"""Compact temporal/spatial CNN with trial-separated epoch selection and refit.

PyTorch is an optional dependency: install the project's ``deep`` extra.
This is a custom compact CNN, not a reproduction of the published EEGNet.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
from torch import nn

from p300_speller.data.preprocessing import ChannelStandardizer
from p300_speller.models.baselines import (
    binary_metrics, chronological_trial_split, retained_trial_split,
)


@dataclass(frozen=True)
class CnnConfig:
    test_fraction: float = 0.2
    validation_fraction: float = 0.2
    input_tmin: float = 0.0
    input_tmax: float = 0.8
    max_epochs: int = 60
    patience: int = 10
    batch_size: int = 64
    learning_rate: float = 0.001
    weight_decay: float = 0.001
    filters: int = 8
    depth_multiplier: int = 2
    temporal_kernel: int = 33
    separable_kernel: int = 9
    dropout: float = 0.5
    num_threads: int = 1

    def validate(self):
        for name in ("test_fraction", "validation_fraction"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 < value < 1:
                raise ValueError(f"{name} must be between 0 and 1")
        for name in ("max_epochs", "patience", "batch_size", "filters", "depth_multiplier",
                     "temporal_kernel", "separable_kernel", "num_threads"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.temporal_kernel % 2 == 0 or self.separable_kernel % 2 == 0:
            raise ValueError("Convolution kernels must be odd")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if not np.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if not np.isfinite([self.input_tmin, self.input_tmax]).all() or self.input_tmin >= self.input_tmax:
            raise ValueError("Require finite input_tmin < input_tmax")


class CompactCNN(nn.Module):
    """Temporal filters, depthwise spatial filters and separable temporal filters."""

    def __init__(self, n_channels, n_times, filters=8, depth_multiplier=2,
                 temporal_kernel=33, separable_kernel=9, dropout=0.5):
        super().__init__()
        if n_channels < 1 or n_times < 32:
            raise ValueError("CNN inputs require channels and at least 32 time samples")
        self.architecture = {
            "n_channels": n_channels, "n_times": n_times, "filters": filters,
            "depth_multiplier": depth_multiplier, "temporal_kernel": temporal_kernel,
            "separable_kernel": separable_kernel, "dropout": dropout,
        }
        width = filters * depth_multiplier
        self.features = nn.Sequential(
            nn.Conv2d(1, filters, (1, temporal_kernel), padding=(0, temporal_kernel // 2), bias=False),
            nn.BatchNorm2d(filters),
            nn.Conv2d(filters, width, (n_channels, 1), groups=filters, bias=False),
            nn.BatchNorm2d(width), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
            nn.Conv2d(width, width, (1, separable_kernel), padding=(0, separable_kernel // 2),
                      groups=width, bias=False),
            nn.Conv2d(width, width, 1, bias=False),
            nn.BatchNorm2d(width), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(width * (n_times // 32), 1)

    def forward(self, X):
        return self.classifier(self.features(X[:, None]).flatten(1)).squeeze(1)


@contextmanager
def _cpu_training(seed, num_threads):
    """Scope RNG, deterministic algorithms and threading to this experiment."""
    previous_threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(num_threads)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.set_num_threads(previous_threads)


def _logits(model, X, batch_size):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch) for batch in X.split(batch_size)])


class CnnPredictor:
    """Inference on full epochs in volts, with the fitted scaler and time crop."""

    classes_ = np.array([0, 1])

    def __init__(self, model, scaler, channels, epoch_times, input_indices, batch_size=64):
        self.model = model.eval()
        self.scaler = scaler
        self.channels = tuple(channels)
        self.epoch_times = np.asarray(epoch_times, dtype=float)
        self.input_indices = np.asarray(input_indices, dtype=int)
        self.batch_size = batch_size

    def predict_proba(self, X, *, channels=None, times=None):
        if channels is not None and tuple(channels) != self.channels:
            raise ValueError("Channel order differs from training data")
        if times is not None and (np.shape(times) != self.epoch_times.shape or
                                  not np.allclose(times, self.epoch_times, rtol=0, atol=1e-12)):
            raise ValueError("Epoch time grid differs from training data")
        array = ChannelStandardizer._array(X)
        if array.shape[1:] != (len(self.channels), len(self.epoch_times)):
            raise ValueError("Epoch shape differs from training data")
        normalized = self.scaler.transform(array)[:, :, self.input_indices]
        tensor = torch.from_numpy(np.ascontiguousarray(normalized, dtype=np.float32))
        probability = torch.sigmoid(_logits(self.model, tensor, self.batch_size)).numpy()
        return np.column_stack([1 - probability, probability])


def save_cnn(predictor, path, metadata=None):
    """Save tensors and primitive metadata; loading uses weights_only=True."""
    torch.save({
        "format_version": 1, "architecture": predictor.model.architecture,
        "state_dict": predictor.model.state_dict(),
        "channel_mean": torch.from_numpy(predictor.scaler.mean_),
        "channel_scale": torch.from_numpy(predictor.scaler.scale_),
        "channels": list(predictor.channels), "epoch_times_s": predictor.epoch_times.tolist(),
        "input_indices": predictor.input_indices.tolist(), "batch_size": predictor.batch_size,
        "metadata": metadata or {},
    }, path)


def load_cnn(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format_version"] != 1:
        raise ValueError("Unsupported CNN checkpoint format")
    # Constructing the module must not change the caller's RNG state.
    with torch.random.fork_rng(devices=[]):
        model = CompactCNN(**checkpoint["architecture"])
    model.load_state_dict(checkpoint["state_dict"])
    scaler = ChannelStandardizer()
    scaler.mean_ = checkpoint["channel_mean"].numpy()
    scaler.scale_ = checkpoint["channel_scale"].numpy()
    scaler.n_channels_in_ = len(checkpoint["channels"])
    return CnnPredictor(model, scaler, checkpoint["channels"], checkpoint["epoch_times_s"],
                        checkpoint["input_indices"], checkpoint["batch_size"])


def _fit(X, y, architecture, config, seed, epochs, validation=None, progress=None, phase="refit"):
    """Fit from scratch; validation, when supplied, only selects epoch count."""
    model = CompactCNN(**architecture)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    positive_weight = float(np.sum(y == 0) / np.sum(y == 1))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight))
    tensor = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    target = torch.from_numpy(y.astype(np.float32))
    if validation is not None:
        X_val, y_val = validation
        val_tensor = torch.from_numpy(np.ascontiguousarray(X_val, dtype=np.float32))
        val_target = torch.from_numpy(y_val.astype(np.float32))
    generator = torch.Generator().manual_seed(seed)
    history, best_auc, best_epoch = [], -np.inf, 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(tensor), generator=generator)
        total_loss = 0.0
        for indices in order.split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(tensor[indices]), target[indices])
            if not torch.isfinite(loss):
                raise ValueError("CNN training loss is not finite")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        row = {"phase": phase, "epoch": epoch, "train_loss": total_loss / len(tensor)}
        if validation is not None:
            logits = _logits(model, val_tensor, config.batch_size)
            row["validation_loss"] = float(criterion(logits, val_target))
            row["validation_roc_auc"] = float(roc_auc_score(y_val, torch.sigmoid(logits).numpy()))
            if row["validation_roc_auc"] > best_auc + 1e-6:
                best_auc, best_epoch = row["validation_roc_auc"], epoch
        history.append(row)
        if progress is not None and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            progress(row)
        if validation is not None and epoch - best_epoch >= config.patience:
            break
    return model.eval(), history, best_epoch, positive_weight


def train_cnn(epochs, source_events, config=CnnConfig(), seed=42, progress=None):
    """Select duration on inner chronological trials, refit, then score holdout.

    Both trial assignments are planned before rejection. Inner normalization,
    batch normalization and class weights never see validation or test epochs.
    Final normalization and refit use all outer training trials for exactly the
    selected number of epochs. The test set is evaluated only after this refit.
    """
    config.validate()
    manifest, train_indices, test_indices = retained_trial_split(epochs, source_events, config.test_fraction)
    training_groups = set(manifest.loc[manifest["split"] == "train", "group"])
    inner = chronological_trial_split(source_events.loc[source_events["group"].isin(training_groups)],
                                      config.validation_fraction)
    fit_groups = set(inner.loc[inner["split"] == "train", "group"])
    val_groups = set(inner.loc[inner["split"] == "test", "group"])
    manifest["selection_split"] = manifest["group"].map(
        {**dict.fromkeys(fit_groups, "fit"), **dict.fromkeys(val_groups, "validation")}
    ).fillna("test")
    metadata = epochs.metadata
    fit_indices = np.flatnonzero(metadata["group"].isin(fit_groups))
    val_indices = np.flatnonzero(metadata["group"].isin(val_groups))
    X = epochs.get_data(copy=False)
    y = (metadata["y"].to_numpy() == 2).astype(int)
    for name, indices in (("inner training", fit_indices), ("validation", val_indices)):
        if set(y[indices]) != {0, 1}:
            raise ValueError(f"Both classes must survive in {name} trials; reduce rejection")
    times = epochs.times
    tolerance = np.min(np.diff(times)) / 2 + 1e-12
    if config.input_tmin < times[0] - tolerance or config.input_tmax > times[-1] + tolerance:
        raise ValueError("CNN input window must lie within the epoch time grid")
    input_indices = np.flatnonzero((times >= config.input_tmin - 1e-12) & (times < config.input_tmax - 1e-12))
    architecture = {
        "n_channels": len(epochs.ch_names), "n_times": len(input_indices), "filters": config.filters,
        "depth_multiplier": config.depth_multiplier, "temporal_kernel": config.temporal_kernel,
        "separable_kernel": config.separable_kernel, "dropout": config.dropout,
    }
    with _cpu_training(seed, config.num_threads):
        inner_scaler = ChannelStandardizer().fit(X[fit_indices])
        _, selection_history, selected_epoch, inner_weight = _fit(
            inner_scaler.transform(X[fit_indices])[:, :, input_indices], y[fit_indices],
            architecture, config, seed, config.max_epochs,
            validation=(inner_scaler.transform(X[val_indices])[:, :, input_indices], y[val_indices]),
            progress=progress, phase="selection",
        )
        # Match initialization and dropout RNG policy when refitting from scratch.
        torch.manual_seed(seed)
        scaler = ChannelStandardizer().fit(X[train_indices])
        model, refit_history, _, final_weight = _fit(
            scaler.transform(X[train_indices])[:, :, input_indices], y[train_indices],
            architecture, config, seed, selected_epoch, progress=progress,
        )
        predictor = CnnPredictor(model, scaler, epochs.ch_names, times, input_indices, config.batch_size)
        probability = predictor.predict_proba(X[test_indices])[:, 1]
    predicted = (probability >= 0.5).astype(int)
    metrics = pd.DataFrame([{
        "model": "compact_cnn", "train_epochs": len(train_indices), "test_epochs": len(test_indices),
        "train_trials": metadata.iloc[train_indices]["group"].nunique(),
        "test_trials": metadata.iloc[test_indices]["group"].nunique(),
        "best_validation_roc_auc": selection_history[selected_epoch - 1]["validation_roc_auc"],
        "selected_epochs": selected_epoch, **binary_metrics(y[test_indices], predicted, probability),
    }])
    predictions = metadata.iloc[test_indices].copy().reset_index(drop=True)
    predictions["model"] = "compact_cnn"
    predictions["is_target"] = y[test_indices]
    predictions["predicted_y"] = predicted + 1
    predictions["target_probability"] = probability
    selection = {
        "metric": "chronological inner-validation ROC-AUC; earliest epoch wins ties",
        "fit_groups": sorted(fit_groups), "validation_groups": sorted(val_groups),
        "fit_epochs": len(fit_indices), "validation_epochs": len(val_indices),
        "selected_epochs": selected_epoch, "selection_epochs_run": len(selection_history),
        "best_validation_roc_auc": float(metrics.iloc[0]["best_validation_roc_auc"]),
        "inner_positive_weight": inner_weight, "refit_positive_weight": final_weight,
        "inner_channel_mean": inner_scaler.mean_.tolist(), "inner_channel_scale": inner_scaler.scale_.tolist(),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "refit": "from scratch on all outer training trials for selected_epochs",
    }
    return {
        "predictor": predictor, "metrics": metrics, "predictions": predictions,
        "split_manifest": manifest, "history": pd.DataFrame(selection_history + refit_history),
        "selection": selection,
    }

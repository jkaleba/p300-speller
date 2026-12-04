"""Synthetic fixtures check leakage and exports, not experimental performance."""

import json
from pathlib import Path
import subprocess
import sys

import joblib
import mne
import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat
import yaml

from p300_speller.models.baselines import (
    BaselineConfig, binary_metrics, chronological_trial_split, train_baselines,
)
from p300_speller.models.features import TemporalMeanFeatures


@pytest.fixture
def baseline_epochs():
    rng = np.random.default_rng(42)
    n_trials = 8
    labels = np.tile([2] + [1] * 5 + [2] + [1] * 5, n_trials)
    trials = np.repeat(np.arange(1, n_trials + 1), 12)
    samples = np.repeat(np.arange(n_trials) * 10000, 12) + np.tile(np.arange(12) * 64, n_trials) + 1000
    metadata = pd.DataFrame({
        "participant": 1, "session": "0", "run": "0", "trial": trials,
        "group": [f"A01/0/0/trial-{trial:02d}" for trial in trials], "sample": samples,
        "stimulus_code": np.tile(np.arange(1, 13), n_trials), "repetition": 1, "y": labels,
    })
    X = rng.normal(0, 1e-6, (len(labels), 2, 81))
    X[labels == 2, :, 35:45] += 2e-6
    events = np.column_stack([samples, np.zeros(len(samples), dtype=int), labels])
    return mne.EpochsArray(
        X, mne.create_info(["Fz", "Pz"], 80, "eeg"), events=events,
        tmin=-0.2, event_id={"NonTarget": 1, "Target": 2}, metadata=metadata, verbose=False,
    )


def small_config():
    return BaselineConfig(cv_folds=2, bin_width=0.1, c_values=(0.1,), lda_shrinkage=("auto",))


def test_time_features_preserve_channel_order_and_use_poststimulus_bins():
    times = tuple(np.arange(-2, 6) / 10)
    X = np.arange(16).reshape(1, 2, 8)
    features = TemporalMeanFeatures(times, 0, 0.4, 0.2).fit_transform(X)
    np.testing.assert_allclose(features, [[2.5, 4.5, 10.5, 12.5]])
    with pytest.raises(ValueError, match="within the epoch"):
        TemporalMeanFeatures(times, 0, 0.8, 0.2).fit(X)
    with pytest.raises(ValueError, match="whole number"):
        TemporalMeanFeatures(times, 0, 0.3, 0.2).fit(X)


def test_chronological_split_and_cv_keep_entire_trials_separate(baseline_epochs):
    result = train_baselines(baseline_epochs, baseline_epochs.metadata.copy(), small_config())
    manifest = result["split_manifest"]
    assert manifest.loc[manifest["split"] == "test", "trial"].tolist() == [7, 8]
    train_groups = set(manifest.loc[manifest["split"] == "train", "group"])
    test_groups = set(manifest.loc[manifest["split"] == "test", "group"])
    validated = set()
    for fold in result["cv_folds"]:
        fit, validation = set(fold["train_groups"]), set(fold["validation_groups"])
        assert fit.isdisjoint(validation)
        assert (fit | validation) == train_groups
        assert (fit | validation).isdisjoint(test_groups)
        assert validated.isdisjoint(validation)
        validated |= validation
    assert validated == train_groups
    assert set(result["metrics"]["model"]) == {"lda", "logistic_regression", "svm"}
    assert result["metrics"]["test_epochs"].eq(24).all()
    for _, frame in result["predictions"].groupby("model"):
        assert set(frame["group"]) == test_groups
        assert frame["sample"].is_unique
        assert frame["target_probability"].between(0, 1).all()
        np.testing.assert_array_equal(frame["predicted_y"], 1 + (frame["target_probability"] >= 0.5))
    assert result["majority_baseline"]["balanced_accuracy"] == 0.5


def test_changing_test_signals_and_labels_cannot_change_training(baseline_epochs):
    epochs = baseline_epochs
    before = train_baselines(epochs, epochs.metadata.copy(), small_config())
    held_out = epochs.metadata["trial"].to_numpy() >= 7
    reference = epochs.get_data()[~held_out].copy()
    epochs._data[held_out] += 1000
    metadata = epochs.metadata.copy()
    metadata.loc[held_out, "y"] = 3 - metadata.loc[held_out, "y"]
    epochs.metadata = metadata
    after = train_baselines(epochs, metadata.copy(), small_config())
    assert before["tuning"] == after["tuning"]
    for name in before["models"]:
        np.testing.assert_allclose(
            before["models"][name].predict_proba(reference),
            after["models"][name].predict_proba(reference), rtol=0, atol=1e-14,
        )
        model = after["models"][name]
        pipeline = model.calibrated_classifiers_[0].estimator if name == "svm" else model
        np.testing.assert_allclose(pipeline.named_steps["scale"].mean_, reference.mean(axis=(0, 2), keepdims=True))


def test_rejection_does_not_move_the_planned_holdout(baseline_epochs):
    original = baseline_epochs.metadata.copy()
    # Simulate rejection of an entire test trial and some training epochs.
    keep = (original["trial"] != 7) & ~((original["trial"] == 1) & (original["stimulus_code"] == 2))
    retained = baseline_epochs[np.flatnonzero(keep.to_numpy())]
    result = train_baselines(retained, original, small_config())
    manifest = result["split_manifest"].set_index("trial")
    assert manifest.loc[[7, 8], "split"].tolist() == ["test", "test"]
    assert manifest.loc[7, "epochs_retained"] == 0
    assert result["predictions"]["trial"].eq(8).all()
    assert result["metrics"]["train_trials"].eq(6).all()


def test_split_rejects_dividing_one_trial_into_multiple_groups(baseline_epochs):
    metadata = baseline_epochs.metadata.copy()
    metadata.loc[0, "group"] = "fake-extra-group"
    with pytest.raises(ValueError, match="multiple groups"):
        chronological_trial_split(metadata)


def test_rejection_cannot_silently_leave_single_class_test_metrics(baseline_epochs):
    original = baseline_epochs.metadata.copy()
    keep = ~((original["trial"] >= 7) & (original["y"] == 2))
    with pytest.raises(ValueError, match="test split"):
        train_baselines(baseline_epochs[np.flatnonzero(keep.to_numpy())], original, small_config())


def test_metrics_treat_target_as_positive():
    metrics = binary_metrics([0, 0, 0, 1, 1], [0, 1, 0, 1, 0], [0.1, 0.8, 0.2, 0.9, 0.4])
    assert {name: metrics[name] for name in ("tn", "fp", "fn", "tp")} == {"tn": 2, "fp": 1, "fn": 1, "tp": 1}
    assert metrics["sensitivity"] == 0.5
    assert metrics["specificity"] == pytest.approx(2 / 3)
    assert metrics["balanced_accuracy"] == pytest.approx(7 / 12)
    assert metrics["roc_auc"] == pytest.approx(5 / 6)


def test_cli_exports_models_predictions_audits_and_reproducible_config(mat_record, tmp_path):
    path, structure = mat_record
    rng = np.random.default_rng(42)
    n_samples = 8 * 2048 + 512
    structure["X"] = rng.normal(0, 2, (n_samples, 8))
    structure["y"] = np.zeros(n_samples, dtype=int)
    structure["y_stim"] = np.zeros(n_samples, dtype=int)
    starts = np.arange(8) * 2048 + 512
    structure["trial"] = starts + 1
    for start in starts:
        for flash in range(12):
            onset = start + flash * 64
            structure["y_stim"][onset:onset + 32] = flash + 1
            structure["y"][onset:onset + 32] = 2 if flash in (0, 6) else 1
    savemat(path, {"data": structure})
    report_dir = tmp_path / "baselines"
    config = {
        "seed": 42, "dataset": {"participants": [2], "raw_dir": str(path.parent)},
        "preprocessing": {}, "training": {"cv_folds": 2, "c_values": [0.1], "lda_shrinkage": ["auto"]},
        "output": {"report_dir": str(tmp_path / "unused")},
    }
    config_path = tmp_path / "baselines.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, str(root / "scripts/train_baselines.py"), "--config", str(config_path),
         "--participant", "1", "--output-dir", str(report_dir), "--reject-uv", "100"],
        cwd=root, capture_output=True, text=True, timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    output = report_dir / "A01"
    predictions = pd.read_csv(output / "predictions.csv")
    assert len(predictions) == 3 * 24
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["participant"] == 1
    assert summary["epochs_dropped"] == 0
    assert len(summary["source_sha256"]) == 64
    assert len(summary["train_groups"]) == 6 and len(summary["test_groups"]) == 2
    effective = yaml.safe_load((output / "config.yaml").read_text(encoding="utf-8"))
    assert effective["dataset"]["participants"] == [1]
    assert effective["preprocessing"]["reject_uv"] == 100
    assert effective["output"]["report_dir"] == str(report_dir)
    assert len(json.loads((output / "cv_folds.json").read_text(encoding="utf-8"))) == 2
    for name in ("lda", "logistic_regression", "svm"):
        model = joblib.load(output / f"{name}.joblib")
        assert model.predict_proba(np.zeros((1, 8, 257))).shape == (1, 2)
    for filename in ("metrics.csv", "aggregate_metrics.csv"):
        assert (report_dir / filename).is_file()
    assert (output / "roc.png").is_file()

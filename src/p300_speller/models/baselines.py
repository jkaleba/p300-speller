"""Tune classical classifiers without sharing spelling trials with the test set."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from p300_speller.data.preprocessing import ChannelStandardizer
from p300_speller.models.features import TemporalMeanFeatures


@dataclass(frozen=True)
class BaselineConfig:
    test_fraction: float = 0.2
    cv_folds: int = 3
    feature_tmin: float = 0.0
    feature_tmax: float = 0.8
    bin_width: float = 0.05
    c_values: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    lda_shrinkage: tuple = ("auto", 0.1, 0.5)

    def validate(self):
        if not np.isfinite(self.test_fraction) or not 0 < self.test_fraction < 1:
            raise ValueError("test_fraction must be between 0 and 1")
        if isinstance(self.cv_folds, bool) or not isinstance(self.cv_folds, int) or self.cv_folds < 2:
            raise ValueError("cv_folds must be an integer of at least 2")
        if not self.c_values or not np.isfinite(self.c_values).all() or np.any(np.asarray(self.c_values) <= 0):
            raise ValueError("c_values must contain finite positive numbers")
        if not self.lda_shrinkage or any(
            value != "auto" and (not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 1)
            for value in self.lda_shrinkage
        ):
            raise ValueError("lda_shrinkage must contain 'auto' or numbers between 0 and 1")


def chronological_trial_split(metadata, test_fraction=0.2):
    """Plan the split from ALL events, before any artifact rejection.

    This is an offline chronological holdout, not a claim that the official
    calibration/feedback word boundaries have been recovered.
    """
    if not np.isfinite(test_fraction) or not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    required = {"participant", "session", "run", "trial", "group", "sample", "y"}
    if not required <= set(metadata) or metadata.empty or metadata[list(required)].isna().any().any():
        raise ValueError("Complete participant, trial, group, sample and label metadata is required")
    if metadata["participant"].nunique() != 1:
        raise ValueError("Train one participant at a time; pooled participants need a different protocol")
    if not metadata["y"].isin([1, 2]).all():
        raise ValueError("Expected original labels 1=NonTarget and 2=Target")
    identity = ["participant", "session", "run", "trial"]
    if (metadata.groupby("group")[identity].nunique() != 1).any().any():
        raise ValueError("Each group must identify exactly one spelling trial")
    if (metadata.groupby(identity)["group"].nunique() != 1).any():
        raise ValueError("A spelling trial cannot be divided into multiple groups")
    if metadata[["session", "run"]].drop_duplicates().shape[0] != 1:
        raise ValueError("Chronological sample ordering currently requires one continuous session/run")
    if metadata["sample"].duplicated().any():
        raise ValueError("Flash onset samples must be unique")
    manifest = metadata.groupby("group", sort=False).agg(
        participant=("participant", "first"), trial=("trial", "first"),
        first_sample=("sample", "min"), last_sample=("sample", "max"),
        events_total=("sample", "size"),
    ).sort_values("first_sample").reset_index()
    if len(manifest) > 1 and np.any(manifest["first_sample"].to_numpy()[1:] <= manifest["last_sample"].to_numpy()[:-1]):
        raise ValueError("Spelling trial groups must not interleave in time")
    n_test = int(np.ceil(len(manifest) * test_fraction))
    if len(manifest) - n_test < 2:
        raise ValueError("Need at least two training trials and one held-out trial")
    manifest["split"] = "train"
    manifest.loc[manifest.index[-n_test:], "split"] = "test"
    return manifest


def binary_metrics(y_true, y_pred, target_probability):
    """Use 1=target internally; preserve original 1/2 labels in exported metadata."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    probability = np.asarray(target_probability)
    if (y_true.ndim != 1 or y_pred.shape != y_true.shape or probability.shape != y_true.shape
            or set(np.unique(y_true)) != {0, 1} or not np.isin(y_pred, [0, 1]).all()
            or not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1))):
        raise ValueError("Metrics require both binary classes and finite target probabilities in [0, 1]")
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def retained_trial_split(epochs, source_events, test_fraction=0.2):
    """Share the pre-rejection holdout and event checks across model families."""
    metadata = epochs.metadata
    if metadata is None or metadata.empty:
        raise ValueError("Epochs must include flash and spelling-trial metadata")
    required = {"participant", "session", "run", "trial", "stimulus_code", "repetition", "sample", "group", "y"}
    if not required <= set(metadata) or not required <= set(source_events):
        raise ValueError("Epoch metadata must retain stimulus, repetition, group, sample and label")
    manifest = chronological_trial_split(source_events, test_fraction)
    original = source_events.set_index("sample")
    if metadata["sample"].duplicated().any() or not metadata["sample"].isin(original.index).all():
        raise ValueError("Retained epochs must be unique events from the original recording")
    for column in sorted(required - {"sample"}):
        if not np.array_equal(metadata[column].to_numpy(), original.loc[metadata["sample"], column].to_numpy()):
            raise ValueError("Epoch metadata is inconsistent with the original events")
    manifest["epochs_retained"] = manifest["group"].map(metadata["group"].value_counts()).fillna(0).astype(int)
    assignment = metadata["group"].map(manifest.set_index("group")["split"])
    train_indices = np.flatnonzero(assignment.to_numpy() == "train")
    test_indices = np.flatnonzero(assignment.to_numpy() == "test")
    y = (metadata["y"].to_numpy() == 2).astype(int)
    for name, indices in (("training", train_indices), ("test", test_indices)):
        if set(y[indices]) != {0, 1}:
            raise ValueError(f"Both target and non-target epochs must survive in the {name} split")
    return manifest, train_indices, test_indices


def train_baselines(epochs, source_events, config=BaselineConfig(), seed=42):
    """Return fitted models, held-out predictions, metrics and split/tuning audits.

    Every learned transform lives inside the pipeline refitted by GridSearchCV.
    The SVM's sigmoid calibration also uses whole-trial held-out folds, with
    an independently fitted scaler in each fold. No test labels are used for
    hyperparameters, calibration, or thresholds (fixed probability >= 0.5).
    """
    config.validate()
    manifest, train_indices, test_indices = retained_trial_split(epochs, source_events, config.test_fraction)
    metadata = epochs.metadata
    X = epochs.get_data(copy=False)
    y = (metadata["y"].to_numpy() == 2).astype(int)
    groups = metadata["group"].to_numpy()[train_indices]
    if len(np.unique(groups)) < config.cv_folds:
        raise ValueError("Not enough retained training trials for cv_folds")
    X_train, y_train = X[train_indices], y[train_indices]
    folds = list(GroupKFold(n_splits=config.cv_folds).split(X_train, y_train, groups))
    fold_audit = []
    for number, (fit, validation) in enumerate(folds, start=1):
        if set(y_train[fit]) != {0, 1} or set(y_train[validation]) != {0, 1}:
            raise ValueError("Each training/validation fold must retain both classes; reduce rejection or cv_folds")
        fold_audit.append({
            "fold": number, "train_groups": sorted(set(groups[fit])),
            "validation_groups": sorted(set(groups[validation])),
            "train_epochs": len(fit), "validation_epochs": len(validation),
        })

    specifications = {
        "lda": (
            LinearDiscriminantAnalysis(solver="lsqr", priors=[0.5, 0.5]),
            {"classifier__shrinkage": list(config.lda_shrinkage)},
        ),
        "logistic_regression": (
            LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=2000, random_state=seed),
            {"classifier__C": list(config.c_values)},
        ),
        "svm": (
            LinearSVC(class_weight="balanced", dual=False, max_iter=10000, random_state=seed),
            {"classifier__C": list(config.c_values)},
        ),
    }
    models, results, predictions, tuning = {}, [], [], []
    for name, (classifier, grid) in specifications.items():
        pipeline = Pipeline([
            ("scale", ChannelStandardizer()),
            ("features", TemporalMeanFeatures(
                tuple(epochs.times), config.feature_tmin, config.feature_tmax, config.bin_width,
            )),
            ("classifier", classifier),
        ])
        search = GridSearchCV(pipeline, grid, scoring="roc_auc", cv=folds, n_jobs=1, error_score="raise")
        search.fit(X_train, y_train)
        model = search.best_estimator_
        if name == "svm":
            # Passing precomputed group folds avoids SVC's epoch-wise internal CV.
            model = CalibratedClassifierCV(clone(model), method="sigmoid", cv=folds, ensemble=False)
            model.fit(X_train, y_train)
        models[name] = model
        target_column = list(model.classes_).index(1)
        probability = model.predict_proba(X[test_indices])[:, target_column]
        predicted = (probability >= 0.5).astype(int)
        results.append({
            "model": name, "train_epochs": len(train_indices), "test_epochs": len(test_indices),
            "train_trials": len(set(groups)), "test_trials": metadata.iloc[test_indices]["group"].nunique(),
            "best_cv_roc_auc": float(search.best_score_),
            **binary_metrics(y[test_indices], predicted, probability),
        })
        frame = metadata.iloc[test_indices].copy().reset_index(drop=True)
        frame["model"] = name
        frame["is_target"] = y[test_indices]
        frame["predicted_y"] = predicted + 1
        frame["target_probability"] = probability
        predictions.append(frame)
        for index, parameters in enumerate(search.cv_results_["params"]):
            tuning.append({
                "model": name, "parameters": parameters,
                "mean_cv_roc_auc": float(search.cv_results_["mean_test_score"][index]),
                "std_cv_roc_auc": float(search.cv_results_["std_test_score"][index]),
                "selected": bool(index == search.best_index_),
            })
    return {
        "models": models, "metrics": pd.DataFrame(results),
        "predictions": pd.concat(predictions, ignore_index=True),
        "split_manifest": manifest, "cv_folds": fold_audit, "tuning": tuning,
        "majority_baseline": binary_metrics(y[test_indices], np.zeros(len(test_indices)), np.zeros(len(test_indices))),
    }

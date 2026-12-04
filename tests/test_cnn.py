"""Synthetic checks for isolation, deterministic refit and usable CNN artifacts."""

import json
from pathlib import Path
import subprocess
import sys

import mne
import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat
import yaml

torch = pytest.importorskip("torch", reason="CNN tests require the optional deep extra")

from p300_speller.models.baselines import chronological_trial_split
from p300_speller.models.cnn import CnnConfig, load_cnn, save_cnn, train_cnn


@pytest.fixture(scope="module", autouse=True)
def small_cpu_tests():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def cnn_epochs():
    rng = np.random.default_rng(42)
    trials = np.repeat(np.arange(1, 9), 12)
    labels = np.tile([2] + [1] * 5 + [2] + [1] * 5, 8)
    samples = np.repeat(np.arange(8) * 10000, 12) + np.tile(np.arange(12) * 64, 8) + 1000
    metadata = pd.DataFrame({
        "participant": 1, "session": "0", "run": "0", "trial": trials,
        "group": [f"A01/0/0/trial-{trial:02d}" for trial in trials], "sample": samples,
        "stimulus_code": np.tile(np.arange(1, 13), 8), "repetition": 1, "y": labels,
    })
    X = rng.normal(0, 1e-6, (96, 2, 81))
    X[labels == 2, :, 35:45] += 2e-6
    events = np.column_stack([samples, np.zeros(96, dtype=int), labels])
    return mne.EpochsArray(X, mne.create_info(["Fz", "Pz"], 80, "eeg"), events=events,
                           tmin=-0.2, event_id={"NonTarget": 1, "Target": 2}, metadata=metadata, verbose=False)


def small_config():
    return CnnConfig(max_epochs=3, patience=3, filters=2, depth_multiplier=1,
                     temporal_kernel=9, separable_kernel=5, batch_size=24, dropout=0.1)


def test_shared_holdout_inner_scaling_and_refit_duration(cnn_epochs):
    result = train_cnn(cnn_epochs, cnn_epochs.metadata.copy(), small_config())
    manifest = result["split_manifest"]
    reference = chronological_trial_split(cnn_epochs.metadata)
    pd.testing.assert_frame_equal(manifest[reference.columns], reference)
    assert manifest.query("selection_split == 'fit'")["trial"].tolist() == [1, 2, 3, 4]
    assert manifest.query("selection_split == 'validation'")["trial"].tolist() == [5, 6]
    assert manifest.query("split == 'test'")["trial"].tolist() == [7, 8]
    X = cnn_epochs.get_data()
    trial = cnn_epochs.metadata["trial"].to_numpy()
    np.testing.assert_allclose(result["selection"]["inner_channel_mean"], X[trial <= 4].mean(axis=(0, 2), keepdims=True))
    np.testing.assert_allclose(result["predictor"].scaler.mean_, X[trial <= 6].mean(axis=(0, 2), keepdims=True))
    history = result["history"]
    selected = result["selection"]["selected_epochs"]
    assert selected == int(history.query("phase == 'selection'")["validation_roc_auc"].idxmax()) + 1
    assert history.query("phase == 'refit'")["epoch"].tolist() == list(range(1, selected + 1))
    assert result["metrics"].iloc[0]["test_epochs"] == 24
    assert set(result["predictions"]["trial"]) == {7, 8}


def test_test_signals_and_labels_cannot_change_training_or_selection(cnn_epochs):
    before = train_cnn(cnn_epochs, cnn_epochs.metadata.copy(), small_config())
    held_out = cnn_epochs.metadata["trial"].to_numpy() >= 7
    cnn_epochs._data[held_out] += 0.1
    changed = cnn_epochs.metadata.copy()
    changed.loc[held_out, "y"] = 3 - changed.loc[held_out, "y"]
    cnn_epochs.metadata = changed
    after = train_cnn(cnn_epochs, changed.copy(), small_config())
    assert before["selection"] == after["selection"]
    pd.testing.assert_frame_equal(before["history"], after["history"])
    for key, tensor in before["predictor"].model.state_dict().items():
        torch.testing.assert_close(tensor, after["predictor"].model.state_dict()[key], rtol=0, atol=0)
    np.testing.assert_array_equal(before["predictor"].scaler.mean_, after["predictor"].scaler.mean_)


def test_validation_never_updates_inner_normalization_or_network(cnn_epochs):
    before = train_cnn(cnn_epochs, cnn_epochs.metadata.copy(), small_config())
    validation = cnn_epochs.metadata["trial"].isin([5, 6]).to_numpy()
    cnn_epochs._data[validation] += 0.01
    after = train_cnn(cnn_epochs, cnn_epochs.metadata.copy(), small_config())
    assert before["selection"]["inner_channel_mean"] == after["selection"]["inner_channel_mean"]
    assert before["selection"]["inner_channel_scale"] == after["selection"]["inner_channel_scale"]
    # Equal fixed-duration inner training loss also checks batchnorm/dropout isolation.
    pd.testing.assert_series_equal(before["history"].query("phase == 'selection'")["train_loss"],
                                   after["history"].query("phase == 'selection'")["train_loss"])


def test_rejection_preserves_both_planned_trial_assignments(cnn_epochs):
    original = cnn_epochs.metadata.copy()
    keep = ~original["trial"].isin([6, 8])
    retained = cnn_epochs[np.flatnonzero(keep.to_numpy())]
    result = train_cnn(retained, original, small_config())
    manifest = result["split_manifest"].set_index("trial")
    assert manifest.loc[6, "selection_split"] == "validation"
    assert manifest.loc[8, "split"] == "test"
    assert manifest.loc[[6, 8], "epochs_retained"].eq(0).all()
    assert result["predictions"]["trial"].eq(7).all()
    assert result["metrics"].iloc[0]["train_trials"] == 5
    no_validation = cnn_epochs[np.flatnonzero(~original["trial"].isin([5, 6]).to_numpy())]
    with pytest.raises(ValueError, match="validation trials"):
        train_cnn(no_validation, original, small_config())


def test_checkpoint_reproduces_predictions_and_checks_input_contract(cnn_epochs, tmp_path):
    result = train_cnn(cnn_epochs, cnn_epochs.metadata.copy(), small_config())
    path = tmp_path / "compact_cnn.pt"
    save_cnn(result["predictor"], path, {"seed": 42, "epoch_unit": "V"})
    loaded = load_cnn(path)
    X = cnn_epochs.get_data()[cnn_epochs.metadata["trial"].to_numpy() >= 7]
    probability = loaded.predict_proba(X, channels=cnn_epochs.ch_names, times=cnn_epochs.times)
    np.testing.assert_allclose(probability[:, 1], result["predictions"]["target_probability"], rtol=0, atol=0)
    np.testing.assert_allclose(probability.sum(axis=1), 1)
    with pytest.raises(ValueError, match="Channel order"):
        loaded.predict_proba(X, channels=["Pz", "Fz"])
    with pytest.raises(ValueError, match="time grid"):
        loaded.predict_proba(X, times=cnn_epochs.times + 0.01)
    with pytest.raises(ValueError, match="Epoch shape"):
        loaded.predict_proba(X[:, :, :-1])
    with pytest.raises(ValueError, match="finite"):
        loaded.predict_proba(X * np.nan)


def test_cli_exports_comparable_models_and_replayable_config(mat_record, tmp_path):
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
    config = {
        "seed": 42, "dataset": {"participants": [2], "raw_dir": str(path.parent)},
        "preprocessing": {}, "training": {"max_epochs": 2, "patience": 1, "filters": 2},
        "baselines": {"cv_folds": 2, "c_values": [0.1], "lda_shrinkage": ["auto"]},
        "output": {"report_dir": str(tmp_path / "unused")},
    }
    config_path = tmp_path / "cnn.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / "cnn"
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, str(root / "scripts/train_cnn.py"), "--config", str(config_path),
         "--participant", "1", "--output-dir", str(output), "--reject-uv", "100"],
        cwd=root, capture_output=True, text=True, timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    participant_dir = output / "A01"
    predictions = pd.read_csv(participant_dir / "predictions.csv")
    assert len(predictions) == 4 * 24
    assert predictions.groupby("model")["sample"].apply(list).map(tuple).nunique() == 1
    assert (participant_dir / "comparison.png").is_file()
    summary = json.loads((participant_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["test_groups"]) == 2
    assert len(summary["source_sha256"]) == 64
    assert summary["preprocessing"]["reject_uv"] == 100
    effective = yaml.safe_load((participant_dir / "config.yaml").read_text(encoding="utf-8"))
    assert effective["dataset"]["participants"] == [1]
    assert effective["baselines"]["test_fraction"] == effective["training"]["test_fraction"]
    model = load_cnn(participant_dir / "compact_cnn.pt")
    assert model.predict_proba(np.zeros((1, 8, 257))).shape == (1, 2)
    for name in ("lda", "logistic_regression", "svm"):
        assert (participant_dir / f"{name}.joblib").is_file()
    for filename in ("metrics.csv", "aggregate_metrics.csv"):
        assert (output / filename).is_file()

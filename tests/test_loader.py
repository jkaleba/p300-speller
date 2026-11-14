from pathlib import Path
from io import BytesIO
from urllib.error import URLError

import numpy as np
import pytest
from scipy.io import savemat

from p300_speller.data.loader import (
    DatasetFormatError, DatasetUnavailableError, fetch_participant, load_participant, read_recording,
)


def test_sustained_states_become_onsets_and_preserve_groups(mat_record):
    path, structure = mat_record
    recording = read_recording(path, 1)
    assert len(recording.events) == 24  # 24 onsets, not 768 illuminated samples.
    assert recording.events["class_name"].value_counts().to_dict() == {"NonTarget": 20, "Target": 4}
    np.testing.assert_array_equal(recording.trial_starts, structure["trial"] - 1)
    assert recording.events["sample"].iloc[0] == 512
    assert recording.events.groupby("trial").size().tolist() == [12, 12]
    assert recording.events["group"].nunique() == 2
    assert recording.events["repetition"].unique().tolist() == [1]
    assert recording.events["stimulus_code"].iloc[0] == 1
    assert recording.events["stimulus_name"].iloc[0] == "Row1"  # Preserved, not reinterpreted.
    np.testing.assert_allclose(recording.raw.get_data(), structure["X"].T * 1e-6)
    assert recording.raw.info["sfreq"] == 256
    assert len(recording.source_sha256) == 64


@pytest.mark.parametrize("fault", ["misaligned", "fractional_trial", "bad_repetition", "nan", "short_y"])
def test_invalid_metadata_is_rejected(mat_record, fault):
    path, data = mat_record
    if fault == "misaligned":
        data["y"][512] = 0
    elif fault == "fractional_trial":
        data["trial"] = np.array([513.5, 3073])
    elif fault == "bad_repetition":
        data["y_stim"][512:544] = 2
    elif fault == "nan":
        data["X"][0, 0] = np.nan
    else:
        data["y"] = data["y"][:-1]
    savemat(path, {"data": data})
    with pytest.raises(DatasetFormatError):
        read_recording(path, 1)


def test_missing_dataset_does_not_download_by_default(tmp_path, monkeypatch):
    def unexpected_network(*args, **kwargs):
        pytest.fail("Network called without opt-in")
    monkeypatch.setattr("p300_speller.data.loader.urlopen", unexpected_network)
    with pytest.raises(FileNotFoundError, match="--download"):
        load_participant(1, tmp_path)


def test_failed_download_is_actionable_and_leaves_no_partial_cache(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise URLError("test-only unavailable server")
    monkeypatch.setattr("p300_speller.data.loader.urlopen", unavailable)
    with pytest.raises(DatasetUnavailableError, match="manually"):
        fetch_participant(1, tmp_path, download=True)
    assert list(tmp_path.iterdir()) == []


def test_truncated_download_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr("p300_speller.data.loader.urlopen", lambda *args, **kwargs: BytesIO(b""))
    with pytest.raises(DatasetUnavailableError, match="manually"):
        fetch_participant(1, tmp_path, download=True)
    assert list(tmp_path.iterdir()) == []


def test_empty_cached_file_has_clear_format_error(tmp_path):
    path = tmp_path / "A01.mat"
    path.write_bytes(b"")
    with pytest.raises(DatasetFormatError, match="Cannot read"):
        read_recording(path, 1)


@pytest.mark.parametrize("participant", [0, 9, -1, True, 1.5])
def test_invalid_participant(participant, tmp_path):
    with pytest.raises(ValueError, match="1 to 8"):
        load_participant(participant, tmp_path)


def test_real_a01_if_cached():
    path = Path(__file__).resolve().parents[1] / "data/raw/A01.mat"
    if not path.is_file():
        pytest.skip("Optional integration test: real A01.mat is not cached")
    recording = read_recording(path, 1)
    assert recording.raw.n_times == 347704
    assert len(recording.trial_starts) == 35
    assert len(recording.events) == 4200
    assert recording.events["y"].value_counts().to_dict() == {1: 3500, 2: 700}
    assert recording.events.groupby("trial").size().eq(120).all()
    assert recording.events["repetition"].max() == 10

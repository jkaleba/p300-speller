import numpy as np
import pytest
from scipy.signal import periodogram
from sklearn.exceptions import NotFittedError

from p300_speller.data.loader import read_recording
from p300_speller.data.preprocessing import ChannelStandardizer, PreprocessingConfig, make_epochs


def test_epoch_timing_baseline_metadata_and_nonmutation(mat_record):
    recording = read_recording(mat_record[0], 1)
    original = recording.raw.get_data().copy()
    epochs = make_epochs(recording, PreprocessingConfig())
    assert epochs.get_data().shape == (24, 8, 257)
    assert epochs.metadata["sample"].tolist() == recording.events["sample"].tolist()
    assert epochs.metadata["trial"].tolist() == recording.events["trial"].tolist()
    baseline = (epochs.times >= -0.2) & (epochs.times <= 0)
    np.testing.assert_allclose(epochs.get_data()[:, :, baseline].mean(axis=-1), 0, atol=1e-18)
    np.testing.assert_array_equal(recording.raw.get_data(), original)


def test_filtering_does_not_share_signal_between_spelling_trials(mat_record):
    recording = read_recording(mat_record[0], 1)
    before = make_epochs(recording, PreprocessingConfig())
    # Change all samples from the second block's boundary onward.
    groups = list(recording.events.groupby("trial"))
    boundary = (groups[0][1]["sample"].iloc[-1] + groups[1][1]["sample"].iloc[0]) // 2
    recording.raw._data[:, boundary:] += 50e-6
    after = make_epochs(recording, PreprocessingConfig())
    mask = before.metadata["trial"].to_numpy() == 1
    np.testing.assert_array_equal(before.get_data()[mask], after.get_data()[mask])


def test_bandpass_suppresses_high_frequency_test_component(mat_record):
    recording = read_recording(mat_record[0], 1)
    t = np.arange(recording.raw.n_times) / 256
    recording.raw._data[:] = (np.sin(2 * np.pi * 5 * t) + np.sin(2 * np.pi * 70 * t)) * 1e-6
    epochs = make_epochs(recording, PreprocessingConfig())
    freq, power = periodogram(epochs.get_data()[0, 0], fs=256)
    assert power[np.argmin(abs(freq - 70))] < power[np.argmin(abs(freq - 5))] * 1e-3


def test_artifact_rejection_keeps_metadata_aligned(mat_record):
    recording = read_recording(mat_record[0], 1)
    # A deterministic large burst is restricted to the second trial.
    t = np.arange(256) / 256
    recording.raw._data[:, 3072:3328] += 1000e-6 * np.sin(2 * np.pi * 5 * t)
    epochs = make_epochs(recording, PreprocessingConfig(reject_uv=100))
    assert 0 < len(epochs) < 24
    assert len(epochs.metadata) == len(epochs)
    assert len(epochs.drop_log) == 24
    assert sum(bool(reason) for reason in epochs.drop_log) == 24 - len(epochs)


@pytest.mark.parametrize("kwargs", [
    {"h_freq": 128}, {"l_freq": 30}, {"baseline": (-0.3, 0)},
    {"baseline": (-0.1, 0.1)}, {"reject_uv": -1}, {"tmin": 0.1}, {"filter_order": 0},
])
def test_invalid_preprocessing_parameters(kwargs):
    with pytest.raises(ValueError):
        PreprocessingConfig(**kwargs).validate(256)


def test_scaler_uses_training_statistics_only():
    train = np.arange(48, dtype=float).reshape(4, 2, 6)
    held_out = train + 1000
    scaler = ChannelStandardizer().fit(train)
    mean = scaler.mean_.copy()
    transformed = scaler.transform(held_out)
    np.testing.assert_array_equal(scaler.mean_, mean)
    np.testing.assert_allclose(transformed, (held_out - train.mean(axis=(0, 2), keepdims=True)) / train.std(axis=(0, 2), keepdims=True))
    assert transformed.mean() > 10
    np.testing.assert_allclose(scaler.transform(train).mean(axis=(0, 2)), 0, atol=1e-14)
    with pytest.raises(NotFittedError):
        ChannelStandardizer().transform(train)
    with pytest.raises(ValueError, match="Channel count"):
        scaler.transform(np.ones((1, 3, 6)))

"""Trial-isolated filtering and epoching; train-only normalization for later ML."""

from dataclasses import dataclass

import mne
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from p300_speller.data.loader import EVENT_ID, Recording


@dataclass(frozen=True)
class PreprocessingConfig:
    l_freq: float = 0.5
    h_freq: float = 20.0
    filter_order: int = 4
    tmin: float = -0.2
    tmax: float = 0.8
    baseline: tuple[float, float] = (-0.2, 0.0)
    reject_uv: float | None = None

    def validate(self, sfreq: float) -> None:
        values = [self.l_freq, self.h_freq, self.tmin, self.tmax, *self.baseline]
        if not np.isfinite(values).all():
            raise ValueError("Preprocessing parameters must be finite")
        if not 0 < self.l_freq < self.h_freq < sfreq / 2:
            raise ValueError("Require 0 < l_freq < h_freq < Nyquist frequency")
        if isinstance(self.filter_order, bool) or not isinstance(self.filter_order, int) or self.filter_order < 1:
            raise ValueError("filter_order must be a positive integer")
        if not self.tmin < 0 < self.tmax:
            raise ValueError("Epoch window must include a prestimulus baseline and poststimulus EEG")
        if not self.tmin <= self.baseline[0] < self.baseline[1] <= 0:
            raise ValueError("baseline must lie within the prestimulus epoch interval")
        if self.reject_uv is not None and (not np.isfinite(self.reject_uv) or self.reject_uv <= 0):
            raise ValueError("reject_uv must be positive or null")


def make_epochs(recording: Recording, config: PreprocessingConfig) -> mne.Epochs:
    """Filter each spelling trial independently, then epoch flash onsets.

    Boundaries bisect the idle interval between the previous trial's last flash
    onset and the next trial's first onset. No signal sample is shared between
    blocks. Filtering is offline, zero-phase Butterworth IIR. Overlapping epochs
    within a trial are expected; future splits must keep entire trials together.
    """
    raw = recording.raw
    sfreq = raw.info["sfreq"]
    config.validate(sfreq)
    groups = list(recording.events.groupby("trial", sort=True))
    boundaries = [0] + [
        (int(previous["sample"].iloc[-1]) + int(following["sample"].iloc[0])) // 2
        for (_, previous), (_, following) in zip(groups[:-1], groups[1:])
    ] + [raw.n_times]
    result = []
    for idx, (_, metadata) in enumerate(groups):
        block = raw.copy().crop(
            tmin=boundaries[idx] / sfreq, tmax=(boundaries[idx + 1] - 1) / sfreq,
        )
        block.filter(
            config.l_freq, config.h_freq, method="iir", phase="zero",
            iir_params={"order": config.filter_order, "ftype": "butter"}, verbose=False,
        )
        samples = metadata["sample"].to_numpy() + raw.first_samp
        events = np.column_stack([samples, np.zeros(len(samples), dtype=int), metadata["y"].to_numpy()])
        epochs = mne.Epochs(
            block, events, event_id=EVENT_ID, tmin=config.tmin, tmax=config.tmax,
            baseline=tuple(config.baseline), picks="eeg", preload=True,
            metadata=metadata.reset_index(drop=True),
            reject={"eeg": config.reject_uv * 1e-6} if config.reject_uv is not None else None,
            reject_by_annotation=True, on_missing="ignore", verbose=False,
        )
        result.append(epochs)
    epochs = mne.concatenate_epochs(result, verbose=False)
    if not len(epochs):
        raise ValueError("No usable epochs remain; inspect epoch boundaries and artifact threshold")
    return epochs


class ChannelStandardizer(TransformerMixin, BaseEstimator):
    """Sklearn-compatible per-channel scaling fitted on training epochs only.

    Input shape: (epochs, channels, times). Use inside an ML Pipeline after a
    group split. Exploration exports unnormalized volts to avoid fitting on
    future held-out observations.
    """

    @staticmethod
    def _array(X: np.ndarray) -> np.ndarray:
        array = np.asarray(X, dtype=np.float64)
        if array.ndim != 3 or 0 in array.shape or not np.isfinite(array).all():
            raise ValueError("Expected finite, nonempty (epochs, channels, times) data")
        return array

    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        array = self._array(X)
        self.n_channels_in_ = array.shape[1]
        self.mean_ = array.mean(axis=(0, 2), keepdims=True)
        self.scale_ = array.std(axis=(0, 2), keepdims=True)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ["mean_", "scale_"])
        array = self._array(X)
        if array.shape[1] != self.n_channels_in_:
            raise ValueError("Channel count differs from training data")
        return (array - self.mean_) / self.scale_

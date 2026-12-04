"""Compact channel-by-time features for classical ERP classifiers."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class TemporalMeanFeatures(TransformerMixin, BaseEstimator):
    """Average each channel in consecutive time bins, then flatten.

    Input is (epochs, channels, times). The supplied time grid is part of the
    saved estimator, so the same epoch grid must be used at inference.
    """

    def __init__(self, times, tmin=0.0, tmax=0.8, bin_width=0.05):
        self.times = times
        self.tmin = tmin
        self.tmax = tmax
        self.bin_width = bin_width

    def _array(self, X):
        array = np.asarray(X, dtype=float)
        if (array.ndim != 3 or 0 in array.shape or not np.isfinite(array).all()
                or array.shape[2] != len(self.times)):
            raise ValueError("Expected finite (epochs, channels, times) data matching the time grid")
        return array

    def fit(self, X, y=None):
        array = self._array(X)
        times = np.asarray(self.times, dtype=float)
        if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0)):
            raise ValueError("times must be a finite, strictly increasing time grid")
        if (not np.isfinite([self.tmin, self.tmax, self.bin_width]).all()
                or self.bin_width <= 0 or self.tmin >= self.tmax):
            raise ValueError("Require finite tmin < tmax and positive bin_width")
        n_bins = (self.tmax - self.tmin) / self.bin_width
        if not np.isclose(n_bins, round(n_bins)):
            raise ValueError("Feature window must contain a whole number of time bins")
        # Allow the half-sample rounding used when MNE constructs epochs.
        tolerance = np.min(np.diff(times)) / 2 + 1e-12
        if self.tmin < times[0] - tolerance or self.tmax > times[-1] + tolerance:
            raise ValueError("Feature window must lie within the epoch time grid")
        edges = np.linspace(self.tmin, self.tmax, round(n_bins) + 1)
        self.bin_indices_ = [
            np.flatnonzero((times >= left - 1e-12) & (times < right - 1e-12))
            for left, right in zip(edges[:-1], edges[1:])
        ]
        if any(len(indices) == 0 for indices in self.bin_indices_):
            raise ValueError("Every feature time bin must contain at least one sample")
        self.n_channels_in_ = array.shape[1]
        self.n_features_out_ = self.n_channels_in_ * len(self.bin_indices_)
        return self

    def transform(self, X):
        check_is_fitted(self, ["bin_indices_", "n_channels_in_"])
        array = self._array(X)
        if array.shape[1] != self.n_channels_in_:
            raise ValueError("Channel count differs from training data")
        means = np.stack([array[:, :, indices].mean(axis=-1) for indices in self.bin_indices_], axis=-1)
        return means.reshape(len(array), -1)

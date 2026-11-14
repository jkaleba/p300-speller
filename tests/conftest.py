"""Small deterministic fixtures test mechanics; these are not experimental EEG."""

import numpy as np
import pytest
from scipy.io import savemat


@pytest.fixture
def mat_record(tmp_path):
    n_samples = 5500
    time = np.arange(n_samples) / 256
    # Test-only waveforms: never used for project plots or performance reports.
    X = np.column_stack([(i + 1) * np.sin(2 * np.pi * 5 * time) for i in range(8)])
    y = np.zeros(n_samples, dtype=int)
    stimulus = np.zeros(n_samples, dtype=int)
    starts = np.array([512, 3072])
    for start in starts:
        for i in range(12):
            onset = start + i * 64
            stimulus[onset:onset + 32] = i + 1
            y[onset:onset + 32] = 2 if i in (0, 6) else 1
    structure = {
        "X": X, "y": y, "y_stim": stimulus, "trial": starts + 1,
        "channels": np.array(["Fz", "Cz", "Pz", "Oz", "P3", "P4", "PO7", "PO8"], dtype=object),
        "classes": np.array(["NonTarget", "Target"], dtype=object),
        "classes_stim": np.array([f"Row{i}" for i in range(1, 7)] + [f"Col{i}" for i in range(1, 7)], dtype=object),
    }
    path = tmp_path / "A01.mat"
    savemat(path, {"data": structure})
    return path, structure

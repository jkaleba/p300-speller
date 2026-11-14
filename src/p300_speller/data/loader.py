"""Load the official Santa Lucia MAT distribution without losing trial metadata.

Interface verified against A01.mat and MOABB's BNCI2014_008 conversion.
The MAT file uses microvolts, sustained sample-aligned stimulus states, and
one-based trial start samples. See docs/dataset.md for provenance and caveats.
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import mne
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.io.matlab import MatReadError

BASE_URL = "https://lampx.tugraz.at/~bci/database/008-2014/"
SFREQ = 256.0  # Official protocol; the MAT structure has no fs field.
EVENT_ID = {"NonTarget": 1, "Target": 2}


class DatasetUnavailableError(RuntimeError):
    """A required real recording could not be downloaded."""


class DatasetFormatError(ValueError):
    """The file does not match the verified BNCI 2014-008 interface."""


@dataclass
class Recording:
    """One participant's continuous recording and one row per flash onset.

    sample and trial_starts are zero-based. Trial IDs are one-based. Neither
    y nor class_name is an inference feature: both contain ground truth.
    """

    participant: int
    raw: mne.io.BaseRaw
    events: pd.DataFrame
    trial_starts: np.ndarray
    source_path: Path
    source_sha256: str
    source_fields: tuple[str, ...]
    session: str = "0"
    run: str = "0"


def _participant_id(participant: int) -> None:
    if isinstance(participant, bool) or not isinstance(participant, int) or not 1 <= participant <= 8:
        raise ValueError("participant must be an integer from 1 to 8")


def fetch_participant(participant: int, raw_dir: str | Path, *, download: bool = False) -> Path:
    """Return a cached official MAT file; network access is opt-in.

    Downloads are written to a temporary sibling, then atomically renamed.
    A failed download never leaves a partial file at the final cache path.
    """
    _participant_id(participant)
    path = Path(raw_dir).expanduser().resolve() / f"A{participant:02d}.mat"
    if path.is_file():
        return path
    if not download:
        raise FileNotFoundError(
            f"Missing real recording: {path}. Run exploration with --download or "
            f"place the official A{participant:02d}.mat file in {path.parent}."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".mat.part")
    try:
        with urlopen(BASE_URL + path.name, timeout=60) as response, temporary.open("wb") as dest:
            while block := response.read(1024 * 1024):
                dest.write(block)
        # Detect HTTP success pages or truncated downloads before caching them.
        if "data" not in loadmat(temporary, variable_names=["data"], simplify_cells=True):
            raise ValueError("download contains no MATLAB data structure")
        temporary.replace(path)
    except (OSError, URLError, ValueError, TypeError, MatReadError, EOFError) as exc:
        temporary.unlink(missing_ok=True)
        raise DatasetUnavailableError(
            f"Could not download {BASE_URL + path.name}: {exc}. "
            f"Download it manually and place it at {path}. No substitute data was generated."
        ) from exc
    return path


def _integers(value: object, name: str) -> np.ndarray:
    array = np.asarray(value).reshape(-1)
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise DatasetFormatError(f"{name} must contain finite numeric integers")
    if not np.equal(array, np.floor(array)).all():
        raise DatasetFormatError(f"{name} contains fractional values")
    return array.astype(np.int64)


def read_recording(path: str | Path, participant: int) -> Recording:
    """Parse real EEG and preserve flash codes, names and spelling trial IDs.

    Stimulus names are retained verbatim, without resolving the conflict between
    classes_stim and the official diagram. Repetition is assigned only after
    verifying that each consecutive 12-flash block contains all 12 codes once.
    """
    _participant_id(participant)
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Recording does not exist: {path}")
    try:
        structure = loadmat(path, simplify_cells=True)["data"]
    except (KeyError, ValueError, OSError, TypeError, NotImplementedError, MatReadError, EOFError) as exc:
        raise DatasetFormatError(f"Cannot read the official MAT structure at {path}: {exc}") from exc
    required = {"X", "y", "y_stim", "trial", "channels", "classes", "classes_stim"}
    if not isinstance(structure, dict) or not required <= structure.keys():
        raise DatasetFormatError(f"Expected data structure with fields {sorted(required)}")
    eeg = np.asarray(structure["X"], dtype=np.float64)
    channels = [str(ch) for ch in np.asarray(structure["channels"]).reshape(-1)]
    if eeg.ndim != 2 or eeg.shape[1] != 8 or len(channels) != 8 or len(set(channels)) != 8:
        raise DatasetFormatError("Expected X with shape (samples, 8) and eight unique channel names")
    if not np.isfinite(eeg).all():
        raise DatasetFormatError("X contains non-finite EEG samples")
    labels = _integers(structure["y"], "y")
    stimulus = _integers(structure["y_stim"], "y_stim")
    trial_starts = _integers(structure["trial"], "trial") - 1
    classes = [str(c) for c in np.asarray(structure["classes"]).reshape(-1)]
    stim_names = [str(c) for c in np.asarray(structure["classes_stim"]).reshape(-1)]
    if classes != ["NonTarget", "Target"] or len(stim_names) != 12:
        raise DatasetFormatError("Unexpected classes or classes_stim encoding")
    if len(labels) != len(eeg) or len(stimulus) != len(eeg):
        raise DatasetFormatError("X, y and y_stim must have the same sample count")
    if not np.isin(labels, [0, 1, 2]).all() or not np.isin(stimulus, np.arange(13)).all():
        raise DatasetFormatError("Unexpected target or flash code")
    if not np.array_equal(labels > 0, stimulus > 0):
        raise DatasetFormatError("Target and flash states are not sample-aligned")
    if (len(trial_starts) == 0 or trial_starts[0] < 0 or trial_starts[-1] >= len(eeg)
            or np.any(np.diff(trial_starts) <= 0)):
        raise DatasetFormatError("trial must contain ordered one-based sample positions within X")

    onsets = np.flatnonzero((stimulus > 0) & (stimulus != np.r_[0, stimulus[:-1]]))
    if not len(onsets):
        raise DatasetFormatError("No flash onsets found")
    # Ensure labels do not change within an illuminated flash.
    if np.any((stimulus[1:] == stimulus[:-1]) & (stimulus[1:] > 0)
              & (labels[1:] != labels[:-1])):
        raise DatasetFormatError("Target state changes inside a flash")
    trial_ids = np.searchsorted(trial_starts, onsets, side="right")
    if np.any(trial_ids == 0) or set(trial_ids) != set(range(1, len(trial_starts) + 1)):
        raise DatasetFormatError("Every flash must belong to a nonempty spelling trial")
    events = pd.DataFrame({
        "participant": participant, "session": "0", "run": "0",
        "sample": onsets, "onset_s": onsets / SFREQ, "trial": trial_ids,
        "stimulus_code": stimulus[onsets],
        "stimulus_name": [stim_names[s - 1] for s in stimulus[onsets]],
        "y": labels[onsets], "class_name": [classes[y - 1] for y in labels[onsets]],
    })
    # Names are globally unique across participants; use these for future splits.
    events["group"] = [f"A{participant:02d}/0/0/trial-{trial:02d}" for trial in trial_ids]
    events["flash_in_trial"] = events.groupby("trial").cumcount() + 1
    for _, group in events.groupby("trial", sort=False):
        codes = group["stimulus_code"].to_numpy()
        if len(codes) % 12 or not np.all(np.sort(codes.reshape(-1, 12), axis=1) == np.arange(1, 13)):
            raise DatasetFormatError("Cannot verify complete 12-flash repetition blocks")
    events["repetition"] = (events["flash_in_trial"] - 1) // 12 + 1

    info = mne.create_info(channels, SFREQ, "eeg")
    raw = mne.io.RawArray(eeg.T * 1e-6, info, verbose=False)
    montage = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
    raw.set_montage(montage, on_missing="raise", verbose=False)
    raw.info["subject_info"] = {"his_id": f"A{participant:02d}"}
    raw.info["description"] = "BNCI2014-008; original right-earlobe reference; units V"
    raw.info["line_freq"] = 50.0
    with path.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    return Recording(participant, raw, events, trial_starts, path, checksum, tuple(sorted(structure)))


def load_participant(participant: int, raw_dir: str | Path = "data/raw", *, download: bool = False) -> Recording:
    """Load one participant from cache or the verified official distribution."""
    return read_recording(fetch_participant(participant, raw_dir, download=download), participant)

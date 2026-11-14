# P300 speller

A university project on EEG-based assistive communication for people with ALS,
using the BNCI 2014-008 dataset. The goal is to classify target responses and
reconstruct characters selected in a 6x6 spelling matrix. The assignment is in
[reqs.pdf](reqs.pdf).

Currently implemented: dataset loading, preprocessing and exploratory plots.

## Setup

Python 3.11 or newer is required (tested with 3.12). In PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For the exact tested package versions, install `requirements-lock.txt` instead.
On Linux/macOS, use `.venv/bin/python` for the commands below.

## Explore the data

```powershell
.\.venv\Scripts\python.exe scripts/explore_dataset.py --participant 1 --download
```

Participants are numbered 1-8. Downloads are cached in `data/raw/`; omit
`--download` to use an existing file. If downloading fails, place the official
`A01.mat` file there manually.

Filter settings, epoch windows, baseline correction and optional artifact
rejection are set in [configs/default.yaml](configs/default.yaml). Use
`--config path.yaml` to load another configuration. Paths inside the config
are relative to the repository root.

The script saves:

- Epochs and event tables in `data/processed/A01/`, including trial IDs,
  stimulus codes, repetitions and rejection reasons.
- Raw EEG, single-epoch, target/non-target ERP, class distribution and channel
  amplitude plots in `reports/exploration/A01/`.
- A JSON summary with the source checksum, package versions and preprocessing
  settings, alongside a copy of the configuration.

Data and generated outputs are excluded from Git. Rerunning a participant
replaces its outputs.

## Data notes

A01 was checked using the actual recording: 8 channels at 256 Hz, 35 spelling
trials, 700 target flashes and 3500 non-target flashes. Default preprocessing
retains 4200 epochs, each with 8 channels and 257 samples.

Filtering is applied separately to each trial. Epochs within a trial overlap,
so train/test splits must keep whole trials together. Exported epochs are in
volts; normalization should be fitted on training data only.

Character decoding still requires resolving a mismatch between the MAT
row/column names and the official stimulus diagram. The file also lacks an
explicit intended-message field. See [dataset notes](docs/dataset.md) for the
file structure, timing and sources.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests cover event extraction, preprocessing, trial isolation, normalization
and exporting/reloading epochs. The real-A01 check runs when its file is
cached; the remaining tests use small artificial fixtures.

Next: add LDA, logistic regression and SVM baselines using a split by spelling
trial, then compare them with a compact CNN and implement offline decoding.

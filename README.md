# P300 speller

A university project on EEG-based assistive communication for people with ALS,
using the BNCI 2014-008 dataset. The goal is to classify target responses and
reconstruct characters selected in a 6x6 spelling matrix. The assignment is in
[reqs.pdf](reqs.pdf).

Currently implemented: dataset loading, preprocessing, exploratory plots, and
trial-separated LDA, logistic regression and linear SVM baselines.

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

## Train the baselines

```powershell
.\.venv\Scripts\python.exe scripts/train_baselines.py --participant 1
```

The script loads the raw recording and preprocesses it using
[configs/baselines.yaml](configs/baselines.yaml), independently of exploration
outputs. Defaults use 128 features: the mean amplitude in sixteen 50 ms bins
from 0 to 800 ms in each of the eight EEG channels.

The last 20% of complete spelling trials are held out chronologically (A01:
trials 1-28 for training and 29-35 for testing). This is an offline evaluation
split; official calibration/feedback word boundaries are not yet verified.
Three-fold GroupKFold within the training trials chooses LDA shrinkage and
LR/SVM regularization by ROC-AUC. Channel normalization is fitted inside each
training fold. LDA uses equal class priors; LR and SVM use balanced class weights.
The linear SVM gets sigmoid probabilities from whole-trial out-of-fold training
predictions, with a final refit on all training epochs. All classifiers use a
fixed target-probability threshold of 0.5. LDA/LR probabilities reflect class
balancing; their calibration quality has not been evaluated.
SVM calibration uses the observed training class distribution, making its 0.5
cutoff more conservative than the class-balanced LDA/LR cutoffs in the initial
experiment. ROC-AUC compares discrimination independently of these cutoffs.

Reports are saved in `reports/baselines/A01/`:

- `metrics.csv` and `roc.png`: held-out balanced accuracy, sensitivity,
  specificity, ROC-AUC, and confusion-matrix counts.
- `predictions.csv`: held-out target probabilities, predictions, original
  labels and flash/trial/repetition metadata for later spelling reconstruction.
- `split_manifest.csv`, `cv_folds.json` and `tuning.json`: trial assignments,
  retained-event counts, validation folds, and all hyperparameter candidates.
- Three fitted `.joblib` models, `config.yaml`, and `summary.json` with source
  checksum, package versions, feature time grid, and evaluation limitations.

The report root also contains per-participant and aggregate metric tables for
the participants requested in that invocation.
Rerunning an experiment replaces its outputs. Model inputs must use the saved
channel order, epoch time grid, volt units, and preprocessing settings.

To compare artifact rejection, use a separate output directory:

```powershell
.\.venv\Scripts\python.exe scripts/train_baselines.py --participant 1 --reject-uv 100 --output-dir reports/baselines_reject100
```

The holdout is planned before rejection, so dropping epochs never moves a trial
between training and testing. Rejection can change test coverage: compare the
retained-event counts and evaluate common held-out events before interpreting
metric differences as an improvement. The 100 microvolt setting is an example,
not an optimized threshold; choose preprocessing settings using training data.

To run all participants (downloads are opt-in):

```powershell
.\.venv\Scripts\python.exe scripts/train_baselines.py --participants 1 2 3 4 5 6 7 8 --download
```

## Data notes

A01 was checked using the actual recording: 8 channels at 256 Hz, 35 spelling
trials, 700 target flashes and 3500 non-target flashes. Default preprocessing
retains 4200 epochs, each with 8 channels and 257 samples.
The baseline experiment has also processed and evaluated all eight participants;
each supplied 35 trials and 4200 epochs with the default preprocessing.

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

Tests cover event extraction, preprocessing, trial isolation, normalization,
baseline split/calibration isolation, metrics, and exported artifacts. The
real-A01 loader check runs when its file is cached; the remaining tests use
small artificial fixtures.

Next: compare these baselines with a compact CNN and resolve the stimulus
mapping before offline character decoding.

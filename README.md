# P300 speller

A university project on EEG-based assistive communication for people with ALS,
using the BNCI 2014-008 dataset. The goal is to classify target responses and
reconstruct characters selected in a 6x6 spelling matrix. The assignment is in
[reqs.pdf](reqs.pdf).

Currently implemented: dataset loading, preprocessing, exploratory plots,
trial-separated LDA, logistic regression and linear SVM baselines, and a compact
CNN comparison using the same held-out trials.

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

## Compare a compact CNN with the baselines

Install the optional deep-learning dependency, then run one comparison:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[deep]"
.\.venv\Scripts\python.exe scripts/train_cnn.py --participants 1 2 3 4 5 6 7 8
```

For the tested CPU environment, install `requirements-deep-lock.txt` instead.
PyTorch is optional; the exploration and classical-baseline commands work
without it. CNN tests are skipped when PyTorch is absent.

The command trains all four models from the same raw recordings and uses
[configs/cnn.yaml](configs/cnn.yaml). `--participant`, `--download`,
`--reject-uv`, `--config` and `--output-dir` work as in the baseline command.
Downloads remain opt-in. Baseline preprocessing, features, tuning and test
trials match the default baseline experiment.

The custom CNN has temporal convolutions, depthwise spatial filters, separable
temporal convolutions, batch normalization, average pooling, dropout and a
binary output. It is not a reproduction of the published EEGNet. Inputs are
the poststimulus samples from 0 to 800 ms, without temporal-bin averaging.
Architecture and optimizer settings are prespecified rather than tuned on
the test results.

For each participant, trials 29-35 remain the outer test set. Within trials
1-28, trials 1-22 fit the initial network and trials 23-28 select the number
of training epochs by validation ROC-AUC, with patience-based early stopping.
Inner channel scaling, batch-normalization statistics and positive-class
weights use only trials 1-22. A fresh network and scaler then fit all trials
1-28 for the selected duration. Both splits are planned before rejection;
dropping epochs never moves a trial to another split. Baselines use grouped
cross-validation within the same 28 outer training trials.

Training uses AdamW and binary cross-entropy with a positive weight equal to
the training non-target/target count ratio. Scores use a fixed 0.5 threshold;
class weighting means they are not calibrated population target probabilities.
The command uses seeded deterministic CPU operations. Reproducibility is
limited to the same software and hardware environment; a single seed does
not establish robustness across initializations.

The initial default run evaluated all eight participants with seed 42. Means
of the participant-level held-out metrics were:

| Model | Balanced accuracy | ROC-AUC |
| --- | --- | --- |
| Compact CNN | 0.8068 | 0.8900 |
| LDA | 0.7963 | 0.8779 |
| Logistic regression | 0.7908 | 0.8761 |
| Linear SVM | 0.6950 | 0.8759 |

Reports go to `reports/cnn/`:

- `metrics.csv` and `aggregate_metrics.csv` compare all four models, per
  participant and as participant-level means and standard deviations.
- Each participant directory contains `metrics.csv`, `predictions.csv`,
  `comparison.png`, `history.csv`, `selection.json`, `split_manifest.csv`,
  baseline `cv_folds.json` and `tuning.json`, `config.yaml`, and `summary.json`.
- `compact_cnn.pt` contains network weights, architecture, normalization,
  channel order, epoch time grid, time crop and preprocessing metadata.
  The three classical models are also saved as `.joblib` files.

Rerunning replaces the requested participants' outputs and root aggregate
tables. Each invocation's aggregate includes only its requested participants.
Use a separate output directory for each experiment. Compare rejection
settings on common test events, as described above.
In metric tables, `train_epochs` and `test_epochs` count retained EEG windows;
`selected_epochs` counts full optimization passes through the CNN training set.

To reload the CNN, pass full epochs in volts with the saved preprocessing:

```python
from p300_speller.models.cnn import load_cnn

model = load_cnn("reports/cnn/A01/compact_cnn.pt")
probabilities = model.predict_proba(
    epochs.get_data(), channels=epochs.ch_names, times=epochs.times,
)  # columns: non-target, target
```

The channel and time-grid arguments validate their order and values. If
omitted, the caller must still supply the saved order and full epoch grid.

Implementation references: PyTorch documentation for
[class-weighted binary loss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html),
[reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html), and
[saving model weights](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html).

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
baseline split/calibration isolation, CNN validation/test isolation, refit
duration, checkpoint reloads, metrics, and exported artifacts. The real-A01
loader check runs when its file is cached; the remaining tests use small
artificial fixtures.

Next: resolve the stimulus mapping, reconstruct characters from held-out
predictions, and evaluate character accuracy and simulated communication speed
as the number of repetitions changes.

# P300 speller

A university project on EEG-based assistive communication for people with ALS,
using the BNCI 2014-008 dataset. The goal is to classify target responses and
reconstruct characters selected in a 6x6 spelling matrix. The assignment is in
[reqs.pdf](reqs.pdf).

Currently implemented: dataset loading, preprocessing, exploratory plots,
trial-separated LDA, logistic regression, linear SVM and compact CNN comparison,
offline character decoding, and a recorded spelling playback demo.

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
split. The original protocol used 15 calibration trials and 20 feedback trials.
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

| Model | Balanced accuracy | Sensitivity | Specificity | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Compact CNN | 0.8068 | 0.8179 | 0.7957 | 0.8900 |
| LDA | 0.7963 | 0.7768 | 0.8157 | 0.8779 |
| Logistic regression | 0.7908 | 0.7688 | 0.8129 | 0.8761 |
| Linear SVM | 0.6950 | 0.4107 | 0.9793 | 0.8759 |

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

## Reconstruct and replay held-out text

### Play four complete recorded words

Open `reports/spelling_four_words/playback.html` and choose **GATTO**,
**MENTE**, **VIOLA** or **REBUS** under **Word**. Each word replays
five consecutive EEG trials from the selected participant. Try two repetitions,
step through the five predictions, then replay at ten to compare the decoded
text with the annotation reference.

Choose **Custom word…** to type a word such as **BRAIN**, **ORANGE** or
**SIGNAL**. This demo has held-out trials for **A B E G I L M N O R S T U V**.
For each typed letter, playback takes the next matching annotated trial in
recording order, cycling back when a letter repeats more often than it was
recorded. The displayed prediction comes from the model's saved scores for
that trial. Changing models or repetition counts lets you compare the same
source trials. Custom words are assembled replays and contribute no additional
trials to the reported metrics.

To generate this demo from the repository root with the deep-learning
dependency installed, run

```powershell
.\.venv\Scripts\python.exe scripts/train_cnn.py --config configs/four_word_demo.yaml
.\.venv\Scripts\python.exe scripts/decode_spelling.py --reports reports/cnn_four_words --output-dir reports/spelling_four_words
```

Add `--download` to the training command if the recordings are missing. For
each of the eight participants, the models train on calibration trials 1–15.
The four words come from feedback trials 16–35, which are held out during
fitting and model selection. The demo writes its own metrics alongside the
playback.

### Replay the seven-trial benchmark

To replay the benchmark reported below, run the decoder after the default
four-model comparison.

```powershell
.\.venv\Scripts\python.exe scripts/decode_spelling.py
```

The decoder reads the participants in `reports/cnn/metrics.csv`, checks each
recording checksum, held-out flash identity and retained count, and uses the
original flash schedule for timing and reference labels. Use `--reports` for
a baseline run, `--participants` for a subset, and `--output-dir` to keep
different evaluations separate. The cached raw recordings are required.

Open `reports/spelling/playback.html` in a browser and select a participant,
model, recorded word or fragment, and repetition count. Play or step through
the selections. The default holdout contains the final two characters of
`VIOLA` and all five of `REBUS`. The reference comes from the annotations.
The decoder averages the available scores for each flash code up to the
selected repetition, then picks the highest-scoring row and column. The
lowest code wins ties. A missing code yields an abstention, counted as an
incorrect attempted character. See [the mapping evidence](docs/dataset.md#rowcolumn-mapping).

`characters.csv` records each decision, reference, retained flash count and
duration. `participant_metrics.csv`, `aggregate_metrics.csv` and
`repetitions.png` show accuracy and simulated information rate across repetition
counts. The 36-choice rate uses the standard uniform-choice, symmetric-error
formula, clipped to zero at or below chance. Time runs from the first flash
onset to the final included flash onset plus the EEG response window. The
aggregate averages participant rates. Cueing, feedback, pauses and processing
overhead are excluded. Zero-phase filtering uses the whole trial, so these
prefix results describe offline replay.

## Spelling results

The compact CNN's highest mean simulated information rate occurred at two
repetitions. After six repetitions it recovered 55 of 56 characters, but the
longer wait reduced the rate to 16.19 bits/min. All three classical models
recovered 56 of 56 characters after ten repetitions.

| CNN repetitions | Correct characters | Character accuracy | Seconds per character | Mean simulated bits/min |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 23/56 | 41.1% | 3.55 | 21.24 |
| 2 | 34/56 | 60.7% | 6.55 | 21.59 |
| 4 | 48/56 | 85.7% | 12.55 | 18.77 |
| 6 | 55/56 | 98.2% | 18.55 | 16.19 |
| 10 | 54/56 | 96.4% | 30.55 | 9.50 |

### Did artifact rejection improve spelling?

Across eight participants, a 100 µV peak-to-peak threshold retained 6,498 of
6,720 held-out flashes. For the flash comparison, we matched predictions from
both runs by participant, trial and sample, computed ROC-AUC on the shared
flashes for each participant, and averaged across participants. For spelling,
we counted all 56 planned characters, including abstentions.

| Model | Shared-flash ROC-AUC, default | Shared-flash ROC-AUC, 100 µV | Correct at 10 repetitions, default | Correct at 10 repetitions, 100 µV |
| --- | ---: | ---: | ---: | ---: |
| LDA | 0.8756 | 0.8765 | 56/56 | 55/56 |
| Logistic regression | 0.8735 | 0.8735 | 56/56 | 55/56 |
| Linear SVM | 0.8736 | 0.8736 | 56/56 | 54/56 |

The threshold had little effect on flash discrimination. In eight of 56 trials,
at least one row or column lost its only flash in the first repetition, so
each decoder abstained eight times. At ten repetitions all three models made
a selection for every character, but each made more errors with rejection.

To reproduce the rejection run from the eight cached recordings, run

```powershell
.\.venv\Scripts\python.exe scripts/train_baselines.py --participants 1 2 3 4 5 6 7 8 --reject-uv 100 --output-dir reports/baselines_reject100
.\.venv\Scripts\python.exe scripts/decode_spelling.py --reports reports/baselines_reject100 --output-dir reports/spelling_reject100
```

### What the holdout measures

Each of the eight participants copied the same seven held-out character
positions after participant-specific training. The 56 attempts therefore
give limited evidence about new users or freely chosen messages. The
annotation-derived reference also depends on the inferred row/column mapping.

The timing calculation excludes cueing, feedback, pauses and error correction.
Whole-trial zero-phase filtering lets later EEG samples influence earlier
scores. Measuring live communication speed would require causal preprocessing
and timing the user's complete interaction.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests cover event extraction, preprocessing, trial isolation, normalization,
baseline split/calibration isolation, CNN validation/test isolation, refit
duration, checkpoint reloads, metrics, and exported artifacts. The real-A01
loader check runs when its file is cached; the remaining tests use small
artificial fixtures.

# BNCI 2014-008 dataset notes

The loader was checked using the official `A01.mat` recording. Files are read
with `scipy.io.loadmat(..., simplify_cells=True)` and converted to MNE objects.
The baseline experiment subsequently loaded all eight participant files through
the same structural and repetition checks. Each supplied 35 trials and 4200
flash onsets; the detailed file contents below describe A01.

## File structure

The root `data` structure contains:

| Field | A01 contents |
| --- | --- |
| `X` | 347704 samples x 8 channels, in microvolts |
| `channels` | Fz, Cz, Pz, Oz, P3, P4, PO7, PO8 |
| `y` | Sample-aligned states: 0 = idle, 1 = NonTarget, 2 = Target |
| `y_stim` | Sample-aligned flash codes 0-12; 0 = idle |
| `trial` | 35 one-based trial start samples |
| `classes` | NonTarget, Target |
| `classes_stim` | Row1 through Row6, then Col1 through Col6 |
| Other fields | gender, age, ALSfrs, onsetALS |

There is no sampling-frequency field. The official protocol and MOABB both
specify 256 Hz. `X` is transposed and multiplied by 1e-6 for MNE's volt units.
The original reference is the right earlobe; no re-referencing is applied.

## Events and trials

Flash annotations stay positive for 32 samples (125 ms). Only the first
sample of each flash is an event. Counting all marked samples would inflate
event counts by a factor of 32.

In A01, the first flash is at zero-based sample 1800 (`trial[0] - 1`). There
are 4200 flash onsets: 700 target and 3500 non-target. Each of the 35 trials
contains 120 flashes. Consecutive blocks of 12 flashes contain every code
once, giving 10 repetitions per trial. Within trials, onsets are spaced by
64 samples (250 ms).

The protocol describes seven five-character word runs: three for calibration
and four for feedback testing. These are stored as one continuous recording,
represented as session `0`, run `0`. The loader preserves individual trial
IDs and assigns a unique group string for train/test splits. Five consecutive
trial annotations reconstruct each copy-spelling prompt. The baseline
experiment instead holds out the last seven whole trials per participant and
uses grouped validation within the first 28.
The CNN comparison uses that same outer holdout. Within trials 1-28, it uses
trials 1-22 for fitting and 23-28 for duration selection, then refits on all
28 training trials. Both assignments are planned before artifact rejection.

MOABB's `BNCI2014_008().get_data(subjects=[1])` returns MNE Raw objects in a
participant/session/run mapping. Its converter scales the EEG and creates
target and flash channels, adding 2 to positive flash codes. It omits the
original `trial` field. Reading the MAT file directly preserves that field
and keeps the original flash codes for later spelling reconstruction.

## Row/column mapping

Figure 2 of the official description assigns codes 1-6 to columns and 7-12
to rows. A01's `classes_stim` labels them the other way round. The matrix in
the figure contains A-Z, 1-9 and an underscore, but the MAT file has no
explicit intended characters or messages to independently check the mapping.

Using the figure's matrix layout and the MAT axis names (1–6 = rows,
7–12 = columns), the two target codes per trial yield the following annotation
references in **each of the eight recordings**:

```text
2BACI 5ROSE ZUPPA GATTO MENTE VIOLA REBUS
```

Using the figure's axes instead gives `WGAMN F7ODY KPUUA BAJJO CYIJY VNO6A 7YGPD`.
The first three calibration words alone distinguish the orientations. This
supports using the MAT convention for these files. The words are inferred
from the annotations, without an independently supplied transcript. The
decoder fixes this mapping for every model and uses target labels only for
reference scoring. The predicted character depends solely on flash codes
and model scores through the requested repetition.

## Preprocessing

The acquisition description specifies a 0.1-30 Hz bandpass. The default
additional filter is a fourth-order, zero-phase Butterworth at 0.5-20 Hz.
Each trial is filtered independently, with boundaries at the midpoints of
the idle gaps between trials. This prevents filtering across a future split.

Epochs cover approximately -0.2 to 0.8 s, rounded to the sample grid, with a
prestimulus baseline through 0 s. Artifact rejection optionally uses a
peak-to-peak threshold in microvolts. Saved epochs remain in volts; plots
show microvolts.

Since flashes occur every 250 ms, neighboring epochs overlap. Split entire
trials, preferably chronological word blocks, and fit normalization only on
training groups. The ERP plots describe the recording; they are not held-out
classification results.

## Sources

- [Official dataset listing and CC BY-NC-ND 4.0 license](https://bnci-horizon-2020.eu/database/data-sets), entry 8.
- [Protocol and file description](https://bnci-horizon-2020.eu/database/data-sets/008-2014/description.pdf).
- [A01 download](https://lampx.tugraz.at/~bci/database/008-2014/A01.mat).
- [MOABB dataset interface](https://moabb.neurotechx.com/docs/generated/moabb.datasets.BNCI2014_008.html).
- [MOABB loader](https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/bnci/bnci_2014.py) and [conversion](https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/bnci/base.py).
- [Riccio et al. (2013), original study](https://doi.org/10.3389/fnhum.2013.00732).

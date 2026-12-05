"""Decode complete spelling trials from flash scores and evaluate repetition prefixes."""

import math

import numpy as np
import pandas as pd

MATRIX = ("ABCDEF", "GHIJKL", "MNOPQR", "STUVWX", "YZ1234", "56789_")
CODES = range(1, 13)


def reference_character(events):
    """Use only the original target annotations to establish a scoring reference."""
    if events.groupby("stimulus_code")["y"].nunique().ne(1).any():
        raise ValueError("Target annotations change within a character")
    targets = sorted(events.loc[events.y == 2, "stimulus_code"].unique())
    if len(targets) != 2 or not (1 <= targets[0] <= 6 < targets[1] <= 12):
        raise ValueError("Expected one target row and one target column")
    return MATRIX[targets[0] - 1][targets[1] - 7]


def decode_prefixes(schedule, scores, response_seconds):
    """Predict from the label-free flash schedule and retained probabilities."""
    probabilities = schedule[["sample", "stimulus_code", "repetition", "onset_s"]].merge(
        scores[["sample", "target_probability"]], on="sample", how="left", validate="one_to_one",
    )
    sums = np.zeros(12)
    counts = np.zeros(12, dtype=int)
    start = probabilities.onset_s.min()
    decisions = []
    for repetition, block in probabilities.groupby("repetition", sort=True):
        if sorted(block.stimulus_code) != list(CODES):
            raise ValueError("Incomplete source flash schedule")
        retained = block.dropna(subset=["target_probability"])
        indices = retained.stimulus_code.to_numpy(dtype=int) - 1
        sums[indices] += retained.target_probability.to_numpy(dtype=float)
        counts[indices] += 1
        prediction = ""
        if counts.all():
            means = sums / counts
            # argmax takes the first (lowest code) on an exact tie.
            prediction = MATRIX[means[:6].argmax()][means[6:].argmax()]
        decisions.append({
            "repetitions": int(repetition), "predicted": prediction,
            "retained_flashes": int(counts.sum()),
            "decision_seconds": float(block.onset_s.max() - start + response_seconds),
        })
    return decisions


def evaluate_recording(recording, predictions, manifest, summary):
    """Verify report provenance, evaluate every planned test trial including dropouts."""
    if recording.source_sha256 != summary["source_sha256"] or recording.participant != summary["participant"]:
        raise ValueError("Recording does not match the training report")
    events = recording.events
    test = manifest.loc[manifest.split == "test"].set_index("group")
    if not test.index.is_unique:
        raise ValueError("Duplicate test group in split manifest")
    if set(test.index) != set(summary["test_groups"]) or set(test.index) & set(summary["train_groups"]):
        raise ValueError("Inconsistent test assignment")
    source = events[events.group.isin(test.index)]
    if not source.groupby("group").size().reindex(test.index).eq(test.events_total).all():
        raise ValueError("Test manifest differs from the original flash schedule")
    models = {row["model"] for row in summary["metrics"]}
    if predictions.model.isna().any() or set(predictions.model) != models:
        raise ValueError("Predictions do not cover the reported models")
    if predictions.target_probability.isna().any() or not predictions.target_probability.between(0, 1).all():
        raise ValueError("Invalid target probability")
    duration = float(summary["epoch_times_s"][-1])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid response window")
    rows = []
    identity = ["sample", "group", "participant", "trial", "repetition", "stimulus_code", "y"]
    source_index = source.set_index("sample")
    common_samples = None
    for model, frame in predictions.groupby("model"):
        observed = frame.set_index("sample")
        if not observed.index.is_unique:
            raise ValueError("Duplicate predicted flash")
        if not observed.index.isin(source_index.index).all():
            raise ValueError("Unexpected sample outside the held-out trials")
        expected = source_index.loc[observed.index]
        for field in identity[1:]:
            if not np.array_equal(observed[field], expected[field]):
                raise ValueError(f"Prediction metadata differs from recording in {field}")
        samples = set(observed.index)
        if common_samples is not None and samples != common_samples:
            raise ValueError("Models must share retained test flashes")
        common_samples = samples
        retained = frame.groupby("group").size().reindex(test.index, fill_value=0)
        if not retained.eq(test.epochs_retained).all():
            raise ValueError("Prediction count differs from the split manifest")
        for group, trial in source.groupby("group", sort=False):
            decisions = decode_prefixes(trial, frame.loc[frame.group == group], duration)
            reference = reference_character(trial)
            for decision in decisions:
                rows.append(dict(participant=recording.participant, model=model, group=group,
                                 trial=int(trial.trial.iloc[0]), reference=reference,
                                 correct=decision["predicted"] == reference, **decision))
    return pd.DataFrame(rows)


def summarize(characters):
    results = []
    for (participant, model, repetitions), trials in characters.groupby(["participant", "model", "repetitions"]):
        p = trials.correct.mean()
        seconds = trials.decision_seconds.mean()
        bits = 0.0
        if p > 1 / 36:
            bits = math.log2(36) + p * math.log2(p)
            if p < 1:
                bits += (1 - p) * math.log2((1 - p) / 35)
        results.append(dict(participant=participant, model=model, repetitions=repetitions,
                            trials=len(trials), correct=int(trials.correct.sum()),
                            selections=int(trials.predicted.ne("").sum()), accuracy=p,
                            seconds_per_character=seconds, simulated_bits_per_minute=60 * bits / seconds))
    return pd.DataFrame(results)

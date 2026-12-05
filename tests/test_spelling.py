from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from p300_speller.spelling import decode_prefixes, evaluate_recording, reference_character, summarize


def example():
    codes = list(range(1, 13)) * 2
    trial = pd.DataFrame(dict(participant=1, trial=29, group="held",
                              sample=np.arange(24) * 64, onset_s=np.arange(24) / 4,
                              stimulus_code=codes, repetition=np.repeat([1, 2], 12),
                              y=[2 if code in (2, 9) else 1 for code in codes]))
    # Scores select row 3 and column 4 (P). Reference labels select row 2 and column 3 (I).
    scores = trial.assign(model="cnn", target_probability=[0.9 if c in (3, 10) else 0.1 for c in codes])
    manifest = pd.DataFrame([dict(group="held", split="test", events_total=24, epochs_retained=24)])
    summary = dict(source_sha256="hash", participant=1, test_groups=["held"], train_groups=["fit"],
                   epoch_times_s=[-0.2, 0.8], metrics=[dict(model="cnn")])
    recording = SimpleNamespace(events=trial, source_sha256="hash", participant=1)
    return recording, scores, manifest, summary


def test_asymmetric_mapping_and_prefix_uses_only_available_scores():
    recording, scores, manifest, summary = example()
    scores.loc[(scores.repetition == 2) & scores.stimulus_code.isin([3, 10]), "target_probability"] = 0
    scores.loc[(scores.repetition == 2) & scores.stimulus_code.isin([2, 9]), "target_probability"] = 1
    result = evaluate_recording(recording, scores.sample(frac=1, random_state=4), manifest, summary)
    assert result.reference.tolist() == ["I", "I"]
    assert result.predicted.tolist() == ["P", "I"]
    assert result.correct.tolist() == [False, True]
    assert result.decision_seconds.tolist() == pytest.approx([3.55, 6.55])
    rates = summarize(result)
    assert rates.simulated_bits_per_minute.tolist() == pytest.approx([0, 60 * np.log2(36) / 6.55])
    assert reference_character(recording.events) == "I"


def test_rejected_flash_abstains_until_covered_and_keeps_original_clock():
    recording, scores, manifest, summary = example()
    scores = scores.drop(index=11)
    manifest["epochs_retained"] = 23
    result = evaluate_recording(recording, scores, manifest, summary)
    assert result.predicted.tolist() == ["", "P"]
    assert result.retained_flashes.tolist() == [11, 23]
    assert result.decision_seconds.iloc[0] == pytest.approx(3.55)
    assert summarize(result).trials.tolist() == [1, 1]


def test_prediction_mismatch_is_rejected():
    recording, scores, manifest, summary = example()
    scores.loc[0, "sample"] = -100
    with pytest.raises(ValueError, match="outside"):
        evaluate_recording(recording, scores, manifest, summary)


def test_reference_must_be_consistent_across_repetitions():
    recording, *_ = example()
    recording.events.loc[0, "y"] = 2
    with pytest.raises(ValueError, match="change"):
        reference_character(recording.events)


def test_decoder_accepts_label_free_inputs_and_breaks_ties_by_code():
    recording, scores, *_ = example()
    schedule = recording.events[["sample", "stimulus_code", "repetition", "onset_s"]]
    decisions = decode_prefixes(schedule, scores[["sample"]].assign(target_probability=0.5), 0.8)
    assert [row["predicted"] for row in decisions] == ["A", "A"]


def test_decoder_rejects_participant_left_over_from_an_earlier_run(tmp_path):
    (tmp_path / "metrics.csv").write_text("participant,model\n1,lda\n", encoding="utf-8")
    (tmp_path / "A02").mkdir()
    script = Path(__file__).resolve().parents[1] / "scripts/decode_spelling.py"
    result = subprocess.run(
        [sys.executable, str(script), "--reports", str(tmp_path), "--participants", "2",
         "--raw-dir", str(tmp_path), "--output-dir", str(tmp_path / "out")],
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 2, result.stderr
    assert "A02 missing from" in result.stderr and "metrics.csv" in result.stderr
    assert not (tmp_path / "out").exists()

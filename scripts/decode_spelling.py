"""Decode and replay held-out predictions from train_cnn.py or train_baselines.py."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from p300_speller.data.loader import load_participant
from p300_speller.spelling import evaluate_recording, summarize

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=ROOT / "reports/cnn")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/spelling")
    parser.add_argument("--participants", "--participant", type=int, nargs="+")
    args = parser.parse_args()
    # Root metrics identify the participants from the last invocation. Old
    # participant directories may also exist under the same report root.
    metrics_path = args.reports / "metrics.csv"
    available = set(pd.read_csv(metrics_path, usecols=["participant"]).participant.tolist())
    participants = sorted(available) if args.participants is None else args.participants
    if not participants or len(participants) != len(set(participants)):
        parser.error("Choose one or more distinct participants")
    missing = set(participants) - available
    if missing:
        names = ", ".join(f"A{p:02d}" for p in sorted(missing))
        parser.error(f"{names} missing from {metrics_path}")
    frames = []
    for participant in participants:
        folder = args.reports / f"A{participant:02d}"
        recording = load_participant(participant, args.raw_dir)
        frames.append(evaluate_recording(
            recording, pd.read_csv(folder / "predictions.csv"), pd.read_csv(folder / "split_manifest.csv"),
            json.loads((folder / "summary.json").read_text(encoding="utf-8")),
        ))
    characters = pd.concat(frames, ignore_index=True)
    metrics = summarize(characters)
    aggregate = metrics.groupby(["model", "repetitions"], as_index=False).agg(
        participants=("participant", "size"), trials=("trials", "sum"), correct=("correct", "sum"),
        selections=("selections", "sum"), mean_accuracy=("accuracy", "mean"),
        mean_seconds=("seconds_per_character", "mean"), mean_simulated_bits_per_minute=("simulated_bits_per_minute", "mean"),
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    characters.to_csv(output / "characters.csv", index=False)
    metrics.to_csv(output / "participant_metrics.csv", index=False)
    aggregate.to_csv(output / "aggregate_metrics.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for model, curve in aggregate.groupby("model"):
        axes[0].plot(curve.repetitions, curve.mean_accuracy * 100, marker=".", label=model)
        axes[1].plot(curve.repetitions, curve.mean_simulated_bits_per_minute, marker=".")
    axes[0].set_ylabel("Character accuracy (%)")
    axes[0].set_ylim(0, 103)
    axes[0].legend()
    axes[1].set_ylabel("Simulated information rate (bits/min)")
    for ax in axes:
        ax.set_xlabel("Flash repetitions per character")
        ax.set_xticks(sorted(metrics.repetitions.unique()))
    fig.savefig(output / "repetitions.png", dpi=150)
    plt.close(fig)
    template = Path(__file__).with_name("spelling_playback.html").read_text(encoding="utf-8")
    fields = ["participant", "model", "trial", "repetitions", "predicted", "reference"]
    payload = characters[fields].to_json(orient="records").replace("<", "\\u003c")
    (output / "playback.html").write_text(template.replace("/*DATA*/", payload), encoding="utf-8")
    print(f"Decoded {characters.group.nunique()} held-out trials. Open {output / 'playback.html'}")


if __name__ == "__main__":
    main()

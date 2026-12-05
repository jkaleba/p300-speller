"""Explore one real participant: python scripts/explore_dataset.py --download."""

import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
import sys

import numpy as np
import yaml

from p300_speller.data.loader import DatasetFormatError, DatasetUnavailableError, load_participant
from p300_speller.data.preprocessing import PreprocessingConfig, make_epochs
from p300_speller.visualization.plots import save_exploration_plots

ROOT = Path(__file__).resolve().parents[1]


def _project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--participant", type=int, help="Participant 1–8 (overrides YAML)")
    parser.add_argument("--download", action="store_true", help="Fetch official MAT if absent")
    args = parser.parse_args()
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        seed = int(config["seed"])
        random.seed(seed)
        np.random.seed(seed)
        participant = args.participant if args.participant is not None else int(config["dataset"]["participant"])
        preprocessing = PreprocessingConfig(**config["preprocessing"])
        recording = load_participant(
            participant, _project_path(config["dataset"]["raw_dir"]), download=args.download,
        )
        epochs = make_epochs(recording, preprocessing)
        if set(epochs.metadata["y"].unique()) != {1, 2}:
            raise ValueError("Both target and non-target epochs are required for ERP comparison")
        processed = _project_path(config["output"]["processed_dir"]) / f"A{participant:02d}"
        report_dir = _project_path(config["output"]["report_dir"]) / f"A{participant:02d}"
        processed.mkdir(parents=True, exist_ok=True)
        report_dir.mkdir(parents=True, exist_ok=True)
        epochs.save(processed / "stimulus-epo.fif", overwrite=True, verbose=False)
        recording.events.to_csv(processed / "events.csv", index=False)
        epochs.metadata.to_csv(processed / "epoch_metadata.csv", index=False)
        retained = set(epochs.metadata["sample"])
        audit = recording.events[["sample", "trial", "group", "class_name"]].copy()
        audit["retained"] = audit["sample"].isin(retained)
        # MNE preserves one entry per input event, including rejected epochs.
        audit["drop_reason"] = [";".join(reasons) for reasons in epochs.drop_log]
        audit.to_csv(processed / "epoch_audit.csv", index=False)
        figures = save_exploration_plots(recording, epochs, report_dir)

        X = epochs.get_data(copy=False)
        window = (epochs.times >= 0.25) & (epochs.times <= 0.6)
        target = epochs.metadata["y"].to_numpy() == 2
        descriptive = {}
        for ch in ["Cz", "Pz", "Oz"]:
            if ch in epochs.ch_names:
                pick = epochs.ch_names.index(ch)
                target_mean = float(X[target, pick][:, window].mean() * 1e6)
                nontarget_mean = float(X[~target, pick][:, window].mean() * 1e6)
                descriptive[ch] = {
                    "target_mean_uv": target_mean, "nontarget_mean_uv": nontarget_mean,
                    "target_minus_nontarget_uv": target_mean - nontarget_mean,
                }
        summary = {
            "dataset": "BNCI2014-008", "participant": participant,
            "session": recording.session, "run": recording.run,
            "source_url": f"https://lampx.tugraz.at/~bci/database/008-2014/A{participant:02d}.mat",
            "source_file": str(recording.source_path.relative_to(ROOT)) if recording.source_path.is_relative_to(ROOT) else str(recording.source_path),
            "source_sha256": recording.source_sha256, "source_fields": recording.source_fields,
            "sampling_frequency_hz": recording.raw.info["sfreq"], "channels": recording.raw.ch_names,
            "samples": int(recording.raw.n_times), "duration_s": float(recording.raw.n_times / recording.raw.info["sfreq"]),
            "spelling_trials": len(recording.trial_starts), "flash_onsets": len(recording.events),
            "class_counts": {str(k): int(v) for k, v in recording.events["class_name"].value_counts().items()},
            "epochs_retained": len(epochs), "epochs_dropped": len(recording.events) - len(epochs),
            "epoch_shape": list(X.shape), "unit": "V", "seed": seed,
            "preprocessing": asdict(preprocessing), "filter_scope": "independent spelling trials",
            "normalization": "not fitted; fit ChannelStandardizer on training groups only",
            "descriptive_250_600_ms": descriptive,
            "interpretation": "Exploratory ERP differences only; no classifier scores or statistical claim of P300 detection.",
            "metadata_limitations": [
                "The offline decoder uses the MAT axis names. See docs/dataset.md for the mapping evidence.",
                "The decoder derives reference text from target annotations. The MAT file supplies no independent transcript.",
                "One continuous session/run; seven word runs and calibration/test roles are described by the protocol, not separate MAT keys.",
                "Only this participant is inspected; do not generalize metadata validation to all eight participants.",
            ],
            "versions": {name: version(name) for name in ["p300-speller", "numpy", "pandas", "scipy", "mne", "scikit-learn", "matplotlib", "seaborn", "PyYAML"]},
            "python": platform.python_version(), "figures": [p.name for p in figures],
        }
        (report_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        # Include effective overrides so a rerun uses the same participant.
        effective = config.copy()
        effective["dataset"] = {**config["dataset"], "participant": participant}
        (report_dir / "config.yaml").write_text(yaml.safe_dump(effective, sort_keys=False), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print(f"\nEpochs and metadata: {processed}\nFigures and report: {report_dir}")
        return 0
    except (FileNotFoundError, DatasetUnavailableError, DatasetFormatError, ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as exc:
        print(f"Exploration failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

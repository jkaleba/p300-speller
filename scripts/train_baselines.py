"""Train/evaluate LDA, logistic regression and a linear SVM on recorded EEG."""

import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_curve
from threadpoolctl import threadpool_limits
import yaml

from p300_speller.data.loader import DatasetUnavailableError, load_participant
from p300_speller.data.preprocessing import PreprocessingConfig, make_epochs
from p300_speller.models.baselines import BaselineConfig, train_baselines

ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def save_result(result, recording, epochs, config, preprocessing, training, output):
    output.mkdir(parents=True, exist_ok=True)
    result["metrics"].to_csv(output / "metrics.csv", index=False)
    result["predictions"].to_csv(output / "predictions.csv", index=False)
    result["split_manifest"].to_csv(output / "split_manifest.csv", index=False)
    for name, model in result["models"].items():
        joblib.dump(model, output / f"{name}.joblib")
    for name in ("cv_folds", "tuning"):
        (output / f"{name}.json").write_text(json.dumps(result[name], indent=2) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, group in result["predictions"].groupby("model", sort=False):
        fpr, tpr, _ = roc_curve(group["is_target"], group["target_probability"])
        auc = result["metrics"].set_index("model").loc[name, "roc_auc"]
        ax.plot(fpr, tpr, label=f"{name}: AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set(xlabel="False positive rate", ylabel="Sensitivity", title=f"A{recording.participant:02d}: held-out spelling trials")
    ax.legend(loc="lower right")
    fig.savefig(output / "roc.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    effective = {
        **config, "dataset": {**config["dataset"], "participants": [recording.participant]},
        "preprocessing": asdict(preprocessing), "training": asdict(training),
        "output": {"report_dir": str(output.parent)},
    }
    # Round-trip through JSON converts dataclass tuples into portable YAML lists.
    (output / "config.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(effective)), sort_keys=False), encoding="utf-8")
    manifest = result["split_manifest"]
    summary = {
        "dataset": "BNCI2014-008", "participant": recording.participant,
        "source_file": str(recording.source_path), "source_sha256": recording.source_sha256,
        "seed": config["seed"], "preprocessing": asdict(preprocessing), "training": asdict(training),
        "channels": epochs.ch_names, "sampling_frequency_hz": epochs.info["sfreq"],
        "epoch_times_s": epochs.times.tolist(), "epoch_unit": "V",
        "events_total": len(recording.events), "epochs_retained": len(epochs),
        "epochs_dropped": len(recording.events) - len(epochs),
        "split": "chronological whole-trial holdout, planned before artifact rejection",
        "train_groups": manifest.loc[manifest["split"] == "train", "group"].tolist(),
        "test_groups": manifest.loc[manifest["split"] == "test", "group"].tolist(),
        "tuning_metric": "mean grouped-CV ROC-AUC on training trials only; before SVM calibration",
        "threshold": "target_probability >= 0.5; fixed before seeing test results",
        "imbalance": "equal LDA priors; balanced LR/SVM class weights; SVM sigmoid fitted to natural training prevalence",
        "svm_calibration": "sigmoid on out-of-fold training margins with whole-trial folds; final pipeline refitted on all training epochs",
        "label_mapping": {"original": {"1": "NonTarget", "2": "Target"}, "internal": {"0": "NonTarget", "1": "Target"}},
        "majority_baseline": result["majority_baseline"],
        "metrics": result["metrics"].to_dict(orient="records"),
        "limitations": [
            "Offline within-participant evaluation; chronological holdout is not a verified official calibration/feedback split.",
            "Inner GroupKFold keeps trials separate but does not enforce chronological order inside the training portion.",
            "No character decoding or communication-speed claim; physical row/column mapping remains unresolved.",
            "Artifact rejection can change test coverage; compare split_manifest.csv and evaluate common events when comparing settings.",
            "LDA/LR probabilities reflect class balancing; probability calibration quality has not been evaluated.",
        ],
        "versions": {name: version(name) for name in ["p300-speller", "numpy", "scipy", "pandas", "mne", "scikit-learn", "joblib", "threadpoolctl", "matplotlib", "PyYAML"]},
        "python": platform.python_version(),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baselines.yaml")
    parser.add_argument("--participants", "--participant", type=int, nargs="+", help="Participants 1-8 (overrides YAML)")
    parser.add_argument("--download", action="store_true", help="Fetch missing official MAT files")
    parser.add_argument("--reject-uv", type=float, help="Override artifact rejection threshold in microvolts")
    parser.add_argument("--output-dir", type=Path, help="Override report directory; use a separate directory for each experiment")
    args = parser.parse_args()
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        seed = int(config["seed"])
        config["seed"] = seed
        preprocessing_options = dict(config["preprocessing"])
        if args.reject_uv is not None:
            preprocessing_options["reject_uv"] = args.reject_uv
        preprocessing = PreprocessingConfig(**preprocessing_options)
        training = BaselineConfig(**config.get("training", {}))
        training.validate()
        participants = args.participants if args.participants is not None else config["dataset"]["participants"]
        if (not participants or any(isinstance(p, bool) or not isinstance(p, int) or not 1 <= p <= 8 for p in participants)
                or len(set(participants)) != len(participants)):
            raise ValueError("participants must be unique integers from 1 to 8")
        output = project_path(args.output_dir if args.output_dir is not None else config["output"]["report_dir"])
        metrics = []
        # Avoid oversubscribed BLAS threads on these small feature matrices.
        with threadpool_limits(limits=1):
            for participant in participants:
                print(f"A{participant:02d}: loading and preprocessing recorded EEG", flush=True)
                recording = load_participant(participant, project_path(config["dataset"]["raw_dir"]), download=args.download)
                epochs = make_epochs(recording, preprocessing)
                print(f"A{participant:02d}: tuning on training trials and evaluating the chronological holdout", flush=True)
                result = train_baselines(epochs, recording.events, training, seed)
                save_result(result, recording, epochs, config, preprocessing, training, output / f"A{participant:02d}")
                frame = result["metrics"].copy()
                frame.insert(0, "participant", participant)
                metrics.append(frame)
                print(frame.to_string(index=False), flush=True)
        combined = pd.concat(metrics, ignore_index=True)
        combined.to_csv(output / "metrics.csv", index=False)
        combined.groupby("model")[["balanced_accuracy", "sensitivity", "specificity", "roc_auc"]].agg(
            ["mean", "std", "count"],
        ).to_csv(output / "aggregate_metrics.csv")
        print(f"\nReports, held-out predictions and fitted models: {output}")
        return 0
    except (OSError, ValueError, TypeError, KeyError, DatasetUnavailableError, yaml.YAMLError) as exc:
        print(f"Baseline training failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

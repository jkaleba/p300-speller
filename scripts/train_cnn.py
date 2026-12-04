"""Train a compact CNN and all three baselines on identical held-out trials."""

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
METRICS = ["balanced_accuracy", "sensitivity", "specificity", "roc_auc"]


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def save_result(cnn, baselines, recording, epochs, config, preprocessing, training, baseline_config, output):
    from p300_speller.models.cnn import save_cnn

    # Fail before exporting if any model used different held-out events or labels.
    reference = cnn["predictions"].set_index("sample").sort_index()
    for _, frame in baselines["predictions"].groupby("model"):
        candidate = frame.set_index("sample").sort_index()
        if not reference[["group", "y"]].equals(candidate[["group", "y"]]):
            raise ValueError("CNN and baseline held-out events differ")
    output.mkdir(parents=True, exist_ok=True)
    metrics = pd.concat([baselines["metrics"], cnn["metrics"]], ignore_index=True)
    predictions = pd.concat([baselines["predictions"], cnn["predictions"]], ignore_index=True)
    metrics.to_csv(output / "metrics.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    cnn["split_manifest"].to_csv(output / "split_manifest.csv", index=False)
    cnn["history"].to_csv(output / "history.csv", index=False)
    effective = {
        **config, "dataset": {**config["dataset"], "participants": [recording.participant]},
        "preprocessing": asdict(preprocessing), "training": asdict(training),
        "baselines": asdict(baseline_config), "output": {"report_dir": str(output.parent)},
    }
    (output / "config.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(effective)), sort_keys=False), encoding="utf-8")
    checkpoint_metadata = {
        "participant": recording.participant, "source_sha256": recording.source_sha256,
        "seed": config["seed"], "preprocessing": asdict(preprocessing), "training": asdict(training),
        "selected_epochs": cnn["selection"]["selected_epochs"], "epoch_unit": "V",
    }
    save_cnn(cnn["predictor"], output / "compact_cnn.pt", checkpoint_metadata)
    for name, model in baselines["models"].items():
        joblib.dump(model, output / f"{name}.joblib")
    for filename, value in (("selection.json", cnn["selection"]), ("cv_folds.json", baselines["cv_folds"]),
                            ("tuning.json", baselines["tuning"])):
        (output / filename).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, group in predictions.groupby("model", sort=False):
        fpr, tpr, _ = roc_curve(group["is_target"], group["target_probability"])
        auc = metrics.set_index("model").loc[name, "roc_auc"]
        axes[0].plot(fpr, tpr, label=f"{name}: {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.8)
    axes[0].set(xlabel="False positive rate", ylabel="Sensitivity", title="Held-out ROC curves")
    axes[0].legend(loc="lower right")
    history = cnn["history"].query("phase == 'selection'")
    axes[1].plot(history["epoch"], history["validation_roc_auc"], label="Inner validation")
    axes[1].axvline(cnn["selection"]["selected_epochs"], color="black", linestyle="--", label="Selected duration")
    axes[1].set(xlabel="Training epoch", ylabel="ROC-AUC", title="CNN duration selection")
    axes[1].legend()
    fig.suptitle(f"A{recording.participant:02d}: compact CNN and classical baselines")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    manifest = cnn["split_manifest"]
    summary = {
        **checkpoint_metadata, "dataset": "BNCI2014-008", "source_file": str(recording.source_path),
        "channels": epochs.ch_names, "sampling_frequency_hz": epochs.info["sfreq"],
        "epoch_times_s": epochs.times.tolist(), "architecture": cnn["predictor"].model.architecture,
        "baselines": asdict(baseline_config), "selection": cnn["selection"],
        "events_total": len(recording.events), "epochs_retained": len(epochs),
        "epochs_dropped": len(recording.events) - len(epochs),
        "train_groups": manifest.loc[manifest["split"] == "train", "group"].tolist(),
        "test_groups": manifest.loc[manifest["split"] == "test", "group"].tolist(),
        "split": "shared chronological whole-trial holdout, planned before artifact rejection",
        "threshold": "target_probability >= 0.5; fixed before seeing test results",
        "device": "cpu", "deterministic_algorithms": True,
        "label_mapping": {"original": {"1": "NonTarget", "2": "Target"}, "internal": {"0": "NonTarget", "1": "Target"}},
        "metrics": metrics.to_dict(orient="records"), "majority_baseline": baselines["majority_baseline"],
        "limitations": [
            "Offline within-participant holdout; official calibration/feedback boundaries remain unverified.",
            "CNN uses one inner chronological validation block; baselines use grouped cross-validation.",
            "One prespecified CNN configuration and seed; no claim of optimal architecture or seed robustness.",
            "CNN/LDA/LR scores reflect class balancing and are not calibrated population target probabilities.",
            "SVM sigmoid calibration uses natural training prevalence, so its fixed 0.5 cutoff is more conservative.",
            "Artifact rejection changes coverage; all four models here use the same retained test events.",
            "Determinism is scoped to the same software and CPU environment; cross-platform equality is not guaranteed.",
            "No character decoding or communication-speed claim; physical stimulus mapping remains unresolved.",
        ],
        "versions": {name: version(name) for name in ["p300-speller", "torch", "numpy", "scipy", "pandas", "mne",
                                                    "scikit-learn", "joblib", "threadpoolctl", "matplotlib", "PyYAML"]},
        "python": platform.python_version(),
    }
    # Different model-selection metrics are absent for some rows; JSON uses null.
    summary["metrics"] = json.loads(metrics.to_json(orient="records"))
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cnn.yaml")
    parser.add_argument("--participants", "--participant", type=int, nargs="+", help="Participants 1-8 (overrides YAML)")
    parser.add_argument("--download", action="store_true", help="Fetch missing official MAT files")
    parser.add_argument("--reject-uv", type=float, help="Override artifact rejection threshold in microvolts")
    parser.add_argument("--output-dir", type=Path, help="Use a separate directory for each experiment")
    args = parser.parse_args()
    try:
        from p300_speller.models.cnn import CnnConfig, train_cnn
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        print('CNN training requires PyTorch. Install with: python -m pip install -e ".[deep]"', file=sys.stderr)
        return 1
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        seed = int(config["seed"])
        config["seed"] = seed
        preprocessing_options = dict(config["preprocessing"])
        if args.reject_uv is not None:
            preprocessing_options["reject_uv"] = args.reject_uv
        preprocessing = PreprocessingConfig(**preprocessing_options)
        training = CnnConfig(**config.get("training", {}))
        training.validate()
        baseline_options = dict(config.get("baselines", {}))
        if baseline_options.get("test_fraction", training.test_fraction) != training.test_fraction:
            raise ValueError("CNN and baseline test_fraction must match")
        baseline_options["test_fraction"] = training.test_fraction
        baseline_config = BaselineConfig(**baseline_options)
        baseline_config.validate()
        participants = args.participants if args.participants is not None else config["dataset"]["participants"]
        if (not participants or any(isinstance(p, bool) or not isinstance(p, int) or not 1 <= p <= 8 for p in participants)
                or len(set(participants)) != len(participants)):
            raise ValueError("participants must be unique integers from 1 to 8")
        output = project_path(args.output_dir if args.output_dir is not None else config["output"]["report_dir"])
        frames = []
        with threadpool_limits(limits=1):
            for participant in participants:
                print(f"A{participant:02d}: loading and preprocessing recorded EEG", flush=True)
                recording = load_participant(participant, project_path(config["dataset"]["raw_dir"]), download=args.download)
                epochs = make_epochs(recording, preprocessing)

                def progress(row):
                    message = f"A{participant:02d}: CNN {row['phase']} epoch {row['epoch']}, loss {row['train_loss']:.4f}"
                    if "validation_roc_auc" in row:
                        message += f", validation AUC {row['validation_roc_auc']:.4f}"
                    print(message, flush=True)

                cnn = train_cnn(epochs, recording.events, training, seed, progress=progress)
                print(f"A{participant:02d}: evaluating LDA/LR/SVM on the same holdout", flush=True)
                baselines = train_baselines(epochs, recording.events, baseline_config, seed)
                metrics = save_result(cnn, baselines, recording, epochs, config, preprocessing, training,
                                      baseline_config, output / f"A{participant:02d}")
                metrics.insert(0, "participant", participant)
                frames.append(metrics)
                print(metrics[["participant", "model", *METRICS]].to_string(index=False), flush=True)
        combined = pd.concat(frames, ignore_index=True)
        combined.to_csv(output / "metrics.csv", index=False)
        combined.groupby("model")[METRICS].agg(["mean", "std", "count"]).to_csv(output / "aggregate_metrics.csv")
        print(f"\nComparison reports, held-out predictions and all four models: {output}")
        return 0
    except (OSError, ValueError, TypeError, KeyError, DatasetUnavailableError, yaml.YAMLError) as exc:
        print(f"CNN comparison failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Exercise the full CLI with explicitly artificial test-only waveforms."""

import json
from pathlib import Path
import subprocess
import sys

import mne
import pandas as pd
import yaml


def test_exploration_exports_reopenable_epochs_and_serializable_report(mat_record, tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = {
        "seed": 42, "dataset": {"participant": 2, "raw_dir": str(mat_record[0].parent)},
        "preprocessing": {},
        "output": {"processed_dir": str(tmp_path / "processed"), "report_dir": str(tmp_path / "reports")},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(root / "scripts/explore_dataset.py"), "--config", str(config_path), "--participant", "1"],
        cwd=root, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stderr
    output = tmp_path / "reports/A01"
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["samples"] == 5500
    assert summary["epoch_shape"] == [24, 8, 257]
    assert summary["epochs_dropped"] == 0
    assert len(summary["source_sha256"]) == 64
    assert all((output / filename).is_file() for filename in summary["figures"])
    assert yaml.safe_load((output / "config.yaml").read_text(encoding="utf-8"))["dataset"]["participant"] == 1
    epochs = mne.read_epochs(tmp_path / "processed/A01/stimulus-epo.fif", preload=True, verbose=False)
    metadata = pd.read_csv(tmp_path / "processed/A01/epoch_metadata.csv")
    assert len(epochs) == len(metadata) == 24
    assert metadata["sample"].tolist() == epochs.metadata["sample"].tolist()
    assert pd.read_csv(tmp_path / "processed/A01/epoch_audit.csv")["retained"].all()

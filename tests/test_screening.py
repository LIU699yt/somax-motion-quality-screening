from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from quality_screening.runner import run


def make_sequence(path: Path, jitter: bool = False) -> None:
    frames = 60
    poses = np.zeros((frames, 77, 3), dtype=np.float32)
    translation = np.zeros((frames, 3), dtype=np.float32)
    if jitter:
        translation[20:30:2, 0] = 0.25
    joints = np.zeros((frames, 77, 3), dtype=np.float32)
    joints[..., 1] = 1.0
    for joint in (7, 8, 10, 11):
        joints[:, joint, 1] = 0.0
    np.savez(
        path,
        poses=poses,
        root_translation=translation,
        identity_coeffs=np.zeros(16, dtype=np.float32),
        joints=joints,
    )


def test_end_to_end(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    make_sequence(data / "normal.npz")
    make_sequence(data / "jitter.npz", jitter=True)
    source_config = Path(__file__).parents[1] / "config.yml"
    config = yaml.safe_load(source_config.read_text(encoding="utf-8"))
    config["input"]["root"] = str(data)
    config["output_dir"] = str(tmp_path / "results")
    config_path = tmp_path / "config.yml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    summary = run(config_path)
    assert summary["total_sequences"] == 2
    assert (tmp_path / "results" / "summary.json").exists()
    report = json.loads((tmp_path / "results" / "jitter.quality.json").read_text(encoding="utf-8"))
    assert report["checks"]["body_jitter"]["status"] == "abnormal"


def test_invalid_pose_reports_error(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    np.savez(data / "bad.npz", poses=np.zeros((3, 10), dtype=np.float32))
    source_config = Path(__file__).parents[1] / "config.yml"
    config = yaml.safe_load(source_config.read_text(encoding="utf-8"))
    config["input"]["root"] = str(data)
    config["output_dir"] = str(tmp_path / "results")
    config_path = tmp_path / "config.yml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    summary = run(config_path)
    assert summary["status_counts"] == {"error": 1}

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from quality_screening.context import build_context
from quality_screening.detectors import detector_parameters
from quality_screening.detectors import detect_float, detect_foot_slide, detect_ground_penetration
from quality_screening.detectors import detect_large_distortion, detect_object_jitter, detect_object_trajectory
from quality_screening.model import ObjectMotion, SequenceData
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


def make_context(frames: int = 30, names: list[str] | None = None):
    names = names or ["Hips", "LeftArm", "RightArm"]
    data = SequenceData(
        sequence_id="synthetic",
        source_path=Path("synthetic.npz"),
        poses=np.zeros((frames, len(names), 3), dtype=np.float32),
        root_translation=np.zeros((frames, 3), dtype=np.float32),
        identity_coeffs=np.zeros(16, dtype=np.float32),
        fps=30.0,
        joint_names=names,
        metadata={"ground_height": 0.0},
    )
    config = yaml.safe_load((Path(__file__).parents[1] / "config.yml").read_text(encoding="utf-8"))
    return build_context(data, config, detector_parameters(config.get("dataset", "default")), "balanced")


def test_large_distortion_energy_and_rotation_jump() -> None:
    context = make_context(names=["Hips", "LeftArm", "RightArm"])
    context.data.poses[5, 1:] = np.array([3.0, 0.0, 0.0])
    context = build_context(context.data, context.config, context.parameters, context.mode)
    report = detect_large_distortion.detect(context, None)
    assert report["status"] == "candidate"
    assert report["metrics"]["max_body_rotation_step_rad"] > 1.0


def test_terminal_float_but_not_middle_jump() -> None:
    names = ["Hips", "Chest", "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase",
             "RightLeg", "RightShin", "RightFoot", "RightToeBase"]
    context = make_context(40, names)
    joints = np.zeros((40, len(names), 3), dtype=np.float32)
    joints[:, 0, 1] = 0.9; joints[:, 1, 1] = 1.3
    joints[:, [2, 6], 1] = 0.9; joints[:, [3, 7], 1] = 0.45
    joints[:, [5, 9], 2] = 0.15
    joints[10:20, :, 1] += 0.3
    context.data.joints = joints
    assert detect_float.detect(context, None)["status"] == "normal"
    joints[25:, :, 1] += 0.3
    assert detect_float.detect(context, None)["status"] == "candidate"


def test_deep_ground_penetration() -> None:
    names = ["LeftFoot", "RightFoot"]
    context = make_context(20, names)
    context.data.joints = np.zeros((20, 2, 3), dtype=np.float32)
    context.data.joints[5:10, :, 1] = -0.2
    report = detect_ground_penetration.detect(context, None)
    assert report["status"] == "abnormal"
    assert report["events"][0]["severity"] == "reject"


def test_foot_slide_translation_but_not_toe_roll() -> None:
    names = ["Hips", "Chest", "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase",
             "RightLeg", "RightShin", "RightFoot", "RightToeBase"]
    context = make_context(30, names)
    joints = np.zeros((30, len(names), 3), dtype=np.float32)
    joints[:, 0, 1] = 0.9; joints[:, 1, 1] = 1.3
    joints[:, [2, 6], 1] = 0.9; joints[:, [3, 7], 1] = 0.45
    joints[:, [5, 9], 2] = 0.15
    joints[:, :, 0] = np.arange(30)[:, None] * 0.01
    context.data.joints = joints
    assert detect_foot_slide.detect(context, None)["status"] == "abnormal"

    joints[:, :, 0] = 0.0
    joints[:, [5, 9], 0] = np.arange(30)[:, None] * 0.01
    assert detect_foot_slide.detect(context, None)["status"] == "normal"


def test_invalid_object_rotation() -> None:
    context = make_context()
    rotation = np.repeat(np.eye(3, dtype=np.float32)[None, None], 30, axis=0)
    rotation[10, 0, 0, 0] = 2.0
    context.data.objects = ObjectMotion(rotation, np.zeros((30, 1, 3), dtype=np.float32))
    report = detect_object_trajectory.detect(context, None)
    assert report["status"] == "abnormal"
    assert report["events"][0]["severity"] == "reject"


def _rotation_y(angles: np.ndarray) -> np.ndarray:
    matrices = Rotation.from_euler("y", angles).as_matrix().astype(np.float32)
    return matrices[:, None]


def test_object_jitter_ignores_monotonic_lid_rotation() -> None:
    context = make_context(30)
    angles = np.r_[np.zeros(10), np.linspace(0.0, 1.4, 8), np.full(12, 1.4)]
    context.data.objects = ObjectMotion(_rotation_y(angles), np.zeros((30, 1, 3), dtype=np.float32))
    assert detect_object_jitter.detect(context, None)["status"] == "normal"


def test_object_jitter_detects_rotation_reversal_and_extreme_jump() -> None:
    context = make_context(30)
    angles = np.zeros(30)
    angles[10:14] = [0.0, 0.3, 0.0, 0.3]
    context.data.objects = ObjectMotion(_rotation_y(angles), np.zeros((30, 1, 3), dtype=np.float32))
    report = detect_object_jitter.detect(context, None)
    assert report["status"] == "abnormal"
    assert report["events"][0]["metrics"]["trigger_type"] == "rotation_reversal"

    angles = np.zeros(30)
    angles[15:] = 1.7
    context.data.objects = ObjectMotion(_rotation_y(angles), np.zeros((30, 1, 3), dtype=np.float32))
    report = detect_object_jitter.detect(context, None)
    assert report["status"] == "abnormal"
    assert report["events"][0]["metrics"]["trigger_type"] == "extreme_rotation_jump"

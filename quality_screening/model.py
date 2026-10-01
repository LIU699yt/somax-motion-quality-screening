from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class ObjectMotion:
    rotation: np.ndarray
    translation: np.ndarray
    parts: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SequenceData:
    sequence_id: str
    source_path: Path
    poses: np.ndarray
    root_translation: np.ndarray
    identity_coeffs: np.ndarray | None
    fps: float
    joint_names: list[str]
    joints: np.ndarray | None = None
    vertices: np.ndarray | None = None
    objects: ObjectMotion | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def num_frames(self) -> int:
        return int(self.poses.shape[0])


@dataclass
class SequenceContext:
    data: SequenceData
    config: dict[str, Any]
    thresholds: dict[str, Any]
    mode: str
    pose_rotation_step: np.ndarray
    root_velocity: np.ndarray
    root_acceleration: np.ndarray
    root_jerk: np.ndarray
    geometry_error: str | None = None


def event(
    start: int,
    end: int,
    peak_frame: int,
    metrics: dict[str, Any],
    severity: str = "warning",
    confidence: str = "medium",
) -> dict[str, Any]:
    return {
        "start_frame": int(start),
        "end_frame": int(end),
        "peak_frame": int(peak_frame),
        "severity": severity,
        "confidence": confidence,
        "metrics": metrics,
    }


def result(
    status: str,
    events: list[dict[str, Any]] | None = None,
    reason: str | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"status": status, "events": events or []}
    if reason:
        out["reason"] = reason
    if metrics:
        out["metrics"] = metrics
    return out

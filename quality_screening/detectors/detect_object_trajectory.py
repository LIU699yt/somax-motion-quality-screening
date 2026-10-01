"""检测非法旋转、瞬移和突然翻转等物体轨迹异常。"""

from __future__ import annotations

import numpy as np

from ..math_utils import rotation_matrix_step
from ..model import SequenceContext, result
from .common import mask_events


def detect(context: SequenceContext, backend) -> dict:
    objects = context.data.objects
    if objects is None:
        return result("unavailable", reason="object motion is missing")
    cfg = context.thresholds["object_trajectory"]
    rotation = objects.rotation.astype(np.float64)
    translation = objects.translation.astype(np.float64)
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        return result("abnormal", [{"start_frame": 0, "end_frame": len(rotation) - 1, "peak_frame": 0, "severity": "reject", "confidence": "high", "metrics": {"non_finite": True}}])
    identity = np.eye(3)
    orth = np.linalg.norm(rotation @ np.swapaxes(rotation, -1, -2) - identity, axis=(-2, -1)).max(axis=1)
    det_error = np.abs(np.linalg.det(rotation) - 1.0).max(axis=1)
    step = np.concatenate([np.zeros((1, translation.shape[1])), np.linalg.norm(np.diff(translation, axis=0), axis=-1)], axis=0).max(axis=1)
    angle = rotation_matrix_step(rotation).max(axis=1)
    score = np.maximum.reduce([
        orth / cfg["rotation_orthogonality_error"],
        det_error / cfg["rotation_det_error"],
        step / cfg["translation_step_m"],
        angle / cfg["rotation_step_rad"],
    ])
    events = mask_events(score > 1.0, score, 1, 1, "normalized_trajectory_error")
    for item in events:
        item["confidence"] = "high"
        item["severity"] = "reject"
    return result("abnormal" if events else "normal", events, metrics={
        "max_orthogonality_error": float(orth.max(initial=0)),
        "max_determinant_error": float(det_error.max(initial=0)),
    })

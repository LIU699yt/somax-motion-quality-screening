"""检测物体刚体轨迹抖动。"""

from __future__ import annotations

import numpy as np

from ..math_utils import finite_difference, rotation_matrix_step
from ..model import SequenceContext, result
from .common import mask_events


def detect(context: SequenceContext, backend) -> dict:
    objects = context.data.objects
    if objects is None:
        return result("unavailable", reason="object motion is missing")
    cfg = context.thresholds["object_jitter"]
    acc = np.linalg.norm(finite_difference(objects.translation, context.data.fps, 2), axis=-1).max(axis=1)
    jerk = np.linalg.norm(finite_difference(objects.translation, context.data.fps, 3), axis=-1).max(axis=1)
    angular_step = rotation_matrix_step(objects.rotation)
    angular_acc = np.abs(finite_difference(angular_step, context.data.fps, 1)).max(axis=1)
    score = np.maximum.reduce([
        acc / cfg["acceleration_mps2"],
        jerk / cfg["jerk_mps3"],
        angular_acc / cfg["angular_acceleration_radps2"],
    ])
    events = mask_events(score > 1.0, score, int(cfg["min_duration_frames"]), 1, "normalized_object_jitter")
    return result("abnormal" if events else "normal", events)

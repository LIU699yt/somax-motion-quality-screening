"""检测人体抖动；高速度本身不构成抖动。"""

from __future__ import annotations

import numpy as np

from ..math_utils import finite_difference, smooth_moving_average
from ..model import SequenceContext, result
from .common import mask_events


def detect(context: SequenceContext, backend) -> dict:
    cfg = context.thresholds["body_jitter"]
    root_acc = np.linalg.norm(context.root_acceleration, axis=-1)
    root_jerk = np.linalg.norm(context.root_jerk, axis=-1)
    local_step = context.pose_rotation_step
    local_baseline = smooth_moving_average(local_step, 7)
    local_high = np.abs(local_step - local_baseline)
    local_acc = finite_difference(local_high, context.data.fps, 1).max(axis=1)
    score = np.maximum.reduce([
        root_acc / cfg["root_acceleration_mps2"],
        root_jerk / cfg["root_jerk_mps3"],
        local_acc / cfg["joint_rotation_acceleration_radps2"],
    ])
    mask = score > 1.0
    events = mask_events(mask, score, int(cfg["min_duration_frames"]), 1, "normalized_jitter_score")
    return result("abnormal" if events else "normal", events)

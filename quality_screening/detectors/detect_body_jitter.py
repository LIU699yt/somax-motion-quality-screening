'''检测人体抖动。

思路：检测根节点加速度、jerk 和局部关节旋转的高频角加速度。
持续而平滑的高速动作不会仅因速度大而判为抖动。

输出：quality.json 中的 checks.body_jitter。
参数：见本文件 PARAMETERS。
'''

from __future__ import annotations

import numpy as np

from ..math_utils import finite_difference, smooth_moving_average
from ..model import SequenceContext, result
from .common import mask_events


PARAMETERS = {
    "root_acceleration_mps2": 25.0,
    "root_jerk_mps3": 500.0,
    "joint_rotation_acceleration_radps2": 80.0,
    "min_duration_frames": 3,
}


def detect(context: SequenceContext, backend) -> dict:
    cfg = context.parameters["body_jitter"]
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

"""检测人体自穿模，使用 joints 近距离作保守预筛。

没有身体区域拓扑/体积模型时只能报告 candidate，绝不把代理距离写成
已确认穿模。V2M 风格体积参数保存在 config.yml，供 SOMA-X 体积后端使用。
"""

from __future__ import annotations

import numpy as np

from ..events import representative_frames
from ..model import SequenceContext, result
from .common import mask_events


def detect(context: SequenceContext, backend) -> dict:
    joints = context.data.joints
    if joints is None:
        return result("unavailable", reason="joints or a SOMA-X joint backend are required")
    count = joints.shape[1]
    if count < 6:
        return result("unavailable", reason="too few joints for non-adjacent body-part screening")
    delta = joints[:, :, None, :] - joints[:, None, :, :]
    distance = np.linalg.norm(delta, axis=-1)
    indices = np.arange(count)
    non_adjacent = np.abs(indices[:, None] - indices[None, :]) > 3
    distance[:, ~non_adjacent] = np.inf
    minimum = distance.min(axis=(1, 2))
    threshold = float(context.thresholds["self_penetration"]["proximity_m"])
    risk = np.maximum(0.0, (threshold - minimum) / max(threshold, 1e-9))
    events = mask_events(minimum < threshold, risk, 1, 1, "joint_proximity_risk")
    frames = representative_frames(risk, 0.0, context.data.num_frames, context.thresholds["candidate"], context.mode)
    if not events:
        return result("normal", metrics={"geometry_candidate_frames": frames})
    return result("candidate", events, reason="joint proximity requires mesh/volume confirmation", metrics={"geometry_candidate_frames": frames})

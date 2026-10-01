"""检测大型异常扭曲。

全帧使用关节姿态幅值和 SO(3) 帧间跳变；命中只表示候选。具有
SOMA-X 几何后端时，runner 会统计需精检的代表帧，后续可加入项目
特定的区域拓扑和面积门槛。
"""

from __future__ import annotations

import numpy as np

from ..events import representative_frames
from ..model import SequenceContext, result
from .common import mask_events


def detect(context: SequenceContext, backend) -> dict:
    cfg = context.thresholds["large_distortion"]
    pose_angle = np.linalg.norm(context.data.poses, axis=-1).max(axis=1)
    jump = context.pose_rotation_step.max(axis=1)
    score = np.maximum(pose_angle / cfg["joint_rotation_warning_rad"], jump / cfg["frame_rotation_jump_rad"])
    mask = score > 1.0
    events = mask_events(mask, score, int(cfg["min_duration_frames"]), 1, "normalized_pose_risk")
    candidates = representative_frames(
        score, 1.0, context.data.num_frames, context.thresholds["candidate"], context.mode
    )
    status = "candidate" if events else "normal"
    return result(status, events, metrics={"mesh_candidate_frames": candidates, "candidate_count": len(candidates)})

"""检测肘、膝、腕附近的糖纸效应、折痕和鼓包候选。"""

from __future__ import annotations

import numpy as np

from ..events import representative_frames
from ..model import SequenceContext, result
from .common import joint_indices, mask_events


def detect(context: SequenceContext, backend) -> dict:
    ids = joint_indices(context, ("elbow", "knee", "wrist"), (4, 5, 7, 8, 18, 19, 20, 21))
    if not ids:
        return result("unavailable", reason="elbow/knee/wrist joint mapping is unavailable")
    angle = np.linalg.norm(context.data.poses[:, ids], axis=-1).max(axis=1)
    threshold = float(context.thresholds["skin_fold_bulge"]["bend_candidate_rad"])
    risk = angle / threshold
    events = mask_events(angle > threshold, risk, 1, 1, "local_bend_risk")
    frames = representative_frames(risk, 1.0, context.data.num_frames, context.thresholds["candidate"], context.mode)
    if not events:
        return result("normal", metrics={"mesh_candidate_frames": frames})
    return result("candidate", events, reason="local surface geometry is required for confirmation", metrics={"mesh_candidate_frames": frames})

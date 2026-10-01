"""检测人物—物体穿模候选；AABB 只用于预筛，不作精确结论。"""

from __future__ import annotations

import numpy as np

from ..model import SequenceContext, result
from .common import mask_events


def detect(context: SequenceContext, backend) -> dict:
    objects = context.data.objects
    if objects is None:
        return result("unavailable", reason="object motion is missing")
    joints = context.data.joints
    if joints is None:
        return result("unavailable", reason="human joints/probes are missing")
    # Without referenced object meshes, use a small translation-centred sphere only
    # to identify frames that require geometry. It never confirms penetration.
    threshold = float(context.thresholds["human_object_penetration"]["proximity_m"])
    human = joints[:, :, None, :]
    obj = objects.translation[:, None, :, :]
    minimum = np.linalg.norm(human - obj, axis=-1).min(axis=(1, 2))
    risk = np.maximum(0.0, threshold - minimum)
    events = mask_events(minimum < threshold, risk, 1, 1, "proxy_proximity_m")
    if not events:
        return result("normal")
    return result("candidate", events, reason="object mesh/BVH confirmation is required")

"""检测人体穿地；优先使用明确地面，否则使用脚部低分位估计。"""

from __future__ import annotations

import numpy as np

from ..model import SequenceContext, result
from .common import foot_points, ground_height, mask_events


def detect(context: SequenceContext, backend) -> dict:
    points = foot_points(context)
    if points is None:
        return result("unavailable", reason="foot joints/probes are unavailable")
    cfg = context.thresholds["ground_penetration"]
    ground, source = ground_height(context, cfg["ground_quantile"])
    if ground is None:
        return result("unavailable", reason=source)
    up = {"x": 0, "y": 1, "z": 2}[context.config["input"].get("up_axis", "y").lower()]
    lowest = points[..., up].min(axis=1)
    depth = np.maximum(0.0, ground - lowest)
    events = mask_events(depth > cfg["warning_depth_m"], depth, 1, 1, "penetration_depth_m")
    for item in events:
        if item["metrics"]["penetration_depth_m"] >= cfg["reject_depth_m"]:
            item["severity"] = "reject"
        item["confidence"] = "high" if source == "metadata" else "low"
    return result("abnormal" if events else "normal", events, metrics={"ground_source": source})

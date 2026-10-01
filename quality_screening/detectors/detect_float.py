"""检测中段或结尾的持续浮空，并排除短时跳跃。"""

from __future__ import annotations

import numpy as np

from ..model import SequenceContext, result
from .common import foot_points, ground_height, mask_events


def detect(context: SequenceContext, backend) -> dict:
    points = foot_points(context)
    if points is None:
        return result("unavailable", reason="foot joints/probes are unavailable")
    cfg = context.thresholds["float"]
    ground, source = ground_height(context, cfg["ground_quantile"])
    if ground is None:
        return result("unavailable", reason=source)
    up = {"x": 0, "y": 1, "z": 2}[context.config["input"].get("up_axis", "y").lower()]
    lowest = points[..., up].min(axis=1)
    height = lowest - ground
    events = mask_events(height > cfg["height_m"], height, int(cfg["min_duration_frames"]), 1, "support_clearance_m")
    for item in events:
        item["confidence"] = "medium" if source == "metadata" else "low"
    return result("candidate" if events else "normal", events, metrics={"ground_source": source})

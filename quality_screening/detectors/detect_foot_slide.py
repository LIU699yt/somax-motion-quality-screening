"""检测脚滑：只有估计为接触的脚部才计算切向速度。"""

from __future__ import annotations

import numpy as np

from ..math_utils import finite_difference
from ..model import SequenceContext, result
from .common import foot_points, ground_height, mask_events


def detect(context: SequenceContext, backend) -> dict:
    points = foot_points(context)
    if points is None:
        return result("unavailable", reason="foot joints/probes are unavailable")
    cfg = context.thresholds["foot_slide"]
    ground, source = ground_height(context, context.thresholds["float"]["ground_quantile"])
    if ground is None:
        return result("unavailable", reason=source)
    up = {"x": 0, "y": 1, "z": 2}[context.config["input"].get("up_axis", "y").lower()]
    velocity = finite_difference(points, context.data.fps, 1)
    horizontal_axes = [axis for axis in range(3) if axis != up]
    height = points[..., up].min(axis=1) - ground
    vertical_speed = np.abs(velocity[..., up]).min(axis=1)
    horizontal_speed = np.linalg.norm(velocity[..., horizontal_axes], axis=-1).min(axis=1)
    contact = (height <= cfg["contact_height_m"]) & (vertical_speed <= cfg["contact_vertical_speed_mps"])
    mask = contact & (horizontal_speed > cfg["horizontal_speed_mps"])
    events = mask_events(mask, horizontal_speed, int(cfg["min_duration_frames"]), 1, "horizontal_speed_mps")
    confidence = "medium" if source == "metadata" else "low"
    for item in events:
        item["confidence"] = confidence
    return result("abnormal" if events else "normal", events, metrics={"ground_source": source})

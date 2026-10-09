'''检测人体穿地。

思路：比较最低足部点和地面高度。优先使用明确地面；没有时用足部低分位估计，
此时只输出低置信度候选。

输出：quality.json 中的 checks.ground_penetration。
参数：见本文件 PARAMETERS。
'''

from __future__ import annotations

import numpy as np

from ..model import SequenceContext, result
from .common import foot_points, ground_height, mask_events


PARAMETERS = {
    "warning_depth_m": 0.08,
    "reject_depth_m": 0.15,
    "ground_quantile": 0.05,
}


def detect(context: SequenceContext, backend) -> dict:
    points = foot_points(context)
    if points is None:
        return result("unavailable", reason="foot joints/probes are unavailable")
    cfg = context.parameters["ground_penetration"]
    ground, source = ground_height(context, cfg["ground_quantile"])
    if ground is None:
        return result("unavailable", reason=source)
    up = {"x": 0, "y": 1, "z": 2}[context.config["input"].get("up_axis", "y").lower()]
    lowest = points[..., up].min(axis=1)
    depth = np.maximum(0.0, ground - lowest)
    events = mask_events(depth > cfg["warning_depth_m"], depth, 1, 1, "penetration_depth_m")
    for item in events:
        if source == "metadata" and item["metrics"]["penetration_depth_m"] >= cfg["reject_depth_m"]:
            item["severity"] = "reject"
        item["confidence"] = "high" if source == "metadata" else "low"
    status = ("abnormal" if source == "metadata" else "candidate") if events else "normal"
    return result(status, events, metrics={"ground_source": source})

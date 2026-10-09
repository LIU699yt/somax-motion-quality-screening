'''检测浮空。

思路：只检查站立/行走姿态；动作结尾持续离地且竖直速度已经稳定才算浮空。
短时跳跃、坐、跪、躺不会报告。

输出：quality.json 中的 checks.float。
参数：见本文件 PARAMETERS。
'''

from __future__ import annotations

import numpy as np

from ..math_utils import finite_difference
from ..model import SequenceContext, result
from .common import foot_points, ground_height, mask_events, standing_support_mask


PARAMETERS = {
    "height_m": 0.20,
    "min_duration_frames": 15,
    "ground_quantile": 0.05,
    "max_terminal_vertical_speed_mps": 0.10,
    "reference_window_frames": 90,
    "standing_trunk_cosine": 0.65,
    "standing_leg_extension_ratio": 0.72,
    "sole_vertical_ratio_max": 0.45,
}


def detect(context: SequenceContext, backend) -> dict:
    points = foot_points(context)
    if points is None:
        return result("unavailable", reason="foot joints/probes are unavailable")
    cfg = context.parameters["float"]
    ground, source = ground_height(context, cfg["ground_quantile"])
    if ground is None:
        return result("unavailable", reason=source)
    up = {"x": 0, "y": 1, "z": 2}[context.config["input"].get("up_axis", "y").lower()]
    lowest = points[..., up].min(axis=1)
    height = lowest - ground
    vertical_speed = np.abs(finite_difference(lowest, context.data.fps, 1))
    standing = standing_support_mask(context, cfg)
    if standing is None:
        return result("unavailable", reason="standing posture joints are unavailable")
    airborne = (height > cfg["height_m"]) & standing
    start = len(airborne)
    while start > 0 and airborne[start - 1]:
        start -= 1
    terminal = np.zeros_like(airborne)
    if len(airborne) - start >= int(cfg["min_duration_frames"]):
        # Ignore the lift-off boundary itself; a floating tail should settle
        # vertically instead of continuing a legitimate jump or climb.
        stable_speed = vertical_speed[min(start + 2, len(vertical_speed)) :]
        if len(stable_speed) and float(np.median(stable_speed)) <= float(cfg["max_terminal_vertical_speed_mps"]):
            terminal[start:] = True
    events = mask_events(
        terminal, height, int(cfg["min_duration_frames"]), 0, "support_clearance_m"
    )
    for item in events:
        item["confidence"] = "medium" if source == "metadata" else "low"
    return result("candidate" if events else "normal", events, metrics={
        "ground_source": source,
        "support_model": "metadata_or_robust_foot_level_with_terminal_stability",
        "posture_gate": "upright_trunk_extended_leg_floor_facing_foot",
    })

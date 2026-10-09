'''检测脚滑。

思路：只在站立/行走且脚部接触地面时计算支撑点切向漂移。
使用最慢接地探针允许正常脚跟到脚尖滚动，并用净位移和方向性排除原地摆动。

输出：quality.json 中的 checks.foot_slide。
参数：见本文件 PARAMETERS。
'''

from __future__ import annotations

import numpy as np

from ..math_utils import contiguous_ranges, finite_difference, smooth_moving_average
from ..model import SequenceContext, result
from .common import ground_height, standing_support_mask


PARAMETERS = {
    "contact_height_m": 0.035,
    "contact_vertical_speed_mps": 0.08,
    "horizontal_speed_mps": 0.20,
    "accumulated_distance_m": 0.20,
    "min_duration_frames": 6,
    "smoothing_frames": 5,
    "min_contact_fraction": 0.5,
    "minimum_net_displacement_m": 0.12,
    "minimum_directionality": 0.60,
    "standing_trunk_cosine": 0.65,
    "standing_leg_extension_ratio": 0.72,
    "sole_vertical_ratio_max": 0.45,
}


def detect(context: SequenceContext, backend) -> dict:
    if context.data.joints is None:
        return result("unavailable", reason="foot joints/probes are unavailable")
    names = [name.lower() for name in context.data.joint_names]
    sides = {
        side: [index for index, name in enumerate(names) if side in name and any(x in name for x in ("foot", "toe", "heel", "ankle"))]
        for side in ("left", "right")
    }
    if not all(sides.values()):
        return result("unavailable", reason="left/right foot joint mapping is unavailable")
    cfg = context.parameters["foot_slide"]
    ground, source = ground_height(context, context.parameters["float"]["ground_quantile"])
    if ground is None:
        return result("unavailable", reason=source)
    up = {"x": 0, "y": 1, "z": 2}[context.config["input"].get("up_axis", "y").lower()]
    horizontal_axes = [axis for axis in range(3) if axis != up]
    events = []
    for side, indices in sides.items():
        standing = standing_support_mask(context, cfg, side)
        if standing is None:
            continue
        points = context.data.joints[:, indices]
        velocity = finite_difference(points, context.data.fps, 1)
        height = points[..., up] - ground
        vertical_speed = np.abs(velocity[..., up])
        horizontal_speed = np.linalg.norm(velocity[..., horizontal_axes], axis=-1)

        # A planted foot may roll around the heel or toe.  Treat the slowest
        # grounded probe as the support point instead of moving the foot centre.
        contact = (
            (height <= cfg["contact_height_m"])
            & (vertical_speed <= cfg["contact_vertical_speed_mps"])
        )
        contact_fraction = contact.mean(axis=1)
        # Track the slowest grounded probe so heel-to-toe rolling remains valid,
        # then smooth sensor-scale oscillation without erasing sustained drift.
        support_speed = np.min(np.where(contact, horizontal_speed, np.inf), axis=1)
        finite = np.isfinite(support_speed)
        smoothed = smooth_moving_average(np.where(finite, support_speed, 0.0), int(cfg["smoothing_frames"]))
        mask = standing & finite & (contact_fraction >= float(cfg["min_contact_fraction"])) & (smoothed > cfg["horizontal_speed_mps"])
        for start, end in contiguous_ranges(mask, int(cfg["min_duration_frames"]), 1):
            event_frames = np.flatnonzero(mask[start : end + 1]) + start
            path = float(smoothed[event_frames].sum() / context.data.fps)
            if path < cfg["accumulated_distance_m"]:
                continue
            # Require directional drift of an actual support probe. Oscillation
            # and heel/toe switching can accumulate speed without visible slide.
            probe_mean = np.nanmean(
                np.where(contact[event_frames], horizontal_speed[event_frames], np.nan), axis=0
            )
            support_index = int(np.argmin(np.where(np.isfinite(probe_mean), probe_mean, np.inf)))
            trace = points[event_frames, support_index][:, horizontal_axes]
            net = float(np.linalg.norm(trace[-1] - trace[0]))
            directionality = net / max(path, 1e-9)
            if net < float(cfg["minimum_net_displacement_m"]) or directionality < float(cfg["minimum_directionality"]):
                continue
            peak = int(event_frames[np.argmax(smoothed[event_frames])])
            events.append({
                "start_frame": start,
                "end_frame": end,
                "peak_frame": peak,
                "severity": "warning",
                "confidence": "medium",
                "metrics": {
                    "side": side,
                    "support_point_speed_mps": float(smoothed[peak]),
                    "accumulated_distance_m": path,
                    "contact_fraction": float(contact_fraction[peak]),
                    "net_displacement_m": net,
                    "directionality": directionality,
                },
            })
    events.sort(key=lambda item: item["start_frame"])
    confidence = "medium" if source == "metadata" else "low"
    for item in events:
        item["confidence"] = confidence
    status = ("abnormal" if source == "metadata" else "candidate") if events else "normal"
    return result(status, events, metrics={"ground_source": source, "posture_gate": "standing_walking_only"})

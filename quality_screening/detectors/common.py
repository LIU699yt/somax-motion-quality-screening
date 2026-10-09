from __future__ import annotations

import numpy as np

from ..math_utils import contiguous_ranges
from ..model import SequenceContext


def joint_indices(context: SequenceContext, keywords: tuple[str, ...], fallback: tuple[int, ...] = ()) -> list[int]:
    names = [name.lower() for name in context.data.joint_names]
    found = [i for i, name in enumerate(names) if any(word in name for word in keywords)]
    if found:
        return found
    return [i for i in fallback if i < context.data.poses.shape[1]]


def foot_indices(context: SequenceContext) -> list[int]:
    return joint_indices(context, ("foot", "ankle", "toe", "heel"))


def foot_points(context: SequenceContext) -> np.ndarray | None:
    if context.data.joints is None:
        return None
    indices = foot_indices(context)
    return context.data.joints[:, indices] if indices else None


def standing_support_mask(context: SequenceContext, cfg: dict, side: str | None = None) -> np.ndarray | None:
    """Return frames whose joint geometry is compatible with standing/walking.

    The mask rejects lying, sitting and kneeling using a signed upright trunk,
    extended hip-knee-ankle geometry, and a roughly horizontal foot-to-toe axis.
    """
    joints = context.data.joints
    if joints is None:
        return None
    names = {name.lower(): index for index, name in enumerate(context.data.joint_names)}
    required = ("hips", "chest")
    if any(name not in names for name in required):
        return None
    up = {"x": 0, "y": 1, "z": 2}[context.config["input"].get("up_axis", "y").lower()]
    trunk = joints[:, names["chest"]] - joints[:, names["hips"]]
    trunk_cosine = trunk[:, up] / np.maximum(np.linalg.norm(trunk, axis=1), 1e-8)
    sides = (side,) if side else ("left", "right")
    valid = []
    for current in sides:
        keys = [f"{current}leg", f"{current}shin", f"{current}foot", f"{current}toebase"]
        if any(key not in names for key in keys):
            continue
        hip, knee, foot, toe = (joints[:, names[key]] for key in keys)
        leg_length = np.linalg.norm(hip - knee, axis=1) + np.linalg.norm(knee - foot, axis=1)
        extension = (hip[:, up] - np.minimum(foot[:, up], toe[:, up])) / np.maximum(leg_length, 1e-8)
        sole_axis = toe - foot
        sole_vertical = np.abs(sole_axis[:, up]) / np.maximum(np.linalg.norm(sole_axis, axis=1), 1e-8)
        valid.append(
            (extension >= float(cfg["standing_leg_extension_ratio"]))
            & (sole_vertical <= float(cfg["sole_vertical_ratio_max"]))
        )
    if not valid:
        return None
    leg_valid = np.logical_or.reduce(valid) if side is None else valid[0]
    return (trunk_cosine >= float(cfg["standing_trunk_cosine"])) & leg_valid


def ground_height(context: SequenceContext, quantile: float) -> tuple[float | None, str]:
    value = context.data.metadata.get("ground_height")
    if value is not None:
        return float(value), "metadata"
    points = foot_points(context)
    if points is None:
        return None, "missing foot joints and ground metadata"
    up = {"x": 0, "y": 1, "z": 2}[context.config["input"].get("up_axis", "y").lower()]
    per_frame_lowest = points[..., up].min(axis=1)
    return float(np.quantile(per_frame_lowest, quantile)), "estimated_from_feet"


def mask_events(mask: np.ndarray, score: np.ndarray, min_length: int, merge_gap: int, metric: str) -> list[dict]:
    events = []
    for start, end in contiguous_ranges(mask, min_length, merge_gap):
        peak = start + int(np.argmax(score[start : end + 1]))
        events.append({
            "start_frame": start,
            "end_frame": end,
            "peak_frame": peak,
            "severity": "warning",
            "confidence": "medium",
            "metrics": {metric: float(score[peak])},
        })
    return events

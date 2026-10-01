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
    return joint_indices(context, ("foot", "ankle", "toe", "heel"), (7, 8, 10, 11))


def foot_points(context: SequenceContext) -> np.ndarray | None:
    if context.data.joints is None:
        return None
    indices = foot_indices(context)
    return context.data.joints[:, indices] if indices else None


def ground_height(context: SequenceContext, quantile: float) -> tuple[float | None, str]:
    value = context.data.metadata.get("ground_height")
    if value is not None:
        return float(value), "metadata"
    points = foot_points(context)
    if points is None:
        return None, "missing foot joints and ground metadata"
    up = {"x": 0, "y": 1, "z": 2}[context.config["input"].get("up_axis", "y").lower()]
    return float(np.quantile(points[..., up], quantile)), "estimated_from_feet"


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

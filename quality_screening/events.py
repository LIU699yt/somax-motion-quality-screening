from __future__ import annotations

import numpy as np

from .math_utils import contiguous_ranges


# 候选帧只控制昂贵几何复核和周期审计，不限制异常事件数量。
CANDIDATE_PARAMETERS = {
    "event_merge_gap_frames": 2,
    "event_context_frames": 2,
    "representatives_per_event": 3,
    "max_candidate_fraction": 0.02,
    "max_candidate_frames": 100,
    "periodic_audit_stride": 300,
}


def events_from_score(
    score: np.ndarray,
    threshold: float,
    min_length: int,
    merge_gap: int,
    metric_name: str,
    reject_threshold: float | None = None,
) -> list[dict]:
    events = []
    for start, end in contiguous_ranges(score > threshold, min_length, merge_gap):
        local = score[start : end + 1]
        peak = start + int(np.nanargmax(local))
        peak_value = float(score[peak])
        events.append(
            {
                "start_frame": start,
                "end_frame": end,
                "peak_frame": peak,
                "severity": "reject" if reject_threshold is not None and peak_value > reject_threshold else "warning",
                "confidence": "medium",
                "metrics": {metric_name: peak_value, "threshold": float(threshold)},
            }
        )
    return events


def representative_frames(
    scores: np.ndarray,
    threshold: float,
    total_frames: int,
    config: dict,
    mode: str,
) -> list[int]:
    if mode == "strict":
        return list(range(total_frames))

    ranges = contiguous_ranges(scores > threshold, 1, int(config["event_merge_gap_frames"]))
    selected: set[int] = set()
    count = max(1, int(config["representatives_per_event"]))
    padding = int(config["event_context_frames"])
    for start, end in ranges:
        peak = start + int(np.nanargmax(scores[start : end + 1]))
        points = np.linspace(start, end, min(count, end - start + 1), dtype=int)
        selected.update(int(x) for x in points)
        selected.add(peak)
        selected.update(range(max(0, peak - padding), min(total_frames, peak + padding + 1)))

    if mode == "balanced":
        stride = max(1, int(config["periodic_audit_stride"]))
        selected.update(range(0, total_frames, stride))

    budget = min(
        int(config["max_candidate_frames"]),
        max(1, int(np.ceil(total_frames * float(config["max_candidate_fraction"])))),
    )
    if len(selected) <= budget:
        return sorted(selected)

    # The budget is soft: it limits context and periodic audit frames, never
    # anomaly events.  A poor sequence with many independent events must keep
    # at least one representative for every event.
    peaks = {
        start + int(np.nanargmax(scores[start : end + 1]))
        for start, end in ranges
    }
    if len(peaks) >= budget:
        return sorted(peaks)
    remaining = sorted(selected - peaks, key=lambda i: scores[i], reverse=True)
    return sorted(peaks | set(remaining[: budget - len(peaks)]))

'''检测人体自穿模。

思路：
- 全帧计算不同身体骨段中心线的最近距离，并按骨段组合使用不同阈值。
- 对深度屈膝产生的同侧大腿—小腿问题，重建候选帧 人体几何模型 mesh 检查表面近邻。
- 中心线或无符号表面距离都不是精确体积相交，因此命中只输出 candidate。

输出：quality.json 中的 checks.self_penetration。
参数：见本文件 PARAMETERS。
'''

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..events import representative_frames
from ..model import SequenceContext, result
from .common import mask_events


PARAMETERS = {
    "n_points_uniform": 300,
    "min_collision_samples": 5,
    "verify_checks": 3,
    "seed": 0,
    "pair_proximity_m": {
        "leg_leg": 0.025,
        "arm_arm": 0.030,
        "arm_leg": 0.035,
        "arm_trunk": 0.055,
    },
    "min_duration_frames": 2,
    "deep_single_frame_ratio": 0.35,
    "require_interior_closest_point": True,
    "same_limb_knee": {
        "bend_candidate_rad": 2.75,
        "exclude_joint_radius_m": 0.06,
        "surface_proximity_m": 0.008,
        "min_close_vertices": 2,
        "min_close_fraction": 0.015,
    },
}


SEGMENTS = {
    "trunk": ("hips", "chest"),
    "left_upper_arm": ("leftarm", "leftforearm"),
    "left_forearm": ("leftforearm", "lefthand"),
    "right_upper_arm": ("rightarm", "rightforearm"),
    "right_forearm": ("rightforearm", "righthand"),
    "left_thigh": ("leftleg", "leftshin"),
    "left_calf": ("leftshin", "leftfoot"),
    "right_thigh": ("rightleg", "rightshin"),
    "right_calf": ("rightshin", "rightfoot"),
}

PAIRS = (
    ("left_thigh", "right_thigh"), ("left_thigh", "right_calf"),
    ("left_calf", "right_thigh"), ("left_calf", "right_calf"),
    ("left_upper_arm", "right_upper_arm"), ("left_forearm", "right_forearm"),
    ("left_upper_arm", "trunk"), ("left_forearm", "trunk"),
    ("right_upper_arm", "trunk"), ("right_forearm", "trunk"),
    ("left_forearm", "right_thigh"), ("left_forearm", "right_calf"),
    ("right_forearm", "left_thigh"), ("right_forearm", "left_calf"),
)


def _segment_distance(p1, q1, p2, q2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u, v, w = q1 - p1, q2 - p2, p1 - p2
    a = np.einsum("ij,ij->i", u, u)
    b = np.einsum("ij,ij->i", u, v)
    c = np.einsum("ij,ij->i", v, v)
    d = np.einsum("ij,ij->i", u, w)
    e = np.einsum("ij,ij->i", v, w)
    denominator = a * c - b * b
    s = np.where(denominator > 1e-12, (b * e - c * d) / denominator, 0.0)
    s = np.clip(s, 0.0, 1.0)
    t = np.clip((b * s + e) / np.maximum(c, 1e-12), 0.0, 1.0)
    s = np.clip((b * t - d) / np.maximum(a, 1e-12), 0.0, 1.0)
    return np.linalg.norm(w + s[:, None] * u - t[:, None] * v, axis=1), s, t


def _pair_threshold(first: str, second: str, cfg: dict) -> float:
    kinds = {first.split("_")[1] if "_" in first else first,
             second.split("_")[1] if "_" in second else second}
    if "trunk" in kinds:
        key = "arm_trunk"
    elif kinds <= {"thigh", "calf"}:
        key = "leg_leg"
    elif kinds <= {"upper", "forearm"}:
        key = "arm_arm"
    else:
        key = "arm_leg"
    return float(cfg["pair_proximity_m"][key])


def _point_segment_distance(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    direction = end - start
    scale = max(float(np.dot(direction, direction)), 1e-12)
    parameter = np.clip(((points - start) @ direction) / scale, 0.0, 1.0)
    return np.linalg.norm(points - (start + parameter[:, None] * direction), axis=1)


def _same_limb_knee_events(context: SequenceContext, backend, names: dict[str, int], cfg: dict) -> list[dict]:
    """Find folded thigh/calf surface overlap that centreline pairs cannot represent."""
    knee_cfg = cfg.get("same_limb_knee", {})
    if backend is None or not getattr(backend, "available", False) or not knee_cfg:
        return []
    required = {
        side: (f"{side}leg", f"{side}shin", f"{side}foot")
        for side in ("left", "right")
    }
    if any(joint not in names for joints in required.values() for joint in joints):
        return []

    candidates = []
    threshold = float(knee_cfg["bend_candidate_rad"])
    for side, (_, knee, _) in required.items():
        index = names[knee]
        angle = Rotation.from_rotvec(context.data.poses[:, index]).magnitude()
        for item in mask_events(angle > threshold, angle / threshold, 1, 1, "knee_bend_risk"):
            candidates.append((side, item["peak_frame"], float(angle[item["peak_frame"]])))
    if not candidates:
        return []

    frames = sorted({frame for _, frame, _ in candidates})
    try:
        reference_vertices, reference_joints = backend.reference_geometry(context.data)
        posed = backend.vertices(context.data, frames)
    except Exception:
        return []
    frame_index = {frame: index for index, frame in enumerate(frames)}
    events = []
    for side, frame, bend_angle in candidates:
        hip_name, knee_name, ankle_name = required[side]
        hip, knee, ankle = (reference_joints[names[name]] for name in (hip_name, knee_name, ankle_name))
        exclusion = float(knee_cfg["exclude_joint_radius_m"])
        away = np.linalg.norm(reference_vertices - knee, axis=1) >= exclusion
        thigh_distance = _point_segment_distance(reference_vertices, hip, knee)
        calf_distance = _point_segment_distance(reference_vertices, knee, ankle)
        # Assign each vertex to only one side of the knee and reject unrelated torso/hand vertices.
        thigh_ids = np.flatnonzero(away & (thigh_distance < calf_distance) & (thigh_distance < 0.12))
        calf_ids = np.flatnonzero(away & (calf_distance < thigh_distance) & (calf_distance < 0.12))
        if not len(thigh_ids) or not len(calf_ids):
            continue
        vertices = posed[frame_index[frame]]
        distance, _ = cKDTree(vertices[calf_ids]).query(vertices[thigh_ids], k=1)
        close = int(np.count_nonzero(distance < float(knee_cfg["surface_proximity_m"])))
        fraction = close / max(1, min(len(thigh_ids), len(calf_ids)))
        if close < int(knee_cfg["min_close_vertices"]) or fraction < float(knee_cfg["min_close_fraction"]):
            continue
        events.append({
            "start_frame": int(frame), "end_frame": int(frame), "peak_frame": int(frame),
            "severity": "warning", "confidence": "low",
            "metrics": {
                "segment_pair": [f"{side}_thigh", f"{side}_calf"],
                "knee_joint": context.data.joint_names[names[knee_name]],
                "knee_bend_angle_rad": bend_angle,
                "surface_proximity_m": float(knee_cfg["surface_proximity_m"]),
                "close_surface_vertices": close,
                "close_surface_fraction": float(fraction),
                "method": "same_limb_folded_surface_proximity",
            },
        })
    return events


def detect(context: SequenceContext, backend) -> dict:
    joints = context.data.joints
    if joints is None:
        return result("unavailable", reason="joints or a 人体几何模型 joint backend are required")
    names = {name.lower(): index for index, name in enumerate(context.data.joint_names)}
    if any(joint not in names for endpoints in SEGMENTS.values() for joint in endpoints):
        return result("unavailable", reason="large-body joint mapping is unavailable")
    segments = {
        name: (joints[:, names[first]], joints[:, names[second]])
        for name, (first, second) in SEGMENTS.items()
    }
    cfg = context.parameters["self_penetration"]
    measurements = [_segment_distance(*segments[a], *segments[b]) for a, b in PAIRS]
    distance = np.stack([item[0] for item in measurements], axis=1)
    s = np.stack([item[1] for item in measurements], axis=1)
    t = np.stack([item[2] for item in measurements], axis=1)
    thresholds = np.asarray([_pair_threshold(a, b, cfg) for a, b in PAIRS])
    ratio = distance / thresholds[None]
    if cfg.get("require_interior_closest_point", True):
        # Endpoint-only proximity is commonly a normal joint contact.  Retain
        # trunk pairs because their short proxy segment has meaningful ends.
        interior = (s > 0.08) & (s < 0.92) & (t > 0.08) & (t < 0.92)
        for index, pair in enumerate(PAIRS):
            if "trunk" in pair:
                interior[:, index] = True
        ratio = np.where(interior, ratio, np.inf)
    best = ratio.argmin(axis=1)
    minimum_ratio = ratio[np.arange(len(ratio)), best]
    risk = np.maximum(0.0, 1.0 - minimum_ratio)
    mask = minimum_ratio < 1.0
    events = mask_events(mask, risk, int(cfg["min_duration_frames"]), 1, "normalized_overlap_risk")
    # A very deep one-frame crossing is retained even when temporal sampling is sparse.
    deep = mask & (minimum_ratio <= float(cfg["deep_single_frame_ratio"]))
    covered = {frame for event in events for frame in range(event["start_frame"], event["end_frame"] + 1)}
    for frame in np.flatnonzero(deep):
        if int(frame) not in covered:
            events.extend(mask_events(np.arange(len(mask)) == frame, risk, 1, 0, "normalized_overlap_risk"))
    events.sort(key=lambda item: item["start_frame"])
    for item in events:
        peak = item["peak_frame"]
        pair_index = int(best[peak])
        pair = PAIRS[pair_index]
        item["metrics"].update({
            "segment_pair": list(pair),
            "minimum_distance_m": float(distance[peak, pair_index]),
            "pair_threshold_m": float(thresholds[pair_index]),
            "closest_point_parameters": [float(s[peak, pair_index]), float(t[peak, pair_index])],
        })
    events.extend(_same_limb_knee_events(context, backend, names, cfg))
    events.sort(key=lambda item: item["start_frame"])
    frames = representative_frames(risk, 0.0, context.data.num_frames, context.parameters["candidate"], context.mode)
    if not events:
        return result("normal", metrics={"geometry_candidate_frames": frames})
    return result("candidate", events, reason="skeleton or same-limb surface proximity requires volume confirmation", metrics={"geometry_candidate_frames": frames})

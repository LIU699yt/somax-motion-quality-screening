'''检测人物—物体穿模候选。

思路：把手部关节变换到物体局部坐标，先用 AABB 预筛，再计算到物体表面
采样点的无符号距离。非封闭物体不能可靠判断内外，因此只输出 candidate。

输出：quality.json 中的 checks.human_object_penetration。
参数：见本文件 PARAMETERS；数据集专用物体列表见 DATASET_PARAMETERS。
'''

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from ..events import representative_frames
from ..model import SequenceContext, result


PARAMETERS = {
    "max_object_extent_m": 1.25,
    "deep_inside_m": 0.05,
    "min_deep_fraction": 0.10,
    "annotation_stride_frames": 10,
}

DATASET_PARAMETERS = {
    "ParaHome": {
        # 只检查可交互物体，排除水槽、炉灶等大而空的 AABB。
        "object_ids": [
            "book", "bowl", "chair", "cup", "cuttingboard", "kettle",
            "knife", "laptop", "pan", "pot", "potlid", "salt",
        ],
    },
}


@lru_cache(maxsize=128)
def _mesh_geometry(path: str) -> tuple[np.ndarray, np.ndarray]:
    vertices = []
    with Path(path).open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if line.startswith("v "):
                fields = line.split()
                vertices.append((float(fields[1]), float(fields[2]), float(fields[3])))
    values = np.asarray(vertices, dtype=np.float32)
    if not len(values):
        raise ValueError("object mesh has no vertices")
    count = min(3000, len(values))
    samples = values[np.linspace(0, len(values) - 1, count, dtype=np.int64)]
    return np.stack([values.min(axis=0), values.max(axis=0)]), samples


def _local_points(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    # Object files use column-vector transforms: world = R @ local + t.
    return np.einsum("...i,...ij->...j", points - translation, rotation)


def _target_frames(context: SequenceContext, object_id: str) -> np.ndarray | None:
    ranges = context.data.metadata.get("text", {}).get("provenance", {}).get("source_frame_ranges")
    if not ranges:
        return None
    target = object_id.lower().replace(" ", "")
    mask = np.zeros(context.data.num_frames, dtype=bool)
    for item in ranges:
        text = str(item.get("text", "")).lower().replace(" ", "")
        if target not in text:
            continue
        start = max(0, int(item.get("start", 0)))
        end = min(context.data.num_frames - 1, int(item.get("end_inclusive", start)))
        mask[start : end + 1] = True
    return mask


def detect(context: SequenceContext, backend) -> dict:
    objects = context.data.objects
    if objects is None:
        return result("unavailable", reason="object motion is missing")
    if context.data.joints is None:
        return result("unavailable", reason="human joints are unavailable")

    cfg = context.parameters["human_object_penetration"]
    names = [name.lower() for name in context.data.joint_names]
    hand_indices = [i for i, name in enumerate(names) if "hand" in name]
    if not hand_indices:
        return result("unavailable", reason="hand joint mapping is unavailable")

    usable = []
    missing = []
    object_ids = set(cfg.get("object_ids", []))
    for part in objects.parts:
        pose_index = int(part.get("pose_index", -1))
        path = part.get("mesh_path")
        if object_ids and part.get("object_id") not in object_ids:
            continue
        if pose_index < 0 or pose_index >= objects.rotation.shape[1] or not path:
            missing.append(f"{part.get('object_id')}/{part.get('part_id')}")
            continue
        try:
            bounds, samples = _mesh_geometry(path)
        except Exception:
            missing.append(f"{part.get('object_id')}/{part.get('part_id')}")
            continue
        if float(np.ptp(bounds, axis=0).max()) <= float(cfg["max_object_extent_m"]):
            usable.append((part, pose_index, bounds, samples))
    if not usable:
        return result("unavailable", reason="no loadable small-object meshes", metrics={"missing_parts": missing})

    hands = context.data.joints[:, hand_indices]
    score = np.zeros(context.data.num_frames, dtype=np.float64)
    broad_hits: dict[int, list[int]] = {}
    hit_details: dict[tuple[int, int], tuple[int, float, float]] = {}
    deep_samples = 0
    total_samples = 0
    annotation_guided = False
    stride = max(1, int(cfg["annotation_stride_frames"]))
    for part_index, (part, pose_index, bounds, samples) in enumerate(usable):
        target = _target_frames(context, str(part.get("object_id", "")))
        if target is not None:
            annotation_guided = True
            if not target.any():
                continue
        else:
            target = np.ones(context.data.num_frames, dtype=bool)
        sampled = np.flatnonzero(target)[::stride]
        local = _local_points(
            hands[sampled],
            objects.rotation[sampled, pose_index, None],
            objects.translation[sampled, pose_index, None],
        )
        inside = np.all((local >= bounds[0]) & (local <= bounds[1]), axis=-1)
        boundary_depth = np.minimum(local - bounds[0], bounds[1] - local).min(axis=-1)
        frame_depth = np.max(np.where(inside, boundary_depth, 0.0), axis=1)
        surface_distance = np.zeros(len(sampled), dtype=np.float64)
        for local_index in np.flatnonzero(inside.any(axis=1)):
            surface_distance[local_index] = float(cdist(local[local_index], samples).min())
        deep = inside.any(axis=1) & (surface_distance >= float(cfg["deep_inside_m"]))
        total_samples += len(sampled)
        deep_samples += int(deep.sum())
        frames = sampled[deep]
        score[frames] = np.maximum(score[frames], surface_distance[deep])
        for local_index, frame in zip(np.flatnonzero(deep), frames):
            broad_hits.setdefault(int(frame), []).append(part_index)
            hit_details[(int(frame), part_index)] = (
                int(inside[local_index].sum()),
                float(frame_depth[local_index]),
                float(surface_distance[local_index]),
            )

    deep_fraction = deep_samples / total_samples if total_samples else 0.0
    if not broad_hits or deep_fraction <= float(cfg["min_deep_fraction"]):
        return result("normal", metrics={
            "checked_parts": len(usable),
            "missing_parts": missing,
            "annotation_guided": annotation_guided,
            "deep_sample_fraction": deep_fraction,
        })

    frames = representative_frames(
        score,
        float(cfg["deep_inside_m"]),
        context.data.num_frames,
        context.parameters["candidate"],
        context.mode,
    )
    events = []
    for frame in frames:
        for part_index in broad_hits.get(frame, []):
            part, _, _, _ = usable[part_index]
            inside_count, aabb_depth, surface_distance = hit_details[(frame, part_index)]
            events.append({
                "start_frame": int(frame),
                "end_frame": int(frame),
                "peak_frame": int(frame),
                "severity": "warning",
                "confidence": "low",
                "metrics": {
                    "object_id": part.get("object_id"),
                    "part_id": part.get("part_id"),
                    "aabb_inside_hand_points": inside_count,
                    "aabb_boundary_depth_m": aabb_depth,
                    "sampled_surface_distance_m": surface_distance,
                },
            })

    return result(
        "candidate" if events else "normal",
        events,
        metrics={
            "method": "annotation_targeted_hand_in_aabb_then_sampled_surface_distance",
            "checked_parts": len(usable),
            "sampled_candidate_frames": len(frames),
            "annotation_guided": annotation_guided,
            "deep_sample_fraction": deep_fraction,
            "missing_parts": missing,
            "limitation": "sampled unsigned distance is a proxy; non-watertight meshes cannot provide signed penetration depth",
        },
    )

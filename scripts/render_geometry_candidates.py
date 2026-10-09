#!/usr/bin/env python3
"""Render one representative 人体几何模型 frame per candidate sequence and category."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pyrender
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from quality_screening.input_adapter import load_sequence
from quality_screening.runner import load_config
from quality_screening.geometry_backend import GeometryBackend


CATEGORIES = (
    "large_distortion",
    "self_penetration",
    "skin_fold_bulge",
    "human_object_penetration",
    "foot_slide",
    "float",
)
COLORS = {
    "large_distortion": (0.84, 0.25, 0.18, 1.0),
    "self_penetration": (0.82, 0.34, 0.12, 1.0),
    "skin_fold_bulge": (0.65, 0.24, 0.72, 1.0),
    "human_object_penetration": (0.10, 0.48, 0.82, 1.0),
    "foot_slide": (0.12, 0.58, 0.72, 1.0),
    "float": (0.18, 0.55, 0.34, 1.0),
}
ISSUES = {
    "large_distortion": ("LD", "大型扭曲"),
    "self_penetration": ("SP", "人体自穿模候选"),
    "skin_fold_bulge": ("SFB", "局部折痕/鼓包候选"),
    "human_object_penetration": ("HOP", "人体—物体穿模候选"),
    "foot_slide": ("FS", "脚滑候选"),
    "float": ("FL", "浮空候选"),
}
JOINT_CN = {
    "hips": "骨盆",
    "spine1": "下腰椎",
    "spine2": "上腰椎",
    "chest": "胸部",
    "neck1": "下颈部",
    "neck2": "上颈部",
    "head": "头部",
    "leftshoulder": "左肩",
    "rightshoulder": "右肩",
    "leftarm": "左上臂",
    "rightarm": "右上臂",
    "leftforearm": "左前臂/肘",
    "rightforearm": "右前臂/肘",
    "lefthand": "左腕/手",
    "righthand": "右腕/手",
    "leftleg": "左大腿/髋",
    "rightleg": "右大腿/髋",
    "leftshin": "左小腿/膝",
    "rightshin": "右小腿/膝",
    "leftfoot": "左脚踝",
    "rightfoot": "右脚踝",
}
SEGMENT_CN = {
    "trunk": "躯干",
    "left_upper_arm": "左上臂",
    "left_forearm": "左前臂",
    "right_upper_arm": "右上臂",
    "right_forearm": "右前臂",
    "left_thigh": "左大腿",
    "left_calf": "左小腿",
    "right_thigh": "右大腿",
    "right_calf": "右小腿",
}


def material(color, alpha=1.0):
    return pyrender.MetallicRoughnessMaterial(
        baseColorFactor=(*color[:3], alpha),
        metallicFactor=0.0,
        roughnessFactor=0.72,
        alphaMode="BLEND" if alpha < 1.0 else "OPAQUE",
    )


def look_at(position, target):
    position = np.asarray(position, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    z_axis = position - target
    z_axis /= max(np.linalg.norm(z_axis), 1e-9)
    x_axis = np.cross(np.array([0.0, 1.0, 0.0]), z_axis)
    if np.linalg.norm(x_axis) < 1e-9:
        x_axis = np.array([1.0, 0.0, 0.0])
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    pose = np.eye(4)
    pose[:3, 0] = x_axis
    pose[:3, 1] = y_axis
    pose[:3, 2] = z_axis
    pose[:3, 3] = position
    return pose


def camera_pose(center, extent, azimuth, elevation):
    azimuth, elevation = math.radians(azimuth), math.radians(elevation)
    direction = np.array([
        math.cos(elevation) * math.sin(azimuth),
        math.sin(elevation),
        math.cos(elevation) * math.cos(azimuth),
    ])
    return look_at(center + direction * max(2.5 * extent, 1.5), center)


def simplify(mesh: trimesh.Trimesh, max_faces: int = 100_000) -> trimesh.Trimesh:
    if len(mesh.faces) <= max_faces:
        return mesh
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    extent = max(float(np.ptp(vertices, axis=0).max()), 1e-4)
    low, high, best = 0.0, extent, None
    for _ in range(9):
        size = (low + high) * 0.5
        cells = np.floor((vertices - vertices.min(axis=0)) / max(size, 1e-8)).astype(np.int32)
        _, inverse = np.unique(cells, axis=0, return_inverse=True)
        counts = np.bincount(inverse)
        reduced_vertices = np.column_stack([
            np.bincount(inverse, weights=vertices[:, axis]) / counts for axis in range(3)
        ])
        reduced_faces = inverse[faces]
        keep = (
            (reduced_faces[:, 0] != reduced_faces[:, 1])
            & (reduced_faces[:, 1] != reduced_faces[:, 2])
            & (reduced_faces[:, 0] != reduced_faces[:, 2])
        )
        reduced_faces = reduced_faces[keep]
        if len(reduced_faces) > max_faces:
            low = size
        else:
            high = size
            best = (reduced_vertices, reduced_faces)
    if best is None:
        return mesh
    return trimesh.Trimesh(vertices=best[0], faces=best[1], process=False)


def event_score(event: dict, category: str | None = None) -> float:
    metrics = event.get("metrics", {})
    preferred = {
        "large_distortion": ("normalized_pose_risk", "pose_energy", "max_body_rotation_step_rad"),
        "self_penetration": ("normalized_overlap_risk",),
        "skin_fold_bulge": ("bad_face_fraction",),
        "human_object_penetration": ("sampled_surface_distance_m", "aabb_boundary_depth_m"),
    }.get(category, ())
    for key in preferred:
        value = metrics.get(key)
        if isinstance(value, (int, float)) and np.isfinite(value):
            return float(value)
    values = [
        float(value) for value in metrics.values()
        if isinstance(value, (int, float)) and np.isfinite(value)
    ]
    return max(values, default=0.0)


def collect_candidates(report_root: Path, categories: set[str], max_per_category: int | None = None) -> list[dict]:
    selected = []
    for path in sorted(report_root.glob("**/*.quality.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        for category in sorted(categories):
            check = report["checks"].get(category, {})
            if check.get("status") not in {"candidate", "abnormal"} or not check.get("events"):
                continue
            event = max(check["events"], key=lambda item: event_score(item, category))
            selected.append({
                "sequence_id": report["sequence_id"],
                "source": report["source"],
                "category": category,
                "frame": int(event["peak_frame"]),
                "event": event,
            })
    if max_per_category is not None:
        limited = []
        for category in sorted(categories):
            group = [item for item in selected if item["category"] == category]
            group.sort(key=lambda item: event_score(item["event"], category), reverse=True)
            limited.extend(group[:max_per_category])
        selected = sorted(limited, key=lambda item: (item["category"], item["sequence_id"]))
    counters = {category: 0 for category in CATEGORIES}
    for candidate in selected:
        category = candidate["category"]
        counters[category] += 1
        candidate["image_id"] = f"{ISSUES[category][0]}-{counters[category]:03d}"
        candidate["issue_name"] = ISSUES[category][1]
    return selected


def collect_removed_candidates(
    old_root: Path,
    new_root: Path,
    categories: set[str],
    max_per_category: int | None,
) -> list[dict]:
    new_reports = {}
    for path in new_root.glob("**/*.quality.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        new_reports[report["sequence_id"]] = report
    selected = []
    for path in old_root.glob("**/*.quality.json"):
        old = json.loads(path.read_text(encoding="utf-8"))
        new = new_reports.get(old["sequence_id"])
        if new is None:
            continue
        for category in sorted(categories):
            before = old["checks"].get(category, {})
            after = new["checks"].get(category, {})
            if before.get("status") not in {"candidate", "abnormal"} or not before.get("events"):
                continue
            if after.get("status") != "normal":
                continue
            event = dict(max(before["events"], key=lambda item: event_score(item, category)))
            event["metrics"] = dict(event.get("metrics", {}))
            frame = int(event["peak_frame"])
            if category == "foot_slide":
                event["metrics"]["comparison_frame"] = int(event["start_frame"])
                frame = int(event["end_frame"])
            selected.append({
                "sequence_id": old["sequence_id"], "source": old["source"],
                "category": category, "frame": frame, "event": event,
                "old_status": before["status"], "new_status": after["status"],
            })
    sampled = []
    for category in sorted(categories):
        group = [item for item in selected if item["category"] == category]
        group.sort(key=lambda item: event_score(item["event"], category))
        if max_per_category is not None and len(group) > max_per_category:
            indices = np.linspace(0, len(group) - 1, max_per_category, dtype=int)
            group = [group[index] for index in indices]
        sampled.extend(group)
    counters = {category: 0 for category in CATEGORIES}
    for candidate in sampled:
        category = candidate["category"]
        counters[category] += 1
        candidate["image_id"] = f"OLD-{ISSUES[category][0]}-{counters[category]:03d}"
        candidate["issue_name"] = f"阈值收紧复核：旧候选→新正常 · {ISSUES[category][1]}"
    return sampled


def describe_body_part(data, candidate: dict) -> tuple[str, list[int]]:
    category = candidate["category"]
    metrics = candidate["event"].get("metrics", {})
    names = [name.lower() for name in data.joint_names]
    name_to_index = {name: index for index, name in enumerate(names)}
    if category == "skin_fold_bulge":
        raw = str(metrics.get("joint_name", "unknown"))
        key = raw.lower()
        return f"{JOINT_CN.get(key, raw)} ({raw})", [name_to_index[key]] if key in name_to_index else []
    if category == "self_penetration":
        pair = list(metrics.get("segment_pair", []))
        labels = [SEGMENT_CN.get(name, name) for name in pair]
        segment_joints = {
            "trunk": ("hips", "chest"), "left_upper_arm": ("leftarm", "leftforearm"),
            "left_forearm": ("leftforearm", "lefthand"), "right_upper_arm": ("rightarm", "rightforearm"),
            "right_forearm": ("rightforearm", "righthand"), "left_thigh": ("leftleg", "leftshin"),
            "left_calf": ("leftshin", "leftfoot"), "right_thigh": ("rightleg", "rightshin"),
            "right_calf": ("rightshin", "rightfoot"),
        }
        indices = [name_to_index[joint] for segment in pair for joint in segment_joints.get(segment, ()) if joint in name_to_index]
        return " ↔ ".join(labels) if labels else "非相邻身体骨段", indices
    if category == "human_object_penetration":
        indices = [index for index, name in enumerate(names) if "hand" in name]
        target = f"{metrics.get('object_id', 'object')}/{metrics.get('part_id', 'part')}"
        return f"双手/手指 ↔ {target}", indices
    if category == "foot_slide":
        side = str(metrics.get("side", "")).lower()
        indices = [index for index, name in enumerate(names) if side in name and any(x in name for x in ("foot", "toe", "heel", "ankle"))]
        return ("左脚支撑区" if side == "left" else "右脚支撑区"), indices
    if category == "float":
        indices = [index for index, name in enumerate(names) if any(x in name for x in ("foot", "toe", "heel", "ankle"))]
        return "双脚/支撑面", indices

    body_words = ("hip", "spine", "chest", "neck", "head", "shoulder", "arm", "forearm", "leg", "shin", "foot")
    trigger = str(metrics.get("trigger_joint_name", ""))
    if trigger and trigger.lower() in name_to_index:
        detail = "帧间旋转跳变" if metrics.get("trigger_type") == "rotation_jump" else "姿态能量"
        return f"{JOINT_CN.get(trigger.lower(), trigger)} ({trigger}; {detail})", [name_to_index[trigger.lower()]]
    body = [index for index, name in enumerate(names) if any(word in name for word in body_words) and "hand" not in name]
    frame = candidate["frame"]
    pose = data.poses[frame, body]
    values = Rotation.from_rotvec(pose).magnitude()
    if metrics.get("max_body_rotation_step_rad", 0.0) / 1.0 >= metrics.get("pose_energy", 0.0) / 35.0 and frame > 0:
        current = Rotation.from_rotvec(data.poses[frame, body]).as_matrix()
        previous = Rotation.from_rotvec(data.poses[frame - 1, body]).as_matrix()
        relative = current @ np.swapaxes(previous, -1, -2)
        values = np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.0) * 0.5, -1.0, 1.0))
    index = body[int(np.argmax(values))]
    raw = data.joint_names[index]
    return f"{JOINT_CN.get(raw.lower(), raw)} ({raw})", [index]


def focus_from_event(joints, indices: list[int]) -> tuple[np.ndarray, float]:
    if indices:
        return joints[np.unique(indices)].mean(axis=0), 0.42
    return joints.mean(axis=0), 0.75


def target_object(data, frame: int, event: dict):
    if data.objects is None:
        return None
    metrics = event.get("metrics", {})
    for part in data.objects.parts:
        if part.get("object_id") != metrics.get("object_id") or part.get("part_id") != metrics.get("part_id"):
            continue
        path = part.get("mesh_path")
        pose_index = int(part.get("pose_index", -1))
        if not path or pose_index < 0:
            return None
        mesh = trimesh.load(path, force="mesh", process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
        mesh = simplify(mesh)
        transform = np.eye(4)
        transform[:3, :3] = data.objects.rotation[frame, pose_index]
        transform[:3, 3] = data.objects.translation[frame, pose_index]
        mesh.apply_transform(transform)
        return mesh
    return None


def label(image: np.ndarray, title: str, body_part: str, evidence: str) -> np.ndarray:
    value = Image.fromarray(image)
    draw = ImageDraw.Draw(value, "RGBA")
    try:
        font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 17)
        small = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 14)
        tiny = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 12)
    except OSError:
        font = small = tiny = ImageFont.load_default()
    draw.rectangle((0, 0, value.width, 75), fill=(0, 0, 0, 180))
    draw.text((9, 5), title, font=font, fill=(255, 255, 255, 255))
    draw.text((9, 29), f"人体部位：{body_part}", font=small, fill=(255, 225, 120, 255))
    draw.text((9, 52), evidence, font=tiny, fill=(220, 235, 255, 255))
    return np.asarray(value)


def render_panel(renderer, body, body_material, center, extent, azimuth, elevation, obj=None):
    scene = pyrender.Scene(bg_color=(0.96, 0.97, 0.98, 1.0), ambient_light=(0.42, 0.42, 0.42))
    scene.add(pyrender.Mesh.from_trimesh(body, material=body_material, smooth=True))
    if obj is not None:
        scene.add(pyrender.Mesh.from_trimesh(obj, material=material((0.15, 0.62, 0.34), 0.45), smooth=False))
    pose = camera_pose(center, extent, azimuth, elevation)
    scene.add(pyrender.OrthographicCamera(xmag=extent * 0.68, ymag=extent * 0.68), pose=pose)
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.4), pose=pose)
    return renderer.render(scene, flags=pyrender.RenderFlags.RGBA)[0][..., :3]


def render_candidate(candidate, data_root, config, backend, renderer, output_root):
    source = Path(candidate["source"])
    data = load_sequence(source, data_root, config["input"])
    frame = candidate["frame"]
    vertices = backend.vertices(data, [frame])[0]
    joints = backend.joints(data, [frame])[0]
    body = trimesh.Trimesh(vertices=vertices, faces=backend.faces(data), process=False)
    comparison_body = None
    comparison_frame = candidate["event"].get("metrics", {}).get("comparison_frame")
    if candidate["category"] in {"large_distortion", "foot_slide"} and comparison_frame is not None and int(comparison_frame) != frame:
        comparison_vertices = backend.vertices(data, [int(comparison_frame)])[0]
        comparison_body = trimesh.Trimesh(vertices=comparison_vertices, faces=backend.faces(data), process=False)
    body_center = (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
    body_extent = max(float(np.ptp(vertices, axis=0).max()), 1.0)
    body_part, focus_indices = describe_body_part(data, candidate)
    candidate["body_part"] = body_part
    focus_center, focus_extent = focus_from_event(joints, focus_indices)
    obj = target_object(data, frame, candidate["event"])
    if obj is not None:
        combined = np.vstack([vertices, np.asarray(obj.vertices)])
        focus_center = (combined.min(axis=0) + combined.max(axis=0)) * 0.5
        focus_extent = max(float(np.ptp(combined, axis=0).max()), 0.5)

    body_material = material(COLORS[candidate["category"]])
    views = [
        (body, body_center, body_extent, 0.0, 8.0, "front"),
        (body, body_center, body_extent, 90.0, 8.0, "side"),
        (body, body_center, body_extent, 180.0, 8.0, "back"),
        (body, focus_center, focus_extent, 35.0, 12.0, "focus"),
    ]
    if comparison_body is not None:
        views = [
            (comparison_body, body_center, body_extent, 0.0, 8.0, "previous"),
            (body, body_center, body_extent, 0.0, 8.0, "current"),
            (body, body_center, body_extent, 90.0, 8.0, "side"),
            (body, focus_center, focus_extent, 35.0, 12.0, "focus"),
        ]
    panels = []
    metrics = json.dumps(candidate["event"].get("metrics", {}), ensure_ascii=False)
    evidence = f"{candidate['sequence_id']} | frame {frame} | {metrics[:82]}"
    view_names = {"front": "正面", "side": "侧面", "back": "背面", "focus": "局部聚焦",
                  "previous": "前一帧", "current": f"触发帧 f{frame:06d}"}
    if comparison_frame is not None:
        view_names["previous"] = f"前一帧 f{int(comparison_frame):06d}"
        if candidate["category"] == "foot_slide":
            view_names["previous"] = f"事件起点 f{int(comparison_frame):06d}"
            view_names["current"] = f"事件终点 f{frame:06d}"
    for panel_body, center, extent, azimuth, elevation, view in views:
        panel = render_panel(
            renderer, panel_body, body_material, center, extent, azimuth, elevation,
            obj if candidate["category"] == "human_object_penetration" else None,
        )
        title = f"[{candidate['image_id']}] {candidate['issue_name']} / {candidate['category']} · {view_names[view]}"
        panels.append(label(panel, title, body_part, evidence))
    image = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
    sequence = candidate["sequence_id"].split("/")[0]
    destination = output_root / candidate["category"] / f"{candidate['image_id']}_{sequence}_f{frame:06d}.jpg"
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(destination, quality=94)
    return {**candidate, "image": str(destination)}


def write_index(rows: list[dict], output_root: Path, elapsed_seconds: float | None = None):
    payload = {
        "count": len(rows),
        "rendering_elapsed_seconds": elapsed_seconds,
        "seconds_per_image": elapsed_seconds / len(rows) if elapsed_seconds and rows else None,
        "categories": {},
        "renders": rows,
    }
    for category in CATEGORIES:
        payload["categories"][category] = sum(row["category"] == category for row in rows)
    (output_root / "index.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output_root / "index.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "image_id", "issue_name", "category", "body_part",
            "sequence_id", "frame", "image", "metrics",
        ))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "image_id": row["image_id"],
                "issue_name": row["issue_name"],
                "category": row["category"],
                "body_part": row.get("body_part", ""),
                "sequence_id": row["sequence_id"],
                "frame": row["frame"],
                "image": row["image"],
                "metrics": json.dumps(row["event"].get("metrics", {}), ensure_ascii=False),
            })
    cards = []
    for row in rows:
        relative = Path(row["image"]).relative_to(output_root)
        cards.append(
            f'<figure><img src="{html.escape(str(relative))}"><figcaption>'
            f'[{html.escape(row["image_id"])}] {html.escape(row["issue_name"])} · '
            f'{html.escape(row.get("body_part", ""))} · {html.escape(row["sequence_id"])} · '
            f'frame {row["frame"]}</figcaption></figure>'
        )
    page = """<!doctype html><meta charset="utf-8"><title>Motion quality candidates</title>
<style>body{font-family:sans-serif;background:#eee}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px}figure{margin:0;background:white;padding:8px}img{width:100%}figcaption{padding:6px}</style>
<h1>Motion quality candidate renders</h1><main>""" + "\n".join(cards) + "</main>"
    (output_root / "index.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--code-path", type=Path, required=True)
    parser.add_argument("--module-path", required=True)
    parser.add_argument("--class-name", required=True)
    parser.add_argument("--assets-path", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--identity-model-type", required=True)
    parser.add_argument("--report-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=list(CATEGORIES))
    parser.add_argument("--panel-size", type=int, default=480)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--max-per-category", type=int)
    parser.add_argument("--comparison-report-root", type=Path,
                        help="New report root; render old-positive/new-normal stratified samples")
    args = parser.parse_args()

    config = load_config(args.config)
    data_root = args.data_root.resolve()
    config["input"]["root"] = str(data_root)
    config["geometry_backend"].update({
        "device": args.device,
        "code_path": str(args.code_path.resolve()),
        "module_path": args.module_path,
        "class_name": args.class_name,
        "assets_path": str(args.assets_path.resolve()),
        "model_path": str(args.model_path.resolve()),
        "identity_model_type": args.identity_model_type,
    })
    backend = GeometryBackend(config["geometry_backend"])
    if not backend.available:
        raise SystemExit(backend.reason or "geometry backend unavailable")
    if args.comparison_report_root:
        candidates = collect_removed_candidates(
            args.report_root, args.comparison_report_root, set(args.categories), args.max_per_category
        )
    else:
        candidates = collect_candidates(args.report_root, set(args.categories), args.max_per_category)
    args.output_root.mkdir(parents=True, exist_ok=True)
    renderer = pyrender.OffscreenRenderer(args.panel_size, args.panel_size)
    rows = []
    started = time.perf_counter()
    try:
        for index, candidate in enumerate(candidates, 1):
            sequence = candidate["sequence_id"].split("/")[0]
            destination = args.output_root / candidate["category"] / f"{candidate['image_id']}_{sequence}_f{candidate['frame']:06d}.jpg"
            if args.skip_existing and destination.is_file() and destination.stat().st_size > 0:
                row = {**candidate, "image": str(destination), "status": "existing"}
            else:
                row = render_candidate(candidate, data_root, config, backend, renderer, args.output_root)
                row["status"] = "rendered"
            rows.append(row)
            write_index(rows, args.output_root, time.perf_counter() - started)
            print(f"[{index}/{len(candidates)}] {candidate['category']} {candidate['sequence_id']} frame={candidate['frame']}", flush=True)
    finally:
        renderer.delete()
    write_index(rows, args.output_root, time.perf_counter() - started)


if __name__ == "__main__":
    main()

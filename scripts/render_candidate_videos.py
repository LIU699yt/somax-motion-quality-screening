#!/usr/bin/env python3
'''为时序候选生成带编号的复核视频。

输入：筛选报告目录、原数据目录、人体几何模型 路径和需要渲染的问题类别。
输出：每个候选约 10 秒的 MP4，以及 index.json、index.csv、index.html 清单。

本脚本不会由 main.py 自动调用。先完成全量筛选，再只渲染 candidate/abnormal，
可以避免正常序列占用 GPU 和存储空间。
'''

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pyrender
import trimesh
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from quality_screening.input_adapter import load_sequence
from quality_screening.runner import load_config
from quality_screening.geometry_backend import GeometryBackend
from render_geometry_candidates import camera_pose, material, simplify


CATEGORIES = (
    "body_jitter", "foot_slide", "float", "ground_penetration",
    "human_object_penetration", "object_jitter", "object_trajectory",
)
ISSUES = {
    "body_jitter": ("BJ", "人体抖动"),
    "foot_slide": ("FS", "脚滑"),
    "float": ("FL", "浮空"),
    "ground_penetration": ("GP", "穿地"),
    "human_object_penetration": ("HOP", "人物穿模"),
    "object_jitter": ("OJ", "物体抖动"),
    "object_trajectory": ("OT", "物体轨迹异常"),
}
COLORS = {
    "body_jitter": (0.87, 0.27, 0.20), "foot_slide": (0.10, 0.58, 0.72),
    "float": (0.20, 0.62, 0.34), "ground_penetration": (0.52, 0.32, 0.76),
    "human_object_penetration": (0.12, 0.48, 0.84), "object_jitter": (0.92, 0.55, 0.12),
    "object_trajectory": (0.78, 0.18, 0.48),
}


def score(event: dict) -> float:
    return max((float(x) for x in event.get("metrics", {}).values()
                if isinstance(x, (int, float)) and np.isfinite(x)), default=0.0)


def collect(report_root: Path, categories: set[str]) -> list[dict]:
    rows = []
    for path in sorted(report_root.rglob("*.quality.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        for category in sorted(categories):
            check = report["checks"].get(category, {})
            if check.get("status") not in {"candidate", "abnormal"} or not check.get("events"):
                continue
            event = max(check["events"], key=score)
            rows.append({"sequence_id": report["sequence_id"], "source": report["source"],
                         "category": category, "event": event})
    counters = Counter()
    for row in rows:
        counters[row["category"]] += 1
        prefix, name = ISSUES[row["category"]]
        row.update(video_id=f"{prefix}-{counters[row['category']]:04d}", issue_name=name)
    return rows


def collect_removed(old_root: Path, new_root: Path, categories: set[str]) -> list[dict]:
    new = {}
    for path in new_root.rglob("*.quality.json"):
        report = json.loads(path.read_text(encoding="utf-8")); new[report["sequence_id"]] = report
    rows = []
    for path in sorted(old_root.rglob("*.quality.json")):
        old = json.loads(path.read_text(encoding="utf-8")); current = new.get(old["sequence_id"])
        if current is None:
            continue
        for category in sorted(categories):
            before = old["checks"].get(category, {}); after = current["checks"].get(category, {})
            if before.get("status") not in {"candidate", "abnormal"} or not before.get("events") or after.get("status") != "normal":
                continue
            event = max(before["events"], key=score); prefix, name = ISSUES[category]
            rows.append({"sequence_id": old["sequence_id"], "source": old["source"], "category": category,
                         "event": event, "video_id": f"REMOVED-{prefix}-0000",
                         "issue_name": f"收紧复核：旧候选→新正常 · {name}", "comparison": "old_positive_new_normal"})
    return rows


def culprit_object(data, category: str, frame: int) -> int | None:
    objects = data.objects
    if objects is None or not objects.translation.shape[1]:
        return None
    if category == "human_object_penetration":
        return None
    lo, hi = max(0, frame - 2), min(data.num_frames - 1, frame + 2)
    displacement = np.linalg.norm(objects.translation[hi] - objects.translation[lo], axis=-1)
    return int(np.argmax(displacement))


def load_object_mesh(data, pose_index: int | None):
    if pose_index is None or data.objects is None:
        return None
    for part in data.objects.parts:
        if int(part.get("pose_index", -1)) != pose_index or not part.get("mesh_path"):
            continue
        mesh = trimesh.load(part["mesh_path"], force="mesh", process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
        return simplify(mesh)
    return None


def transform_object(base, data, pose_index: int, frame: int):
    if base is None:
        return None
    mesh = base.copy()
    transform = np.eye(4)
    transform[:3, :3] = data.objects.rotation[frame, pose_index]
    transform[:3, 3] = data.objects.translation[frame, pose_index]
    mesh.apply_transform(transform)
    return mesh


def font(size: int):
    for path in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def annotate(image: np.ndarray, lines: list[str]) -> np.ndarray:
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle((0, 0, canvas.width, 82), fill=(20, 20, 20, 220))
    draw.text((10, 7), lines[0], font=font(21), fill=(255, 255, 255, 255))
    draw.text((10, 36), lines[1], font=font(16), fill=(255, 225, 120, 255))
    draw.text((10, 59), lines[2], font=font(13), fill=(230, 230, 230, 255))
    return np.asarray(canvas)


def render_frame(renderer, body, obj, color, center, extent):
    scene = pyrender.Scene(bg_color=(0.95, 0.96, 0.98, 1.0), ambient_light=(0.45, 0.45, 0.45))
    scene.add(pyrender.Mesh.from_trimesh(body, material=material((*color, 1.0)), smooth=True))
    if obj is not None:
        scene.add(pyrender.Mesh.from_trimesh(obj, material=material((0.12, 0.62, 0.30), 0.75), smooth=False))
    camera = pyrender.PerspectiveCamera(yfov=np.pi / 4.0)
    scene.add(camera, pose=camera_pose(center, extent, 28.0, 8.0))
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.6)
    scene.add(light, pose=camera_pose(center, extent, 30.0, 45.0))
    return renderer.render(scene, flags=pyrender.RenderFlags.RGBA)[0][..., :3]


def render_video(row, data_root, config, backend, renderer, output_root, output_fps, seconds):
    data = load_sequence(Path(row["source"]).resolve(), data_root, config["input"])
    peak = int(row["event"]["peak_frame"])
    source_count = max(2, int(round(seconds * data.fps)))
    start = max(0, min(data.num_frames - source_count, peak - source_count // 2))
    end = min(data.num_frames - 1, start + source_count - 1)
    count = max(2, int(round(seconds * output_fps)))
    frames = np.rint(np.linspace(start, end, count)).astype(int).tolist()
    vertices = backend.vertices(data, sorted(set(frames)))
    vertex_map = {frame: value for frame, value in zip(sorted(set(frames)), vertices)}
    faces = backend.faces(data)
    all_vertices = np.concatenate([vertex_map[frames[0]], vertex_map[frames[-1]]], axis=0)
    center = (all_vertices.min(axis=0) + all_vertices.max(axis=0)) * 0.5
    extent = max(float(np.ptp(all_vertices, axis=0).max()), 1.0)
    pose_index = culprit_object(data, row["category"], peak)
    base_object = load_object_mesh(data, pose_index)
    destination = output_root / row["category"] / f"{row['video_id']}.mp4"
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{renderer.viewport_width}x{renderer.viewport_height}", "-r", str(output_fps),
               "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    metrics = json.dumps(row["event"].get("metrics", {}), ensure_ascii=False)
    try:
        for source_frame in frames:
            body = trimesh.Trimesh(vertices=vertex_map[source_frame], faces=faces, process=False)
            obj = transform_object(base_object, data, pose_index, source_frame) if pose_index is not None else None
            image = render_frame(renderer, body, obj, COLORS[row["category"]], center, extent)
            image = annotate(image, [
                f"[{row['video_id']}] {row['issue_name']} / {row['category']}",
                f"{row['sequence_id']} · frame {source_frame} · event {row['event']['start_frame']}-{row['event']['end_frame']}",
                metrics[:110],
            ])
            process.stdin.write(np.ascontiguousarray(image).tobytes())
    finally:
        if process.stdin:
            process.stdin.close()
        code = process.wait()
    if code:
        raise RuntimeError(f"ffmpeg exited with {code}")
    return {**row, "video": str(destination), "window_start_frame": start,
            "window_end_frame": end, "duration_seconds": seconds, "output_fps": output_fps,
            "object_pose_index": pose_index}


def write_index(rows, output_root, elapsed, unavailable):
    payload = {"count": len(rows), "rendering_elapsed_seconds": elapsed,
               "seconds_per_video": elapsed / len(rows) if rows else None,
               "categories": {category: sum(x["category"] == category for x in rows) for category in CATEGORIES},
               "unavailable": unavailable, "videos": rows}
    (output_root / "index.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output_root / "index.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle); writer.writerow(["video_id", "category", "issue_name", "sequence_id", "peak_frame", "window_start", "window_end", "video", "metrics"])
        for x in rows:
            writer.writerow([x["video_id"], x["category"], x["issue_name"], x["sequence_id"], x["event"]["peak_frame"], x["window_start_frame"], x["window_end_frame"], x["video"], json.dumps(x["event"].get("metrics", {}), ensure_ascii=False)])
    cards = []
    for x in rows:
        relative = Path(x["video"]).relative_to(output_root)
        cards.append(f'<figure><video controls preload="metadata" src="{html.escape(str(relative))}"></video><figcaption>[{x["video_id"]}] {html.escape(x["issue_name"])} · {html.escape(x["sequence_id"])} · peak {x["event"]["peak_frame"]}</figcaption></figure>')
    page = '<!doctype html><meta charset="utf-8"><title>Motion quality event videos</title><style>body{font-family:sans-serif;background:#eee}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px}figure{margin:0;background:white;padding:8px}video{width:100%}</style><h1>Motion quality event videos</h1><main>' + "\n".join(cards) + "</main>"
    (output_root / "index.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    for name in ("config", "data_root", "code_path", "assets_path", "model_path", "report_root", "output_root"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--module-path", required=True)
    parser.add_argument("--class-name", required=True)
    parser.add_argument("--identity-model-type", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=list(CATEGORIES))
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--output-fps", type=int, default=15)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--max-per-category", type=int)
    parser.add_argument("--comparison-report-root", type=Path)
    args = parser.parse_args()
    config = load_config(args.config); data_root = args.data_root.resolve(); config["input"]["root"] = str(data_root)
    config["geometry_backend"].update(
        device=args.device,
        code_path=str(args.code_path.resolve()),
        module_path=args.module_path,
        class_name=args.class_name,
        assets_path=str(args.assets_path.resolve()),
        model_path=str(args.model_path.resolve()),
        identity_model_type=args.identity_model_type,
    )
    backend = GeometryBackend(config["geometry_backend"])
    rows = (collect_removed(args.report_root, args.comparison_report_root, set(args.categories))
            if args.comparison_report_root else collect(args.report_root, set(args.categories)))
    if args.max_per_category is not None:
        sampled = []
        for category in args.categories:
            group = [row for row in rows if row["category"] == category]
            group.sort(key=lambda row: score(row["event"]))
            if len(group) > args.max_per_category:
                indices = np.linspace(0, len(group) - 1, args.max_per_category, dtype=int)
                group = [group[index] for index in indices]
            for index, row in enumerate(group, 1):
                prefix = f"REMOVED-{ISSUES[category][0]}" if args.comparison_report_root else ISSUES[category][0]
                row["video_id"] = f"{prefix}-{index:04d}"
            sampled.extend(group)
        rows = sampled
    if args.max_videos is not None:
        rows = rows[:args.max_videos]
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary = json.loads((args.report_root / "summary.json").read_text(encoding="utf-8"))
    unavailable = {category: summary["counts"][category].get("unavailable", 0) for category in args.categories}
    renderer = pyrender.OffscreenRenderer(args.size, args.size); completed = []; started = time.perf_counter()
    try:
        for index, row in enumerate(rows, 1):
            destination = args.output_root / row["category"] / f"{row['video_id']}.mp4"
            if args.skip_existing and destination.is_file() and destination.stat().st_size > 0:
                item = {**row, "video": str(destination), "window_start_frame": None, "window_end_frame": None, "duration_seconds": args.seconds, "output_fps": args.output_fps, "status": "existing"}
            else:
                item = render_video(row, data_root, config, backend, renderer, args.output_root, args.output_fps, args.seconds); item["status"] = "rendered"
            completed.append(item); write_index(completed, args.output_root, time.perf_counter() - started, unavailable)
            print(f"[{index}/{len(rows)}] {row['category']} {row['sequence_id']}", flush=True)
    finally:
        renderer.delete()
    write_index(completed, args.output_root, time.perf_counter() - started, unavailable)


if __name__ == "__main__":
    main()

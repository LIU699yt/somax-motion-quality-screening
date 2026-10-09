#!/usr/bin/env python3
'''批量运行 人体几何模型 质量筛选并记录吞吐。

输入：数据目录、输出目录、人体几何模型 路径、设备和数据集名称。
输出：每序列 quality.json、summary.json、总耗时和帧吞吐。
'''

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from quality_screening.detectors import detector_parameters
from quality_screening.input_adapter import discover_sequences
from quality_screening.runner import load_config, process_sequence, save_json
from quality_screening.geometry_backend import GeometryBackend


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--code-path", type=Path, required=True)
    parser.add_argument("--module-path", required=True)
    parser.add_argument("--class-name", required=True)
    parser.add_argument("--assets-path", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--identity-model-type", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    config["dataset"] = args.dataset
    config["active_parameters"] = detector_parameters(args.dataset)
    root = args.data_root.resolve()
    config["input"]["root"] = str(root)
    config["device"] = args.device
    config["geometry_backend"].update({
        "device": args.device,
        "code_path": str(args.code_path.resolve()),
        "module_path": args.module_path,
        "class_name": args.class_name,
        "assets_path": str(args.assets_path.resolve()),
        "model_path": str(args.model_path.resolve()),
        "identity_model_type": args.identity_model_type,
        "compute_joints": True,
    })
    paths = discover_sequences(config["input"])
    backend = GeometryBackend(config["geometry_backend"])
    if not backend.available:
        raise SystemExit(backend.reason or "人体几何模型 backend unavailable")

    categories = tuple(name for name, enabled in config["features"].items() if enabled)
    counts = {category: {} for category in categories}
    total_frames = 0
    started = time.perf_counter()
    for index, path in enumerate(paths, 1):
        report = process_sequence(path, root, config, backend)
        total_frames += int(report.get("num_frames", 0))
        save_json(args.output_root / f"{report.get('sequence_id', path.stem)}.quality.json", report)
        labels = []
        for category in categories:
            status = report["checks"][category]["status"]
            counts[category][status] = counts[category].get(status, 0) + 1
            if status in {"candidate", "abnormal"}:
                labels.append(category)
        print(f"[{index}/{len(paths)}] {report.get('sequence_id')} {' '.join(labels) or 'normal'}", flush=True)

    elapsed = time.perf_counter() - started
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": args.device,
        "total_sequences": len(paths),
        "total_frames": total_frames,
        "screening_elapsed_seconds": elapsed,
        "sequences_per_second": len(paths) / elapsed if elapsed else None,
        "frames_per_second": total_frames / elapsed if elapsed else None,
        "counts": counts,
    }
    save_json(args.output_root / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()

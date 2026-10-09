#!/usr/bin/env python3
'''只重新筛选指定问题类别。

思路：读取旧报告，重新计算 --categories 指定的检查，其余检查原样保留。
输出到新目录，不覆盖旧报告，适合调参后的定向回归验证。
'''

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from quality_screening.context import build_context
from quality_screening.detectors import DETECTORS, detector_parameters
from quality_screening.input_adapter import load_sequence
from quality_screening.runner import load_config, save_json, sequence_status
from quality_screening.geometry_backend import GeometryBackend


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("config", "data_root", "input_report_root", "output_root", "code_path", "assets_path", "model_path"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--categories", nargs="+", choices=tuple(DETECTORS), required=True)
    args = parser.parse_args()

    config = load_config(args.config); root = args.data_root.resolve(); config["dataset"] = args.dataset
    config["input"]["root"] = str(root)
    config["active_parameters"] = detector_parameters(args.dataset)
    config["geometry_backend"].update(device=args.device, code_path=str(args.code_path.resolve()), assets_path=str(args.assets_path.resolve()), model_path=str(args.model_path.resolve()))
    backend = GeometryBackend(config["geometry_backend"]); reports = []; started = time.perf_counter()
    paths = sorted(args.input_report_root.rglob("*.quality.json"))
    for index, report_path in enumerate(paths, 1):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        data = load_sequence(Path(report["source"]).resolve(), root, config["input"])
        if data.joints is None:
            data.joints = backend.joints(data, list(range(data.num_frames)))
        context = build_context(data, config, config["active_parameters"], config["mode"])
        for category in args.categories:
            module = importlib.import_module(f"quality_screening.detectors.{DETECTORS[category]}")
            report["checks"][category] = module.detect(context, backend)
        report["sequence_status"] = sequence_status(report["checks"])
        save_json(args.output_root / report_path.relative_to(args.input_report_root), report)
        reports.append(report)
        print(f"[{index}/{len(paths)}] {report['sequence_id']}", flush=True)
    source_summary = json.loads((args.input_report_root / "summary.json").read_text(encoding="utf-8"))
    for category in args.categories:
        source_summary["counts"][category] = dict(Counter(x["checks"][category]["status"] for x in reports))
    source_summary["selected_rescreen"] = {"categories": args.categories, "elapsed_seconds": time.perf_counter() - started, "preserved_report_root": str(args.input_report_root)}
    save_json(args.output_root / "summary.json", source_summary)


if __name__ == "__main__":
    main()

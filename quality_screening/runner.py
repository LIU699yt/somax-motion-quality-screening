'''批量筛选的公共编排。

负责读取 config.yml、遍历序列、依次调用已启用检测器，并保存每序列 JSON 和汇总 JSON。
检测公式和参数不放在这里，全部由对应 detect_xxx.py 管理。
'''

from __future__ import annotations

import importlib
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .context import build_context
from .detectors import DETECTORS, detector_parameters
from .input_adapter import discover_sequences, load_sequence
from .geometry_backend import GeometryBackend


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if config.get("mode") not in {"fast", "balanced", "strict"}:
        raise ValueError("mode must be fast, balanced, or strict")
    dataset = config.get("dataset", "default")
    config["active_parameters"] = detector_parameters(dataset)
    config["geometry_backend"]["device"] = config.get("device", "cpu")
    return config


def _detector(name: str):
    module = importlib.import_module(f"quality_screening.detectors.{DETECTORS[name]}")
    return module.detect


def sequence_status(checks: dict[str, dict]) -> str:
    statuses = {value["status"] for value in checks.values()}
    if "error" in statuses:
        return "error"
    if any(
        value["status"] == "abnormal" and any(event.get("severity") == "reject" for event in value.get("events", []))
        for value in checks.values()
    ):
        return "reject"
    if statuses & {"abnormal", "candidate"}:
        return "review"
    return "pass"


def process_sequence(path: Path, root: Path, config: dict, backend: GeometryBackend) -> dict:
    try:
        data = load_sequence(path, root, config["input"])
    except Exception as error:
        return {
            "source": str(path),
            "sequence_status": "error",
            "input_error": str(error),
            "checks": {},
        }
    if data.joints is None and backend.available and config["geometry_backend"].get("compute_joints", True):
        try:
            data.joints = backend.joints(data, list(range(data.num_frames)))
        except Exception as error:
            data.warnings.append(f"geometry joint reconstruction failed: {error}")
    context = build_context(data, config, config["active_parameters"], config["mode"])
    checks = {}
    for name, enabled in config["features"].items():
        if not enabled:
            checks[name] = {"status": "unavailable", "events": [], "reason": "disabled in config"}
            continue
        try:
            checks[name] = _detector(name)(context, backend)
        except Exception as error:
            checks[name] = {
                "status": "error",
                "events": [],
                "reason": str(error),
                "traceback": traceback.format_exc(),
            }
    return {
        "sequence_id": data.sequence_id,
        "source": str(path),
        "num_frames": data.num_frames,
        "fps": data.fps,
        "mode": config["mode"],
        "warnings": data.warnings,
        "sequence_status": sequence_status(checks),
        "checks": checks,
    }


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(config_path: Path) -> dict:
    config = load_config(config_path)
    input_root = Path(config["input"]["root"]).expanduser()
    if not input_root.is_absolute():
        input_root = config_path.parent / input_root
    input_root = input_root.resolve()
    config["input"]["root"] = str(input_root)
    output_root = Path(config["output_dir"]).expanduser()
    if not output_root.is_absolute():
        output_root = (config_path.parent / output_root).resolve()
    paths = discover_sequences(config["input"])
    backend = GeometryBackend(config["geometry_backend"])
    reports = []
    for index, path in enumerate(paths, 1):
        report = process_sequence(path, input_root, config, backend)
        reports.append(report)
        identity = report.get("sequence_id", path.stem)
        save_json(output_root / f"{identity}.quality.json", report)
        print(f"[{index}/{len(paths)}] {report['sequence_status']}: {identity}", flush=True)
    counts: dict[str, int] = {}
    for report in reports:
        status = report["sequence_status"]
        counts[status] = counts.get(status, 0) + 1
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": config["mode"],
        "dataset": config.get("dataset", "default"),
        "geometry_backend_available": backend.available,
        "geometry_backend_reason": backend.reason,
        "total_sequences": len(reports),
        "status_counts": counts,
        "reports": [{"sequence_id": x.get("sequence_id"), "status": x["sequence_status"]} for x in reports],
    }
    save_json(output_root / "summary.json", summary)
    return summary

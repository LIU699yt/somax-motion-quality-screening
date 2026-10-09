#!/usr/bin/env python3
"""Apply a stricter same-limb knee entry threshold to completed reports."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from quality_screening.runner import save_json, sequence_status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--bend-threshold-rad", type=float, required=True)
    args = parser.parse_args()

    reports = []
    for source in sorted(args.input_root.glob("**/*.quality.json")):
        report = json.loads(source.read_text(encoding="utf-8"))
        check = report["checks"]["self_penetration"]
        check["events"] = [
            event for event in check.get("events", [])
            if event.get("metrics", {}).get("method") != "same_limb_folded_surface_proximity"
            or float(event["metrics"].get("knee_bend_angle_rad", 0.0)) >= args.bend_threshold_rad
        ]
        check["status"] = "candidate" if check["events"] else "normal"
        report["sequence_status"] = sequence_status(report["checks"])
        destination = args.output_root / source.relative_to(args.input_root)
        save_json(destination, report)
        reports.append(report)

    original = json.loads((args.input_root / "summary.json").read_text(encoding="utf-8"))
    categories = original["counts"].keys()
    counts = {name: Counter(report["checks"][name]["status"] for report in reports) for name in categories}
    original["counts"] = {name: dict(value) for name, value in counts.items()}
    original["postfilter"] = {
        "source_report_root": str(args.input_root),
        "same_limb_knee_bend_threshold_rad": args.bend_threshold_rad,
        "equivalence": "removes precomputed same-limb events below the stricter detector entry threshold",
    }
    save_json(args.output_root / "summary.json", original)
    print(json.dumps(original, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
'''汇总一个筛选结果目录。

输出 statistics.json，记录每类问题的事件数、涉及序列数、状态分布，
以及 summary.json 中的总帧数、总耗时和吞吐率。
'''

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize motion quality reports")
    parser.add_argument("--report-root", type=Path, required=True)
    args = parser.parse_args()

    root = args.report_root.resolve()
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(root.rglob("*.quality.json"))
    ]
    categories = list(reports[0]["checks"]) if reports else []
    issues = {}
    for category in categories:
        selected = [
            report for report in reports
            if report["checks"][category]["status"] in {"candidate", "abnormal"}
        ]
        issues[category] = {
            "event_count": sum(len(report["checks"][category].get("events", [])) for report in selected),
            "sequence_count": len(selected),
            "status_counts": dict(Counter(report["checks"][category]["status"] for report in reports)),
        }

    output = {
        "report_root": str(root),
        "total_sequences": len(reports),
        "total_frames": summary.get("total_frames"),
        "screening_elapsed_seconds": summary.get("screening_elapsed_seconds"),
        "sequences_per_second": summary.get("sequences_per_second"),
        "frames_per_second": summary.get("frames_per_second"),
        "sequence_status_counts": dict(Counter(report["sequence_status"] for report in reports)),
        "issues": issues,
    }
    destination = root / "statistics.json"
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()

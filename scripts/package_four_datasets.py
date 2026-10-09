#!/usr/bin/env python3
'''把四个数据集的筛选报告整理为每个数据集三个文件，并生成 ZIP。'''

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path


DATASETS = ("ParaHome", "Trumans", "LINGO", "CIRCLE")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    args = parser.parse_args()

    sources = {
        name: args.reports_root / name / "motion_quality_balanced_gpu0_20261003"
        for name in DATASETS
    }
    if args.output_dir.exists():
        raise FileExistsError(f"output directory already exists: {args.output_dir}")
    if args.zip_path.exists():
        raise FileExistsError(f"zip already exists: {args.zip_path}")

    for dataset, source in sources.items():
        destination = args.output_dir / dataset
        destination.mkdir(parents=True)
        reports = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(source.rglob("*.quality.json"))
        ]
        quality = {
            "dataset": dataset,
            "total_sequences": len(reports),
            "sequences": reports,
        }
        (destination / f"{dataset}_quality.json").write_text(
            json.dumps(quality, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        for kind in ("summary", "statistics"):
            source_file = source / f"{kind}.json"
            if not source_file.is_file():
                raise FileNotFoundError(source_file)
            shutil.copy2(source_file, destination / f"{dataset}_{kind}.json")

    args.zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(args.output_dir.rglob("*.json")):
            archive.write(path, path.relative_to(args.output_dir))
    print(args.zip_path)


if __name__ == "__main__":
    main()

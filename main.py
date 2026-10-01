"""批量运行 SOMA-X 动作质量筛选。

启动命令：python main.py --config config.yml
所有检测只读取输入，结果写入配置的 output_dir。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from quality_screening.runner import run


def main() -> None:
    parser = argparse.ArgumentParser(description="SOMA-X motion quality screening")
    parser.add_argument("--config", type=Path, default=Path("config.yml"))
    args = parser.parse_args()
    summary = run(args.config.resolve())
    print(f"完成：{summary['total_sequences']} 条序列；结果统计：{summary['status_counts']}")


if __name__ == "__main__":
    main()

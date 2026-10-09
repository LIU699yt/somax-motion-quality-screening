'''批量运行动作质量筛选。

流程：
- 从 config.yml 读取输入、输出、人体几何后端路径和功能开关。
- 递归遍历输入目录中的动作序列。
- 对每条序列依次调用十项检测，把结果写入同一个 quality.json。
- 最后生成数据集级 summary.json。

输出示例：
{output_dir}/
- a/b/human.quality.json
- summary.json

注意：本脚本不自动渲染。候选图片和视频由 scripts 下的渲染脚本单独生成。
启动命令：python main.py --config config.yml
'''

from __future__ import annotations

import argparse
from pathlib import Path

from quality_screening.runner import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Motion quality screening")
    parser.add_argument("--config", type=Path, default=Path("config.yml"))
    args = parser.parse_args()
    summary = run(args.config.resolve())
    print(f"完成：{summary['total_sequences']} 条序列；结果统计：{summary['status_counts']}")


if __name__ == "__main__":
    main()

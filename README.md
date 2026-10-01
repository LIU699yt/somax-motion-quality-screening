# SOMA-X Motion Quality Screening

面向 SOMA-X 人体动作数据的批量质量筛选工具。系统只检查转换后的数据，不区分异常来自源数据还是转换过程。

检测类别直接对应最终质量问题：

- 大型异常扭曲
- 人体自穿模
- 糖纸效应、局部折痕及鼓包
- 人体抖动
- 脚滑
- 浮空
- 穿地
- 人与物体接触穿模
- 物体抖动
- 物体轨迹异常

## 快速开始

```bash
pip install -r requirements.txt
python main.py --config config.yml
```

先在 `config.yml` 中设置 `input.root`、SOMA-X 代码/资产路径及数据集阈值。没有 SOMA-X 运行库时，参数和物体轨迹类检测仍可运行；依赖人体几何的检测会明确返回 `unavailable`。

系统不会改写输入数据。每条序列生成一个 JSON，另生成数据集汇总 `summary.json`。

详细设计见 [DESIGN.md](DESIGN.md)。

## 输入范围

输入不要求符合某一固定目录结构。默认递归发现 `.npz`，自动识别常见字段：

- 姿态：`poses`、`pose`、`rotvec`、`motion`
- 根平移：`root_translation`、`transl`、`translation`、`trans`
- identity：`identity_coeffs`、`betas`、`shape`
- 可选几何：`joints`、`vertices`

有歧义时，在配置的 `input.fields` 中显式指定。物体数据通过同目录 `objects.npz` 和可选 `meta.json` 读取。

## 三种运行模式

- `fast`：全帧低成本信号，只精检强候选。
- `balanced`：默认；全帧低成本信号、候选事件代表帧、正常区间审计。
- `strict`：全帧流式低 LOD 几何检查，候选帧才运行昂贵精检；不会保存全序列 mesh。

阈值全部集中在 `config.yml`，支持 `datasets.<name>` 覆盖默认配置。

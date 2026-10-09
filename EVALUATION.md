# 纯 人体几何模型 质量筛选评估

## 范围

本评估只读取最终 人体几何模型 的 `poses`、`root_translation`、`identity_coeffs`、
重建 joints、物体轨迹、物体 OBJ 和可选动作区间。不读取 `quality.npz`，不读取源
其他人体模型 参数，也不把输入来源差异作为质量指标。

评估数据为 ParaHome 动作数据：

- 全量参数扫描：207 条、875,395 帧；
- joints/物体接口复测：固定 5% 样本中的 11 条序列；
- 大型折叠回归集：旧 ParaHome mesh 筛选得到的 20 个事件、13 条序列。

## 结果

大型异常扭曲使用身体关节 SO(3) 姿态能量 `>35` 或相邻帧最大旋转跳变
`>1.0 rad`。它覆盖旧 ParaHome 的 20/20 个大型折叠事件，同时把全量 207 条缩减为
55 条候选和 152 条正常。全量姿态能量分布为 P95=25.56、P99=33.29、
P99.5=38.04、P99.9=42.96，因此 35 不是任意经验值，而是位于 P99 与 P99.5 之间的
高风险门槛。该规则是高召回预筛，不等价于 mesh 折叠确认。

11 条样本的最终 CPU 结果如下：

| 类别 | normal | candidate/abnormal | 结论 |
|---|---:|---:|---|
| large_distortion | 8 | 3 candidate | 不再全命中；旧 20 事件全部召回 |
| self_penetration | 8 | 3 candidate | 骨段近距预筛，仍需 mesh/体积确认 |
| skin_fold_bulge | 8 | 3 candidate | 精确限定肘、膝、腕，不再误匹配全部手指 |
| body_jitter | 10 | 1 abnormal | 全帧轨迹检测 |
| foot_slide | 5 | 6 candidate | 支撑探针最小速度，允许脚掌滚动 |
| float | 11 | 0 | 采用 早期基线 风格的结尾持续浮空语义 |
| ground_penetration | 10 | 1 candidate | 估计地面时只报低置信候选 |
| human_object_penetration | 10 | 1 candidate | 与旧 ParaHome 的 `s54` 候选对齐 |
| object_jitter | 10 | 1 abnormal | 全帧刚体轨迹检测 |
| object_trajectory | 11 | 0 | 旋转合法性、瞬移和翻转检查 |

最终序列汇总不再是 11/11 全部候选；3 条为 `pass`，8 条为 `review`。样本全流程使用
CPU，约 95 秒完成；GPU 未被使用。全量 207 条的纯参数/轨迹扫描约 88 秒。昂贵几何
工作受每序列最多 2%、最多 100 帧的候选预算限制。

## 与旧 ParaHome 和 早期基线 的比较

旧 ParaHome 大型折叠流程先取源姿态能量 Top 2%，再对 mesh 的六项边长/面积指标做
全局 2.5% 排名和 3/6 投票。它适合产生人工复核真值，但依赖源数据且成本较高。本系统
改用最终 人体几何模型 姿态能量做全帧高召回入口，以旧 20 个事件作为回归集；静态 rest mesh
比值在正负样本间明显重叠，因此没有把未经验证的固定 mesh 阈值写成自动结论。

旧 ParaHome 人物—物体筛选只在动作文本指向的小型可搬动物体上检查手部，使用 AABB
内部和到 3000 个采样 OBJ 顶点的无符号距离，并以深入样本比例筛选。本系统复用了同一
逻辑，但输入改为最终 人体几何模型 joints 和统一数据集物体接口。旧报告唯一候选 `s54` 的比例
为 0.1538；纯 人体几何模型 重算为 0.102，因此门槛取 0.10。ParaHome OBJ 均非封闭，这仍只能
叫候选，不能声称得到 signed penetration depth。

早期基线 可直接借鉴的部分是结尾浮空/穿地语义和自穿模采样参数。本系统保留
`n_points_uniform=300`、`min_collision_samples=5`、`verify_checks=3` 作为后续体积后端参数，
并采用结尾持续 15 帧、离地 0.15 m 的保守浮空规则。早期基线 没有覆盖其余七类，不能直接
复制为完整十类系统。

## 当前可信边界

- 可以直接判定：非法数值/旋转、明显轨迹跳变、达到门槛的抖动；
- 已回归验证的高召回候选：大型异常扭曲；
- 有效的低成本候选：脚滑、浮空、穿地、人物—物体风险；
- 尚不能自动淘汰：自穿模、局部折痕/鼓包、非封闭物体穿模。它们缺少带标注的
  人体几何模型 mesh 真值或可靠有符号体积，只能输出 `candidate`。

因此当前系统适合大规模第一轮筛选和候选帧压缩，但不应把十类代理指标全部当成无人复核
的自动删除规则。后续最有价值的工作不是继续盲目抬阈值，而是为后三类建立少量人工标注的
人体几何模型 几何验证集，再训练或标定二阶段 mesh 精检。

## 复现实验产物

- 最终 11 条报告：
  `/home/yutong/data/hsi_workspace/reports/ParaHome/motion_quality_screening_eval_20261001_v8/`
- 阈值标定：
  `/home/yutong/data/hsi_workspace/reports/ParaHome/motion_quality_screening_calibration_20261001/`
- 旧大型折叠回归集：
  `/home/yutong/data/hsi_workspace/reports/ParaHome/parahome_full_gpu3_YYYYMMDD_large_body_folding_frames/selection.json`

# Motion Quality Screening

批量检查人体动作和物体轨迹中的十类质量问题：大型异常扭曲、自穿模、糖纸效应/局部折痕/鼓包、人体抖动、脚滑、浮空、穿地、人物—物体穿模、物体抖动和物体轨迹异常。

系统不会修改输入数据。最终交付分为：

1. **机器可读筛选结果**：每条序列的 `quality.json` 和数据集汇总 `summary.json`。
2. **人工复核包**：带问题类别、序号、序列名和帧号的图片或约 10 秒视频，以及 `index.csv/json/html` 清单。

## 安装

```bash
conda create -y -n motion-quality python=3.10
conda activate motion-quality
pip install -r requirements.txt
```

需要生成人工复核包时，再安装：

```bash
pip install -r requirements-visualization.txt
ffmpeg -version
```

依赖局部 mesh 的检查还需要准备可导入的人体几何模型、模型资产和 identity 模型，并把路径填写到 `config.yml` 的 `geometry_backend`。

## 使用

### 1. 配置

打开 `config.yml`，至少修改：

- `input.root`：输入数据根目录。
- `output_dir`：机器可读结果目录。
- `device`：`cpu`、`cuda` 或具体 GPU。
- `geometry_backend`：人体几何模型的代码路径、模块名、类名、资产和模型路径。
- `features`：十项功能开关。

配置文件中的每个字段均有注释。各功能阈值不放在总配置中，而在对应的 `quality_screening/detectors/detect_xxx.py` 顶部 `PARAMETERS` 中；需要调某一项时，只修改该功能脚本。

### 2. 批量筛选

```bash
python main.py --config config.yml
```

输出结构：

```text
results/
├── 子目录/序列名.quality.json
└── summary.json
```

每项检查返回 `normal`、`candidate`、`abnormal`、`unavailable` 或 `error`，并记录异常事件的开始帧、结束帧、峰值帧、严重度、置信度和指标。`candidate` 需要进入人工复核包确认。

### 3. 生成人工复核包

批量筛选不会自动渲染。筛选完成后，只对候选和异常结果运行：

```bash
PYOPENGL_PLATFORM=egl python scripts/render_candidate_videos.py \
  --config config.yml \
  --data-root /path/to/data \
  --code-path /path/to/geometry/code \
  --assets-path /path/to/geometry/assets \
  --model-path /path/to/identity/models \
  --report-root /path/to/results \
  --output-root /path/to/review_package \
  --device cuda \
  --seconds 10
```

时序问题生成 MP4；大型扭曲、自穿模和局部折痕等几何问题使用 `scripts/render_geometry_candidates.py` 生成标注图片。复核目录同时生成 `index.csv`、`index.json` 和可直接浏览的 `index.html`。

## 调参和验证

- 修改单项检测：编辑对应 `detect_xxx.py` 的 `PARAMETERS`。
- 修改事件代表帧软预算：编辑 `quality_screening/events.py` 的 `CANDIDATE_PARAMETERS`。
- 修改后运行回归测试：

```bash
PYTHONPATH=. pytest -q
```

参数调整后应重新筛选，并抽查旧正例、旧正常例和新候选，不能只根据候选数量判断效果。

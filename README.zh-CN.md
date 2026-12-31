<div align="center">

<img src="assets/readme/banner.png" alt="LibreYOLO26，SOTA YOLO 模型家族，Apache 2.0 许可。pip install libreyolo" width="100%">

<br><br>

<picture><img src="https://img.shields.io/badge/arXiv-%E5%8D%B3%E5%B0%86%E5%8F%91%E5%B8%83-b31b1b?logo=arxiv&logoColor=white" alt="arXiv: 即将发布"></picture>
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LibreYOLO/libreyolo26/blob/main/notebooks/quickstart.ipynb)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-%E6%A8%A1%E5%9E%8B-ffd21e?logo=huggingface&logoColor=ffd21e)](https://huggingface.co/LibreYOLO)
[![Docs](https://img.shields.io/badge/%E6%96%87%E6%A1%A3-LibreYOLO26-0891b2)](https://www.libreyolo.com/zh/docs/models/libreyolo26)

[![License](https://img.shields.io/badge/%E8%AE%B8%E5%8F%AF%E8%AF%81-Apache%202.0-0891b2)](LICENSE)
[![Sponsor](https://img.shields.io/badge/%E8%B5%9E%E5%8A%A9-Open%20Collective-3385ff?logo=opencollective&logoColor=white)](https://opencollective.com/libreyolo)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Xuban%20Ceccon-0a66c2?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI%2BPHBhdGggZmlsbD0iI2ZmZiIgZD0iTTMgOC41aDRWMjFIM3pNNSAyLjgwMGEyLjMwMCAyLjMwMCAwIDEgMSAwIDQuNjAwIDIuMzAwIDIuMzAwIDAgMCAxIDAtNC42MDB6TTkuNTAwIDguNTAwaDMuODAwdjEuODAwYy42LTEuMTAwIDItMi4xMDAgNC0yLjEwMCAzLjkwMCAwIDQuNzAwIDIuNDAwIDQuNzAwIDUuODAwdjdoLTR2LTYuMzAwYzAtMS41MDAtLjEtMy4zMDAtMi4xMDAtMy4zMDBzLTIuNDAwIDEuNTAwLTIuNDAwIDMuMjAwVjIxaC00eiIvPjwvc3ZnPg%3D%3D)](https://www.linkedin.com/in/xuban-ceccon/)

[English](README.md) | [简体中文](README.zh-CN.md)

<br>

</div>

## 认识 LibreYOLO26

**LibreYOLO26 是一个自由开放的 YOLO 模型家族，支持检测、分割、姿态估计、旋转框检测和分类。** 每种任务都提供 `n`、`s`、`m`、`l`、`xl` 五种尺寸，您可以选择最快的、最准确的，或介于两者之间的模型；检测模型的参数量从 3.4M 到 55M。这些模型专为用您自己的数据训练而打造：在 RF100-VL 的 100 个真实数据集上，LibreYOLO26 [在所有尺寸上均优于 YOLO26](#微调)。代码和权重以 [Apache 2.0](LICENSE) 许可证发布，可自由使用。

https://github.com/user-attachments/assets/e2f7876a-bfb4-430d-aaeb-ca1247cfe8a8

<p align="center"><a href="https://github.com/LibreYOLO/libreyolo"><img src="assets/readme/library.zh-CN.png" alt="在 LibreYOLO 库中使用" height="40"></a>&nbsp;&nbsp;<a href="#让您的智能体上手"><img src="assets/readme/agent.zh-CN.png" alt="让您的智能体上手" height="40"></a></p>

<br>

## 五种任务，五种尺寸

尺寸有 `n`、`s`、`m`、`l` 和 `xl`。其他任务请加上 `-seg`、`-pose`、`-obb` 或 `-cls`，例如 `LibreYOLO26m-seg.pt`。

<p align="center">
<a href="https://huggingface.co/LibreYOLO/LibreYOLO26m"><img src="assets/readme/task-detect.webp" alt="Detect" width="16.6%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-seg"><img src="assets/readme/task-segment.webp" alt="Segment" width="16.6%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-pose"><img src="assets/readme/task-pose.webp" alt="Pose" width="16.6%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-obb"><img src="assets/readme/task-orient.webp" alt="Orient" width="16.6%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-cls"><img src="assets/readme/task-classify.webp" alt="Classify" width="16.6%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-obj365"><img src="assets/readme/task-objects365.webp" alt="Objects365" width="16.6%"></a><br>
<a href="https://huggingface.co/LibreYOLO/LibreYOLO26n"><img src="assets/readme/size-n.png" alt="n" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26s"><img src="assets/readme/size-s.png" alt="s" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m"><img src="assets/readme/size-m.png" alt="m" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26l"><img src="assets/readme/size-l.png" alt="l" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26xl"><img src="assets/readme/size-xl.png" alt="xl" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26n-seg"><img src="assets/readme/size-n.png" alt="n" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26s-seg"><img src="assets/readme/size-s.png" alt="s" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-seg"><img src="assets/readme/size-m.png" alt="m" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26l-seg"><img src="assets/readme/size-l.png" alt="l" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26xl-seg"><img src="assets/readme/size-xl.png" alt="xl" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26n-pose"><img src="assets/readme/size-n.png" alt="n" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26s-pose"><img src="assets/readme/size-s.png" alt="s" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-pose"><img src="assets/readme/size-m.png" alt="m" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26l-pose"><img src="assets/readme/size-l.png" alt="l" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26xl-pose"><img src="assets/readme/size-xl.png" alt="xl" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26n-obb"><img src="assets/readme/size-n.png" alt="n" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26s-obb"><img src="assets/readme/size-s.png" alt="s" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-obb"><img src="assets/readme/size-m.png" alt="m" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26l-obb"><img src="assets/readme/size-l.png" alt="l" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26xl-obb"><img src="assets/readme/size-xl.png" alt="xl" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26n-cls"><img src="assets/readme/size-n.png" alt="n" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26s-cls"><img src="assets/readme/size-s.png" alt="s" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-cls"><img src="assets/readme/size-m.png" alt="m" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26l-cls"><img src="assets/readme/size-l.png" alt="l" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26xl-cls"><img src="assets/readme/size-xl.png" alt="xl" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26n-obj365"><img src="assets/readme/size-n.png" alt="n" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26s-obj365"><img src="assets/readme/size-s.png" alt="s" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-obj365"><img src="assets/readme/size-m.png" alt="m" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26l-obj365"><img src="assets/readme/size-l.png" alt="l" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26xl-obj365"><img src="assets/readme/size-xl.png" alt="xl" width="3.32%"></a>
</p>

点击尺寸即可在 Hugging Face 上打开对应的权重。`-obj365` 是在 Objects365 上预训练、尚未经过 COCO 训练的检测模型，可作为您自己训练的起点。

<br>

## 快速开始

LibreYOLO26 通过 [LibreYOLO](https://github.com/LibreYOLO/libreyolo) 使用。LibreYOLO 是我们采用 MIT 许可证的开源库，用于训练、推理和导出视觉模型。

```bash
pip install libreyolo
```

```python
from libreyolo import LibreYOLO

model = LibreYOLO("LibreYOLO26m.pt")
result = model("image.jpg", save=True)

model.train(data="dataset.yaml", epochs=100)
model.export(format="onnx")  # needs: pip install "libreyolo[onnx]"
```

更多用法见[中文文档](https://www.libreyolo.com/zh/docs/models/libreyolo26)，与库有关的问题请提交到 [LibreYOLO/libreyolo](https://github.com/LibreYOLO/libreyolo/issues)。

### 用本仓库训练

训练最简单的方式是使用 LibreYOLO 库。如果想用原始研究代码训练，请准备一个 YOLO 格式的数据集文件（例如 Roboflow 导出的文件）：

```bash
git clone https://github.com/LibreYOLO/libreyolo26 && cd libreyolo26
pip install -e ".[train]"
python -m ly26 configs/custom/m.yaml data=path/to/dataset.yaml
```

预训练权重会自动下载，训练设置与我们的 [RF100-VL 成绩](#微调)所用的相同。训练好的模型可以直接在库中打开，并保留您的类别名称：

```python
model = LibreYOLO("runs/LibreYOLO26m-custom/best.pt")
```

- **设置：** 任何设置都可以用 `key=value` 修改，例如 `epochs=50 batch=8 imgsz=960`。
- **旋转框：** 改用 `configs/obb/m.yaml`，这是我们用于航拍图像的训练设置。在自己的数据上训练分割、姿态和分类，请使用 LibreYOLO 库。
- **Windows 上训练很慢：** `pip` 在 Windows 上安装的 PyTorch 不支持 GPU，请从 [pytorch.org](https://pytorch.org/get-started/locally) 安装 CUDA 版本。

### 让您的智能体上手

将下面这段话复制到 Claude Code、Codex、Cursor 或任何其他编程智能体中：

```text
阅读 https://raw.githubusercontent.com/LibreYOLO/libreyolo26/main/AGENT_GUIDE.md ，告诉我 LibreYOLO26 是否适合本项目。如果适合，请完成配置并询问我想检测什么。
```

<br>

## 结果

<p align="center"><img src="assets/readme/chart-overview.png" alt="LibreYOLO26 与其他 YOLO 系列在五种任务上的精度与 NVIDIA T4 延迟对比：上排为检测和分割，下排为姿态、旋转框和分类" width="100%"></p>

| | 检测<br><sub>框 mAP</sub> | 分割<br><sub>掩码 mAP</sub> | 姿态<br><sub>关键点 mAP</sub> | 旋转框<br><sub>旋转 mAP</sub> | 分类<br><sub>top-1</sub> |
|:--|:-:|:-:|:-:|:-:|:-:|
| **LibreYOLO26n** | 41.8 | 36.3 | 56.9 | 37.2 | 73.4 |
| **LibreYOLO26s** | 50.7 | 43.5 | 66.3 | 40.1 | 75.4 |
| **LibreYOLO26m** | 52.4 | 45.4 | 69.0 | 41.2 | 79.9 |
| **LibreYOLO26l** | 56.0 | 48.0 | 71.1 | 42.0 | 82.4 |
| **LibreYOLO26xl** | 57.7 | 49.5 | 72.4 | 43.3 | 84.3 |

### 各任务完整结果

点击任务即可展开。

<details>
<summary>📦 <b>检测</b>：图表与完整表格</summary>
<br>
<p align="center">COCO val2017，640 px</p>
<p align="center"><img src="assets/readme/chart-det.png" alt="检测精度与 NVIDIA T4 延迟、参数量和 FLOPs 对比" width="100%"></p>

| 模型 | mAP 50:95 | 参数量 (M) | FLOPs (G) | T4 (ms) |
|:--|--:|--:|--:|--:|
| LibreYOLO26n | 41.78 | 3.38 | 8.7 | 1.80 |
| LibreYOLO26s | 50.69 | 9.18 | 27.5 | 3.78 |
| LibreYOLO26m | 52.38 | 12.37 | 38.7 | 4.70 |
| LibreYOLO26l | 55.97 | 31.39 | 95.1 | 8.54 |
| LibreYOLO26xl | 57.71 | 55.18 | 173.8 | 14.00 |

</details>

<details>
<summary>✂️ <b>分割</b>：图表与完整表格</summary>
<br>
<p align="center">COCO val2017，640 px</p>
<p align="center"><img src="assets/readme/chart-seg.png" alt="分割精度与 NVIDIA T4 延迟、参数量和 FLOPs 对比" width="100%"></p>

| 模型 | 掩码 mAP 50:95 | 框 mAP 50:95 | 参数量 (M) | FLOPs (G) | T4 (ms) |
|:--|--:|--:|--:|--:|--:|
| LibreYOLO26n-seg | 36.32 | 41.32 | 3.61 | 9.8 | 2.34 |
| LibreYOLO26s-seg | 43.48 | 50.08 | 9.74 | 31.6 | 4.84 |
| LibreYOLO26m-seg | 45.40 | 52.16 | 13.41 | 45.7 | 6.08 |
| LibreYOLO26l-seg | 47.99 | 55.67 | 33.13 | 106.1 | 10.52 |
| LibreYOLO26xl-seg | 49.52 | 57.45 | 57.46 | 189.0 | 16.13 |

</details>

<details>
<summary>🤸 <b>姿态</b>：图表与完整表格</summary>
<br>
<p align="center">COCO val2017 关键点，640 px</p>
<p align="center"><img src="assets/readme/chart-pose.png" alt="姿态精度与 NVIDIA T4 延迟、参数量和 FLOPs 对比" width="100%"></p>

| 模型 | mAP 50:95 | mAP 50 | 参数量 (M) | FLOPs (G) | T4 (ms) |
|:--|--:|--:|--:|--:|--:|
| LibreYOLO26n-pose | 56.94 | 82.58 | 4.39 | 9.7 | 2.05 |
| LibreYOLO26s-pose | 66.33 | 87.72 | 11.72 | 30.0 | 4.03 |
| LibreYOLO26m-pose | 69.00 | 88.97 | 16.69 | 43.4 | 4.98 |
| LibreYOLO26l-pose | 71.10 | 90.00 | 36.28 | 99.2 | 8.82 |
| LibreYOLO26xl-pose | 72.38 | 90.99 | 59.99 | 175.3 | 14.09 |

</details>

<details>
<summary>🛰️ <b>旋转框</b>：图表与完整表格</summary>
<br>
<p align="center">DOTA-v1.0，1024 px</p>
<p align="center"><img src="assets/readme/chart-obb.png" alt="旋转框精度与 NVIDIA T4 延迟、参数量和 FLOPs 对比" width="100%"></p>

| 模型 | mAP 50:95 | 参数量 (M) | FLOPs (G) | T4 (ms) |
|:--|--:|--:|--:|--:|
| LibreYOLO26n-obb | 37.22 | 3.50 | 23.6 | 4.14 |
| LibreYOLO26s-obb | 40.14 | 9.49 | 73.8 | 9.20 |
| LibreYOLO26m-obb | 41.16 | 12.74 | 103.4 | 11.29 |
| LibreYOLO26l-obb | 41.99 | 32.13 | 251.7 | 19.86 |
| LibreYOLO26xl-obb | 43.33 | 55.99 | 454.3 | 32.73 |

</details>

<details>
<summary>🏷️ <b>分类</b>：图表与完整表格</summary>
<br>
<p align="center">ImageNet-1K，224 px</p>
<p align="center"><img src="assets/readme/chart-cls.png" alt="分类精度与 NVIDIA T4 延迟、参数量和 FLOPs 对比" width="100%"></p>

| 模型 | Top-1 | Top-5 | 参数量 (M) | FLOPs (G) | T4 (ms) |
|:--|--:|--:|--:|--:|--:|
| LibreYOLO26n-cls | 73.36 | 91.47 | 2.87 | 0.6 | 0.34 |
| LibreYOLO26s-cls | 75.38 | 92.67 | 3.21 | 1.0 | 0.39 |
| LibreYOLO26m-cls | 79.88 | 94.97 | 7.55 | 2.3 | 0.63 |
| LibreYOLO26l-cls | 82.41 | 96.58 | 15.58 | 5.5 | 1.02 |
| LibreYOLO26xl-cls | 84.30 | 97.25 | 35.33 | 13.1 | 2.00 |

</details>

<details>
<summary>🔬 <b>基准测试方法</b>：这些数值是如何测得的</summary>
<br>

[`benchmarks/`](benchmarks/) 提供我们各项数值背后的脚本和原始结果。有两类精度无法由此复现：微调精度所用的脚本不在本仓库中；其他系列的旋转框精度使用 Ultralytics 评测，这里只提供结果。

- **精度**：LibreYOLO26 的精度使用发布的权重以 FP16 测得：COCO 任务使用 val2017 全部 5,000 张图像，分类使用 ImageNet-1K 全部 50,000 张验证图像。其他系列采用其作者公布的数值；旋转框除外，我们统一在 458 张 DOTA-v1.0 验证图像上以 1024 px、不切片的方式评测所有系列。Ultralytics 的姿态精度只在 2,346 张含有人体标注的图像上评测，LibreYOLO26 在这些图像上为 57.3 至 72.7。
- **延迟**：仅包含模型前向推理，不含 NMS，测试条件为 NVIDIA T4、TensorRT 10.9、FP16、batch 1。同一张图表中的所有模型都在同一张显卡的同一次会话中完成测试。这些数值适合相互比较，不宜与其他来源的延迟直接对比。LibreYOLO26 的姿态延迟包含 20 个人的关键点解码。`model.export()` 导出的 ONNX 文件会解码 300 个候选目标以避免漏检，因此比这里的数值慢。
- **FLOPs**：为乘加次数的 2 倍。其他系列的参数量和 FLOPs 采用其作者公布的数值，YOLO-NAS 由我们直接统计。
- **预训练**：LibreYOLO26 的 COCO 模型使用了 ImageNet 和 Objects365 预训练。YOLO26 和 YOLO-NAS 同样使用了 Objects365。旋转框模型使用 DOTA 训练。

**自行验证**

- **精度**：`accuracy.py`、`accuracy_obb.py` 和 `accuracy_cls.py` 评测 LibreYOLO26；`accuracy_onnx.py` 用相同的图像、设置和评分代码评测任意其他 YOLO 的 ONNX 模型。
- **速度**：`t4.py` 在单张 NVIDIA T4 上以单次 TensorRT 会话测试任意模型。
- **规模**：`onnx_cost.py` 以相同方式统计融合后的参数量和 FLOPs。
- **记录与图表**：`results.json` 保存全部公布数值，`records/` 保存原始输出，`update.py` 同步表格，`charts.py` 绘制图表。

完整协议与复现命令见 [`benchmarks/README.md`](benchmarks/README.md)（英文）。

</details>

<br>

## 微调

多数人会用自己的图像训练 YOLO。[RF100-VL](https://rf100-vl.org) 衡量的正是这一点：在 100 个真实数据集（从 X 光片到航拍照片）上分别训练，再取平均精度。

**在所有尺寸上，LibreYOLO26 均优于 YOLO26。LibreYOLO26m 的精度高于 YOLO26x，速度是其三倍。**

<p align="center"><img src="assets/readme/chart-rf100vl.png" alt="LibreYOLO26、YOLO26 和 YOLO11 的 RF100-VL 微调精度与 NVIDIA T4 延迟" width="100%"></p>

| RF100-VL mAP 50:95 | LibreYOLO26 | YOLO26 | YOLO11 |
|:--|:-:|:-:|:-:|
| n | **57.7** | 52.0 | 55.3 |
| s | **59.7** | 57.0 | 56.2 |
| m | **60.2** | 58.7 | 56.5 |
| l | **60.9** | 59.3 | 56.5 |
| xl / x | **61.3** | 60.0 | 56.2 |

<sub>LibreYOLO26：所有数据集使用同一套训练设置，640 px，100 个 epoch，在测试图像上评测。YOLO26 和 YOLO11：采用 [Roboflow 公布的数值](https://github.com/roboflow/rf-detr)，训练设置由其自定。我们的训练设置和每个数据集的精度见 [`rf100vl.json`](benchmarks/records/rf100vl.json)。</sub>

<br>

## 架构与仓库结构

每个模型都由读取图像的骨干网络和给出任务结果的任务头组成。骨干网络为 **HGNetv2**。两者之间是融合细节与整体信息的颈部：采用 [YOLOX](https://arxiv.org/abs/2107.08430) 风格的 **CSP-PAFPN**，并加入轻量级**局部自注意力**模块（思路来自 [YOLOv10 论文](https://arxiv.org/abs/2405.14458)）。分类不需要颈部，任务头直接连接骨干网络。边界框直接预测，后处理采用标准 NMS。

| 目录 | 内容 |
|:--|:--|
| [`src/ly26/`](src/ly26/) | 模型定义（`core.py`、`tasks/{cls,obb,pose}.py`）、数据增强、几何算子与训练代码 |
| [`configs/`](configs/) | 五种任务与五种尺寸的训练配置，以及用于自己数据的配置（`custom/`） |
| [`benchmarks/`](benchmarks/) | 精度、ONNX 规模、T4 延迟与绘图脚本以及原始记录 |
| [`tests/`](tests/) | 架构、几何、增强与各任务的单元测试 |

本地开发与运行测试：

```bash
pip install -e ".[train,dev]"
pytest
```

要复现我们在 COCO 上的训练，每步使用 64 张图像（COCO 会自动下载，约 20 GB）：

```bash
python -m ly26 configs/det/m.yaml batch=64
```

<br>

## 引用

```bibtex
@software{libreyolo26,
  title  = {LibreYOLO26},
  author = {Ceccon, Xuban},
  year   = {2026},
  doi    = {10.5281/zenodo.25725781},
  url    = {https://github.com/LibreYOLO/libreyolo26}
}
```

<br>

## 关注我们

- [X (Twitter)](https://x.com/ehxuban11)
- [LinkedIn](https://www.linkedin.com/company/libreyolo/)
- [Reddit](https://www.reddit.com/r/LibreYOLO/)

给仓库点一个 star 就是很大的帮助。欢迎在 [GitHub](https://github.com/LibreYOLO/libreyolo26/issues) 反馈问题或提交 PR。

<br>

## 赞助

LibreYOLO 在业余时间开发，而训练 LibreYOLO26 这样的模型需要租用 GPU。LibreYOLO 赞助计划用于支持后续模型的训练。详情见[这篇文章](https://www.libreyolo.com/zh/sponsors)。

[![Sponsor](https://img.shields.io/badge/sponsor-Open%20Collective-0891b2?style=flat-square&logo=opencollective&logoColor=white)](https://opencollective.com/libreyolo)

**赞助商。**

<a href="https://everxcloud.ai" title="EverXCloud"><img src="https://raw.githubusercontent.com/LibreYOLO/libreyolo/release/docs/readme/supporters/everxcloud.png" width="48" height="48" alt="EverXCloud"></a>

**支持者。** 感谢所有捐助过的朋友：

<a href="https://github.com/picjul" title="Mattia Di Giusto"><img src="https://raw.githubusercontent.com/LibreYOLO/libreyolo/release/docs/readme/supporters/picjul.png" width="48" height="48" alt="Mattia Di Giusto"></a> <a href="https://github.com/Magellol" title="Thomas Lefebvre (ma.ge)"><img src="https://raw.githubusercontent.com/LibreYOLO/libreyolo/release/docs/readme/supporters/Magellol.png" width="48" height="48" alt="Thomas Lefebvre"></a> <a href="https://opencollective.com/guest-7130697f" title="Lucas Mello"><img src="https://raw.githubusercontent.com/LibreYOLO/libreyolo/release/docs/readme/supporters/lucas-mello.png" width="48" height="48" alt="Lucas Mello"></a>

<br>

## 许可证

代码和模型权重以 [Apache-2.0](LICENSE) 许可证发布，第三方署名见 [NOTICE](NOTICE)。LibreYOLO26 是独立项目，与其他 YOLO 模型的作者没有关联。

<sub>本中文 README 由 AI 翻译，如有出入请以[英文版](README.md)为准。</sub>

<div align="center">

<img src="assets/readme/banner.png" alt="LibreYOLO26, the SOTA YOLO family, Apache 2.0. pip install libreyolo" width="100%">

<br><br>

<picture><img src="https://img.shields.io/badge/arXiv-coming%20soon-b31b1b?logo=arxiv&logoColor=white" alt="arXiv: coming soon"></picture>
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LibreYOLO/libreyolo26/blob/main/notebooks/quickstart.ipynb)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-models-ffd21e?logo=huggingface&logoColor=ffd21e)](https://huggingface.co/LibreYOLO)
[![Docs](https://img.shields.io/badge/docs-LibreYOLO26-0891b2)](https://www.libreyolo.com/docs/models/libreyolo26)

[![License](https://img.shields.io/badge/license-Apache%202.0-0891b2)](LICENSE)
[![Sponsor](https://img.shields.io/badge/sponsor-Open%20Collective-3385ff?logo=opencollective&logoColor=white)](https://opencollective.com/libreyolo)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Xuban%20Ceccon-0a66c2?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI%2BPHBhdGggZmlsbD0iI2ZmZiIgZD0iTTMgOC41aDRWMjFIM3pNNSAyLjgwMGEyLjMwMCAyLjMwMCAwIDEgMSAwIDQuNjAwIDIuMzAwIDIuMzAwIDAgMCAxIDAtNC42MDB6TTkuNTAwIDguNTAwaDMuODAwdjEuODAwYy42LTEuMTAwIDItMi4xMDAgNC0yLjEwMCAzLjkwMCAwIDQuNzAwIDIuNDAwIDQuNzAwIDUuODAwdjdoLTR2LTYuMzAwYzAtMS41MDAtLjEtMy4zMDAtMi4xMDAtMy4zMDBzLTIuNDAwIDEuNTAwLTIuNDAwIDMuMjAwVjIxaC00eiIvPjwvc3ZnPg%3D%3D)](https://www.linkedin.com/in/xuban-ceccon/)

[English](README.md) | [简体中文](README.zh-CN.md)

<br>

</div>

## Meet LibreYOLO26

**LibreYOLO26 is a free YOLO family for detection, segmentation, pose, oriented boxes and classification.** Every task comes in five sizes, `n`, `s`, `m`, `l` and `xl`, so you can pick the fastest, the most accurate, or anything in between. In detection they go from 3.4M to 55M parameters. The models are made to be trained on your own data: on the 100 real-world datasets of RF100-VL, LibreYOLO26 [beats YOLO26 at every size](#fine-tuning). Code and weights are free to use under [Apache 2.0](LICENSE).

https://github.com/user-attachments/assets/e2f7876a-bfb4-430d-aaeb-ca1247cfe8a8

<p align="center"><a href="https://github.com/LibreYOLO/libreyolo"><img src="assets/readme/library.png" alt="Use it in the LibreYOLO library" height="40"></a>&nbsp;&nbsp;<a href="#onboard-your-agent"><img src="assets/readme/agent.png" alt="Onboard your agent" height="40"></a></p>

<br>

## Five tasks, five sizes

Sizes are `n`, `s`, `m`, `l` and `xl`. Add `-seg`, `-pose`, `-obb` or `-cls` for the other tasks, as in `LibreYOLO26m-seg.pt`.

<p align="center">
<a href="https://huggingface.co/LibreYOLO/LibreYOLO26m"><img src="assets/readme/task-detect.webp" alt="Detect" width="16.6%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-seg"><img src="assets/readme/task-segment.webp" alt="Segment" width="16.6%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-pose"><img src="assets/readme/task-pose.webp" alt="Pose" width="16.6%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-obb"><img src="assets/readme/task-orient.webp" alt="Orient" width="16.6%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-cls"><img src="assets/readme/task-classify.webp" alt="Classify" width="16.6%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-obj365"><img src="assets/readme/task-objects365.webp" alt="Objects365" width="16.6%"></a><br>
<a href="https://huggingface.co/LibreYOLO/LibreYOLO26n"><img src="assets/readme/size-n.png" alt="n" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26s"><img src="assets/readme/size-s.png" alt="s" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m"><img src="assets/readme/size-m.png" alt="m" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26l"><img src="assets/readme/size-l.png" alt="l" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26xl"><img src="assets/readme/size-xl.png" alt="xl" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26n-seg"><img src="assets/readme/size-n.png" alt="n" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26s-seg"><img src="assets/readme/size-s.png" alt="s" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-seg"><img src="assets/readme/size-m.png" alt="m" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26l-seg"><img src="assets/readme/size-l.png" alt="l" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26xl-seg"><img src="assets/readme/size-xl.png" alt="xl" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26n-pose"><img src="assets/readme/size-n.png" alt="n" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26s-pose"><img src="assets/readme/size-s.png" alt="s" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-pose"><img src="assets/readme/size-m.png" alt="m" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26l-pose"><img src="assets/readme/size-l.png" alt="l" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26xl-pose"><img src="assets/readme/size-xl.png" alt="xl" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26n-obb"><img src="assets/readme/size-n.png" alt="n" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26s-obb"><img src="assets/readme/size-s.png" alt="s" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-obb"><img src="assets/readme/size-m.png" alt="m" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26l-obb"><img src="assets/readme/size-l.png" alt="l" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26xl-obb"><img src="assets/readme/size-xl.png" alt="xl" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26n-cls"><img src="assets/readme/size-n.png" alt="n" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26s-cls"><img src="assets/readme/size-s.png" alt="s" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-cls"><img src="assets/readme/size-m.png" alt="m" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26l-cls"><img src="assets/readme/size-l.png" alt="l" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26xl-cls"><img src="assets/readme/size-xl.png" alt="xl" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26n-obj365"><img src="assets/readme/size-n.png" alt="n" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26s-obj365"><img src="assets/readme/size-s.png" alt="s" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26m-obj365"><img src="assets/readme/size-m.png" alt="m" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26l-obj365"><img src="assets/readme/size-l.png" alt="l" width="3.32%"></a><a href="https://huggingface.co/LibreYOLO/LibreYOLO26xl-obj365"><img src="assets/readme/size-xl.png" alt="xl" width="3.32%"></a>
</p>

Every size opens its weights on Hugging Face. The `-obj365` models are the detectors pretrained on Objects365, before COCO. Use them to start your own training.

<br>

## Quickstart

LibreYOLO26 runs through [LibreYOLO](https://github.com/LibreYOLO/libreyolo), our MIT-licensed library for training, inference and export.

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

See the [documentation](https://www.libreyolo.com/docs/models/libreyolo26) for full usage, and open library issues in [LibreYOLO/libreyolo](https://github.com/LibreYOLO/libreyolo/issues).

### Training with this repository

The library is the easiest way to train. To train with the original research code instead, you need a dataset file in YOLO format, like the ones Roboflow exports:

```bash
git clone https://github.com/LibreYOLO/libreyolo26 && cd libreyolo26
pip install -e ".[train]"
python -m ly26 configs/custom/m.yaml data=path/to/dataset.yaml
```

The pretrained weights download by themselves, and the settings are the ones behind our [RF100-VL scores](#fine-tuning). The trained model opens in the library, with your class names:

```python
model = LibreYOLO("runs/LibreYOLO26m-custom/best.pt")
```

- **Settings:** change any of them with `key=value`, for example `epochs=50 batch=8 imgsz=960`.
- **Oriented boxes:** use `configs/obb/m.yaml`, our recipe for aerial images. For segmentation, pose and classification on your own data, use the library.
- **Slow training on Windows:** `pip` installs PyTorch without GPU support there. Get the CUDA version from [pytorch.org](https://pytorch.org/get-started/locally).

### Onboard your agent

Copy this into Claude Code, Codex, Cursor or any other coding agent:

```text
Read https://raw.githubusercontent.com/LibreYOLO/libreyolo26/main/AGENT_GUIDE.md and tell me if LibreYOLO26 fits this project. If it does, set it up and ask me what I want to detect.
```

<br>

## Results

<p align="center"><img src="assets/readme/chart-overview.png" alt="Accuracy against NVIDIA T4 latency on five tasks for LibreYOLO26 and other YOLO families: detection and segmentation on top, pose, oriented boxes and classification below" width="100%"></p>

| | Detection<br><sub>box mAP</sub> | Segmentation<br><sub>mask mAP</sub> | Pose<br><sub>keypoint mAP</sub> | Oriented boxes<br><sub>rotated mAP</sub> | Classification<br><sub>top-1</sub> |
|:--|:-:|:-:|:-:|:-:|:-:|
| **LibreYOLO26n** | 41.8 | 36.3 | 56.9 | 37.2 | 73.4 |
| **LibreYOLO26s** | 50.7 | 43.5 | 66.3 | 40.1 | 75.4 |
| **LibreYOLO26m** | 52.4 | 45.4 | 69.0 | 41.2 | 79.9 |
| **LibreYOLO26l** | 56.0 | 48.0 | 71.1 | 42.0 | 82.4 |
| **LibreYOLO26xl** | 57.7 | 49.5 | 72.4 | 43.3 | 84.3 |

### Full results by task

Click a task to open it.

<details>
<summary>📦 <b>Detection</b>: charts and full table</summary>
<br>
<p align="center">COCO val2017, 640 px</p>
<p align="center"><img src="assets/readme/chart-det.png" alt="Detection accuracy against NVIDIA T4 latency, parameters and FLOPs" width="100%"></p>

| Model | mAP 50:95 | Params (M) | FLOPs (G) | T4 (ms) |
|:--|--:|--:|--:|--:|
| LibreYOLO26n | 41.78 | 3.38 | 8.7 | 1.80 |
| LibreYOLO26s | 50.69 | 9.18 | 27.5 | 3.78 |
| LibreYOLO26m | 52.38 | 12.37 | 38.7 | 4.70 |
| LibreYOLO26l | 55.97 | 31.39 | 95.1 | 8.54 |
| LibreYOLO26xl | 57.71 | 55.18 | 173.8 | 14.00 |

</details>

<details>
<summary>✂️ <b>Segmentation</b>: charts and full table</summary>
<br>
<p align="center">COCO val2017, 640 px</p>
<p align="center"><img src="assets/readme/chart-seg.png" alt="Segmentation accuracy against NVIDIA T4 latency, parameters and FLOPs" width="100%"></p>

| Model | Mask mAP 50:95 | Box mAP 50:95 | Params (M) | FLOPs (G) | T4 (ms) |
|:--|--:|--:|--:|--:|--:|
| LibreYOLO26n-seg | 36.32 | 41.32 | 3.61 | 9.8 | 2.34 |
| LibreYOLO26s-seg | 43.48 | 50.08 | 9.74 | 31.6 | 4.84 |
| LibreYOLO26m-seg | 45.40 | 52.16 | 13.41 | 45.7 | 6.08 |
| LibreYOLO26l-seg | 47.99 | 55.67 | 33.13 | 106.1 | 10.52 |
| LibreYOLO26xl-seg | 49.52 | 57.45 | 57.46 | 189.0 | 16.13 |

</details>

<details>
<summary>🤸 <b>Pose</b>: charts and full table</summary>
<br>
<p align="center">COCO val2017 keypoints, 640 px</p>
<p align="center"><img src="assets/readme/chart-pose.png" alt="Pose accuracy against NVIDIA T4 latency, parameters and FLOPs" width="100%"></p>

| Model | mAP 50:95 | mAP 50 | Params (M) | FLOPs (G) | T4 (ms) |
|:--|--:|--:|--:|--:|--:|
| LibreYOLO26n-pose | 56.94 | 82.58 | 4.39 | 9.7 | 2.05 |
| LibreYOLO26s-pose | 66.33 | 87.72 | 11.72 | 30.0 | 4.03 |
| LibreYOLO26m-pose | 69.00 | 88.97 | 16.69 | 43.4 | 4.98 |
| LibreYOLO26l-pose | 71.10 | 90.00 | 36.28 | 99.2 | 8.82 |
| LibreYOLO26xl-pose | 72.38 | 90.99 | 59.99 | 175.3 | 14.09 |

</details>

<details>
<summary>🛰️ <b>Oriented boxes</b>: charts and full table</summary>
<br>
<p align="center">DOTA-v1.0, 1024 px</p>
<p align="center"><img src="assets/readme/chart-obb.png" alt="Oriented boxes accuracy against NVIDIA T4 latency, parameters and FLOPs" width="100%"></p>

| Model | mAP 50:95 | Params (M) | FLOPs (G) | T4 (ms) |
|:--|--:|--:|--:|--:|
| LibreYOLO26n-obb | 37.22 | 3.50 | 23.6 | 4.14 |
| LibreYOLO26s-obb | 40.14 | 9.49 | 73.8 | 9.20 |
| LibreYOLO26m-obb | 41.16 | 12.74 | 103.4 | 11.29 |
| LibreYOLO26l-obb | 41.99 | 32.13 | 251.7 | 19.86 |
| LibreYOLO26xl-obb | 43.33 | 55.99 | 454.3 | 32.73 |

</details>

<details>
<summary>🏷️ <b>Classification</b>: charts and full table</summary>
<br>
<p align="center">ImageNet-1K, 224 px</p>
<p align="center"><img src="assets/readme/chart-cls.png" alt="Classification accuracy against NVIDIA T4 latency, parameters and FLOPs" width="100%"></p>

| Model | Top-1 | Top-5 | Params (M) | FLOPs (G) | T4 (ms) |
|:--|--:|--:|--:|--:|--:|
| LibreYOLO26n-cls | 73.36 | 91.47 | 2.87 | 0.6 | 0.34 |
| LibreYOLO26s-cls | 75.38 | 92.67 | 3.21 | 1.0 | 0.39 |
| LibreYOLO26m-cls | 79.88 | 94.97 | 7.55 | 2.3 | 0.63 |
| LibreYOLO26l-cls | 82.41 | 96.58 | 15.58 | 5.5 | 1.02 |
| LibreYOLO26xl-cls | 84.30 | 97.25 | 35.33 | 13.1 | 2.00 |

</details>

<details>
<summary>🔬 <b>Benchmarking methodology</b>: how we measured all of this</summary>
<br>

[`benchmarks/`](benchmarks/) has the scripts and raw results behind our numbers. Two kinds of score cannot be repeated from it: fine-tuning was run with a script that is not here, and the oriented boxes of other families were scored with Ultralytics, so only the results are here.

- **Accuracy:** LibreYOLO26 scores use the released weights in FP16, on all 5,000 COCO val2017 images and, for classification, all 50,000 ImageNet-1K validation images. Other families are as published by their authors, except oriented boxes, where we scored every family on the 458 DOTA-v1.0 validation images at 1024 px without tiling. Ultralytics scores pose on the 2,346 images with labelled people, where LibreYOLO26 scores 57.3 to 72.7.
- **Latency:** Model forward pass only (no NMS), batch 1, FP16, TensorRT 10.9 on an NVIDIA T4. All models in a chart are timed in the same session on the same card. Compare times within each chart rather than against external tables. LibreYOLO26 pose includes keypoint decoding for 20 people. ONNX files from `model.export()` decode 300 candidates to miss nobody, so they are slower than these times.
- **FLOPs:** 2 x multiply-adds. Other families use author-published params and FLOPs, except YOLO-NAS which we counted directly.
- **Pretraining:** LibreYOLO26 COCO models pretrain on ImageNet and Objects365. YOLO26 and YOLO-NAS also use Objects365. The oriented box models are trained on DOTA.

**Check it yourself**

- **Accuracy:** `accuracy.py`, `accuracy_obb.py` and `accuracy_cls.py` score LibreYOLO26; `accuracy_onnx.py` puts any other YOLO ONNX model through the same images, settings and scoring code.
- **Latency:** `t4.py` times any set of ONNX models in one TensorRT session on one NVIDIA T4.
- **Cost:** `onnx_cost.py` counts fused parameters and FLOPs identically across models.
- **Records & charts:** `results.json` stores all published figures, `records/` stores raw run outputs, `update.py` syncs tables, and `charts.py` renders the charts.

Read [`benchmarks/README.md`](benchmarks/README.md) for the exact protocol and reproduction commands.

</details>

<br>

## Fine-tuning

Most people train a YOLO on their own images. [RF100-VL](https://rf100-vl.org) measures that: train on each of 100 real-world datasets, from X-rays to aerial photos, and average the scores.

**LibreYOLO26 beats YOLO26 at every size. LibreYOLO26m scores higher than YOLO26x and runs three times faster.**

<p align="center"><img src="assets/readme/chart-rf100vl.png" alt="RF100-VL fine-tuning accuracy against NVIDIA T4 latency for LibreYOLO26, YOLO26 and YOLO11" width="100%"></p>

| RF100-VL mAP 50:95 | LibreYOLO26 | YOLO26 | YOLO11 |
|:--|:-:|:-:|:-:|
| n | **57.7** | 52.0 | 55.3 |
| s | **59.7** | 57.0 | 56.2 |
| m | **60.2** | 58.7 | 56.5 |
| l | **60.9** | 59.3 | 56.5 |
| xl / x | **61.3** | 60.0 | 56.2 |

<sub>LibreYOLO26: one recipe for all datasets, 100 epochs at 640 px, scored on the test images. YOLO26 and YOLO11: [published by Roboflow](https://github.com/roboflow/rf-detr), with their own training settings. Our recipe and the score of every dataset are in [`rf100vl.json`](benchmarks/records/rf100vl.json).</sub>

<br>

## Architecture & Repository

Every model has a backbone that reads the image and a head that gives the answer for its task. The backbone is **HGNetv2**. Between the two sits a neck that mixes small details with the big picture: a **CSP-PAFPN** in the style of [YOLOX](https://arxiv.org/abs/2107.08430), with a light **partial self-attention** block, an idea from the [YOLOv10 paper](https://arxiv.org/abs/2405.14458). Classification does not need a neck, so its head sits right on the backbone. Boxes are predicted directly and filtered with standard NMS.

| Path | Contents |
|:--|:--|
| [`src/ly26/`](src/ly26/) | Model definitions (`core.py`, `tasks/{cls,obb,pose}.py`), augmentations, geometry and training stack |
| [`configs/`](configs/) | Training configs for all five tasks and five sizes, and for your own data (`custom/`) |
| [`benchmarks/`](benchmarks/) | Accuracy, ONNX cost, T4 latency and chart scripts plus raw records |
| [`tests/`](tests/) | Architecture, geometry, augmentation and task unit tests |

To develop or run tests locally:

```bash
pip install -e ".[train,dev]"
pytest
```

To train the way we did on COCO, with 64 images per step (COCO downloads by itself, about 20 GB):

```bash
python -m ly26 configs/det/m.yaml batch=64
```

<br>

## Citation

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

## Follow us

- [X (Twitter)](https://x.com/ehxuban11)
- [LinkedIn](https://www.linkedin.com/company/libreyolo/)
- [Reddit](https://www.reddit.com/r/LibreYOLO/)

Starring the repo helps a lot. Bug reports and pull requests are welcome on [GitHub](https://github.com/LibreYOLO/libreyolo26/issues).

<br>

## Sponsors

LibreYOLO is built in free time, and training models like LibreYOLO26 costs rented GPU time. The LibreYOLO Sponsorship Program helps pay for the next ones. You can read all the details in [this article](https://www.libreyolo.com/sponsors).

[![Sponsor](https://img.shields.io/badge/sponsor-Open%20Collective-0891b2?style=flat-square&logo=opencollective&logoColor=white)](https://opencollective.com/libreyolo)

**Sponsors.**

<a href="https://everxcloud.ai" title="EverXCloud"><img src="https://raw.githubusercontent.com/LibreYOLO/libreyolo/release/docs/readme/supporters/everxcloud.png" width="48" height="48" alt="EverXCloud"></a>

**Supporters.** Thank you to everyone who has donated:

<a href="https://github.com/picjul" title="Mattia Di Giusto"><img src="https://raw.githubusercontent.com/LibreYOLO/libreyolo/release/docs/readme/supporters/picjul.png" width="48" height="48" alt="Mattia Di Giusto"></a> <a href="https://github.com/Magellol" title="Thomas Lefebvre (ma.ge)"><img src="https://raw.githubusercontent.com/LibreYOLO/libreyolo/release/docs/readme/supporters/Magellol.png" width="48" height="48" alt="Thomas Lefebvre"></a> <a href="https://opencollective.com/guest-7130697f" title="Lucas Mello"><img src="https://raw.githubusercontent.com/LibreYOLO/libreyolo/release/docs/readme/supporters/lucas-mello.png" width="48" height="48" alt="Lucas Mello"></a>

<br>

## License

Code and model weights are released under [Apache-2.0](LICENSE). Third-party attributions are listed in [NOTICE](NOTICE). LibreYOLO26 is an independent project and is not affiliated with the authors of other YOLO models.

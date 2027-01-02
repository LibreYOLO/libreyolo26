"""Training on your own data: the dataset file, the labels, the configs and the run folder."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from ly26.__main__ import run_folder
from ly26.config import load_config
from ly26.core import YOLODataset, build_datasets, parse_args, resolve_checkpoint_path
from ly26.data import read_dataset

ROOT = Path(__file__).resolve().parent.parent
SIZES = ["n", "s", "m", "l", "xl"]


def make(root, train, val, text, label="1 0.5 0.5 0.4 0.2\n"):
    for folder in (train, val):
        (root / folder).mkdir(parents=True)
        labels = root / "labels".join(folder.rsplit("images", 1))
        labels.mkdir(parents=True)
        cv2.imwrite(str(root / folder / "a.jpg"), np.zeros((50, 100, 3), np.uint8))
        (labels / "a.txt").write_text(label)
    (root / "data.yaml").write_text(text, encoding="utf-8")
    return root / "data.yaml"


@pytest.mark.parametrize("train, val, text", [
    ("images/train", "images/val", "train: images/train\nval: images/val\nnames: {1: perro, 0: niña}"),
    ("train/images", "valid/images", "train: ../train/images\nval: ../valid/images\nnc: 2\nnames: [niña, perro]"),
])
def test_reads_a_dataset_file(tmp_path, monkeypatch, train, val, text):
    file = make(tmp_path, train, val, text)
    folders, names = read_dataset(file)
    assert names == ["niña", "perro"]
    assert [f.resolve().relative_to(tmp_path.resolve()).as_posix() for f in folders[::2]] == [train, val]
    monkeypatch.setattr("sys.argv", ["ly26", "--data", str(file)])
    args = parse_args()
    train_set, val_set, classes, _ = build_datasets(args)
    assert (len(train_set), len(val_set), classes) == (1, 1, 2)
    _, boxes, labels, _ = val_set.load_raw_np(0)
    np.testing.assert_allclose(boxes, [[30, 20, 70, 30]], atol=1e-4)
    assert labels.tolist() == [1]


def test_says_what_is_wrong_with_a_dataset(tmp_path):
    file = make(tmp_path, "images/train", "images/val", "train: images/train\nval: images/test\nnames: [a, b]")
    with pytest.raises(FileNotFoundError, match="images/test"):
        read_dataset(file)
    file.write_text("train: images/train\nval: images/val\n")
    with pytest.raises(ValueError, match="names"):
        read_dataset(file)
    data = YOLODataset(tmp_path / "images/train", tmp_path / "labels/train", num_classes=1)
    with pytest.raises(ValueError, match="class 1, but the dataset has 1"):
        data.load_raw_np(0)


def test_class_names_keep_their_numbers(tmp_path):
    # Quoted keys are class numbers too, so 10 and 11 stay after 2.
    names = ", ".join(f'"{i}": class{i}' for i in range(12))
    file = make(tmp_path, "images/train", "images/val",
                f"train: images/train\nval: images/val\nnames: {{{names}}}")
    assert read_dataset(file)[1] == [f"class{i}" for i in range(12)]
    for text in ("names: person", "names: {0: a, 2: c}", 'names: {0: a, "0": b}'):
        file.write_text(f"train: images/train\nval: images/val\n{text}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="names"):
            read_dataset(file)


def test_an_outline_becomes_its_box(tmp_path):
    make(tmp_path, "images/train", "images/val", "", label="0 0.3 0.4 0.7 0.4 0.5 0.6\n")
    _, boxes, _, _ = YOLODataset(tmp_path / "images/train", tmp_path / "labels/train").load_raw_np(0)
    np.testing.assert_allclose(boxes, [[30, 20, 70, 30]], atol=1e-4)


def test_all_sizes_share_one_recipe():
    model = {"run_name", "size", "backbone", "init_ckpt", "strip_lab", "neck_channels", "neck_depth", "neck_act", "pan_p5_context",
             "p2_bridge", "head_act", "head_box_widths", "head_cls_widths", "fast_stem", "fast_stem_act", "fast_stem_mid_ch",
             "fast_stem_refine", "stem_distill_steps"}
    recipes = [{k: v for k, v in load_config(ROOT / f"configs/custom/{size}.yaml").items() if k not in model} for size in SIZES]
    assert all(recipe == recipes[0] for recipe in recipes)
    assert (recipes[0]["epochs"], recipes[0]["lr"], recipes[0]["mixup_prob"]) == (100, 4e-4, 0.0)


def test_a_released_model_is_found_by_its_name(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo_id, filename: f"{repo_id}/{filename}")
    assert resolve_checkpoint_path("LibreYOLO26n-obj365.pt").as_posix() == "LibreYOLO/LibreYOLO26n-obj365/LibreYOLO26n-obj365.pt"
    (tmp_path / "LibreYOLO26n.pt").touch()
    assert resolve_checkpoint_path("LibreYOLO26n.pt") == Path("LibreYOLO26n.pt")


def test_a_new_run_keeps_the_old_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert run_folder("a") == Path("runs/a")
    (tmp_path / "runs/a").mkdir(parents=True)
    (tmp_path / "runs/a/last.pt").touch()
    assert run_folder("a") == Path("runs/a-2")
    assert run_folder("a", resume="runs/a/last.pt") == Path("runs/a")

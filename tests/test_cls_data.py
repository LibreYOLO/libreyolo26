"""The classification data reader, options and configs, on every operating system."""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

from ly26.config import read_config
from ly26.core import CleanExportWrapper
from ly26.tasks.train_cls import IndexedTarClsDataset, parse_args


@pytest.mark.parametrize("pread", [True, False])
def test_classification_reads_its_tar_files(tmp_path, monkeypatch, pread):
    if not pread:
        monkeypatch.delattr(os, "pread", raising=False)
    elif not hasattr(os, "pread"):
        pytest.skip("this system has no os.pread")
    (tmp_path / "meta").mkdir()
    photos = [cv2.imencode(".jpg", np.full((8, 8, 3), v, np.uint8))[1].tobytes() for v in (0, 200)]
    (tmp_path / "a.tar").write_bytes(b"".join(photos))
    (tmp_path / "meta/classes.json").write_text(json.dumps(["café", "犬"], ensure_ascii=False), encoding="utf-8")
    (tmp_path / "meta/train_shards.json").write_text('["a.tar"]', encoding="utf-8")
    columns = {"shard_id": [0, 0], "byte_offset": [0, len(photos[0])], "byte_len": [len(p) for p in photos], "labels": [0, 1]}
    for name, values in columns.items():
        np.save(tmp_path / f"meta/train_{name}.npy", np.array(values))
    data = IndexedTarClsDataset(tmp_path)
    assert data.class_names == ["café", "犬"]
    assert [(label, round(np.asarray(image).mean() / 100)) for image, label in data] == [(0, 0), (1, 2)]


@pytest.mark.parametrize("option", ["pretrained", "strip_lab", "fast_stem", "smart_head_init", "compile", "export_onnx"])
def test_every_switch_of_a_config_can_be_turned_off(option):
    args = ["--config", str(ROOT / "configs/cls/n.yaml")]
    name = option.replace("_", "-")
    assert getattr(parse_args([*args, f"--{name}"]), option) is True
    assert getattr(parse_args([*args, f"--no-{name}"]), option) is False


def test_two_parents_can_share_a_config(tmp_path):
    for name, text in {"a": "x: 1\ny: 1", "b": "extends: a.yaml\nx: 2", "c": "extends: a.yaml\nz: 3",
                       "d": "extends: [b.yaml, c.yaml]", "loop": "extends: loop.yaml"}.items():
        (tmp_path / f"{name}.yaml").write_text(text)
    assert read_config(tmp_path / "d.yaml") == {"x": 2, "y": 1, "z": 3}
    with pytest.raises(ValueError, match="Circular"):
        read_config(tmp_path / "loop.yaml")

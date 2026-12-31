"""Dataset files in YOLO format, such as the ones Roboflow exports."""
from __future__ import annotations

from pathlib import Path

import yaml


def read_dataset(file: Path | str) -> tuple[list[Path], list[str]]:
    """The folders [train images, train labels, val images, val labels] and the class names."""
    file = Path(file)
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    if missing := [key for key in ("train", "val", "names") if not data.get(key)]:
        raise ValueError(f"{file} needs {', '.join(missing)}")
    names = data["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else names
    folders = []
    for split in ("train", "val"):
        value = str(data[split])
        # Roboflow writes ../train/images for a folder that is next to the file
        tries = [file.parent / (data.get("path") or "") / value, file.parent / value, file.parent / value.removeprefix("../")]
        images = next((folder for folder in tries if folder.is_dir()), None)
        if images is None:
            raise FileNotFoundError(f"{file}: found no folder for {split}: {value}")
        parts = list(images.parts)
        if "images" not in parts:
            raise ValueError(f"{file}: {split} must be a folder called images, or inside one, with its labels in a folder called labels")
        parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
        labels = Path(*parts)
        if not labels.is_dir():
            raise FileNotFoundError(f"{file}: {split} has no labels in {labels}")
        folders += [images, labels]
    return folders, [str(name) for name in names]


def yolo_folders(root: Path) -> list[Path]:
    """The same four folders of a dataset without a file: images/train, labels/train and val or valid."""
    val = "val" if (root / "images/val").exists() else "valid"
    return [root / kind / split for split in ("train", val) for kind in ("images", "labels")]

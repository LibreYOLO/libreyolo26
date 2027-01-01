"""Dataset files in YOLO format, such as the ones Roboflow exports."""
from __future__ import annotations

from pathlib import Path

import yaml


def _class_names(names, file: Path) -> list[str]:
    """The class names in label order, refusing shapes that would reorder or split them."""
    if isinstance(names, dict):
        by_number = {}
        for key, name in names.items():
            if isinstance(key, bool) or not (isinstance(key, int) or str(key).strip().lstrip("-").isdigit()):
                raise ValueError(f"{file}: names keys must be class numbers, not {key!r}")
            number = int(key)
            if number in by_number:
                raise ValueError(f"{file}: names has class {number} twice")
            by_number[number] = name
        if sorted(by_number) != list(range(len(by_number))):
            raise ValueError(
                f"{file}: names keys must be 0 to {len(by_number) - 1} with no gaps, "
                f"not {sorted(by_number)}"
            )
        names = [by_number[number] for number in range(len(by_number))]
    if not isinstance(names, (list, tuple)):
        raise ValueError(f"{file}: names must be a list or a mapping of class number to name")
    return [str(name) for name in names]


def read_dataset(file: Path | str) -> tuple[list[Path], list[str]]:
    """The folders [train images, train labels, val images, val labels] and the class names."""
    file = Path(file)
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    if missing := [key for key in ("train", "val", "names") if not data.get(key)]:
        raise ValueError(f"{file} needs {', '.join(missing)}")
    names = _class_names(data["names"], file)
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
    return folders, names


def yolo_folders(root: Path) -> list[Path]:
    """The same four folders of a dataset without a file: images/train, labels/train and val or valid."""
    val = "val" if (root / "images/val").exists() else "valid"
    return [root / kind / split for split in ("train", val) for kind in ("images", "labels")]

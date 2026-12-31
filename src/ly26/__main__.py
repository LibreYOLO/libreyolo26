"""Train a model from a config file.

On your own images, with a dataset file in YOLO format:

    python -m ly26 configs/custom/m.yaml data=dataset.yaml

The way we trained on COCO:

    python -m ly26 configs/det/m.yaml batch=64

Any setting of the config can be changed with key=value. For several GPUs, start it with torchrun:

    torchrun --nproc_per_node=4 -m ly26 configs/custom/m.yaml data=dataset.yaml
"""
import sys
from itertools import count
from pathlib import Path

from ly26.config import config_to_cli_args, load_config, read_config


def flag(change: str) -> list[str]:
    key, value = change.split("=", 1)
    name = key.strip().replace("_", "-")
    return {"true": [f"--{name}"], "false": [f"--no-{name}"]}.get(value.lower(), [f"--{name}", value])


def run_folder(name: str, resume: str = "") -> Path:
    """runs/<name>, then runs/<name>-2 and so on, so that no run replaces an older one."""
    if resume and Path(resume).exists():
        return Path(resume).parent
    folders = (Path("runs") / (name if i == 1 else f"{name}-{i}") for i in count(1))
    return next(folder for folder in folders if not (folder / "last.pt").exists())


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    path, *changes = sys.argv[1:]
    if read_config(path).get("task") == "cls":
        from ly26.tasks.train_cls import main as train

        train(["--config", path, *(part for change in changes for part in flag(change))])
    else:
        from ly26.core import main as train

        if any(change.startswith("data=") for change in changes):
            changes = ["compile=none", *changes]  # on a small dataset, compiling takes longer than it saves
        config = load_config(path, changes)
        config.setdefault("output_dir", str(run_folder(config["run_name"], config.get("resume") or "")))
        sys.argv = ["ly26", *config_to_cli_args(config)]
        train()


if __name__ == "__main__":
    main()

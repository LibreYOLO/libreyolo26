"""Reads images straight from tar files, without unpacking them.

An index says where each image starts. It is mapped from disk, so all workers share it.

  - IndexedTarStore: the reader.
  - build_ly26_tar_dataset: a detection dataset for `ly26.core`.
  - LibreYOLOIndexedTarDataset: the same for the LibreYOLO library.
"""

from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from torch.utils.data import Dataset

_TJ_PID: int = -1
_TJ_HANDLE = None  # False if unavailable, else (TurboJPEG(), TJPF_RGB)
_FALLBACK_READ_LOCK = threading.Lock()


def _get_turbojpeg():
    global _TJ_PID, _TJ_HANDLE
    pid = os.getpid()
    if pid != _TJ_PID:
        _TJ_PID = pid
        try:
            from turbojpeg import TJPF_RGB, TurboJPEG  # type: ignore

            _TJ_HANDLE = (TurboJPEG(), TJPF_RGB)
        except Exception:
            _TJ_HANDLE = False
    return None if _TJ_HANDLE is False else _TJ_HANDLE


def _pread_exact(
    fd: int,
    length: int,
    offset: int,
    lock: Optional[threading.Lock] = None,
) -> bytes:
    """Read exactly `length` bytes at `offset`, handling short reads.

    Uses os.pread where available. On platforms without it (Windows), falls back
    to a lock-guarded os.lseek + os.read loop on the shared file descriptor.
    """
    if not hasattr(os, "pread"):
        read_lock = _FALLBACK_READ_LOCK if lock is None else lock
        with read_lock:
            os.lseek(fd, offset, os.SEEK_SET)
            chunks = []
            remaining = length
            while remaining > 0:
                part = os.read(fd, remaining)
                if not part:
                    raise EOFError(
                        f"Short os.read at offset={offset} len={length}: got {length - remaining} bytes"
                    )
                chunks.append(part)
                remaining -= len(part)
            return b"".join(chunks)

    buf = os.pread(fd, length, offset)
    if len(buf) == length:
        return buf
    chunks = [buf]
    remaining = length - len(buf)
    cur = offset + len(buf)
    while remaining > 0:
        part = os.pread(fd, remaining, cur)
        if not part:
            raise EOFError(
                f"Short os.pread at offset={offset} len={length}: got {length - remaining} bytes"
            )
        chunks.append(part)
        remaining -= len(part)
        cur += len(part)
    return b"".join(chunks)


def _class_names(raw, path: Path) -> List[str]:
    """The class names from classes.json, refusing a string that would split into letters."""
    if not isinstance(raw, list):
        raise ValueError(f"{path}: class names must be a JSON list of names")
    return [str(name) for name in raw]


class IndexedTarStore:
    """
    Fork-safe, mmap-backed reader for unextracted POSIX .tar shards + .npy label bundle.

    Expected layout under `root`:
        root/
          meta/
            classes.json                # list[str] of length num_classes
            {split}_shards.json         # list[str] relative shard paths (e.g. "train_shards/train_p00_s000.tar")
            {split}_shard_id.npy        # uint16 [N]
            {split}_byte_offset.npy     # uint64 [N]  (exact TarInfo.offset_data)
            {split}_byte_len.npy        # uint32 [N]
            {split}_img_hw.npy          # uint16 [N, 2]  (H, W) of stored JPEG
            {split}_img_ids.npy         # int64  [N]  original COCO/O365 image_id
            {split}_offsets.npy         # int64  [N+1] CSR offsets into boxes/cls
            {split}_boxes_xyxy_norm.npy # float32 [M, 4] normalized [x1/W, y1/H, x2/W, y2/H]
            {split}_cls.npy             # int16  [M] 0..num_classes-1
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        subset_indices: Optional[np.ndarray] = None,
        ignore_orientation: bool = True,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.ignore_orientation = bool(ignore_orientation)
        meta_dir = self.root / "meta"

        classes_path = meta_dir / "classes.json"
        classes_raw = json.loads(classes_path.read_text(encoding="utf-8"))
        if isinstance(classes_raw, dict):
            self.class_names: List[str] = _class_names(classes_raw["names"], classes_path)
            raw_map = classes_raw.get("idx_to_orig_cat_id")
            self.idx_to_cat_id: Dict[int, int] = (
                {int(k): int(v) for k, v in raw_map.items()}
                if raw_map
                else {i: i + 1 for i in range(len(self.class_names))}
            )
        else:
            self.class_names = _class_names(classes_raw, classes_path)
            self.idx_to_cat_id = {i: i + 1 for i in range(len(self.class_names))}
        self.num_classes: int = len(self.class_names)

        # Support "minival" as a zero-duplication index view over "val"
        base_split = "val" if split == "minival" else split
        if split == "minival" and subset_indices is None:
            minival_idx_path = meta_dir / "minival_indices.npy"
            if not minival_idx_path.exists():
                raise FileNotFoundError(f"Missing minival index file: {minival_idx_path}")
            subset_indices = np.load(minival_idx_path)

        shard_rel_paths: List[str] = json.loads(
            (meta_dir / f"{base_split}_shards.json").read_text(encoding="utf-8")
        )
        self.shard_paths: List[str] = [str(self.root / rel) for rel in shard_rel_paths]
        for p in self.shard_paths:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Missing tar shard: {p}")

        # All arrays mmap'd read-only -> shared page cache across all DDP ranks & workers
        self._shard_id = np.load(meta_dir / f"{base_split}_shard_id.npy", mmap_mode="r")
        self._byte_offset = np.load(meta_dir / f"{base_split}_byte_offset.npy", mmap_mode="r")
        self._byte_len = np.load(meta_dir / f"{base_split}_byte_len.npy", mmap_mode="r")
        self._img_hw = np.load(meta_dir / f"{base_split}_img_hw.npy", mmap_mode="r")
        self._img_ids = np.load(meta_dir / f"{base_split}_img_ids.npy", mmap_mode="r")
        self._offsets = np.load(meta_dir / f"{base_split}_offsets.npy", mmap_mode="r")
        self._boxes_norm = np.load(meta_dir / f"{base_split}_boxes_xyxy_norm.npy", mmap_mode="r")
        self._cls = np.load(meta_dir / f"{base_split}_cls.npy", mmap_mode="r")

        self._subset: Optional[np.ndarray] = (
            np.ascontiguousarray(subset_indices, dtype=np.int64)
            if subset_indices is not None
            else None
        )
        self._num_samples: int = (
            int(len(self._subset)) if self._subset is not None else int(len(self._img_ids))
        )

        # Lazy per-process file descriptor table (safe across fork)
        self._fd_pid: int = -1
        self._fds: Dict[int, int] = {}
        self._read_locks: Dict[int, threading.Lock] = {}

    def __len__(self) -> int:
        return self._num_samples

    def _raw_idx(self, idx: int) -> int:
        if self._subset is not None:
            return int(self._subset[idx])
        return int(idx)

    def _get_fd(self, shard_id: int) -> int:
        pid = os.getpid()
        if pid != self._fd_pid:
            # Child after fork: never close inherited fds (parent owns them); drop dict refs
            self._fds = {}
            self._read_locks = {}
            self._fd_pid = pid
        fd = self._fds.get(shard_id)
        if fd is None:
            fd = os.open(
                self.shard_paths[shard_id],
                os.O_RDONLY | getattr(os, "O_BINARY", 0),
            )
            self._fds[shard_id] = fd
            self._read_locks[shard_id] = threading.Lock()
        return fd

    def close(self) -> None:
        if self._fd_pid == os.getpid():
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._fds = {}
        self._read_locks = {}
        self._fd_pid = -1

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __getstate__(self) -> dict:
        return {
            "root": str(self.root),
            "split": self.split,
            "subset_indices": None if self.split == "minival" else self._subset,
            "ignore_orientation": self.ignore_orientation,
        }

    def __setstate__(self, state: dict) -> None:
        self.__init__(
            root=state["root"],
            split=state["split"],
            subset_indices=state["subset_indices"],
            ignore_orientation=state["ignore_orientation"],
        )

    def read_jpeg_bytes(self, idx: int) -> bytes:
        ridx = self._raw_idx(idx)
        sid = int(self._shard_id[ridx])
        off = int(self._byte_offset[ridx])
        length = int(self._byte_len[ridx])
        fd = self._get_fd(sid)
        return _pread_exact(fd, length, off, self._read_locks[sid])

    def decode_bgr(self, idx: int) -> np.ndarray:
        raw = self.read_jpeg_bytes(idx)
        flags = cv2.IMREAD_COLOR
        if self.ignore_orientation:
            flags |= cv2.IMREAD_IGNORE_ORIENTATION
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), flags)
        if img is None:
            ridx = self._raw_idx(idx)
            raise RuntimeError(
                f"cv2.imdecode failed for idx={idx} (raw={ridx}, img_id={int(self._img_ids[ridx])}, "
                f"shard={self.shard_paths[int(self._shard_id[ridx])]})"
            )
        return img

    def decode_rgb(self, idx: int) -> np.ndarray:
        """Fast single-pass SIMD JPEG->RGB decode via PyTurboJPEG, with OpenCV fallback."""
        raw = self.read_jpeg_bytes(idx)
        tj = _get_turbojpeg()
        if tj is not None:
            try:
                return tj[0].decode(raw, pixel_format=tj[1])
            except Exception:
                pass
        flags = cv2.IMREAD_COLOR
        if self.ignore_orientation:
            flags |= cv2.IMREAD_IGNORE_ORIENTATION
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), flags)
        if bgr is None:
            ridx = self._raw_idx(idx)
            raise RuntimeError(
                f"cv2.imdecode failed for idx={idx} (raw={ridx}, img_id={int(self._img_ids[ridx])}, "
                f"shard={self.shard_paths[int(self._shard_id[ridx])]})"
            )
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def get_meta_and_boxes_px(
        self, idx: int
    ) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
        """Return (boxes_xyxy_px float32 [K,4], cls int64 [K], img_id, h, w)."""
        ridx = self._raw_idx(idx)
        h = int(self._img_hw[ridx, 0])
        w = int(self._img_hw[ridx, 1])
        img_id = int(self._img_ids[ridx])
        s = int(self._offsets[ridx])
        e = int(self._offsets[ridx + 1])
        if e > s:
            boxes = np.array(self._boxes_norm[s:e], dtype=np.float32, copy=True)
            boxes[:, [0, 2]] *= float(w)
            boxes[:, [1, 3]] *= float(h)
            labels = np.array(self._cls[s:e], dtype=np.int64, copy=True)
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)
        return boxes, labels, img_id, h, w


def build_ly26_tar_dataset(base_cls):
    """
    Create a drop-in subclass of `ly26.core.BaseDetDataset` backed by IndexedTarStore.

    Example:
        from ly26.core import BaseDetDataset
        IndexedTarDetDataset = build_ly26_tar_dataset(BaseDetDataset)
        train_ds = IndexedTarDetDataset("./datasets/obj365v2-640", split="train", imgsz=640, augment=True)
        val_ds   = IndexedTarDetDataset("./datasets/obj365v2-640", split="minival", imgsz=640, augment=False)
    """

    class IndexedTarDetDataset(base_cls):
        def __init__(
            self,
            root: str | Path,
            split: str = "train",
            imgsz: int = 640,
            augment: bool = False,
            mosaic_prob: float = 1.0,
            mixup_prob: float = 0.15,
            copy_paste_prob: float = 0.0,
            scale_jitter: float = 0.5,
            clean_scale_jitter: float = 0.0,
            translate_jitter: float = 0.1,
            gpu_augment: bool = True,
            subset_indices: Optional[np.ndarray] = None,
            ignore_orientation: bool = True,
            **kwargs,
        ) -> None:
            super().__init__(
                imgsz=imgsz,
                augment=augment,
                mosaic_prob=mosaic_prob,
                mixup_prob=mixup_prob,
                copy_paste_prob=copy_paste_prob,
                scale_jitter=scale_jitter,
                clean_scale_jitter=clean_scale_jitter,
                translate_jitter=translate_jitter,
                gpu_augment=gpu_augment,
                **kwargs,
            )
            self.store = IndexedTarStore(
                root=root,
                split=split,
                subset_indices=subset_indices,
                ignore_orientation=ignore_orientation,
            )
            self.num_classes = self.store.num_classes
            self.class_names = self.store.class_names

        def __len__(self) -> int:
            return len(self.store)

        def load_raw_np(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
            bgr = self.store.decode_bgr(idx)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            boxes, labels, img_id, h_exp, w_exp = self.store.get_meta_and_boxes_px(idx)
            h_act, w_act = rgb.shape[:2]
            if (h_act, w_act) != (h_exp, w_exp) and len(boxes) > 0:
                boxes[:, [0, 2]] *= w_act / float(w_exp)
                boxes[:, [1, 3]] *= h_act / float(h_exp)
            return rgb, boxes, labels, img_id

    return IndexedTarDetDataset


class LibreYOLOIndexedTarDataset(Dataset):
    """
    Drop-in dataset implementing LibreYOLO's YOLODataset/COCODataset interface
    (pull_item, load_anno, load_resized_img, input_dim) for zero-unpack Objects365v2.

    Caching is intentionally disabled (raw shards already live on NVMe and are
    already pre-resized to <=640px for train).
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        img_size: int | Tuple[int, int] = (640, 640),
        preproc=None,
        single_cls: bool = False,
        subset_indices: Optional[np.ndarray] = None,
        ignore_orientation: bool = True,
    ) -> None:
        self.store = IndexedTarStore(
            root=root,
            split=split,
            subset_indices=subset_indices,
            ignore_orientation=ignore_orientation,
        )
        if isinstance(img_size, int):
            self.img_size = (img_size, img_size)
        else:
            self.img_size = (int(img_size[0]), int(img_size[1]))
        self._input_dim = self.img_size
        self.preproc = preproc
        self.single_cls = bool(single_cls)
        self.load_segments = False
        self.load_obb = False
        self.num_classes = 1 if self.single_cls else self.store.num_classes
        self.names = self.store.class_names
        self.num_imgs = len(self.store)

    def __len__(self) -> int:
        return self.num_imgs

    @property
    def input_dim(self) -> Tuple[int, int]:
        return self._input_dim

    @input_dim.setter
    def input_dim(self, value: Tuple[int, int]) -> None:
        self._input_dim = value

    def enable_cache(self, *args, **kwargs) -> None:
        """No-op: IndexedTarDataset already streams pre-sized JPEGs from tar shards."""
        return None

    def load_image(self, index: int) -> np.ndarray:
        return self.store.decode_bgr(index)

    def load_resized_img(self, index: int) -> np.ndarray:
        img = self.store.decode_bgr(index)
        h, w = img.shape[:2]
        r = min(self.img_size[0] / float(h), self.img_size[1] / float(w))
        nw, nh = int(w * r), int(h * r)
        if (nw, nh) != (w, h):
            interp = cv2.INTER_AREA if r < 1.0 else cv2.INTER_LINEAR
            img = cv2.resize(img, (nw, nh), interpolation=interp)
        return img

    def load_anno(self, index: int) -> np.ndarray:
        boxes, labels, _, h, w = self.store.get_meta_and_boxes_px(index)
        if len(boxes) == 0:
            return np.zeros((0, 5), dtype=np.float32)
        if self.single_cls:
            labels = np.zeros_like(labels)
        r = min(self.img_size[0] / float(h), self.img_size[1] / float(w))
        boxes *= r
        return np.concatenate([boxes, labels[:, None].astype(np.float32)], axis=1)

    def pull_item(self, index: int):
        boxes, labels, img_id, h, w = self.store.get_meta_and_boxes_px(index)
        if len(boxes) > 0:
            if self.single_cls:
                labels = np.zeros_like(labels)
            target = np.concatenate([boxes, labels[:, None].astype(np.float32)], axis=1)
        else:
            target = np.zeros((0, 5), dtype=np.float32)

        origin_image_size = (h, w)
        if getattr(self.preproc, "wants_unresized_image", False):
            img = self.load_image(index)
            return img, target, origin_image_size, img_id

        img = self.load_resized_img(index)
        if target.shape[0] > 0:
            r = min(self.img_size[0] / float(h), self.img_size[1] / float(w))
            target[:, :4] *= r
        return img, target, origin_image_size, img_id

    def __getitem__(self, index: int):
        img, target, img_info, img_id = self.pull_item(index)
        if self.preproc is not None:
            img, target = self.preproc(img, copy.deepcopy(target), self.input_dim)
        return img, target, img_info, img_id

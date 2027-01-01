"""Regression tests for IndexedTarStore Windows pread fallback and UTF-8 metadata."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_SRC = REPO_ROOT / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from ly26.indexed_tar_dataset import IndexedTarStore, _pread_exact


def _open_binary(path: Path) -> int:
    return os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))


def _write_store(
    root: Path, payloads: list[bytes], class_names: list[str]
) -> tuple[Path, list[tuple[int, int]], Path]:
    meta = root / "meta"
    meta.mkdir(parents=True)
    (meta / "classes.json").write_text(
        json.dumps(class_names, ensure_ascii=False), encoding="utf-8"
    )

    shard_rel = "train_shards/train_p00_s000.tar"
    shard_path = root / shard_rel
    shard_path.parent.mkdir(parents=True)
    blob = bytearray(b"HEADER")
    spans = []
    for payload in payloads:
        offset = len(blob)
        blob.extend(payload)
        spans.append((offset, len(payload)))
    shard_path.write_bytes(bytes(blob))
    (meta / "train_shards.json").write_text(
        json.dumps([shard_rel]), encoding="utf-8"
    )

    n = len(payloads)
    np.save(meta / "train_shard_id.npy", np.zeros(n, dtype=np.uint16))
    np.save(
        meta / "train_byte_offset.npy",
        np.array([off for off, _ in spans], dtype=np.uint64),
    )
    np.save(
        meta / "train_byte_len.npy",
        np.array([ln for _, ln in spans], dtype=np.uint32),
    )
    np.save(meta / "train_img_hw.npy", np.full((n, 2), 2, dtype=np.uint16))
    np.save(meta / "train_img_ids.npy", np.arange(n, dtype=np.int64))
    np.save(meta / "train_offsets.npy", np.zeros(n + 1, dtype=np.int64))
    np.save(meta / "train_boxes_xyxy_norm.npy", np.zeros((0, 4), dtype=np.float32))
    np.save(meta / "train_cls.npy", np.zeros((0,), dtype=np.int16))
    return root, spans, shard_path


@pytest.mark.skipif(not hasattr(os, "pread"), reason="os.pread unavailable")
def test_pread_exact_uses_pread_and_handles_short_reads(tmp_path, monkeypatch):
    data = b"0123456789abcdef"
    path = tmp_path / "shard.bin"
    path.write_bytes(data)
    fd = _open_binary(path)
    real_pread = os.pread
    calls = []

    def short_pread(fd_: int, length: int, offset: int) -> bytes:
        calls.append((length, offset))
        return real_pread(fd_, min(length, 2), offset)

    try:
        assert _pread_exact(fd, 6, 4) == b"456789"
        assert _pread_exact(fd, 0, 3) == b""
        with pytest.raises(EOFError):
            _pread_exact(fd, 10, 10)

        monkeypatch.setattr(os, "pread", short_pread)
        assert _pread_exact(fd, 6, 4) == b"456789"
        assert len(calls) >= 3
        with pytest.raises(EOFError):
            _pread_exact(fd, 10, 10)
    finally:
        os.close(fd)


def test_pread_exact_fallback_without_os_pread(tmp_path, monkeypatch):
    data = bytes(range(64))
    path = tmp_path / "shard.bin"
    path.write_bytes(data)
    fd = _open_binary(path)
    monkeypatch.delattr(os, "pread", raising=False)
    lock = threading.Lock()
    try:
        assert _pread_exact(fd, 8, 3, lock) == data[3:11]
        assert _pread_exact(fd, 0, len(data), lock) == b""
        with pytest.raises(EOFError):
            _pread_exact(fd, 4, len(data) - 1, lock)
        with pytest.raises(EOFError):
            _pread_exact(fd, 1, len(data) + 5, lock)

        real_read = os.read

        def short_read(fd_: int, length: int) -> bytes:
            return real_read(fd_, min(length, 3))

        with monkeypatch.context() as m:
            m.setattr(os, "read", short_read)
            assert _pread_exact(fd, 10, 5, lock) == data[5:15]
            with pytest.raises(EOFError):
                _pread_exact(fd, 10, len(data) - 4, lock)

        assert _pread_exact(fd, 4, 0) == data[:4]
    finally:
        os.close(fd)


def test_indexed_tar_store_reads_utf8_metadata(tmp_path, monkeypatch):
    class_names = ["café", "猫", "dog"]
    payloads = [b"\xff\xd8first", b"\x00\x01binary-payload\xfe"]
    root, spans, _ = _write_store(tmp_path / "store", payloads, class_names)

    original_read_text = Path.read_text
    encodings = []

    def recording_read_text(self, *args, **kwargs):
        encodings.append(kwargs.get("encoding", args[0] if args else None))
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", recording_read_text)
    store = IndexedTarStore(root)
    try:
        assert encodings == ["utf-8", "utf-8"]
        assert store.class_names == class_names
        for idx, payload in enumerate(payloads):
            assert store.read_jpeg_bytes(idx) == payload
            assert spans[idx][1] == len(payload)
    finally:
        store.close()


@pytest.mark.parametrize("classes", ['"person"', '{"names": "person"}', '{"names": {"0": "cat"}}'])
def test_indexed_tar_store_refuses_class_names_that_are_not_a_list(tmp_path, classes):
    root, _, _ = _write_store(tmp_path / "store", [b"payload"], ["cat"])
    (root / "meta" / "classes.json").write_text(classes, encoding="utf-8")
    with pytest.raises(ValueError, match="class names must be a JSON list"):
        IndexedTarStore(root)


def test_indexed_tar_store_opens_shards_with_o_binary(tmp_path, monkeypatch):
    payloads = [b"\x00\xffbinary"]
    root, _, shard_path = _write_store(tmp_path / "store", payloads, ["cat"])
    had_o_binary = hasattr(os, "O_BINARY")
    binary_flag = getattr(os, "O_BINARY", 0x8000)
    if not had_o_binary:
        monkeypatch.setattr(os, "O_BINARY", binary_flag, raising=False)

    real_open = os.open
    opened = []

    def recording_open(path, flags, *args, **kwargs):
        opened.append((str(path), flags))
        real_flags = flags if had_o_binary else flags & ~binary_flag
        return real_open(path, real_flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", recording_open)
    monkeypatch.delattr(os, "pread", raising=False)
    store = IndexedTarStore(root)
    try:
        assert store.read_jpeg_bytes(0) == payloads[0]
    finally:
        store.close()
    assert (str(shard_path), os.O_RDONLY | binary_flag) in opened


def test_indexed_tar_store_fallback_reads_and_eof(tmp_path, monkeypatch):
    payloads = [b"first-payload", b"second-payload-\x00\xff"]
    root, spans, _ = _write_store(tmp_path / "store", payloads, ["cat", "dog"])
    meta = root / "meta"
    byte_len = np.load(meta / "train_byte_len.npy")
    byte_len[1] += 5
    np.save(meta / "train_byte_len.npy", byte_len)

    monkeypatch.delattr(os, "pread", raising=False)
    store = IndexedTarStore(root)
    real_read = os.read

    def short_read(fd_: int, length: int) -> bytes:
        return real_read(fd_, min(length, 2))

    try:
        assert store.read_jpeg_bytes(0) == payloads[0]
        with monkeypatch.context() as m:
            m.setattr(os, "read", short_read)
            assert store.read_jpeg_bytes(0) == payloads[0]
            with pytest.raises(EOFError):
                store.read_jpeg_bytes(1)
    finally:
        store.close()


def test_indexed_tar_store_fallback_is_thread_safe(tmp_path, monkeypatch):
    payloads = [bytes([idx]) * (idx + 3) for idx in range(10)]
    root, _, _ = _write_store(tmp_path / "store", payloads, ["cat", "dog"])
    monkeypatch.delattr(os, "pread", raising=False)
    real_read = os.read

    def slow_short_read(fd_: int, length: int) -> bytes:
        time.sleep(0.001)
        return real_read(fd_, min(length, 2))

    monkeypatch.setattr(os, "read", slow_short_read)
    store = IndexedTarStore(root)
    errors = []

    def worker(idx: int) -> None:
        try:
            for _ in range(3):
                assert store.read_jpeg_bytes(idx) == payloads[idx]
        except Exception as exc:  # pragma: no cover - reported by assertion below
            errors.append(exc)

    try:
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(payloads))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        store.close()
    assert not errors, errors

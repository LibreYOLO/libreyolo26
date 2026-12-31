#!/usr/bin/env python3
"""Trains the classification models on ImageNet-1K, on one or more GPUs.

The data comes from indexed tar files, image folders or made-up images for a quick test. MixUp, CutMix, random erasing
and normalization run on the GPU. The end of the run recomputes batch normalization, merges layers and exports to ONNX.

License: Apache-2.0 (see LICENSE and NOTICE).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import datasets as tv_datasets
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from ly26.config import read_config
from ly26.indexed_tar_dataset import _pread_exact
from ly26.tasks.cls import (
    AnnealedLABBias,
    LibreYOLO26Classifier,
    build_cls_model,
    count_params_and_flops,
    resolve_cls_size,
)


# =============================================================================
# 1. Fork-Safe High-Throughput Datasets (IndexedTar / ImageFolder / Synthetic)
# =============================================================================

_TJ_PID: int = -1
_TJ_HANDLE = None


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


def _decode_jpeg_rgb(raw_bytes: bytes) -> np.ndarray:
    tj = _get_turbojpeg()
    if tj is not None:
        decoder, pf_rgb = tj
        try:
            return decoder.decode(raw_bytes, pixel_format=pf_rgb)
        except Exception:
            pass
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode JPEG buffer")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class IndexedTarClsDataset(Dataset):
    """Zero-unpack mmap-indexed tar reader for ImageNet-1K classification.

    Expected layout under `root`:
        root/
          meta/
            classes.json             # list[str] len=num_classes
            {split}_shards.json      # list[str] relative shard paths
            {split}_shard_id.npy     # uint16 [N]
            {split}_byte_offset.npy  # uint64 [N]
            {split}_byte_len.npy     # uint32 [N]
            {split}_labels.npy       # int32  [N]
    """

    def __init__(self, root: str | Path, split: str = "train", transform=None) -> None:
        self.root = Path(root)
        self.split = str(split)
        self.transform = transform
        meta = self.root / "meta"

        self.class_names: List[str] = json.loads((meta / "classes.json").read_text(encoding="utf-8"))
        self.num_classes = len(self.class_names)
        shard_rels: List[str] = json.loads((meta / f"{split}_shards.json").read_text(encoding="utf-8"))
        self.shard_paths: List[str] = [str(self.root / rel) for rel in shard_rels]
        for p in self.shard_paths:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Missing tar shard: {p}")

        self._shard_id = np.load(meta / f"{split}_shard_id.npy", mmap_mode="r")
        self._byte_offset = np.load(meta / f"{split}_byte_offset.npy", mmap_mode="r")
        self._byte_len = np.load(meta / f"{split}_byte_len.npy", mmap_mode="r")
        self._labels = np.load(meta / f"{split}_labels.npy", mmap_mode="r")
        self._n = int(len(self._labels))
        self._fd_pid = -1
        self._fds: Dict[int, int] = {}

    def __len__(self) -> int:
        return self._n

    def _get_fd(self, sid: int) -> int:
        pid = os.getpid()
        if pid != self._fd_pid:
            self._fds = {}
            self._fd_pid = pid
        fd = self._fds.get(sid)
        if fd is None:
            fd = os.open(self.shard_paths[sid], os.O_RDONLY | getattr(os, "O_BINARY", 0))
            self._fds[sid] = fd
        return fd

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sid = int(self._shard_id[idx])
        off = int(self._byte_offset[idx])
        ln = int(self._byte_len[idx])
        lbl = int(self._labels[idx])
        raw = _pread_exact(self._get_fd(sid), ln, off)
        rgb = _decode_jpeg_rgb(raw)
        img = Image.fromarray(rgb)
        if self.transform is not None:
            img = self.transform(img)
        return img, lbl


class SyntheticClsDataset(Dataset):
    """Deterministic zero-download synthetic dataset for fast local verification."""

    def __init__(self, num_samples: int = 256, num_classes: int = 1000, imgsz: int = 224) -> None:
        self.num_samples = int(num_samples)
        self.num_classes = int(num_classes)
        self.imgsz = int(imgsz)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        gen = torch.Generator().manual_seed(idx + 1000)
        x = torch.randint(0, 256, (3, self.imgsz, self.imgsz), dtype=torch.uint8, generator=gen)
        return x, idx % self.num_classes


def _pil_to_uint8_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def build_cpu_transforms(
    imgsz: int,
    *,
    is_train: bool,
    rand_aug_m: int = 7,
    rand_aug_n: int = 2,
    crop_pct: float = 0.875,
) -> T.Compose:
    """Fast CPU-side spatial transforms returning CHW uint8 tensors (normalized on GPU)."""
    if is_train:
        ops: List[Any] = [
            T.RandomResizedCrop(
                imgsz,
                scale=(0.08, 1.0),
                ratio=(3.0 / 4.0, 4.0 / 3.0),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            T.RandomHorizontalFlip(p=0.5),
        ]
        if rand_aug_m > 0 and rand_aug_n > 0:
            ops.append(
                T.RandAugment(
                    num_ops=int(rand_aug_n),
                    magnitude=int(rand_aug_m),
                    interpolation=InterpolationMode.BILINEAR,
                )
            )
        ops.append(_pil_to_uint8_tensor)
        return T.Compose(ops)

    resize_dim = int(math.floor(imgsz / crop_pct))
    return T.Compose([
        T.Resize(resize_dim, interpolation=InterpolationMode.BICUBIC, antialias=True),
        T.CenterCrop(imgsz),
        _pil_to_uint8_tensor,
    ])


# =============================================================================
# 2. GPU-Side Batch Normalization, MixUp/CutMix & RandomErasing (Zero CPU Wait)
# =============================================================================

class GPUBatchAugment:
    """Fast GPU-batched ImageNet normalization, MixUp, CutMix, and RandomErasing."""

    def __init__(
        self,
        num_classes: int,
        *,
        device: torch.device,
        mixup_alpha: float = 0.2,
        cutmix_alpha: float = 0.5,
        mix_prob: float = 0.8,
        switch_prob: float = 0.5,
        label_smoothing: float = 0.1,
        reprob: float = 0.2,
    ) -> None:
        self.num_classes = int(num_classes)
        self.mixup_alpha = float(mixup_alpha)
        self.cutmix_alpha = float(cutmix_alpha)
        self.mix_prob = float(mix_prob)
        self.switch_prob = float(switch_prob)
        self.label_smoothing = float(label_smoothing)
        self.reprob = float(reprob)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def normalize(self, x_u8: torch.Tensor) -> torch.Tensor:
        x = x_u8.to(dtype=torch.float32).div_(255.0)
        return x.sub_(self.mean).div_(self.std)

    def _one_hot_smooth(self, targets: torch.Tensor, ls: float) -> torch.Tensor:
        off = ls / self.num_classes
        on = 1.0 - ls + off
        y = torch.full((targets.size(0), self.num_classes), off, device=targets.device, dtype=torch.float32)
        y.scatter_(1, targets.long().unsqueeze(1), on)
        return y

    def _random_erasing(self, x: torch.Tensor) -> torch.Tensor:
        if self.reprob <= 0.0:
            return x
        b, c, h, w = x.shape
        area = h * w
        for i in range(b):
            if random.random() >= self.reprob:
                continue
            target_area = random.uniform(0.02, 0.25) * area
            aspect = math.exp(random.uniform(math.log(0.3), math.log(3.33)))
            eh = int(round(math.sqrt(target_area * aspect)))
            ew = int(round(math.sqrt(target_area / aspect)))
            if 0 < eh < h and 0 < ew < w:
                top = random.randint(0, h - eh)
                left = random.randint(0, w - ew)
                x[i, :, top:top + eh, left:left + ew].normal_(0.0, 1.0)
        return x

    def __call__(
        self,
        x_u8: torch.Tensor,
        targets: torch.Tensor,
        *,
        clean_mode: bool = False,
        clean_ls: float = 0.05,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.normalize(x_u8)
        if clean_mode:
            return x, self._one_hot_smooth(targets, clean_ls)

        y = self._one_hot_smooth(targets, self.label_smoothing)
        use_mix = (self.mixup_alpha > 0.0 or self.cutmix_alpha > 0.0) and (random.random() < self.mix_prob)
        if use_mix and x.size(0) >= 2:
            use_cutmix = (
                self.cutmix_alpha > 0.0
                and (self.mixup_alpha <= 0.0 or random.random() < self.switch_prob)
            )
            perm = torch.roll(torch.arange(x.size(0), device=x.device), shifts=1)
            if use_cutmix:
                lam = float(np.random.beta(self.cutmix_alpha, self.cutmix_alpha))
                _, _, h, w = x.shape
                cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
                ch, cw = int(h * cut_ratio), int(w * cut_ratio)
                cy, cx = random.randint(0, h - 1), random.randint(0, w - 1)
                y1, y2 = max(0, cy - ch // 2), min(h, cy + ch // 2)
                x1, x2 = max(0, cx - cw // 2), min(w, cx + cw // 2)
                x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
                lam = 1.0 - ((y2 - y1) * (x2 - x1) / float(h * w))
            else:
                lam = float(np.random.beta(self.mixup_alpha, self.mixup_alpha))
                x = x * lam + x[perm] * (1.0 - lam)
            y = y * lam + y[perm] * (1.0 - lam)

        x = self._random_erasing(x)
        return x, y


def soft_target_ce(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -(soft_targets * log_probs).sum(dim=-1).mean()


def kl_distill_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temp: float = 2.0) -> torch.Tensor:
    """Temperature-scaled KL(teacher || student) matching FunMatch / SSLD soft-logit KD."""
    t = float(temp)
    s_logp = F.log_softmax(student_logits.float() / t, dim=-1)
    t_prob = F.softmax(teacher_logits.float() / t, dim=-1)
    return F.kl_div(s_logp, t_prob, reduction="batchmean") * (t * t)


@torch.no_grad()
def smart_ridge_head_init(
    student: LibreYOLO26Classifier,
    teacher: nn.Module,
    loader: DataLoader,
    aug: GPUBatchAugment,
    device: torch.device,
    *,
    num_batches: int = 64,
    ridge_rel: float = 1e-2,
    use_channels_last: bool = True,
) -> Dict[str, float]:
    """Closed-form FP64 ridge regression porting teacher logits onto student's direct GAP->Linear head.

    Fits on clean training batches (no validation leakage) in ~2s on GPU,
    eliminating random-head cold-start shock and the need for frozen probe epochs.
    """
    if student.head.head_dim != 0:
        raise ValueError("smart_ridge_head_init requires head_dim == 0 (direct GAP->Linear head)")

    student.eval()
    teacher.eval()
    in_dim = int(student.head.fc.in_features)
    out_dim = int(student.head.fc.out_features)
    xtx = torch.zeros((in_dim + 1, in_dim + 1), dtype=torch.float64, device=device)
    xty = torch.zeros((in_dim + 1, out_dim), dtype=torch.float64, device=device)
    n_samples = 0

    for b_idx, (imgs_u8, _) in enumerate(loader):
        if b_idx >= num_batches:
            break
        x = aug.normalize(imgs_u8.to(device, non_blocking=True))
        if use_channels_last:
            x = x.to(memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            feats = student.head.pool(student.forward_features(x)).flatten(1)
            t_logits = teacher(x)
        feats_f64 = feats.to(dtype=torch.float64)
        ones = torch.ones((feats_f64.size(0), 1), dtype=torch.float64, device=device)
        xa = torch.cat([feats_f64, ones], dim=1)
        y_f64 = t_logits.to(dtype=torch.float64)
        xtx.addmm_(xa.T, xa)
        xty.addmm_(xa.T, y_f64)
        n_samples += int(feats_f64.size(0))

    if n_samples == 0:
        return {"samples": 0.0, "ridge_lam": 0.0}

    # Relative Tikhonov regularization on weight dimensions only (unregularized intercept)
    diag_mean = float(torch.diagonal(xtx)[:in_dim].mean().item())
    lam = max(1e-4, float(ridge_rel) * diag_mean)
    reg = torch.zeros((in_dim + 1,), dtype=torch.float64, device=device)
    reg[:in_dim] = lam
    reg[in_dim] = 1e-6
    xtx_reg = xtx + torch.diag(reg)
    w_aug = torch.linalg.solve(xtx_reg, xty)  # [in_dim + 1, out_dim]

    student.head.fc.weight.copy_(w_aug[:in_dim].T.to(dtype=student.head.fc.weight.dtype))
    if student.head.fc.bias is not None:
        student.head.fc.bias.copy_(w_aug[in_dim].to(dtype=student.head.fc.bias.dtype))
    return {"samples": float(n_samples), "ridge_lam": lam}


# =============================================================================
# 3. Optimizer: Batched MuAdamW (MIT Muon + Moonlight RMS + Fused CUDA AdamW)
# =============================================================================

def _batched_newton_schulz5(
    mats: List[torch.Tensor],
    steps: int = 5,
    out_dtypes: Optional[List[torch.dtype]] = None,
) -> List[torch.Tensor]:
    a, b, c = 3.4445, -4.7750, 2.0315
    results: List[Optional[torch.Tensor]] = [None] * len(mats)
    buckets: Dict[Tuple[int, int, torch.device, bool], List[Tuple[int, torch.Tensor, bool]]] = {}
    cap_cache: Dict[torch.device, bool] = {}

    for idx, g in enumerate(mats):
        dev = g.device
        use_bf16 = cap_cache.get(dev)
        if use_bf16 is None:
            use_bf16 = g.is_cuda and torch.cuda.get_device_capability(dev)[0] >= 8
            cap_cache[dev] = use_bf16
        r, col = g.size(0), g.size(1)
        transposed = r > col
        sm, lg = (col, r) if transposed else (r, col)
        buckets.setdefault((sm, lg, dev, use_bf16), []).append((idx, g, transposed))

    for (_sm, _lg, _dev, use_bf16), items in buckets.items():
        work_dtype = torch.bfloat16 if use_bf16 else torch.float32
        xs = [(g.T if tr else g).to(dtype=work_dtype) for (_i, g, tr) in items]
        X = torch.stack(xs, dim=0)
        X = X / (X.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7)
        for _ in range(steps):
            A = torch.bmm(X, X.transpose(1, 2))
            B_mat = torch.bmm(A, A)
            B_mat.mul_(c).add_(A, alpha=b)
            X = torch.bmm(B_mat, X).add_(X, alpha=a)
        for (idx, _g, tr), out_x in zip(items, X.unbind(0)):
            if tr:
                out_x = out_x.T
            if out_dtypes is not None:
                out_x = out_x.to(dtype=out_dtypes[idx])
            results[idx] = out_x

    return [r for r in results if r is not None]


class MuAdamW(torch.optim.Optimizer):
    """Hybrid Muon (hidden dense conv/linear) + fused CUDA AdamW (1D/DW/stem/head)."""

    def __init__(
        self,
        params: Sequence[Dict[str, Any]],
        lr: float = 5e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
        muon_momentum: float = 0.95,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            muon_momentum=muon_momentum,
            ns_steps=ns_steps,
            use_muon=False,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        use_foreach = hasattr(torch, "_foreach_lerp_") and hasattr(torch, "_foreach_add_")
        has_fused_adamw = hasattr(torch, "_fused_adamw_")

        for group in self.param_groups:
            lr = float(group["lr"])
            if lr == 0.0:
                continue
            wd = float(group["weight_decay"])
            if group.get("use_muon", False):
                mom = float(group.get("muon_momentum", 0.95))
                ns_steps = int(group.get("ns_steps", 5))
                ps, gs, bufs = [], [], []
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(p)
                    ps.append(p)
                    gs.append(p.grad)
                    bufs.append(st["momentum_buffer"])
                if not ps:
                    continue
                if use_foreach:
                    torch._foreach_lerp_(bufs, gs, 1.0 - mom)
                    upds = list(torch._foreach_lerp(gs, bufs, mom))
                else:
                    upds = []
                    for g, buf in zip(gs, bufs):
                        buf.lerp_(g, 1.0 - mom)
                        upds.append(g.lerp(buf, mom))
                mats_2d = [u.reshape(u.size(0), -1) for u in upds]
                orths_2d = _batched_newton_schulz5(mats_2d, steps=ns_steps, out_dtypes=[p.dtype for p in ps])
                orths = [o.reshape_as(p) for o, p in zip(orths_2d, ps)]
                scales = [-lr * 0.2 * math.sqrt(max(m.size(0), m.size(1))) for m in mats_2d]
                if use_foreach:
                    if wd != 0.0:
                        torch._foreach_mul_(ps, 1.0 - lr * wd)
                    torch._foreach_mul_(orths, scales)
                    torch._foreach_add_(ps, orths)
                else:
                    for p, orth, sc in zip(ps, orths, scales):
                        if wd != 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(orth, alpha=sc)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                cuda_buckets: Dict[Tuple[torch.device, torch.dtype], Tuple[list, list, list, list, list]] = {}
                fallback = []
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    if has_fused_adamw and p.is_cuda and not p.is_complex():
                        st = self.state[p]
                        if len(st) == 0:
                            st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                            st["exp_avg"] = torch.zeros_like(p)
                            st["exp_avg_sq"] = torch.zeros_like(p)
                        b = cuda_buckets.setdefault((p.device, p.dtype), ([], [], [], [], []))
                        b[0].append(p)
                        b[1].append(p.grad)
                        b[2].append(st["exp_avg"])
                        b[3].append(st["exp_avg_sq"])
                        b[4].append(st["step"])
                    else:
                        fallback.append(p)

                for (ps, gs, ms, vs, steps) in cuda_buckets.values():
                    torch._foreach_add_(steps, 1)
                    torch._fused_adamw_(
                        ps, gs, ms, vs, [], steps,
                        amsgrad=False, lr=lr, beta1=beta1, beta2=beta2,
                        weight_decay=wd, eps=eps, maximize=False,
                        grad_scale=None, found_inf=None,
                    )
                for p in fallback:
                    g = p.grad
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    st["step"] += 1
                    m, v = st["exp_avg"], st["exp_avg_sq"]
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** st["step"]
                    bc2 = 1.0 - beta2 ** st["step"]
                    p.addcdiv_(m, v.sqrt().add_(eps), value=-lr * math.sqrt(bc2) / bc1)
        return loss


def build_param_groups(
    model: LibreYOLO26Classifier,
    *,
    base_lr: float,
    backbone_mult: float,
    weight_decay: float,
    use_muon: bool,
    llrd: float = 1.0,
    fast_stem: bool = False,
) -> List[Dict[str, Any]]:
    """Build differential-LR, zero-WD-on-1D, Muon-split parameter groups."""
    # Map each HGNetv2 depth level (stem=0, stages_0=1, stages_1=2, stages_2=3, stages_3=4)
    def stage_mult(name: str) -> float:
        if name.startswith("head."):
            return 1.0
        if fast_stem and ".stem." in name:
            return 1.0
        if llrd >= 0.999:
            return backbone_mult
        if "stages_3" in name:
            depth_from_top = 0
        elif "stages_2" in name:
            depth_from_top = 1
        elif "stages_1" in name:
            depth_from_top = 2
        elif "stages_0" in name:
            depth_from_top = 3
        else:
            depth_from_top = 4
        return backbone_mult * (llrd ** depth_from_top)

    buckets: Dict[Tuple[float, float, bool, str], List[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = name.startswith("head.")
        is_no_wd = (
            p.ndim <= 1
            or name.endswith(".bias")
            or ".bn." in name
            or ".norm." in name
        )
        wd = 0.0 if is_no_wd else float(weight_decay)
        # Apply Muon only to hidden dense 2D/4D conv weights (not depthwise, stem, 1D, or final linear)
        is_dw = p.ndim == 4 and p.shape[1] == 1
        is_stem = ".stem." in name
        muon_ok = bool(use_muon) and (not is_head) and (not is_stem) and (not is_no_wd) and (not is_dw) and p.ndim >= 2
        mult = stage_mult(name)
        tag = "head" if is_head else ("stem" if (fast_stem and is_stem) else "backbone")
        buckets.setdefault((mult, wd, muon_ok, tag), []).append(p)

    groups: List[Dict[str, Any]] = []
    for (mult, wd, muon_ok, tag), params in buckets.items():
        groups.append({
            "params": params,
            "lr": base_lr * mult,
            "lr_mult": mult,
            "weight_decay": wd,
            "use_muon": muon_ok,
            "group_tag": tag,
        })
    return groups


# =============================================================================
# 4. Model EMA, Precise BN, and Exact Deduplicated Distributed Validation
# =============================================================================

class ModelEMA:
    """FP32 exponential moving average with smooth warmup ramp."""

    def __init__(self, model: nn.Module, decay: float = 0.9996) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.detach().to(device=v.device, dtype=v.dtype), alpha=1.0 - d)
            else:
                v.copy_(src.detach().to(device=v.device))


@torch.no_grad()
def update_precise_bn(
    model: nn.Module,
    loader: DataLoader,
    aug: GPUBatchAugment,
    device: torch.device,
    num_batches: int = 512,
    use_channels_last: bool = True,
    distributed: bool = False,
) -> None:
    """Recompute exact BatchNorm running mean/var over clean batches (synced across DDP ranks)."""
    if num_batches <= 0:
        return
    bn_layers = [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    if not bn_layers:
        return
    old_momenta = [m.momentum for m in bn_layers]
    model.eval()
    for m in bn_layers:
        m.reset_running_stats()
        m.momentum = None
        m.train()

    seen = 0
    for imgs_u8, _ in loader:
        x = aug.normalize(imgs_u8.to(device, non_blocking=True))
        if use_channels_last:
            x = x.to(memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            model(x)
        seen += 1
        if seen >= num_batches:
            break

    if distributed and dist.is_initialized():
        for m in bn_layers:
            if m.running_mean is not None:
                dist.all_reduce(m.running_mean, op=dist.ReduceOp.AVG)
            if m.running_var is not None:
                dist.all_reduce(m.running_var, op=dist.ReduceOp.AVG)

    for m, mom in zip(bn_layers, old_momenta):
        m.momentum = mom
        m.eval()
    model.eval()


@torch.no_grad()
def sync_model_buffers_from_rank0(model: nn.Module, distributed: bool) -> None:
    """Broadcast rank-0 buffers so distributed evaluation scores the exact model saved on rank 0."""
    if not (distributed and dist.is_initialized()):
        return
    for buf in model.buffers():
        dist.broadcast(buf, src=0)


@torch.no_grad()
def evaluate_cls(
    model: nn.Module,
    loader: DataLoader,
    aug: GPUBatchAugment,
    device: torch.device,
    total_val_samples: int,
    *,
    use_channels_last: bool = True,
    distributed: bool = False,
) -> Dict[str, float]:
    """Exact ImageNet-1K Top-1 / Top-5 evaluation (deduplicates DDP sampler padding)."""
    model.eval()
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1

    # DistributedSampler(drop_last=False) pads tail indices cyclically; track exact valid count per rank.
    valid_this_rank = (total_val_samples - rank + world - 1) // world if distributed else total_val_samples
    seen_this_rank = 0

    top1_ok = 0.0
    top5_ok = 0.0
    loss_sum = 0.0
    count = 0

    for imgs_u8, targets in loader:
        rem = valid_this_rank - seen_this_rank
        if rem <= 0:
            break
        if imgs_u8.size(0) > rem:
            imgs_u8 = imgs_u8[:rem]
            targets = targets[:rem]
        bs = int(targets.size(0))
        seen_this_rank += bs

        x = aug.normalize(imgs_u8.to(device, non_blocking=True))
        if use_channels_last:
            x = x.to(memory_format=torch.channels_last)
        y = targets.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        logits_f = logits.float()
        loss_sum += float(F.cross_entropy(logits_f, y, reduction="sum").item())

        k = min(5, logits_f.size(1))
        _, pred = logits_f.topk(k, dim=1, largest=True, sorted=True)
        correct = pred.eq(y.view(-1, 1))
        top1_ok += float(correct[:, :1].sum().item())
        top5_ok += float(correct[:, :k].any(dim=1).sum().item())
        count += bs

    stats = torch.tensor([top1_ok, top5_ok, loss_sum, float(count)], dtype=torch.float64, device=device)
    if distributed:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    n = max(1.0, float(stats[3].item()))
    return {
        "top1": float(stats[0].item() / n * 100.0),
        "top5": float(stats[1].item() / n * 100.0),
        "val_loss": float(stats[2].item() / n),
        "n_val": int(round(stats[3].item())),
    }


# =============================================================================
# 5. Config Loading, HF Upload & Main Training Loop
# =============================================================================

def maybe_sync_hf(hf_repo: str, run_name: str, save_dir: Path, files: Sequence[str]) -> None:
    if not hf_repo:
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=hf_repo, repo_type="model", private=True, exist_ok=True)
        for fname in files:
            p = save_dir / fname
            if p.exists():
                api.upload_file(
                    path_or_fileobj=str(p),
                    path_in_repo=f"{run_name}/{fname}",
                    repo_id=hf_repo,
                    repo_type="model",
                )
    except Exception as exc:  # pragma: no cover
        print(f"[hf_sync] warning: {exc}", flush=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a LibreYOLO26 classification model")
    p.add_argument("--config", type=str, default="", help="Optional YAML config (supports extends:)")
    p.add_argument("--run-name", type=str, default="v19_in1k_m_cls")
    p.add_argument("--save-dir", type=str, default="./runs/cls")
    p.add_argument("--hf-repo", type=str, default="")

    # Model
    p.add_argument("--size", type=str, default="m")
    p.add_argument("--backbone", type=str, default="")
    p.add_argument("--num-classes", type=int, default=1000)
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--head-dim", type=int, default=0)
    p.add_argument("--strip-lab", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lab-anneal-epochs", type=int, default=5)
    p.add_argument("--fast-stem", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--fast-stem-mid-ch", type=int, default=32)
    p.add_argument("--stem-align-epochs", type=int, default=3)
    p.add_argument("--stem-align-weight", type=float, default=1.0)
    p.add_argument("--backbone-trim-s2", type=int, default=0)
    p.add_argument("--drop-rate", type=float, default=0.1)
    p.add_argument("--drop-path-rate", type=float, default=0.1)

    # Data
    p.add_argument("--data-mode", type=str, default="indexed_tar", choices=["indexed_tar", "imagefolder", "synthetic"])
    p.add_argument("--data-root", type=str, default="/dev/shm/imagenet1k-384")
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--eval-crop-pct", type=float, default=0.875)
    p.add_argument("--batch", type=int, default=128, help="Per-GPU batch size (128x8=1024 on 8x5090)")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--prefetch", type=int, default=4)

    # Optimization & Schedule
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--probe-epochs", type=int, default=2, help="Stage-1 frozen-backbone linear probe epochs")
    p.add_argument("--probe-lr", type=float, default=1.5e-3)
    p.add_argument("--close-aug-epochs", type=int, default=8, help="Clean closeout window (MixUp/CutMix/RE off)")
    p.add_argument("--optimizer", type=str, default="muadamw", choices=["muadamw", "adamw"])
    p.add_argument("--lr", type=float, default=5.0e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.01)
    p.add_argument("--lr-backbone-mult", type=float, default=0.10)
    p.add_argument("--llrd", type=float, default=0.90, help="Layer-wise LR decay across HGNetv2 stages (1.0=off)")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--l2sp-weight", type=float, default=0.0, help="Optional decoupled L2-SP anchor toward init weights")
    p.add_argument("--warmup-epochs", type=float, default=2.0)
    p.add_argument("--grad-clip", type=float, default=2.0)

    # Distillation & Smart Weight Porting
    p.add_argument("--teacher-backbone", type=str, default="", help="Optional Apache-2.0 timm teacher for soft-logit KL KD")
    p.add_argument("--kd-alpha", type=float, default=0.90, help="Weight on KL distillation loss (1-kd_alpha on CE)")
    p.add_argument("--kd-temp", type=float, default=2.0, help="Temperature for KL distillation")
    p.add_argument("--smart-head-init", action=argparse.BooleanOptionalAction, default=False, help="Closed-form ridge init of direct GAP->Linear head from teacher logits")
    p.add_argument("--smart-head-batches", type=int, default=64, help="Clean train batches used for closed-form ridge head porting")

    # Augmentations & EMA
    p.add_argument("--rand-aug-m", type=int, default=7)
    p.add_argument("--rand-aug-n", type=int, default=2)
    p.add_argument("--mixup", type=float, default=0.2)
    p.add_argument("--cutmix", type=float, default=0.5)
    p.add_argument("--mix-prob", type=float, default=0.8)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--clean-label-smoothing", type=float, default=0.05)
    p.add_argument("--reprob", type=float, default=0.2)
    p.add_argument("--ema-decay", type=float, default=0.9995)
    p.add_argument("--precise-bn-batches", type=int, default=512)

    # System
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--eval-interval", type=int, default=2)
    p.add_argument("--sync-interval", type=int, default=5)
    p.add_argument("--export-onnx", action=argparse.BooleanOptionalAction, default=True)

    pre, _ = p.parse_known_args(argv)
    if pre.config:
        cfg = read_config(pre.config)
        valid_dests = {a.dest for a in p._actions}
        defaults = {k.replace("-", "_"): v for k, v in cfg.items() if k.replace("-", "_") in valid_dests}
        p.set_defaults(**defaults)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)

    # DDP bootstrap
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    use_channels_last = device.type == "cuda"

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    seed = int(args.seed) + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    save_dir = Path(args.save_dir) / args.run_name
    if is_main:
        save_dir.mkdir(parents=True, exist_ok=True)

    # Build datasets
    train_tf_aug = build_cpu_transforms(args.imgsz, is_train=True, rand_aug_m=args.rand_aug_m, rand_aug_n=args.rand_aug_n)
    train_tf_clean = build_cpu_transforms(args.imgsz, is_train=True, rand_aug_m=0, rand_aug_n=0)
    val_tf = build_cpu_transforms(args.imgsz, is_train=False, crop_pct=args.eval_crop_pct)

    if args.data_mode == "synthetic":
        train_ds: Dataset = SyntheticClsDataset(256, args.num_classes, args.imgsz)
        val_ds: Dataset = SyntheticClsDataset(64, args.num_classes, args.imgsz)
    elif args.data_mode == "indexed_tar":
        train_ds = IndexedTarClsDataset(args.data_root, split="train", transform=train_tf_aug)
        val_ds = IndexedTarClsDataset(args.data_root, split="val", transform=val_tf)
    else:
        root = Path(args.data_root)
        train_ds = tv_datasets.ImageFolder(str(root / "train"), transform=train_tf_aug)
        val_ds = tv_datasets.ImageFolder(str(root / "val"), transform=val_tf)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True) if distributed else None
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False) if distributed else None

    dl_common = dict(
        num_workers=int(args.workers) if args.data_mode != "synthetic" else 0,
        pin_memory=(device.type == "cuda"),
    )
    if dl_common["num_workers"] > 0:
        dl_common["prefetch_factor"] = int(args.prefetch)
        dl_common["persistent_workers"] = True

    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch),
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        drop_last=(args.data_mode != "synthetic"),
        **dl_common,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(args.batch) * 2,
        shuffle=False,
        sampler=val_sampler,
        drop_last=False,
        **dl_common,
    )

    # Never upload synthetic smoke runs to Hugging Face
    if args.data_mode == "synthetic":
        args.hf_repo = ""

    # Never freeze BN or anneal pretrained LAB bias on a randomly initialized backbone
    if not bool(args.pretrained):
        args.probe_epochs = 0
        args.lab_anneal_epochs = 0

    # Build model (pre-download timm backbone weights on rank 0 first to avoid 8-rank HF cache races)
    size_key = resolve_cls_size(args.size)
    if distributed and bool(args.pretrained):
        if is_main:
            _pre_bb = build_cls_model(
                size_key,
                num_classes=int(args.num_classes),
                pretrained=True,
                backbone_name=str(args.backbone),
                head_dim=int(args.head_dim),
                strip_lab=False,
                fast_stem=False,
            )
            del _pre_bb
        dist.barrier()
    raw_model = build_cls_model(
        size_key,
        num_classes=int(args.num_classes),
        pretrained=bool(args.pretrained),
        strip_lab=bool(args.strip_lab),
        lab_anneal_epochs=int(args.lab_anneal_epochs),
        backbone_name=args.backbone or None,
        head_dim=int(args.head_dim),
        fast_stem=bool(args.fast_stem),
        fast_stem_mid_ch=int(args.fast_stem_mid_ch),
        backbone_trim_s2=int(args.backbone_trim_s2),
        drop_rate=float(args.drop_rate),
        drop_path_rate=float(args.drop_path_rate),
        normalize_input=False,
    )
    raw_model.to(device)
    if use_channels_last:
        raw_model.to(memory_format=torch.channels_last)

    # Optional L2-SP reference snapshot of pretrained backbone tensors (pre-paired for O(1) inner loop)
    l2sp_pairs: List[Tuple[nn.Parameter, torch.Tensor]] = []
    if float(args.l2sp_weight) > 0.0 and bool(args.pretrained):
        for n, p in raw_model.named_parameters():
            if bool(args.fast_stem) and n.startswith("backbone.stem."):
                continue
            if not n.startswith("head.") and p.ndim >= 2:
                l2sp_pairs.append((p, p.detach().clone()))

    # Optional frozen Apache-2.0 teacher model for soft-logit KL distillation
    kd_teacher: Optional[nn.Module] = None
    if str(args.teacher_backbone).strip():
        import timm

        # Pre-download weights on rank 0 first to avoid 8-rank HF cache races
        if distributed and is_main:
            _pre = timm.create_model(
                str(args.teacher_backbone).strip(),
                pretrained=True,
                num_classes=int(args.num_classes),
            )
            del _pre
        if distributed:
            dist.barrier()

        kd_teacher = timm.create_model(
            str(args.teacher_backbone).strip(),
            pretrained=True,
            num_classes=int(args.num_classes),
        )
        kd_teacher.to(device).eval()
        for p in kd_teacher.parameters():
            p.requires_grad_(False)
        if use_channels_last:
            kd_teacher.to(memory_format=torch.channels_last)

    # Optional closed-form ridge porting of stock backbone's own pretrained head onto direct GAP->Linear head
    # (training then starts at about 79% top-1)
    if bool(args.smart_head_init) and bool(args.pretrained) and int(args.head_dim) == 0:
        aug_init = GPUBatchAugment(num_classes=int(args.num_classes), device=device)
        if is_main:
            import timm

            init_teacher = timm.create_model(
                raw_model.backbone_name,
                pretrained=True,
                num_classes=int(args.num_classes),
            ).to(device).eval()
            if use_channels_last:
                init_teacher.to(memory_format=torch.channels_last)
            # Use clean train transforms from train_ds (no val leakage)
            if args.data_mode == "indexed_tar":
                init_ds: Dataset = IndexedTarClsDataset(args.data_root, split="train", transform=train_tf_clean)
            elif args.data_mode == "imagefolder":
                init_ds = tv_datasets.ImageFolder(str(Path(args.data_root) / "train"), transform=train_tf_clean)
            else:
                init_ds = train_ds
            init_loader = DataLoader(
                init_ds,
                batch_size=int(args.batch),
                shuffle=True,
                num_workers=min(8, int(args.workers)) if args.data_mode != "synthetic" else 0,
                pin_memory=(device.type == "cuda"),
            )
            t_ri = time.perf_counter()
            ri_stats = smart_ridge_head_init(
                raw_model,
                init_teacher,
                init_loader,
                aug_init,
                device,
                num_batches=int(args.smart_head_batches),
                use_channels_last=use_channels_last,
            )
            print(
                f"[ly26-cls] smart_ridge_head_init (stock {raw_model.backbone_name} head): "
                f"{int(ri_stats['samples'])} clean train imgs in {time.perf_counter() - t_ri:.2f}s "
                f"(lam={ri_stats['ridge_lam']:.3f})",
                flush=True,
            )
            del init_teacher
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if distributed:
            dist.broadcast(raw_model.head.fc.weight.data, src=0)
            if raw_model.head.fc.bias is not None:
                dist.broadcast(raw_model.head.fc.bias.data, src=0)
            dist.barrier()

    # Optional frozen teacher stem for FastStem MSE alignment
    teacher_stem: Optional[nn.Module] = None
    if bool(args.fast_stem) and raw_model._teacher_stem_ref:
        teacher_stem = raw_model._teacher_stem_ref[0].to(device).eval()
        raw_model._teacher_stem_ref = None

    # Measure fused deployment footprint before training
    probe_copy = copy.deepcopy(raw_model).cpu().float().eval().fuse().eval()
    fused_params_m, flops_g = count_params_and_flops(probe_copy, imgsz=int(args.imgsz))
    del probe_copy

    eff_batch = int(args.batch) * int(args.grad_accum) * world_size
    if is_main:
        print(
            f"[ly26-cls] run={args.run_name} size={size_key} bb={raw_model.backbone_name} "
            f"fused={fused_params_m:.2f}M FLOPs@{args.imgsz}={flops_g:.2f}G "
            f"world={world_size} eff_batch={eff_batch} epochs={args.epochs} "
            f"(probe={args.probe_epochs}, lab_anneal={args.lab_anneal_epochs}, close_aug={args.close_aug_epochs})",
            flush=True,
        )
        manifest = {
            "run_name": args.run_name,
            "size": size_key,
            "backbone": raw_model.backbone_name,
            "fused_params_m": round(fused_params_m, 3),
            "flops_g": round(flops_g, 3),
            "eff_batch": eff_batch,
            "world_size": world_size,
            "args": vars(args),
        }
        (save_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2))

    # Build optimizer + EMA
    param_groups = build_param_groups(
        raw_model,
        base_lr=float(args.lr),
        backbone_mult=float(args.lr_backbone_mult),
        weight_decay=float(args.weight_decay),
        use_muon=(args.optimizer == "muadamw"),
        llrd=float(args.llrd),
        fast_stem=bool(args.fast_stem),
    )
    optimizer = MuAdamW(param_groups, lr=float(args.lr), weight_decay=float(args.weight_decay))

    ema = ModelEMA(raw_model, decay=float(args.ema_decay))
    aug = GPUBatchAugment(
        num_classes=int(args.num_classes),
        device=device,
        mixup_alpha=float(args.mixup),
        cutmix_alpha=float(args.cutmix),
        mix_prob=float(args.mix_prob),
        label_smoothing=float(args.label_smoothing),
        reprob=float(args.reprob),
    )

    train_model: nn.Module = raw_model
    kd_teacher_run: Optional[nn.Module] = kd_teacher
    if bool(args.compile) and device.type == "cuda":
        train_model = torch.compile(train_model)  # type: ignore[assignment]
        if kd_teacher_run is not None:
            kd_teacher_run = torch.compile(kd_teacher_run)  # type: ignore[assignment]
    if distributed:
        train_model = DDP(train_model, device_ids=[local_rank], find_unused_parameters=False)

    best_top1 = -1.0
    best_epoch = 0

    # Optional Step-0 validation readout right after smart weight porting (before gradient step 1)
    if bool(args.smart_head_init) and args.data_mode != "synthetic":
        sync_model_buffers_from_rank0(raw_model, distributed)
        init_val = evaluate_cls(
            raw_model,
            val_loader,
            aug,
            device,
            total_val_samples=len(val_ds),
            use_channels_last=use_channels_last,
            distributed=distributed,
        )
        if is_main:
            print(
                f"Ep 000/{args.epochs} [init    ] Step-0 ported head | "
                f"Top1={init_val['top1']:.2f}% Top5={init_val['top5']:.2f}% val_loss={init_val['val_loss']:.4f}",
                flush=True,
            )
            # For 0-LAB models (L/X), Step-0 is already a deployable baseline; retain as eligible best_raw.pt.
            if int(args.lab_anneal_epochs) <= 0 and init_val["top1"] > best_top1:
                best_top1 = init_val["top1"]
                best_epoch = 0
                torch.save(
                    {
                        "epoch": 0,
                        "top1": best_top1,
                        "top5": init_val["top5"],
                        "size": size_key,
                        "backbone": raw_model.backbone_name,
                        "head_dim": int(args.head_dim),
                        "fast_stem": bool(args.fast_stem),
                        "fast_stem_mid_ch": int(args.fast_stem_mid_ch),
                        "backbone_trim_s2": int(args.backbone_trim_s2),
                        "strip_lab": bool(args.strip_lab),
                        "ema_model": raw_model.state_dict(),
                        "model": raw_model.state_dict(),
                    },
                    save_dir / "best_raw.pt",
                )

    steps_per_epoch = max(1, len(train_loader) // int(args.grad_accum))
    probe_epochs = max(0, int(args.probe_epochs))
    unfrozen_epochs = max(1, int(args.epochs) - probe_epochs)
    total_unfrozen_steps = unfrozen_epochs * steps_per_epoch
    warmup_steps = max(1, int(round(float(args.warmup_epochs) * steps_per_epoch)))
    lab_anneal_steps = max(0, int(args.lab_anneal_epochs) * steps_per_epoch)

    metrics_path = save_dir / "metrics.jsonl"
    unfrozen_step = 0
    switched_clean_tf = False

    def _set_stage_lrs(epoch_idx: int, step_in_unfrozen: int) -> Tuple[float, float]:
        if epoch_idx <= probe_epochs:
            # Stage 1: Linear probe (pretrained stages lr=0; head + fresh FastStem warm cosine)
            t = min(1.0, (step_in_unfrozen + 1) / max(1, probe_epochs * steps_per_epoch))
            head_lr = float(args.probe_lr) * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * max(0.0, t - 0.15) / 0.85)))
            for g in optimizer.param_groups:
                g["lr"] = head_lr if g["group_tag"] in ("head", "stem") else 0.0
            return 0.0, head_lr

        # Stage 2: Smooth warmup + cosine decay across all groups
        if step_in_unfrozen < warmup_steps:
            scale = float(step_in_unfrozen + 1) / float(warmup_steps)
        else:
            prog = (step_in_unfrozen - warmup_steps) / max(1, total_unfrozen_steps - warmup_steps)
            prog = min(1.0, max(0.0, prog))
            min_r = float(args.min_lr_ratio)
            scale = min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * prog))
        head_lr = float(args.lr) * scale
        bb_lr = float(args.lr) * float(args.lr_backbone_mult) * scale
        for g in optimizer.param_groups:
            g["lr"] = float(args.lr) * float(g["lr_mult"]) * scale
        return bb_lr, head_lr

    probe_step = 0
    t_train_start = time.perf_counter()

    for epoch in range(1, int(args.epochs) + 1):
        ep_t0 = time.perf_counter()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        in_probe = epoch <= probe_epochs
        in_closeout = (int(args.close_aug_epochs) > 0) and (epoch > int(args.epochs) - int(args.close_aug_epochs))

        # Rebuild train_loader once at closeout start so persistent_workers pick up clean CPU transforms
        if in_closeout and not switched_clean_tf and hasattr(train_ds, "transform"):
            train_ds.transform = train_tf_clean  # type: ignore[attr-defined]
            train_loader = DataLoader(
                train_ds,
                batch_size=int(args.batch),
                shuffle=(train_sampler is None),
                sampler=train_sampler,
                drop_last=(args.data_mode != "synthetic"),
                **dl_common,
            )
            switched_clean_tf = True

        train_model.train()
        if in_probe:
            # Lock pretrained backbone BN running stats during Stage-1 probe; keep requires_grad=True
            # so DDP/torch.compile buckets stay static while MuAdamW skips lr==0.0 groups.
            # When using a fresh FastStem, keep backbone.stem in train() so it aligns immediately.
            raw_model.backbone.eval()
            if bool(args.fast_stem):
                raw_model.backbone.stem.train()
        else:
            raw_model.backbone.train()

        use_stem_align = (
            teacher_stem is not None
            and (epoch <= int(args.stem_align_epochs))
        )
        if teacher_stem is not None and epoch > int(args.stem_align_epochs):
            teacher_stem = None

        loss_acc = 0.0
        n_batches = 0
        imgs_seen = 0
        optimizer.zero_grad(set_to_none=True)

        for b_idx, (imgs_u8, targets) in enumerate(train_loader):
            imgs_u8 = imgs_u8.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            x, y_soft = aug(
                imgs_u8,
                targets,
                clean_mode=(in_probe or in_closeout),
                clean_ls=float(args.clean_label_smoothing),
            )
            if use_channels_last:
                x = x.to(memory_format=torch.channels_last)

            if not in_probe and lab_anneal_steps > 0:
                alpha = max(0.0, 1.0 - float(unfrozen_step) / float(lab_anneal_steps))
                raw_model.set_lab_anneal_alpha(alpha)
            else:
                alpha = 1.0 if in_probe else 0.0

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if use_stem_align and teacher_stem is not None:
                    logits, s_feat = train_model(x, return_stem=True)
                    with torch.no_grad():
                        t_feat = teacher_stem(x)
                else:
                    logits = train_model(x)
                    s_feat = None
                ce_loss = soft_target_ce(logits, y_soft)
                if kd_teacher_run is not None and not in_probe:
                    with torch.no_grad():
                        t_logits = kd_teacher_run(x)
                    kd_a = float(args.kd_alpha)
                    kd_l = kl_distill_loss(logits, t_logits, temp=float(args.kd_temp))
                    loss = kd_a * kd_l + (1.0 - kd_a) * ce_loss
                else:
                    loss = ce_loss
                if s_feat is not None:
                    loss = loss + float(args.stem_align_weight) * F.mse_loss(s_feat.float(), t_feat.float())

            (loss / float(args.grad_accum)).backward()

            if (b_idx + 1) % int(args.grad_accum) == 0 or (b_idx + 1) == len(train_loader):
                if in_probe:
                    bb_lr, head_lr = _set_stage_lrs(epoch, probe_step)
                    probe_step += 1
                else:
                    bb_lr, head_lr = _set_stage_lrs(epoch, unfrozen_step)
                    unfrozen_step += 1

                if float(args.grad_clip) > 0.0:
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), float(args.grad_clip))
                optimizer.step()

                # Decoupled L2-SP anchor pull toward pretrained backbone weights
                if l2sp_pairs and (not in_probe) and bb_lr > 0.0:
                    l2sp_step = bb_lr * float(args.l2sp_weight)
                    with torch.no_grad():
                        for p, w0 in l2sp_pairs:
                            p.add_(w0 - p, alpha=l2sp_step)

                optimizer.zero_grad(set_to_none=True)
                if not in_probe:
                    ema.update(raw_model)
                    if lab_anneal_steps > 0:
                        ema.ema.set_lab_anneal_alpha(alpha)

            loss_acc += float(loss.detach().item())
            n_batches += 1
            imgs_seen += int(imgs_u8.size(0)) * world_size

        # Keep EMA synced at end of probe stage so EMA starts clean on unfreeze
        if in_probe:
            ema.ema.load_state_dict(raw_model.state_dict())

        ep_dt = time.perf_counter() - ep_t0
        throughput = imgs_seen / max(1e-6, ep_dt)
        train_loss = loss_acc / max(1, n_batches)

        do_eval = (
            epoch == 1
            or epoch == probe_epochs
            or epoch == int(args.epochs)
            or in_closeout
            or (epoch % int(args.eval_interval) == 0)
        )
        row: Dict[str, Any] = {
            "epoch": epoch,
            "stage": "probe" if in_probe else ("closeout" if in_closeout else "main"),
            "train_loss": round(train_loss, 4),
            "bb_lr": bb_lr,
            "head_lr": head_lr,
            "img_per_s": round(throughput, 1),
            "ep_s": round(ep_dt, 1),
        }

        if do_eval:
            eval_net = raw_model if in_probe else ema.ema
            sync_model_buffers_from_rank0(eval_net, distributed)
            val_metrics = evaluate_cls(
                eval_net,
                val_loader,
                aug,
                device,
                total_val_samples=len(val_ds),
                use_channels_last=use_channels_last,
                distributed=distributed,
            )
            row.update({
                "top1": round(val_metrics["top1"], 3),
                "top5": round(val_metrics["top5"], 3),
                "val_loss": round(val_metrics["val_loss"], 4),
                "n_val": val_metrics["n_val"],
            })

            if is_main:
                anneal_done = (int(args.lab_anneal_epochs) <= 0) or (epoch >= probe_epochs + int(args.lab_anneal_epochs)) or (epoch == int(args.epochs))
                is_best = anneal_done and (val_metrics["top1"] > best_top1)
                if is_best:
                    best_top1 = val_metrics["top1"]
                    best_epoch = epoch
                    torch.save(
                        {
                            "epoch": epoch,
                            "top1": best_top1,
                            "top5": val_metrics["top5"],
                            "size": size_key,
                            "backbone": raw_model.backbone_name,
                            "head_dim": int(args.head_dim),
                            "fast_stem": bool(args.fast_stem),
                            "fast_stem_mid_ch": int(args.fast_stem_mid_ch),
                            "backbone_trim_s2": int(args.backbone_trim_s2),
                            "strip_lab": bool(args.strip_lab),
                            "ema_model": eval_net.state_dict(),
                            "model": raw_model.state_dict(),
                        },
                        save_dir / "best_raw.pt",
                    )

        if is_main:
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            msg = f"Ep {epoch:03d}/{args.epochs} [{row['stage']:8s}] loss={train_loss:.4f} {throughput:7.0f} img/s ({ep_dt:.1f}s)"
            if "top1" in row:
                msg += f" | Top1={row['top1']:.2f}% Top5={row['top5']:.2f}% (best={best_top1:.2f}%@E{best_epoch})"
            print(msg, flush=True)

            if epoch % int(args.sync_interval) == 0:
                torch.save({"epoch": epoch, "ema_model": ema.ema.state_dict(), "model": raw_model.state_dict()}, save_dir / "last.pt")
                maybe_sync_hf(args.hf_repo, args.run_name, save_dir, ["metrics.jsonl", "run_manifest.json", "best_raw.pt"])

    # -------------------------------------------------------------------------
    # Finalization: precise_bn + Conv+BN+LAB Fusion + Final Eval + ONNX Export
    # -------------------------------------------------------------------------
    if distributed:
        dist.barrier()

    final_summary: Dict[str, Any] = {"best_epoch": best_epoch, "best_top1_raw": best_top1}
    if (save_dir / "best_raw.pt").exists():
        ckpt = torch.load(save_dir / "best_raw.pt", map_location=device, weights_only=True)
        ema.ema.load_state_dict(ckpt["ema_model"])

    # Ensure AnnealedLABBias alpha is exact 0.0 before precise_bn and fuse.
    # Skip precise_bn when best_epoch == 0 so exact pretrained SSLD BN stats are preserved.
    ema.ema.set_lab_anneal_alpha(0.0)
    if int(args.precise_bn_batches) > 0 and args.data_mode != "synthetic" and best_epoch > 0:
        update_precise_bn(
            ema.ema,
            train_loader,
            aug,
            device,
            num_batches=int(args.precise_bn_batches),
            use_channels_last=use_channels_last,
            distributed=distributed,
        )

    fused_model = copy.deepcopy(ema.ema).cpu().float().eval().fuse().eval()
    fused_dev = copy.deepcopy(fused_model).to(device)
    if use_channels_last:
        fused_dev.to(memory_format=torch.channels_last)

    final_val = evaluate_cls(
        fused_dev,
        val_loader,
        aug,
        device,
        total_val_samples=len(val_ds),
        use_channels_last=use_channels_last,
        distributed=distributed,
    )

    # Also evaluate at timm HGNetv2 crop_pct=0.965 to compare with the original PP-HGNetV2
    final_val_965: Optional[Dict[str, float]] = None
    if args.data_mode != "synthetic" and abs(float(args.eval_crop_pct) - 0.965) > 0.01:
        # Release existing persistent worker pools first so we never hit container pids.max
        del train_loader, val_loader
        val_tf_965 = build_cpu_transforms(args.imgsz, is_train=False, crop_pct=0.965)
        if args.data_mode == "indexed_tar":
            val_ds_965: Dataset = IndexedTarClsDataset(args.data_root, split="val", transform=val_tf_965)
        else:
            val_ds_965 = tv_datasets.ImageFolder(str(Path(args.data_root) / "val"), transform=val_tf_965)
        val_sampler_965 = DistributedSampler(val_ds_965, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False) if distributed else None
        dl_965 = dict(num_workers=min(4, int(args.workers)), pin_memory=(device.type == "cuda"))
        if dl_965["num_workers"] > 0:
            dl_965["prefetch_factor"] = 2
            dl_965["persistent_workers"] = False
        val_loader_965 = DataLoader(val_ds_965, batch_size=int(args.batch) * 2, shuffle=False, sampler=val_sampler_965, drop_last=False, **dl_965)
        final_val_965 = evaluate_cls(
            fused_dev,
            val_loader_965,
            aug,
            device,
            total_val_samples=len(val_ds_965),
            use_channels_last=use_channels_last,
            distributed=distributed,
        )

    if is_main:
        p_m, fl_g = count_params_and_flops(fused_model, imgsz=int(args.imgsz))
        labs_left = sum(1 for m in fused_model.modules() if isinstance(m, AnnealedLABBias))
        total_min = (time.perf_counter() - t_train_start) / 60.0

        # Save final best.pt UNFUSED (Conv+BN intact, trainable, zeroed .lab.* stripped)
        # matching core.py for det/seg/pose/obb; .fuse() is reserved for eval/ONNX/TRT export.
        unfused_sd: Dict[str, torch.Tensor] = {}
        for k, v in ema.ema.state_dict().items():
            if bool(args.strip_lab) and ".lab." in k:
                if k.endswith(".alpha"):
                    alpha_val = abs(float(v.detach().item()))
                    if alpha_val > 1e-3:
                        raise RuntimeError(
                            f"Refusing to strip active AnnealedLABBias buffer {k} with alpha={alpha_val:.6e} > 1e-3"
                        )
                continue
            unfused_sd[k] = v.detach().cpu().clone()
        bn_layers = sum(1 for k in unfused_sd if k.endswith(".running_mean"))

        final_summary.update({
            "final_fused_top1": round(final_val["top1"], 3),
            "final_fused_top5": round(final_val["top5"], 3),
            "fused_params_m": round(p_m, 3),
            "flops_g": round(fl_g, 3),
            "remaining_labs": labs_left,
            "bn_layers": bn_layers,
            "total_minutes": round(total_min, 2),
        })
        if final_val_965 is not None:
            final_summary["final_fused_top1_crop965"] = round(final_val_965["top1"], 3)
            final_summary["final_fused_top5_crop965"] = round(final_val_965["top5"], 3)
        torch.save(
            {
                "fused": False,
                "epoch": int(best_epoch),
                "task": "classify",
                "size": size_key,
                "backbone": raw_model.backbone_name,
                "head_dim": int(args.head_dim),
                "fast_stem": bool(args.fast_stem),
                "fast_stem_mid_ch": int(args.fast_stem_mid_ch),
                "backbone_trim_s2": int(args.backbone_trim_s2),
                "strip_lab": bool(args.strip_lab),
                "imgsz": int(args.imgsz),
                "eval_crop_pct": float(args.eval_crop_pct),
                "num_classes": int(args.num_classes),
                "top1": final_val["top1"],
                "top5": final_val["top5"],
                "fused_params_m": p_m,
                "flops_g": fl_g,
                "model": unfused_sd,
            },
            save_dir / "best.pt",
        )
        if bool(args.export_onnx):
            onnx_path = save_dir / "best_fused.onnx"
            x_ex = torch.rand(1, 3, int(args.imgsz), int(args.imgsz), generator=torch.Generator().manual_seed(7))
            torch.onnx.export(
                fused_model,
                x_ex,
                str(onnx_path),
                opset_version=17,
                input_names=["images"],
                output_names=["logits"],
                do_constant_folding=True,
                dynamo=False,
            )
            try:
                import onnx

                g = onnx.load(str(onnx_path)).graph
                id_nodes = sum(1 for n in g.node if n.op_type == "Identity")
                final_summary["onnx_identity_nodes"] = id_nodes
            except Exception:
                pass

        (save_dir / "final_summary.json").write_text(json.dumps(final_summary, indent=2))
        print(f"[ly26-cls] DONE: {json.dumps(final_summary)}", flush=True)
        maybe_sync_hf(
            args.hf_repo,
            args.run_name,
            save_dir,
            ["best.pt", "best_fused.onnx", "metrics.jsonl", "run_manifest.json", "final_summary.json"],
        )

    if distributed:
        dist.destroy_process_group()
    return final_summary


if __name__ == "__main__":
    main()

"""Phase 4 skeleton preprocessing following ``Project Progress Checklist.txt``.

Builds on the Phase 3 dense tracked arrays ``tracked_outputs/yolov8n-pose/tracks/*.npz``
and produces windowed ``(N, C, T, V, M)`` tensors for Phase 5 ST-GCN training.

Checklist coverage (Phase 4):
  26. Skeleton format: COCO-17 (V=17) with the 16 standard physical edges from
      ``COCO_SKELETON`` (self-loops added by the ST-GCN graph in Phase 5).
  27. Temporal window: ``T=32`` sampled frames, FPS-aware resampling to
      ``--target-fps 15`` (override with ``--sample-stride``), hop 8 (train) /
      6 (val/test), max 8 evenly spaced windows per clip.
  28. Normalization: torso-centered aspect-preserving ``1/max(W, H)`` (default)
      or raw ``(x/W, y/H)`` with confidence untouched.
  29. Channels (default ``C=6``): ``x, y, conf, valid(kpt & person), vx, vy``.
      Optional ``--include-bones`` (bone dx, dy) and ``--include-proximity``
      (inter-person hip distance, bbox IoU) for Phase 5 ablations.
  30. Augmentation (train only, callable by the Phase 5 DataLoader):
      slot swap, horizontal flip with symmetric COCO joint swap, rotation,
      scale/shift (random crop), coordinate jitter, keypoint/slot dropout,
      and temporal jitter.
  31. Dataset format: memmapped ``windows/<split>.npy`` of shape
      ``(N, C, T, V, M)`` + ``<split>_labels.npy`` + ``<split>_meta.csv``,
      verified with skeleton strip plots and video-frame overlays.

Train policy: clips flagged ``train_eligible=False`` (``0p``) are excluded from
training by default (override with ``--include-train-ineligible``); val/test
windows are never dropped (0p clips carry the Phase 3 ``NonFight`` fallback).

Examples:
  python skeleton_preprocessor.py
  python skeleton_preprocessor.py --T 32 --sample-stride 2 --include-bones
  python skeleton_preprocessor.py --no-visuals --dtype float32
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - visualization is optional
    plt = None


# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

COCO_KEYPOINT_NAMES: Tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)

# 16 physical COCO-17 bones (child joint appears as the second element).
COCO_SKELETON: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8),
    (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)
BONE_CHILD_TO_PARENT: Dict[int, int] = {child: parent for parent, child in COCO_SKELETON}

# Symmetric joint pairs for horizontal flip (COCO-17).
COCO_FLIP_PAIRS: Tuple[Tuple[int, int], ...] = (
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
)
FLIP_PERM = list(range(17))
for _a, _b in COCO_FLIP_PAIRS:
    FLIP_PERM[_a], FLIP_PERM[_b] = _b, _a
FLIP_PERM = tuple(FLIP_PERM)

CH_X, CH_Y, CH_CONF, CH_VALID, CH_VX, CH_VY = range(6)
CH_BDX, CH_BDY = 6, 7
CH_HIP_DIST, CH_BBOX_IOU = 8, 9
BASE_CHANNELS = 6
HIP_L, HIP_R = 11, 12
TORSO_JOINTS = (5, 6, 11, 12)  # symmetric shoulders + hips: torso core

SUMMARY_FIELDNAMES = [
    "split", "rel_path", "group", "class_label", "person_regime",
    "train_eligible", "eval_eligible", "fallback_prediction",
    "window_start", "source_frame_start", "window_idx_in_clip",
    "num_windows_in_clip", "padded", "window_weight",
    "valid_joint_frac", "person_mask_frac", "mean_kpt_conf",
    "aspect", "clip_duration_sec", "source_dataset", "interp_frame_frac",
]


# --------------------------------------------------------------------------------------
# Window geometry
# --------------------------------------------------------------------------------------

def window_starts(
    num_sampled: int,
    T: int,
    hop: int,
    max_windows: int,
) -> Tuple[List[int], bool]:
    """Return start indices into the subsampled frame axis and a padded flag."""
    if num_sampled <= 0:
        return [0], True
    max_start = max(0, num_sampled - T)
    if num_sampled < T:
        return [0], True
    starts = list(range(0, max_start + 1, max(1, hop)))
    if starts[-1] != max_start and (max_start - starts[-1]) >= max(1, hop // 2):
        starts.append(max_start)
    if max_windows > 0 and len(starts) > max_windows:
        idx = np.linspace(0, len(starts) - 1, max_windows).round().astype(int)
        starts = [starts[int(i)] for i in sorted(set(idx.tolist()))]
    return starts, False


def split_from_group(group: str) -> str:
    return group.replace("\\", "/").split("/")[0].lower() if group else ""


def scalar(data, key: str, default=None):
    if key not in data.files:
        return default
    v = data[key]
    return v.item() if getattr(v, "ndim", 1) == 0 else v


def label_from_class(class_label: str) -> int:
    return 1 if str(class_label).strip().lower() == "fight" else 0


def resolve_target_indices(
    sampled_frame_indices: np.ndarray,
    fps: float,
    target_fps: float,
    sample_stride: int,
) -> np.ndarray:
    """Select dense-frame positions at a target FPS (or fixed stride override).

    ``sampled_frame_indices`` holds the source-frame numbers of the Phase 2/3
    dense axis. Selecting by source frame makes subsampling FPS-aware and
    independent of the stride used during pose extraction.
    """
    n = len(sampled_frame_indices)
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    if sample_stride > 0:
        return np.arange(0, n, sample_stride, dtype=np.int64)
    if target_fps <= 0 or fps <= 0:
        return np.arange(0, n, dtype=np.int64)
    target_step_frames = max(1.0, float(fps) / float(target_fps))
    first_src = float(sampled_frame_indices[0])
    last_src = float(sampled_frame_indices[-1])
    target_grid = np.arange(first_src, last_src + target_step_frames * 0.5, target_step_frames)
    right = np.searchsorted(sampled_frame_indices, target_grid)
    right = np.clip(right, 0, n - 1)
    left = np.maximum(right - 1, 0)
    d_right = np.abs(sampled_frame_indices[right] - target_grid)
    d_left = np.abs(sampled_frame_indices[left] - target_grid)
    pos = np.where(d_left < d_right, left, right)
    return np.unique(pos).astype(np.int64)


def estimate_num_sampled(
    total_frames: int,
    sampled_frames: int,
    fps: float,
    target_fps: float,
    sample_stride: int,
) -> int:
    """Pass-1 estimate of the FPS-aware subsampled frame count for one clip."""
    if sampled_frames <= 0:
        return 0
    if sample_stride > 0:
        return int(math.ceil(sampled_frames / sample_stride))
    dense_stride = max(1.0, (total_frames / sampled_frames) if sampled_frames else 1.0)
    step = (max(1.0, (fps / target_fps) / dense_stride)
            if fps > 0 and target_fps > 0 else 1.0)
    return int(math.ceil(sampled_frames / step))


# --------------------------------------------------------------------------------------
# Feature construction: (T, M, 17, 3) -> (C, T, V, M)
# --------------------------------------------------------------------------------------

def _torso_centers(kpts: np.ndarray, kvalid: np.ndarray, person_mask: np.ndarray, w: float, h: float):
    """Per-(T, M) torso center in pixel coordinates, with a fallback validity flag."""
    T, M, V, _ = kpts.shape
    hv = (kvalid & person_mask[:, :, None]).astype(np.float32)
    torso_v = hv[:, :, list(TORSO_JOINTS)]
    torso_xy = kpts[:, :, list(TORSO_JOINTS), :2]
    wsum = torso_v.sum(axis=2)
    center = (torso_xy * torso_v[..., None]).sum(axis=2) / np.maximum(wsum[..., None], 1e-6)
    has_torso = wsum > 0

    all_sum = hv.sum(axis=2)
    mean_xy = (kpts[:, :, :, :2] * hv[..., None]).sum(axis=2) / np.maximum(all_sum[..., None], 1e-6)
    center = np.where(has_torso[..., None], center, mean_xy)
    has_center = (all_sum > 0).astype(np.float32)
    center = np.where(has_center[..., None], center, np.array([w * 0.5, h * 0.5], dtype=np.float32))
    return center.astype(np.float32), has_center


def build_features(
    kpts: np.ndarray,
    kvalid: np.ndarray,
    person_mask: np.ndarray,
    scores: np.ndarray,
    bboxes: np.ndarray,
    width: int,
    height: int,
    slot_track_ids: Optional[np.ndarray] = None,
    include_bones: bool = False,
    include_proximity: bool = False,
    velocity_clip: float = 0.5,
    spatial_norm: str = "centered",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Build one window's channels from dense ``(T, M, 17, 3)`` arrays.

    Channel order (default C=6): x, y, conf, valid, vx, vy.
    Optional: bone_dx, bone_dy (+2), hip_distance, bbox_iou (+2).

    Invalid joints/persons are always zeroed in x, y, conf, vx, vy. With
    ``spatial_norm="centered"``, coordinates are torso-centered and scaled by
    ``1 / max(W, H)`` so horizontal and vertical motion share the same pixel
    scale (aspect-preserving) and camera position cannot be memorized directly.
    """
    T, M, V, _ = kpts.shape
    w = max(1, float(width))
    h = max(1, float(height))
    pm = person_mask.astype(bool)
    valid = (kvalid & pm[:, :, None]).astype(np.float32)

    conf = np.where(valid > 0, kpts[:, :, :, 2], 0.0).astype(np.float32)
    if spatial_norm == "centered":
        center, _ = _torso_centers(kpts, kvalid, pm, w, h)
        scale = 1.0 / max(w, h)
        x = ((kpts[:, :, :, 0] - center[:, :, None, 0]) * scale + 0.5) * valid
        y = ((kpts[:, :, :, 1] - center[:, :, None, 1]) * scale + 0.5) * valid
    else:
        x = (kpts[:, :, :, 0] / w) * valid
        y = (kpts[:, :, :, 1] / h) * valid

    # Velocity: finite difference over sampled frames; zero whenever either
    # endpoint is invalid OR the person slot changes track ID (no teleport spikes).
    vx = np.zeros((T, M, V), dtype=np.float32)
    vy = np.zeros((T, M, V), dtype=np.float32)
    if T > 1:
        ok = valid[1:] * valid[:-1]
        if slot_track_ids is not None:
            ids = np.asarray(slot_track_ids)
            if ids.shape[:2] == (T, M):
                same_track = (ids[1:] == ids[:-1]) & (ids[1:] >= 0) & (ids[:-1] >= 0)
                ok = ok * same_track[:, :, None]
        vx[1:] = np.clip((x[1:] - x[:-1]) * ok, -velocity_clip, velocity_clip)
        vy[1:] = np.clip((y[1:] - y[:-1]) * ok, -velocity_clip, velocity_clip)

    channels = [x, y, conf, valid, vx, vy]
    if include_bones:
        bdx = np.zeros((T, M, V), dtype=np.float32)
        bdy = np.zeros((T, M, V), dtype=np.float32)
        for child, parent in BONE_CHILD_TO_PARENT.items():
            pair = valid[:, :, child] * valid[:, :, parent]
            bdx[:, :, child] = (x[:, :, child] - x[:, :, parent]) * pair
            bdy[:, :, child] = (y[:, :, child] - y[:, :, parent]) * pair
        channels.extend([bdx, bdy])
    if include_proximity:
        # Broadcast inter-person interaction features to all valid joints of both slots.
        hip_dist = np.zeros((T, M, V), dtype=np.float32)
        bbox_iou = np.zeros((T, M, V), dtype=np.float32)
        if M >= 2:
            # Use raw pixel coordinates (scaled isotropically) so hip distance
            # remains meaningful even when x, y are torso-centered per person.
            inv_s = 1.0 / max(w, h)
            rx = kpts[:, :, :, 0] * inv_s
            ry = kpts[:, :, :, 1] * inv_s
            v0l, v0r = valid[:, 0, HIP_L], valid[:, 0, HIP_R]
            v1l, v1r = valid[:, 1, HIP_L], valid[:, 1, HIP_R]
            p1, p2 = v0l * v1r, v0r * v1l
            d1 = np.linalg.norm(
                np.stack([rx[:, 0, HIP_L] - rx[:, 1, HIP_R], ry[:, 0, HIP_L] - ry[:, 1, HIP_R]], axis=-1),
                axis=-1,
            ) * p1
            d2 = np.linalg.norm(
                np.stack([rx[:, 0, HIP_R] - rx[:, 1, HIP_L], ry[:, 0, HIP_R] - ry[:, 1, HIP_L]], axis=-1),
                axis=-1,
            ) * p2
            d = np.where(p1 >= p2, d1, d2) * (person_mask[:, 0] * person_mask[:, 1])
            hip_dist = np.broadcast_to(d[:, None, None], (T, M, V)).copy() * valid
            a = bboxes[:, 0, :] / np.array([w, h, w, h], dtype=np.float32)
            b = bboxes[:, 1, :] / np.array([w, h, w, h], dtype=np.float32)
            both = person_mask[:, 0] * person_mask[:, 1]
            x1 = np.maximum(a[:, 0], b[:, 0])
            y1 = np.maximum(a[:, 1], b[:, 1])
            x2 = np.minimum(a[:, 2], b[:, 2])
            y2 = np.minimum(a[:, 3], b[:, 3])
            inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
            area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
            area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
            union = area_a + area_b - inter
            iou = np.where(union > 0, inter / np.maximum(union, 1e-6), 0.0) * both
            bbox_iou = np.broadcast_to(iou[:, None, None], (T, M, V)).copy() * valid
        channels.extend([hip_dist, bbox_iou])

    # channels are (T, M, V); stack -> (C, T, M, V) -> channel-first (C, T, V, M).
    arr = np.transpose(np.stack(channels, axis=0), (0, 1, 3, 2)).astype(np.float32, copy=False)
    stats = {
        "valid_joint_frac": float(valid.mean()) if valid.size else 0.0,
        "person_mask_frac": float(person_mask.mean()) if person_mask.size else 0.0,
        "mean_kpt_conf": float(conf.mean()) if conf.size else 0.0,
    }
    return arr, stats


# --------------------------------------------------------------------------------------
# Augmentation (train only; also imported by the Phase 5 DataLoader)
# --------------------------------------------------------------------------------------

def temporal_jitter_window(
    window: np.ndarray,
    rng: np.random.Generator,
    p_jitter: float = 0.3,
    max_shift: int = 1,
) -> np.ndarray:
    """Roll valid frames slightly in time (padding with zeros, not repeated poses).

    Train-only temporal jitter wired from the Phase 5 DataLoader. Zero-padding
    the rolled-in boundary frames keeps CH_VALID and all other channels consistent.
    """
    x = window.copy()
    C, T, V, M = x.shape
    if max_shift < 1 or rng.random() >= p_jitter:
        return x
    shift = int(rng.integers(-max_shift, max_shift + 1))
    if shift == 0:
        return x
    rolled = np.roll(x, shift, axis=1)
    if shift > 0:
        rolled[:, :shift] = 0.0
        if shift < T:
            rolled[CH_VX, shift] = 0.0
            rolled[CH_VY, shift] = 0.0
    else:
        rolled[:, shift:] = 0.0
    return rolled


def recompute_aux_channels(
    window: np.ndarray,
    include_bones: bool = True,
    include_proximity: bool = True,
) -> np.ndarray:
    """Recompute/clean derived channels after geometric augmentation.

    Bones are recomputed from the augmented x/y/valid coordinates; proximity
    channels are masked by the augmented validity so no stale values survive.
    """
    x = window
    if x.shape[0] <= BASE_CHANNELS:
        return x
    valid = x[CH_VALID] > 0.5
    if include_bones and x.shape[0] > CH_BDY:
        bdx = np.zeros_like(x[CH_X])
        bdy = np.zeros_like(x[CH_Y])
        for child, parent in BONE_CHILD_TO_PARENT.items():
            pair = valid[:, child, :] * valid[:, parent, :]
            bdx[:, child, :] = (x[CH_X, :, child, :] - x[CH_X, :, parent, :]) * pair
            bdy[:, child, :] = (x[CH_Y, :, child, :] - x[CH_Y, :, parent, :]) * pair
        x[CH_BDX] = bdx
        x[CH_BDY] = bdy
    if include_proximity and x.shape[0] > CH_BBOX_IOU:
        x[CH_HIP_DIST] *= valid
        x[CH_BBOX_IOU] *= valid
    for c in range(BASE_CHANNELS, x.shape[0]):
        x[c][~valid] = 0.0
    return x


def augment_window(
    window: np.ndarray,
    rng: np.random.Generator,
    p_flip: float = 0.5,
    p_rotate: float = 0.5,
    max_angle_deg: float = 15.0,
    p_crop: float = 0.5,
    scale_range: Tuple[float, float] = (0.90, 1.10),
    shift_range: float = 0.05,
    jitter_std: float = 0.005,
    p_kpt_dropout: float = 0.0,
    kpt_dropout_rate: float = 0.05,
    p_slot_dropout: float = 0.0,
    aspect: float = 16.0 / 9.0,
    p_slot_swap: float = 0.5,
    centered: bool = True,
) -> np.ndarray:
    """Augment a single ``(C, T, V, M)`` float32 window (returns a copy).

    ``aspect`` is the clip's actual W/H (used for rotation in raw normalized
    coordinates); with ``centered=True`` coordinates are already isotropic
    (scaled by ``1/max(W,H)``) so rotation uses aspect=1. Invalid/zero-padded
    slots and joints are re-zeroed across ALL channels after every transform.
    """
    x = window.copy()
    C, T, V, M = x.shape
    eff_aspect = 1.0 if centered else max(1e-3, float(aspect))

    # 0) Random person-slot permutation (slot order is arbitrary / by appearance).
    if p_slot_swap > 0 and M >= 2 and rng.random() < p_slot_swap:
        x = x[:, :, :, rng.permutation(M)]

    # 1) Horizontal flip with symmetric COCO joint swap.
    if rng.random() < p_flip:
        x[CH_X] = 1.0 - x[CH_X]
        x[CH_VX] = -x[CH_VX]
        x = x[:, :, FLIP_PERM, :]

    # 2) Rotation in pixel space (aspect-corrected) around center 0.5.
    if rng.random() < p_rotate:
        ang = math.radians(float(rng.uniform(-max_angle_deg, max_angle_deg)))
        c, s = math.cos(ang), math.sin(ang)
        px = (x[CH_X] - 0.5) * eff_aspect
        py = x[CH_Y] - 0.5
        rx = c * px - s * py
        ry = s * px + c * py
        x[CH_X] = rx / eff_aspect + 0.5
        x[CH_Y] = ry + 0.5
        vx = x[CH_VX] * eff_aspect
        vy = x[CH_VY]
        x[CH_VX] = (c * vx - s * vy) / eff_aspect
        x[CH_VY] = s * vx + c * vy

    # 3) Random scale + translation (crop-like framing jitter).
    if rng.random() < p_crop:
        sc = float(rng.uniform(*scale_range))
        tx = float(rng.uniform(-shift_range, shift_range))
        ty = float(rng.uniform(-shift_range, shift_range))
        x[CH_X] = (x[CH_X] - 0.5) * sc + 0.5 + tx
        x[CH_Y] = (x[CH_Y] - 0.5) * sc + 0.5 + ty
        x[CH_VX] *= sc
        x[CH_VY] *= sc
        outside = (x[CH_X] < 0.0) | (x[CH_X] > 1.0) | (x[CH_Y] < 0.0) | (x[CH_Y] > 1.0)
        x[CH_VALID] *= (~outside).astype(np.float32)

    # 4) Coordinate jitter on valid joints (must not move zero-padded slots).
    valid = x[CH_VALID] > 0.5
    if jitter_std > 0:
        x[CH_X] += rng.normal(0.0, jitter_std, size=(T, V, M)).astype(np.float32) * valid
        x[CH_Y] += rng.normal(0.0, jitter_std, size=(T, V, M)).astype(np.float32) * valid

    # 5) Keypoint dropout (robustness to occlusion / low-confidence joints).
    if p_kpt_dropout > 0 and rng.random() < p_kpt_dropout:
        drop = (rng.random((T, V, M)) < kpt_dropout_rate) & valid
        x[CH_VALID][drop] = 0.0

    # 6) Optional single-slot dropout (ablation for missing-person robustness).
    if p_slot_dropout > 0 and rng.random() < p_slot_dropout and M >= 2:
        slot = int(rng.integers(0, M))
        x[CH_VALID][:, :, slot] = 0.0

    # 7) Enforce invariants: binary valid mask and ALL other channels zeroed
    #    wherever CH_VALID <= 0.5 (flip/rotate/crop/dropout never leak coords).
    x[CH_VALID] = (x[CH_VALID] > 0.5).astype(np.float32)
    bad = x[CH_VALID] <= 0.5
    for c in range(C):
        if c != CH_VALID:
            x[c][bad] = 0.0

    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def sample_temporal_window(
    buffer: np.ndarray,
    T: int,
    rng: np.random.Generator,
    max_shift: int = 4,
) -> np.ndarray:
    """Sample a ``T``-frame window from a longer ``(C, F, V, M)`` clip buffer."""
    F = buffer.shape[1]
    if F <= T:
        return buffer[:, :T].copy()
    start = int(rng.integers(0, min(max_shift, F - T) + 1))
    return buffer[:, start : start + T].copy()


# --------------------------------------------------------------------------------------
# Visualization / verification
# --------------------------------------------------------------------------------------

def save_strip_plot(
    out_path: Path,
    window: np.ndarray,
    title: str,
    max_frames: int = 8,
) -> None:
    """Draw a grid of skeleton frames for both person slots (normalized coordinates)."""
    if plt is None:
        return
    C, T, V, M = window.shape
    pick = np.linspace(0, T - 1, min(T, max_frames)).round().astype(int)
    fig, axes = plt.subplots(1, len(pick), figsize=(2.2 * len(pick), 2.4), squeeze=False)
    colors = ["tab:green", "tab:orange"]
    for ax, t in zip(axes[0], pick):
        ax.set_xlim(-0.1, 1.1)
        ax.set_ylim(1.1, -0.1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"t={int(t)}", fontsize=8)
        for m in range(M):
            color = colors[m % len(colors)]
            xx, yy, vv = window[CH_X, t, :, m], window[CH_Y, t, :, m], window[CH_VALID, t, :, m]
            for a, b in COCO_SKELETON:
                if vv[a] > 0.5 and vv[b] > 0.5:
                    ax.plot([xx[a], xx[b]], [yy[a], yy[b]], color=color, lw=1.5, alpha=0.85)
            ax.scatter(xx[vv > 0.5], yy[vv > 0.5], s=8, color=color)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def save_frame_overlay(
    out_path: Path,
    video_path: Path,
    source_frame: int,
    kpts_px: np.ndarray,
    kvalid: Optional[np.ndarray] = None,
    frame_idx: int = 0,
) -> bool:
    """Overlay raw pixel-coordinate skeletons on the matching source video frame.

    Uses the Phase 3 raw ``selected_keypoints`` (pixels) so overlays remain
    accurate regardless of the feature-space normalization used for training.
    """
    if not video_path.is_file():
        return False
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(source_frame)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return False
    h, w = frame.shape[:2]
    colors = [(0, 220, 0), (0, 140, 255)]
    k_w = kpts_px[frame_idx] if kpts_px.ndim == 4 else kpts_px
    v_w = kvalid[frame_idx] if (kvalid is not None and kvalid.ndim == 3) else kvalid
    M = k_w.shape[0]
    for m in range(M):
        color = colors[m % len(colors)]
        xx = k_w[m, :, 0]
        yy = k_w[m, :, 1]
        vv = v_w[m] if v_w is not None else (k_w[m, :, 2] >= 0.25)
        for a, b in COCO_SKELETON:
            if vv[a] and vv[b]:
                cv2.line(frame, (int(xx[a]), int(yy[a])), (int(xx[b]), int(yy[b])), color, 2)
        for j in np.nonzero(vv)[0]:
            cv2.circle(frame, (int(xx[j]), int(yy[j])), 3, color, -1)
    cv2.putText(frame, f"src_frame={source_frame}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(out_path), frame))


# --------------------------------------------------------------------------------------
# Preprocessing driver
# --------------------------------------------------------------------------------------

def resolve_tracks(input_path: Path) -> List[Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")
    if input_path.is_file():
        return [input_path]
    tracks_dir = input_path / "tracks" if (input_path / "tracks").is_dir() else input_path
    return sorted(tracks_dir.rglob("*.npz"))


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Phase 4: skeleton window preprocessing -> (N, C, T, V, M).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--input", default="tracked_outputs/yolov8n-pose",
                    help="Phase 3 output dir (tracks/ subdir) or a directory/file of tracked .npz files.")
    ap.add_argument("--output", default="phase4_windows", help="Output root for windows and reports.")
    ap.add_argument("--video-root", default="dataset", help="Dataset root for overlay verification frames.")
    ap.add_argument("--T", type=int, default=32, help="Temporal window length (sampled frames).")
    ap.add_argument("--target-fps", type=float, default=15.0,
                    help="FPS-aware resampling target (0 = no resampling; ignores video fps differences).")
    ap.add_argument("--sample-stride", type=int, default=0,
                    help="Override FPS-aware resampling with a fixed dense-frame stride (0 = use --target-fps).")
    ap.add_argument("--train-hop", type=int, default=8,
                    help="Window hop for train (0 = auto T//2; 8 gives 2 windows per 5s clip).")
    ap.add_argument("--eval-hop", type=int, default=6,
                    help="Window hop for val/test (0 = auto T; 6 gives 3 windows per 5s clip).")
    ap.add_argument("--max-windows-per-clip", type=int, default=8,
                    help="Cap windows from long clips by even spacing (0 = no cap).")
    ap.add_argument("--zero-person-weight", type=float, default=0.5,
                    help="Loss weight for windows with zero selected persons (Phase 5 can use it).")
    ap.add_argument("--include-train-ineligible", action="store_true",
                    help="Keep train clips flagged train_eligible=False (0p) in training (excluded by default).")
    ap.add_argument("--include-bones", action="store_true", help="Add bone (dx, dy) channels (+2, ablation).")
    ap.add_argument("--include-proximity", action="store_true",
                    help="Add inter-person hip distance & bbox IoU channels (+2, ablation).")
    ap.add_argument("--spatial-norm", choices=("centered", "raw"), default="centered",
                    help="Torso-centered aspect-preserving coords (centered) or raw (x/W, y/H).")
    ap.add_argument("--velocity-clip", type=float, default=0.5, help="Clamp per-frame velocity magnitude.")
    ap.add_argument("--dtype", choices=("float16", "float32"), default="float32",
                    help="Storage dtype for the window memmaps (float32 avoids float16 quantization noise).")
    ap.add_argument("--save-visuals", type=int, default=8,
                    help="Number of sample windows to visualize (0 = skip).")
    ap.add_argument("--verify-augmentations", action="store_true",
                    help="Also render before/after plots for each train augmentation.")
    ap.add_argument("--limit", type=int, default=0, help="Limit number of tracked .npz files (0 = all).")
    ap.add_argument("--exclude-list", default=None,
                    help="Optional text file of rel_path entries (one per line) to exclude (e.g. duplicate leaks).")
    ap.add_argument("--skip-existing", action="store_true", help="Skip regeneration if output memmaps exist.")
    return ap


def validate_args(args: argparse.Namespace) -> None:
    if args.T < 2:
        raise ValueError("--T must be >= 2.")
    if args.sample_stride < 0:
        raise ValueError("--sample-stride must be >= 0 (0 = FPS-aware).")
    if args.target_fps < 0:
        raise ValueError("--target-fps must be >= 0.")
    if args.target_fps == 0 and args.sample_stride == 0:
        raise ValueError("Set --target-fps > 0 or --sample-stride > 0.")
    if args.train_hop < 0 or args.eval_hop < 0:
        raise ValueError("Hop values must be >= 0.")
    if args.max_windows_per_clip < 0:
        raise ValueError("--max-windows-per-clip must be >= 0.")
    if not (0.0 <= args.zero_person_weight <= 1.0):
        raise ValueError("--zero-person-weight must be in [0, 1].")
    if args.save_visuals < 0:
        raise ValueError("--save-visuals must be >= 0.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    t_start = time.perf_counter()
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    try:
        validate_args(args)
        tracks = resolve_tracks(Path(args.input))
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.limit > 0:
        tracks = tracks[: args.limit]
    if not tracks:
        print(f"No Phase 3 tracked .npz files found under '{args.input}'.", file=sys.stderr)
        return 1

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    train_hop = args.train_hop if args.train_hop > 0 else args.T // 2
    eval_hop = args.eval_hop if args.eval_hop > 0 else args.T
    C = BASE_CHANNELS + (2 if args.include_bones else 0) + (2 if args.include_proximity else 0)
    storage_dtype = np.float16 if args.dtype == "float16" else np.float32

    # Pass 1: derive exact window counts from tracking_summary.csv (no NPZ decompression).
    summary_path = Path(args.input) / "tracking_summary.csv"
    if not summary_path.is_file():
        summary_path = Path(args.input).parent / "tracking_summary.csv"
    if not summary_path.is_file():
        print(f"Error: tracking_summary.csv not found next to '{args.input}'.", file=sys.stderr)
        return 2
    exclude_paths = set()
    if args.exclude_list:
        excl_file = Path(args.exclude_list)
        if not excl_file.is_file():
            print(f"Error: --exclude-list file not found: {excl_file}", file=sys.stderr)
            return 2
        for line in excl_file.read_text(encoding="utf-8").splitlines():
            clean = line.split("#", 1)[0].strip().replace("\\", "/").lower()
            if clean:
                exclude_paths.add(clean)
        print(f"Loaded {len(exclude_paths)} excluded rel_path entries from {excl_file}")

    rows_by_path: Dict[str, Dict] = {}
    with summary_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("status") == "saved":
                rel = Path(row["rel_path"]).as_posix()
                rows_by_path[rel] = row
                rows_by_path[Path(rel).with_suffix("").as_posix()] = row
                rows_by_path[rel.lower()] = row
                rows_by_path[Path(rel).with_suffix("").as_posix().lower()] = row

    tracks_root = Path(args.input)
    tracks_root = tracks_root / "tracks" if (tracks_root / "tracks").is_dir() else tracks_root
    split_counts: Counter = Counter()
    skipped_extra = 0
    skipped_excluded = 0
    tasks: List[Dict] = []
    for npz_path in tracks:
        stem = npz_path.stem
        # Match the full relative path first: stems like Fight0001 repeat across splits.
        candidates: List[str] = []
        try:
            rel_noext = npz_path.relative_to(tracks_root).with_suffix("").as_posix()
            candidates.extend([rel_noext, rel_noext + ".mp4", rel_noext.lower(), (rel_noext + ".mp4").lower()])
        except ValueError:
            pass
        candidates.extend(stem + ext for ext in (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ""))
        meta_row = next((rows_by_path[c] for c in candidates if c in rows_by_path), None)
        if meta_row is None:
            # Fallback: derive split from parent folders.
            parts = npz_path.parts
            split = next((p.lower() for p in parts if p.lower() in ("train", "val", "test")), "unknown")
            class_label = next((p for p in parts if p.lower() in ("fight", "nonfight")), "unknown")
            meta_row = {"split": split, "class_label": class_label, "sampled_frames": "0",
                        "rel_path": stem, "group": "", "person_regime": "",
                        "train_eligible": "", "eval_eligible": "", "fallback_prediction": ""}
        rel_norm = str(meta_row.get("rel_path", "")).replace("\\", "/").lower()
        if rel_norm in exclude_paths:
            skipped_excluded += 1
            continue
        split = str(meta_row.get("split") or split_from_group(str(meta_row.get("group", "")))).lower()
        if split not in ("train", "val", "test"):
            skipped_extra += 1
            continue
        # Enforce train_eligible (0p) policy consistently: clips flagged
        # train_eligible=False are excluded from training windows by default.
        eligible_raw = str(meta_row.get("train_eligible", "")).strip().lower()
        if split == "train" and not args.include_train_ineligible and eligible_raw == "false":
            continue
        F = int(float(meta_row.get("sampled_frames") or 0))
        fps = float(meta_row.get("fps") or 0.0)
        num_sampled = estimate_num_sampled(
            int(float(meta_row.get("total_frames") or F)), F, fps,
            args.target_fps, args.sample_stride,
        )
        hop = train_hop if split == "train" else eval_hop
        starts, padded = window_starts(num_sampled, args.T, hop, args.max_windows_per_clip)
        split_counts[split] += len(starts)
        tasks.append({
            "npz": npz_path, "split": split, "row": meta_row,
            "starts": starts, "padded": padded, "num_sampled": num_sampled,
            "hop": hop,
        })

    if skipped_extra or skipped_excluded:
        print(f"Skipped clips -> non-split/external={skipped_extra}, exclude_list={skipped_excluded}")

    splits = ["train", "val", "test"]
    memmaps: Dict[str, np.ndarray] = {}
    label_maps: Dict[str, np.ndarray] = {}
    shapes: Dict[str, List[int]] = {}
    for split in splits:
        n = split_counts.get(split, 0)
        w_path = out_root / "windows" / f"{split}.npy"
        l_path = out_root / "windows" / f"{split}_labels.npy"
        if args.skip_existing and w_path.is_file() and l_path.is_file():
            existing = np.load(w_path, mmap_mode="r")
            expected = (n, C, args.T, 17, 2)
            shape_ok = existing.shape == expected
            existing_shape = list(existing.shape)
            del existing
            if shape_ok:
                print(f"Reusing existing {split} windows: {w_path}")
                shapes[split] = existing_shape
                continue
            print(f"Warning: existing {split} shape {existing_shape} != expected {expected}; regenerating.",
                  file=sys.stderr)
        (out_root / "windows").mkdir(parents=True, exist_ok=True)
        memmaps[split] = np.lib.format.open_memmap(
            w_path, mode="w+", dtype=storage_dtype, shape=(n, C, args.T, 17, 2))
        label_maps[split] = np.lib.format.open_memmap(
            l_path, mode="w+", dtype=np.int64, shape=(n,))
        shapes[split] = [n, C, args.T, 17, 2]

    meta_rows: Dict[str, List[Dict]] = {s: [] for s in splits}
    split_stats: Dict[str, Dict] = {s: {"windows": 0, "clips": 0, "fight_windows": 0,
                                        "zero_person_windows": 0, "padded_windows": 0,
                                        "sum_valid_joint_frac": 0.0, "sum_person_mask_frac": 0.0,
                                        "sum_mean_kpt_conf": 0.0, "x_min": 1e9, "x_max": -1e9,
                                        "y_min": 1e9, "y_max": -1e9, "nonfinite": 0}
                                    for s in splits}
    visual_candidates: List[Dict] = []
    errors: List[str] = []
    cursors: Dict[str, int] = {s: 0 for s in splits}

    skipped_existing = {s for s in splits if s not in memmaps}
    for task in tqdm(tasks, desc="phase4 windows", unit="clip"):
        split = task["split"]
        if split in skipped_existing:
            continue
        try:
            with np.load(task["npz"], allow_pickle=False) as data:
                F = int(scalar(data, "sampled_frames", 0) or data["person_mask"].shape[0])
                sidx_all = data["sampled_frame_indices"]
                fps = float(scalar(data, "fps", 0.0) or 0.0)
                idxs = resolve_target_indices(sidx_all, fps, args.target_fps, args.sample_stride)
                sel_k = data["selected_keypoints_processed" if "selected_keypoints_processed" in data.files
                             else "selected_keypoints"][idxs].astype(np.float32, copy=False)
                raw_k = data["selected_keypoints"][idxs].astype(np.float32, copy=False)
                sel_v = data["selected_keypoint_valid"][idxs]
                pm = data["person_mask"][idxs]
                sel_s = data["selected_scores"][idxs].astype(np.float32, copy=False)
                sel_b = data["selected_bboxes"][idxs].astype(np.float32, copy=False)
                slot_ids = data["slot_track_ids"][idxs].astype(np.int32, copy=False)
                sidx = sidx_all[idxs]
                width = int(scalar(data, "width", 640) or 640)
                height = int(scalar(data, "height", 360) or 360)
                rel_path = str(scalar(data, "rel_path", task["row"]["rel_path"]))
                group = str(scalar(data, "group", task["row"].get("group", "")))
                class_label = str(scalar(data, "class_label", task["row"].get("class_label", "unknown")))
                regime = str(scalar(data, "person_regime", task["row"].get("person_regime", "")))
                train_eligible = bool(scalar(data, "train_eligible", False))
                eval_eligible = bool(scalar(data, "eval_eligible", False))
                fallback = str(scalar(data, "fallback_prediction", ""))
                label = label_from_class(class_label)
                clip_duration = float(scalar(data, "total_frames", 0) or 0) / max(fps, 1e-3)
                interp_mask = (data["interpolated_mask"][idxs] if "interpolated_mask" in data.files
                               else np.zeros((len(idxs), pm.shape[1]), dtype=bool))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{task['npz']}: {type(exc).__name__}: {exc}")
            continue

        starts = task["starts"]
        for wi, start in enumerate(starts):
            end = start + args.T
            if end <= sel_k.shape[0]:
                k_w = sel_k[start:end]
                v_w = sel_v[start:end]
                pm_w = pm[start:end]
                s_w = sel_s[start:end]
                b_w = sel_b[start:end]
                id_w = slot_ids[start:end]
                raw_w = raw_k[start:end]
                im_w = interp_mask[start:end]
                padded = False
            else:
                pad = end - sel_k.shape[0]
                k_w = np.concatenate([sel_k[start:], np.repeat(sel_k[-1:], pad, axis=0)], axis=0)
                v_w = np.concatenate([sel_v[start:], np.zeros((pad,) + sel_v.shape[1:], dtype=sel_v.dtype)], axis=0)
                pm_w = np.concatenate([pm[start:], np.zeros((pad,) + pm.shape[1:], dtype=pm.dtype)], axis=0)
                s_w = np.concatenate([sel_s[start:], np.zeros((pad,) + sel_s.shape[1:], dtype=sel_s.dtype)], axis=0)
                b_w = np.concatenate([sel_b[start:], np.zeros((pad,) + sel_b.shape[1:], dtype=sel_b.dtype)], axis=0)
                id_w = np.concatenate([slot_ids[start:], np.full((pad,) + slot_ids.shape[1:], -1, dtype=slot_ids.dtype)], axis=0)
                raw_w = np.concatenate([raw_k[start:], np.repeat(raw_k[-1:], pad, axis=0)], axis=0)
                im_w = np.concatenate([interp_mask[start:], np.zeros((pad,), dtype=interp_mask.dtype)], axis=0)
                padded = True

            feat, fstats = build_features(
                k_w, v_w, pm_w, s_w, b_w, width, height,
                slot_track_ids=id_w,
                include_bones=args.include_bones,
                include_proximity=args.include_proximity,
                velocity_clip=args.velocity_clip,
                spatial_norm=args.spatial_norm,
            )
            pos = cursors[split]
            if pos >= memmaps[split].shape[0]:
                break
            memmaps[split][pos] = feat.astype(storage_dtype, copy=False)
            label_maps[split][pos] = label
            zero_person = fstats["person_mask_frac"] == 0.0
            src_start = int(sidx[min(start, len(sidx) - 1)]) if len(sidx) else start * args.sample_stride
            meta_rows[split].append({
                "split": split,
                "rel_path": rel_path,
                "group": group,
                "class_label": class_label,
                "person_regime": regime,
                "train_eligible": train_eligible,
                "eval_eligible": eval_eligible,
                "fallback_prediction": fallback,
                "window_start": start,
                "source_frame_start": src_start,
                "window_idx_in_clip": wi,
                "num_windows_in_clip": len(starts),
                "padded": padded,
                "window_weight": args.zero_person_weight if zero_person else 1.0,
                "valid_joint_frac": round(fstats["valid_joint_frac"], 5),
                "person_mask_frac": round(fstats["person_mask_frac"], 5),
                "mean_kpt_conf": round(fstats["mean_kpt_conf"], 5),
                "aspect": round(width / max(1.0, float(height)), 5),
                "clip_duration_sec": round(clip_duration, 3),
                "source_dataset": ("UBI-Fights" if ("ubi-fight/" in str(rel_path).lower()
                                                    or Path(rel_path).stem.startswith(("F_", "N_")))
                                   else "RWF-2000"),
                "interp_frame_frac": round(float(im_w.mean()), 5),
            })
            st = split_stats[split]
            st["windows"] += 1
            st["fight_windows"] += label
            st["zero_person_windows"] += int(zero_person)
            st["padded_windows"] += int(padded)
            st["sum_valid_joint_frac"] += fstats["valid_joint_frac"]
            st["sum_person_mask_frac"] += fstats["person_mask_frac"]
            st["sum_mean_kpt_conf"] += fstats["mean_kpt_conf"]
            st["x_min"] = min(st["x_min"], float(feat[CH_X].min()))
            st["x_max"] = max(st["x_max"], float(feat[CH_X].max()))
            st["y_min"] = min(st["y_min"], float(feat[CH_Y].min()))
            st["y_max"] = max(st["y_max"], float(feat[CH_Y].max()))
            st["nonfinite"] += int(np.count_nonzero(~np.isfinite(feat)))
            cursors[split] += 1

            if args.save_visuals > 0 and wi == 0:
                visual_candidates.append({
                    "split": split, "rel_path": rel_path, "class_label": class_label,
                    "regime": regime, "source_frame_start": src_start,
                    "window": feat.astype(np.float32, copy=True),
                    "kpts_px": raw_w.astype(np.float32, copy=True),
                    "kvalid": v_w.copy(),
                    "aspect": width / max(1.0, float(height)),
                })
        split_stats[split]["clips"] += 1

    for split in splits:
        if split not in memmaps:
            continue
        n = cursors[split]
        memmaps[split].flush()
        label_maps[split].flush()
        if memmaps[split].shape[0] > n:
            # Copy first, then close the memmap handles before overwriting
            # the .npy files (Windows locks files with open memmaps).
            trimmed = memmaps[split][:n].copy()
            trimmed_labels = label_maps[split][:n].copy()
            shapes[split] = list(trimmed.shape)
            del memmaps[split], label_maps[split]
            gc.collect()
            np.save(out_root / "windows" / f"{split}.npy", trimmed)
            np.save(out_root / "windows" / f"{split}_labels.npy", trimmed_labels)
        meta_path = out_root / "windows" / f"{split}_meta.csv"
        with meta_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES)
            writer.writeheader()
            writer.writerows(meta_rows[split])

    # Visual verification: stratified across class, regime, split.
    visuals: List[str] = []
    if args.save_visuals > 0 and visual_candidates:
        viz_root = out_root / "visual_checks"
        rng = np.random.default_rng(42)
        buckets: Dict[Tuple[str, str], List[Dict]] = {}
        for c in visual_candidates:
            buckets.setdefault((c["split"], c["regime"]), []).append(c)
        chosen: List[Dict] = []
        keys = sorted(buckets.keys())
        for i in range(args.save_visuals):
            key = keys[i % len(keys)]
            pool = buckets[key]
            chosen.append(pool[int(rng.integers(0, len(pool)))])
        for i, c in enumerate(chosen):
            tag = f"{i:02d}_{c['split']}_{c['class_label']}_{c['regime']}"
            strip = viz_root / f"{tag}_strip.png"
            save_strip_plot(strip, c["window"], f"{tag} (T={args.T}, C={C}, M=2)")
            visuals.append(str(strip))
            video_path = Path(args.video_root) / c["rel_path"]
            overlay = viz_root / f"{tag}_overlay.jpg"
            if save_frame_overlay(overlay, video_path, c["source_frame_start"],
                                  c["kpts_px"], c["kvalid"]):
                visuals.append(str(overlay))
        if args.verify_augmentations:
            aug_src = next((c for c in chosen if c["regime"] == "ge2p"),
                           next((c for c in chosen if c["regime"] != "0p"), chosen[0]))
            sample = aug_src["window"]
            centered = args.spatial_norm == "centered"
            aug_cfgs = [
                ("flip", dict(p_flip=1.0, p_rotate=0.0, p_crop=0.0, jitter_std=0.0)),
                ("rotate_crop_jitter", dict(p_flip=0.0, p_rotate=1.0, max_angle_deg=15.0,
                                            p_crop=1.0, jitter_std=0.005)),
                ("kpt_dropout", dict(p_flip=0.0, p_rotate=0.0, p_crop=0.0, jitter_std=0.0,
                                     p_kpt_dropout=1.0, kpt_dropout_rate=0.15)),
                ("slot_swap", dict(p_flip=0.0, p_rotate=0.0, p_crop=0.0, jitter_std=0.0,
                                   p_slot_swap=1.0)),
            ]
            for name, cfg in aug_cfgs:
                aug = augment_window(sample, rng, aspect=aug_src["aspect"],
                                     centered=centered, **cfg)
                aug = recompute_aux_channels(
                    aug, include_bones=args.include_bones, include_proximity=args.include_proximity)
                p = viz_root / f"aug_{name}.png"
                save_strip_plot(p, aug, f"augmentation: {name}")
                visuals.append(str(p))

    channel_names = ["x_norm", "y_norm", "conf", "valid", "vx", "vy"]
    if args.include_bones:
        channel_names += ["bone_dx", "bone_dy"]
    if args.include_proximity:
        channel_names += ["hip_dist", "bbox_iou"]

    report = {
        "phase": 4,
        "checklist_phase4": {
            "26_skeleton_format": f"COCO-17 (V=17), {len(COCO_SKELETON)} physical edges: {list(COCO_SKELETON)}",
            "27_temporal_window": f"T={args.T}, target_fps={args.target_fps}, "
                                  f"sample_stride={args.sample_stride}, "
                                  f"train_hop={train_hop}, eval_hop={eval_hop}, "
                                  f"max_windows_per_clip={args.max_windows_per_clip}",
            "28_normalization": f"{args.spatial_norm}: torso-centered aspect-preserving (1/max(W,H)) "
                                "or raw (x/W, y/H); invalid joints/persons zeroed",
            "29_channels": f"C={C}: {channel_names}",
            "30_augmentation": "train-only augment_window(): slot swap, flip, rotation, "
                               "random crop/scale/shift, jitter, keypoint dropout, "
                               "temporal jitter (call from Phase 5 DataLoader)",
            "31_dataset_format": f"(N, C={C}, T={args.T}, V=17, M=2), dtype={args.dtype}, "
                                 "memmap .npy per split + labels + metadata, visualized",
        },
        "config": {
            "T": args.T, "target_fps": args.target_fps, "sample_stride": args.sample_stride,
            "train_hop": train_hop, "eval_hop": eval_hop,
            "max_windows_per_clip": args.max_windows_per_clip,
            "C": C, "channels": channel_names, "dtype": args.dtype,
            "zero_person_weight": args.zero_person_weight,
            "spatial_norm": args.spatial_norm,
            "train_policy": ("all train clips; 0-person windows downweighted" if args.include_train_ineligible
                             else "exclude train_eligible=False (0p) clips from training"),
            "include_bones": args.include_bones, "include_proximity": args.include_proximity,
        },
        "counts_by_split": {
            s: {
                **{k: v for k, v in st.items() if k not in ("sum_valid_joint_frac", "sum_person_mask_frac", "sum_mean_kpt_conf", "x_min", "x_max", "y_min", "y_max")},
                "mean_valid_joint_frac": round(st["sum_valid_joint_frac"] / max(1, st["windows"]), 5),
                "mean_person_mask_frac": round(st["sum_person_mask_frac"] / max(1, st["windows"]), 5),
                "mean_kpt_conf": round(st["sum_mean_kpt_conf"] / max(1, st["windows"]), 5),
                "x_range": [round(st["x_min"], 4), round(st["x_max"], 4)] if st["windows"] else [],
                "y_range": [round(st["y_min"], 4), round(st["y_max"], 4)] if st["windows"] else [],
            }
            for s, st in split_stats.items()
        },
        "errors": errors[:50],
        "error_count": len(errors),
        "visual_checks": visuals,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
            "opencv": cv2.__version__,
        },
    }
    report_path = out_root / "preprocess_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    manifest = {
        "script": "skeleton_preprocessor.py",
        "args": vars(args),
        "shape_per_split": shapes,
        "skipped_external": skipped_extra,
        "skipped_excluded": skipped_excluded,
        "elapsed_sec": report["elapsed_sec"],
        "report": str(report_path),
    }
    with (out_root / "run_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\nPhase 4 done in {report['elapsed_sec']:.1f}s | shape=(N, {C}, {args.T}, 17, 2)")
    for s in splits:
        st = report["counts_by_split"][s]
        print(f"  {s:5s}: windows={st['windows']:6d} clips={st['clips']:5d} "
              f"fight={st['fight_windows']:6d} 0p={st['zero_person_windows']:5d} "
              f"padded={st['padded_windows']} valid_kpt={st['mean_valid_joint_frac']:.3f}")
    print(f"  Report: {report_path} | errors={len(errors)}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

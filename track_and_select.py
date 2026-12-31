"""Phase 3 tracking and person selection following ``Project Progress Checklist.txt``.

Builds directly on the Phase 2 CSR ``.npz`` files written by ``pose_extractor.py``
(no YOLO re-inference and no raw video pixels are required).

Checklist coverage (Phase 3):
  1. Tracker & ID consistency: offline ByteTrack (``ultralytics`` ``BYTETracker``)
     fed with the Phase 2 ``bboxes``/``scores`` frame by frame. Every tracker
     output is mapped back to the original detection index (tracker ``idx``
     verified with IoU >= 0.5, optimal Hungarian IoU matching as fallback), so
     raw keypoints are carried over untouched. ``--tune-val`` compares tracker
     presets on a ``val/Fight`` subset (never ``test``) and freezes the best one.
     ``--save-visuals`` renders skeleton + track-ID + slot overlays for review.
  2. ID-switch frequency: no MOT ground truth exists, so per-video stability
     metrics are reported (track churn, ID birth rate, short-gap re-entry,
     spatial swaps, sudden jumps, track-length distribution) and summed into a
     ``proxy_id_switches`` count / rate per 100 active frames, aggregated
     overall / by split group / by class.
  3. Max persons ``M`` (default 2) with fight-aware selection (Option B):
     duration + motion energy + bbox scale per track, then pairwise
     co-occurrence + proximity for the pair. ``--selection length_area`` is the
     simple top-N baseline for Phase 5 ablations.
  4. 0/1-person handling: each clip gets ``person_regime`` in ``0p``/``1p``/``ge2p``;
     ``train`` 0p clips are flagged ``train_eligible = False``; ``val``/``test``
     clips are never dropped (0p -> ``fallback_prediction = NonFight``).
  5. Variable person counts: fixed-slot dense tensors ``(F, M, 17, 3)`` with
     zero-padding for missing persons and sticky-slot locking for crowds.

Outputs under ``<output>/``:
  - ``tracks/<rel_stem>.npz``      full tracked CSR + fixed-slot dense arrays
  - ``tracking_summary.csv``       per-video metrics
  - ``tracking_report.json``       aggregate report + ``checklist_phase3`` block
  - ``tuning_comparison.json``     tracker preset comparison (``--tune-val``)
  - ``run_manifest.json``          CLI config, tracker params, selection weights
  - ``visual_checks/``             overlay MP4s + contact sheets (``--save-visuals``)

Examples:
  # Tune on val/Fight, freeze the best preset, then process the full dataset
  python track_and_select.py --tune-val --save-visuals
  # Use the adaptive preset directly, M = 3, baseline selection
  python track_and_select.py --tracker-preset adaptive_m080 --max-persons 3 --selection length_area
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm


# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

COCO_SKELETON: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)
LEFT_HIP, RIGHT_HIP = 11, 12
SLOT_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (0, 255, 0), (0, 128, 255), (255, 0, 255), (255, 255, 0), (0, 255, 255), (255, 128, 0),
)

# ByteTrack presets compared by ``--tune-val``.
TRACKER_PRESETS: Dict[str, Dict[str, float]] = {
    # Original ByteTrack paper defaults.
    "bytetrack_default": dict(track_high_thresh=0.50, track_low_thresh=0.10, new_track_thresh=0.60,
                              track_buffer=30, match_thresh=0.80),
    # Adaptive to Phase 2 conf=0.25 detections and fight occlusion.
    "adaptive_m080": dict(track_high_thresh=0.35, track_low_thresh=0.10, new_track_thresh=0.45,
                          track_buffer=60, match_thresh=0.80),
    "adaptive_m085": dict(track_high_thresh=0.35, track_low_thresh=0.10, new_track_thresh=0.45,
                          track_buffer=60, match_thresh=0.85),
}

# Option B (fight-aware) weights.
W_IND = {"duration": 0.40, "motion": 0.45, "scale": 0.15}
W_PAIR = {"individual": 0.45, "cooccurrence": 0.20, "proximity": 0.35}
W_LENGTH_AREA = {"duration": 0.70, "scale": 0.30}
PAIR_TOPK = 10
PROXIMITY_SIGMA = 2.0
MOTION_STEP_CLIP = 1.0  # per-step motion (in bbox heights) clipped to damp ID-switch spikes

MAPPING_IOU = 0.50      # Hungarian fallback threshold (Kalman box vs detection box)
IDX_SANITY_IOU = 0.30   # ByteTrack's own detection index is trusted if IoU >= this (Kalman lag on fast motion)
REENTRY_IOU = 0.30
REENTRY_HIP_FRAC = 0.15
SWAP_RATIO = 0.60
SWAP_MIN_MOTION = 0.10  # combined self-motion must exceed 0.1 x mean bbox height
JUMP_FRAC = 0.50

SUMMARY_FIELDNAMES = [
    "rel_path", "group", "split", "class_label", "status", "error",
    "fps", "width", "height", "total_frames", "sampled_frames",
    "frames_ge1", "frames_ge2", "det_rate_ge1", "det_rate_ge2",
    "max_persons_detected", "mean_persons_detected",
    "total_detections", "tracked_detections", "track_coverage", "active_frames",
    "unique_track_ids", "churn_ratio", "id_birth_rate",
    "short_gap_reentries", "spatial_swaps", "sudden_jumps", "frames_interpolated",
    "proxy_id_switches", "proxy_id_switch_rate",
    "track_len_mean", "track_len_p10", "track_len_p50", "track_len_p90", "track_len_max",
    "track_len_ratio_mean", "track_len_ratio_p50", "track_len_ratio_max",
    "mapping_outputs", "mapping_idx_agree_rate", "mapping_fallback", "mapping_unmatched", "mapping_mean_iou",
    "num_candidates", "num_tracks_gt_m", "primary_track_ids", "primary_scores",
    "slot_handovers", "frames_selected_0", "frames_selected_1", "frames_selected_ge2", "slot_fill_rate",
    "person_regime", "train_eligible", "eval_eligible", "has_valid_pose", "fallback_prediction",
    "elapsed_sec", "output_npz",
]


# --------------------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------------------

def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between xyxy boxes ``a`` (N, 4) and ``b`` (K, 4)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def split_from_group(group: str) -> str:
    return group.replace("\\", "/").split("/")[0].lower() if group else ""


def scalar(data, key, default=None):
    if key not in data.files:
        return default
    v = data[key]
    return v.item() if getattr(v, "ndim", 1) == 0 else v


def pct(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q)) if len(values) else 0.0


def r(x: float, n: int = 5) -> float:
    return round(float(x), n)


# --------------------------------------------------------------------------------------
# Offline ByteTrack
# --------------------------------------------------------------------------------------

class _Detections:
    """Minimal NumPy ``Boxes``-like object accepted by ``BYTETracker.update``."""

    __slots__ = ("xyxy", "conf", "cls", "xywh")

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.zeros_like(self.conf)
        xywh = np.empty_like(self.xyxy)
        xywh[:, 0] = (self.xyxy[:, 0] + self.xyxy[:, 2]) * 0.5
        xywh[:, 1] = (self.xyxy[:, 1] + self.xyxy[:, 3]) * 0.5
        xywh[:, 2] = self.xyxy[:, 2] - self.xyxy[:, 0]
        xywh[:, 3] = self.xyxy[:, 3] - self.xyxy[:, 1]
        self.xywh = xywh

    def __len__(self) -> int:
        return int(self.conf.shape[0])

    def __getitem__(self, mask) -> "_Detections":
        return _Detections(self.xyxy[mask], self.conf[mask])


def effective_buffer(track_buffer: int, fps: float) -> int:
    """Scale the lost-track buffer by fps/30 as in the original ByteTrack implementation."""
    scale = (fps / 30.0) if fps and fps > 0 else 1.0
    return max(1, int(round(track_buffer * scale)))


def run_bytetrack(
    bboxes: np.ndarray,
    scores: np.ndarray,
    offsets: np.ndarray,
    cfg: Dict[str, float],
    fps: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Run ByteTrack over all sampled frames and map every output back to a detection index."""
    from ultralytics.trackers.byte_tracker import BYTETracker

    args = SimpleNamespace(
        track_high_thresh=float(cfg["track_high_thresh"]),
        track_low_thresh=float(cfg["track_low_thresh"]),
        new_track_thresh=float(cfg["new_track_thresh"]),
        track_buffer=effective_buffer(int(cfg["track_buffer"]), fps),
        match_thresh=float(cfg["match_thresh"]),
        fuse_score=True,
    )
    tracker = BYTETracker(args)

    n_det = int(scores.shape[0])
    track_ids = np.full((n_det,), -1, dtype=np.int32)
    n_out = n_agree = n_fallback = n_unmatched = 0
    iou_sum = 0.0
    empty = _Detections(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))

    num_frames = int(offsets.shape[0]) - 1
    for f in range(num_frames):
        s, e = int(offsets[f]), int(offsets[f + 1])
        dets = _Detections(bboxes[s:e], scores[s:e]) if e > s else empty
        out = tracker.update(dets)
        if e == s or out is None or len(out) == 0:
            continue
        out = np.asarray(out, dtype=np.float64).reshape(-1, 8)
        n_out += out.shape[0]
        det_boxes = bboxes[s:e]
        ious = iou_matrix(out[:, :4], det_boxes)
        used = np.zeros((e - s,), dtype=bool)
        pending: List[int] = []
        for k in range(out.shape[0]):
            j = int(round(out[k, 7]))
            if 0 <= j < e - s and not used[j] and ious[k, j] >= IDX_SANITY_IOU:
                track_ids[s + j] = int(out[k, 4])
                used[j] = True
                n_agree += 1
                iou_sum += ious[k, j]
            else:
                pending.append(k)
        if pending:
            free = np.flatnonzero(~used)
            if free.size:
                sub = ious[np.ix_(pending, free)]
                rows, cols = linear_sum_assignment(-sub)
                matched = 0
                for a, b in zip(rows, cols):
                    if sub[a, b] >= MAPPING_IOU:
                        track_ids[s + free[b]] = int(out[pending[a], 4])
                        n_fallback += 1
                        iou_sum += sub[a, b]
                        matched += 1
                n_unmatched += len(pending) - matched
            else:
                n_unmatched += len(pending)

    mapped = n_agree + n_fallback
    stats = {
        "mapping_outputs": n_out,
        "mapping_idx_agree_rate": (n_agree / n_out) if n_out else 1.0,
        "mapping_fallback": n_fallback,
        "mapping_unmatched": n_unmatched,
        "mapping_mean_iou": (iou_sum / mapped) if mapped else 0.0,
        "effective_track_buffer": args.track_buffer,
    }
    return track_ids, stats


# --------------------------------------------------------------------------------------
# Track structures & stability metrics
# --------------------------------------------------------------------------------------

def geometry(bboxes: np.ndarray, kpts: np.ndarray, kvalid: np.ndarray) -> Dict[str, np.ndarray]:
    bb = bboxes.astype(np.float64)
    centers = np.stack([(bb[:, 0] + bb[:, 2]) * 0.5, (bb[:, 1] + bb[:, 3]) * 0.5], axis=1)
    w = np.clip(bb[:, 2] - bb[:, 0], 1e-6, None)
    h = np.clip(bb[:, 3] - bb[:, 1], 1e-6, None)
    if kpts.shape[0]:
        hips = kpts[:, [LEFT_HIP, RIGHT_HIP], :2].astype(np.float64)
        hv = kvalid[:, [LEFT_HIP, RIGHT_HIP]].astype(np.float64)
        cnt = hv.sum(axis=1)
        hipc = (hips * hv[..., None]).sum(axis=1) / np.maximum(cnt, 1)[:, None]
        hipc = np.where(cnt[:, None] > 0, hipc, centers)
    else:
        hipc = centers.copy()
    return {"centers": centers, "hip": hipc, "w": w, "h": h, "diag": np.sqrt(w * w + h * h)}


def build_tracks(track_ids: np.ndarray, frame_of_det: np.ndarray) -> Dict[int, Dict[str, np.ndarray]]:
    idx = np.flatnonzero(track_ids >= 0)
    tracks: Dict[int, Dict[str, np.ndarray]] = {}
    if idx.size == 0:
        return tracks
    order = np.lexsort((frame_of_det[idx], track_ids[idx]))
    idx = idx[order]
    splits = np.flatnonzero(np.diff(track_ids[idx])) + 1
    for chunk in np.split(idx, splits):
        tracks[int(track_ids[chunk[0]])] = {"det": chunk, "pos": frame_of_det[chunk].astype(np.int64)}
    return tracks


def frame_index_structure(track_ids: np.ndarray, frame_of_det: np.ndarray, num_frames: int):
    """Tracked detections sorted by (frame, track_id) plus per-frame start offsets."""
    idx = np.flatnonzero(track_ids >= 0)
    order = np.lexsort((track_ids[idx], frame_of_det[idx]))
    sidx = idx[order]
    fstart = np.searchsorted(frame_of_det[sidx], np.arange(num_frames + 1), side="left")
    return sidx, fstart


def stability_metrics(
    tracks: Dict[int, Dict[str, np.ndarray]],
    track_ids: np.ndarray,
    sidx: np.ndarray,
    fstart: np.ndarray,
    geo: Dict[str, np.ndarray],
    bboxes: np.ndarray,
    sampled_counts: np.ndarray,
    num_frames: int,
    reentry_gap: int,
) -> Dict[str, float]:
    centers, hipc, h, diag = geo["centers"], geo["hip"], geo["h"], geo["diag"]
    per_frame_tracked = np.diff(fstart)
    active = int(np.count_nonzero(per_frame_tracked > 0))
    det_frames = sampled_counts[sampled_counts > 0]
    mean_persons = float(det_frames.mean()) if det_frames.size else 0.0
    unique_ids = len(tracks)

    # Short-gap re-entry (fragmentation proxy).
    starts = sorted((int(t["pos"][0]), tid) for tid, t in tracks.items())
    start_pos = np.asarray([s for s, _ in starts], dtype=np.int64)
    claimed = set()
    reentries = 0
    for tid_a, t_a in sorted(tracks.items(), key=lambda kv: int(kv[1]["pos"][-1])):
        t1 = int(t_a["pos"][-1])
        if t1 >= num_frames - 1:
            continue
        d_a = int(t_a["det"][-1])
        lo = int(np.searchsorted(start_pos, t1 + 1, side="left"))
        hi = int(np.searchsorted(start_pos, t1 + reentry_gap, side="right"))
        best, best_gap = None, None
        for k in range(lo, hi):
            t2, tid_b = starts[k]
            if tid_b == tid_a or tid_b in claimed or int(tracks[tid_b]["pos"][0]) <= int(t_a["pos"][0]):
                continue
            d_b = int(tracks[tid_b]["det"][0])
            iou = float(iou_matrix(bboxes[d_a], bboxes[d_b])[0, 0])
            dist = float(np.linalg.norm(hipc[d_a] - hipc[d_b]))
            if iou >= REENTRY_IOU or dist <= REENTRY_HIP_FRAC * diag[d_a]:
                if best is None or (t2 - t1) < best_gap:
                    best, best_gap = tid_b, t2 - t1
        if best is not None:
            claimed.add(best)
            reentries += 1

    # Sudden jumps on the same ID (vectorised per track).
    jumps = 0
    for t in tracks.values():
        if t["pos"].size < 2:
            continue
        consec = np.diff(t["pos"]) == 1
        c = centers[t["det"]]
        disp = np.linalg.norm(np.diff(c, axis=0), axis=1)
        hm = (h[t["det"][:-1]] + h[t["det"][1:]]) * 0.5
        jumps += int(np.count_nonzero(consec & (disp > JUMP_FRAC * hm)))

    # Spatial swaps between nearby track pairs on consecutive frames.
    swaps = 0
    for f in np.flatnonzero((per_frame_tracked[:-1] >= 2) & (per_frame_tracked[1:] >= 2)):
        a0, a1, b1 = fstart[f], fstart[f + 1], fstart[f + 2]
        da_all, db_all = sidx[a0:a1], sidx[a1:b1]
        common, ia, ib = np.intersect1d(track_ids[da_all], track_ids[db_all], assume_unique=True,
                                        return_indices=True)
        if common.size < 2:
            continue
        da, db = da_all[ia], db_all[ib]
        ca, cb = centers[da], centers[db]
        hm = (h[da][:, None] + h[da][None, :]) * 0.5
        self_d = np.linalg.norm(cb - ca, axis=1)
        cross = np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=2)  # d(A_t, B_t+1)
        dist_t = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=2)
        close = (iou_matrix(bboxes[da], bboxes[da]) > 0) | (dist_t < hm)
        self_sum = self_d[:, None] + self_d[None, :]
        cross_sum = cross + cross.T
        cond = close & (cross_sum < SWAP_RATIO * self_sum) & (self_sum > SWAP_MIN_MOTION * hm)
        swaps += int(np.count_nonzero(np.triu(cond, 1)))

    lengths = np.asarray([t["pos"].size for t in tracks.values()], dtype=np.float64)
    ratio = lengths / max(num_frames, 1)
    proxy = reentries + swaps + jumps
    return {
        "active_frames": active,
        "mean_persons_detected": mean_persons,
        "unique_track_ids": unique_ids,
        "churn_ratio": unique_ids / max(mean_persons, 1e-6) if unique_ids else 0.0,
        "id_birth_rate": 100.0 * unique_ids / active if active else 0.0,
        "short_gap_reentries": reentries,
        "spatial_swaps": swaps,
        "sudden_jumps": jumps,
        "proxy_id_switches": proxy,
        "proxy_id_switch_rate": 100.0 * proxy / active if active else 0.0,
        "track_len_mean": float(lengths.mean()) if lengths.size else 0.0,
        "track_len_p10": pct(lengths, 10),
        "track_len_p50": pct(lengths, 50),
        "track_len_p90": pct(lengths, 90),
        "track_len_max": float(lengths.max()) if lengths.size else 0.0,
        "track_len_ratio_mean": float(ratio.mean()) if ratio.size else 0.0,
        "track_len_ratio_p50": pct(ratio, 50),
        "track_len_ratio_max": float(ratio.max()) if ratio.size else 0.0,
        "_lengths": lengths.astype(np.int64).tolist(),
    }


# --------------------------------------------------------------------------------------
# Person selection (Option B fight-aware / length_area baseline)
# --------------------------------------------------------------------------------------

class Selector:
    def __init__(self, tracks, geo, kpts, kvalid, active, width, height, method, min_track_len):
        self.tracks = tracks
        self.geo = geo
        self.method = method
        self.active = max(active, 1)
        frame_area = float(max(width, 1) * max(height, 1))

        lens = {tid: t["pos"].size for tid, t in tracks.items()}
        long_ids = [tid for tid, n in lens.items() if n >= min_track_len]
        candidates = list(long_ids)
        if len(candidates) < 2:  # keep short tracks only when nothing longer exists
            short = sorted((tid for tid in lens if tid not in long_ids), key=lambda t: -lens[t])
            candidates += short[: max(0, 2 - len(candidates))]
        self.candidates = candidates

        D, E, S = {}, {}, {}
        for tid in candidates:
            t = tracks[tid]
            det = t["det"]
            D[tid] = t["pos"].size / self.active
            S[tid] = float(np.mean(geo["w"][det] * geo["h"][det]) / frame_area)
            if det.size >= 2:
                consec = np.diff(t["pos"]) == 1
                k_prev, k_cur = kpts[det[:-1], :, :2], kpts[det[1:], :, :2]
                v = kvalid[det[:-1]] & kvalid[det[1:]]
                disp = np.linalg.norm(k_cur - k_prev, axis=2)
                cnt = v.sum(axis=1)
                mean_disp = (disp * v).sum(axis=1) / np.maximum(cnt, 1)
                hm = (geo["h"][det[:-1]] + geo["h"][det[1:]]) * 0.5
                step = np.clip(mean_disp / hm, 0, MOTION_STEP_CLIP)
                ok = consec & (cnt > 0)
                E[tid] = float(step[ok].mean()) if np.any(ok) else 0.0
            else:
                E[tid] = 0.0
        e_max = max(E.values(), default=0.0)
        s_max = max(S.values(), default=0.0)
        self.D, self.E, self.S = D, E, S
        self.En = {k: (v / e_max if e_max > 0 else 0.0) for k, v in E.items()}
        self.Sn = {k: (v / s_max if s_max > 0 else 0.0) for k, v in S.items()}
        if method == "fight_aware":
            self.ind = {k: W_IND["duration"] * D[k] + W_IND["motion"] * self.En[k] + W_IND["scale"] * self.Sn[k]
                        for k in candidates}
        else:
            self.ind = {k: W_LENGTH_AREA["duration"] * D[k] + W_LENGTH_AREA["scale"] * self.Sn[k]
                        for k in candidates}
        self._pair_cache: Dict[Tuple[int, int], Tuple[float, float]] = {}

    def pair_stats(self, a: int, b: int) -> Tuple[float, float]:
        key = (a, b) if a < b else (b, a)
        if key in self._pair_cache:
            return self._pair_cache[key]
        ta, tb = self.tracks[a], self.tracks[b]
        _, ia, ib = np.intersect1d(ta["pos"], tb["pos"], assume_unique=True, return_indices=True)
        if ia.size == 0:
            res = (0.0, 0.0)
        else:
            da, db = ta["det"][ia], tb["det"][ib]
            d = np.linalg.norm(self.geo["centers"][da] - self.geo["centers"][db], axis=1)
            hbar = (self.geo["h"][da] + self.geo["h"][db]) * 0.5
            res = (ia.size / self.active, float(np.mean(np.exp(-d / (PROXIMITY_SIGMA * hbar)))))
        self._pair_cache[key] = res
        return res

    def pair_score(self, a: int, b: int) -> float:
        o, p = self.pair_stats(a, b)
        return (W_PAIR["individual"] * (self.ind[a] + self.ind[b]) * 0.5
                + W_PAIR["cooccurrence"] * o + W_PAIR["proximity"] * p)

    def select(self, m: int) -> List[int]:
        ranked = sorted(self.candidates, key=lambda t: -self.ind[t])
        if m <= 0 or not ranked:
            return []
        if self.method != "fight_aware" or m == 1 or len(ranked) <= 1:
            chosen = ranked[:m]
        else:
            top = ranked[:PAIR_TOPK]
            best, best_score = None, -1.0
            for a, b in combinations(top, 2):
                if self.pair_stats(a, b)[0] <= 0:
                    continue
                sc = self.pair_score(a, b)
                if sc > best_score:
                    best, best_score = [a, b], sc
            chosen = best if best is not None else ranked[:2]
            # Greedy extension for M > 2: individual score + closeness to the selected group.
            while len(chosen) < m:
                rest = [t for t in ranked if t not in chosen]
                if not rest:
                    break

                def group_score(t):
                    closeness = np.mean([0.4 * self.pair_stats(t, s)[0] + 0.6 * self.pair_stats(t, s)[1]
                                         for s in chosen])
                    return 0.5 * self.ind[t] + 0.5 * closeness

                chosen.append(max(rest, key=group_score))
        # Slot order = first appearance (earliest track -> slot 0).
        return sorted(chosen, key=lambda t: int(self.tracks[t]["pos"][0]))

    def refill_score(self, cand: int, occupants: Sequence[int]) -> float:
        occ = [o for o in occupants if o in self.ind]
        if self.method != "fight_aware" or not occ:
            return self.ind.get(cand, 0.0)
        return float(np.mean([self.pair_score(cand, o) for o in occ]))


def interpolate_slot_gaps(
    sel_k: np.ndarray,
    sel_kp: np.ndarray,
    sel_v: np.ndarray,
    sel_b: np.ndarray,
    sel_s: np.ndarray,
    slot_ids: np.ndarray,
    person_mask: np.ndarray,
    max_gap: int = 5,
    min_kpts: int = 4,
    kpt_conf: float = 0.25,
) -> np.ndarray:
    """Fill short 1..``max_gap`` frame detection drops along a consistent ``slot_track_ids``.

    Only gaps bracketed by the SAME non-negative track ID in the same person slot
    are filled, so we never interpolate across a person swap or slot handover.
    Interpolated keypoints/boxes are linear in time; validity flags require at
    least ``min_kpts`` joints with confidence >= ``kpt_conf``. Returns a boolean
    ``(T, M)`` mask marking filled slots (saved as ``interpolated_mask`` in NPZ).
    """
    T, M, V, _ = sel_k.shape
    interp = np.zeros((T, M), dtype=bool)
    if max_gap <= 0 or T < 3:
        return interp
    for m in range(M):
        t = 0
        while t < T:
            if person_mask[t, m]:
                t += 1
                continue
            start = t
            while t < T and not person_mask[t, m]:
                t += 1
            end = t
            gap = end - start
            if gap <= 0 or gap > max_gap or start == 0 or end >= T:
                continue
            tid_l, tid_r = int(slot_ids[start - 1, m]), int(slot_ids[end, m])
            if tid_l < 0 or tid_l != tid_r:
                continue
            alpha = (np.arange(1, gap + 1, dtype=np.float32) / (gap + 1))[:, None]
            k_l, k_r = sel_k[start - 1, m], sel_k[end, m]
            kp_l, kp_r = sel_kp[start - 1, m], sel_kp[end, m]
            b_l, b_r = sel_b[start - 1, m], sel_b[end, m]
            s_l, s_r = float(sel_s[start - 1, m]), float(sel_s[end, m])
            for i, off in enumerate(range(start, end)):
                a = float(alpha[i, 0])
                cand_kp = (1 - a) * kp_l + a * kp_r
                valid_j = sel_v[start - 1, m] & sel_v[end, m] & (cand_kp[:, 2] >= kpt_conf)
                if int(valid_j.sum()) < min_kpts:
                    continue
                sel_kp[off, m] = cand_kp
                sel_k[off, m] = (1 - a) * k_l + a * k_r
                sel_v[off, m] = valid_j
                sel_b[off, m] = (1 - a) * b_l + a * b_r
                sel_s[off, m] = (1 - a) * s_l + a * s_r
                person_mask[off, m] = True
                slot_ids[off, m] = tid_l
                interp[off, m] = True
    return interp


def assign_slots(
    selector: Selector,
    primaries: List[int],
    track_ids: np.ndarray,
    sidx: np.ndarray,
    fstart: np.ndarray,
    num_frames: int,
    m: int,
    hold: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Sticky-slot assignment. Returns per-frame det index (F, M) (-1 = empty), slot track IDs, handovers."""
    eligible = set(selector.candidates)
    primary_slot = {tid: k for k, tid in enumerate(primaries[:m])}
    slot_tid = [-1] * m
    slot_last = [-1] * m
    prev_tid = [-1] * m
    handovers = 0
    det_map = np.full((num_frames, m), -1, dtype=np.int64)
    slot_ids = np.full((num_frames, m), -1, dtype=np.int32)

    for t in range(num_frames):
        a0, a1 = fstart[t], fstart[t + 1]
        present = {int(track_ids[d]): int(d) for d in sidx[a0:a1] if int(track_ids[d]) in eligible}

        # Release slots whose track has been absent longer than the hold window.
        for k in range(m):
            if slot_tid[k] != -1 and slot_tid[k] not in present and t - slot_last[k] > hold:
                slot_tid[k] = -1

        # Primary tracks reclaim their reserved slot (displacing temporary fillers).
        for tid, k in primary_slot.items():
            if tid in present and slot_tid[k] != tid and slot_tid[k] not in primary_slot:
                if tid in slot_tid:  # never duplicate a track across slots
                    continue
                slot_tid[k] = tid
                slot_last[k] = t

        # Refill free slots with the best present, unassigned track (Option B ranking).
        free = [k for k in range(m) if slot_tid[k] == -1]
        if free:
            cands = [tid for tid in present if tid not in slot_tid and tid not in primary_slot]
            cands += [tid for tid in present if tid in primary_slot and tid not in slot_tid]
            for k in free:
                if not cands:
                    break
                occupants = [s for s in slot_tid if s != -1]
                best = max(cands, key=lambda c: selector.refill_score(c, occupants))
                slot_tid[k] = best
                slot_last[k] = t
                cands.remove(best)

        for k in range(m):
            tid = slot_tid[k]
            if tid != -1 and tid != prev_tid[k]:
                if prev_tid[k] != -1:
                    handovers += 1
                prev_tid[k] = tid
            if tid != -1 and tid in present:
                det_map[t, k] = present[tid]
                slot_ids[t, k] = tid
                slot_last[k] = t
    return det_map, slot_ids, handovers


# --------------------------------------------------------------------------------------
# Regime / eligibility
# --------------------------------------------------------------------------------------

def person_regime(frames_ge1: int, det_rate_ge1: float, frames_ge2: int, opts: Dict) -> str:
    if frames_ge1 < opts["min_valid_frames"] or det_rate_ge1 < opts["min_det_rate"]:
        return "0p"
    if frames_ge2 < opts["min_ge2_frames"]:
        return "1p"
    return "ge2p"


def eligibility(split: str, regime: str) -> Dict:
    is_train = split == "train"
    return {
        "train_eligible": bool(is_train and regime != "0p"),
        "eval_eligible": bool(not is_train),
        "has_valid_pose": regime != "0p",
        "fallback_prediction": "NonFight" if regime == "0p" else "",
    }


# --------------------------------------------------------------------------------------
# Per-video worker
# --------------------------------------------------------------------------------------

def process_video(task: Dict) -> Dict:
    npz_path = Path(task["npz"])
    out_path = Path(task["out"]) if task.get("out") else None
    opts = task["opts"]
    cfg = task["tracker_cfg"]
    t0 = time.time()
    row: Dict = {k: "" for k in SUMMARY_FIELDNAMES}
    row["output_npz"] = str(out_path) if out_path else ""

    try:
        if out_path is not None and opts.get("skip_existing") and out_path.exists():
            with np.load(out_path, allow_pickle=False) as ex:
                if "summary_json" in ex.files:
                    cached = json.loads(str(ex["summary_json"]))
                    cached["status"] = "skipped_existing"
                    return {"row": cached, "lengths": json.loads(str(ex["track_lengths_json"]))}

        with np.load(npz_path, allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}

        def sc(key, default=None):
            if key not in data:
                return default
            v = data[key]
            return v.item() if v.ndim == 0 else v

        rel_path = str(sc("rel_path", npz_path.name))
        group = str(sc("group", ""))
        class_label = str(sc("class_label", "unknown"))
        fps = float(sc("fps", 30.0))
        width, height = int(sc("width", 0)), int(sc("height", 0))
        total_frames = int(sc("total_frames", 0))
        offsets = data["frame_offsets"].astype(np.int64)
        num_frames = int(offsets.shape[0]) - 1
        bboxes = data["bboxes"].astype(np.float32)
        scores = data["scores"].astype(np.float32)
        kpts = data["keypoints"].astype(np.float32)
        kpts_proc = data["keypoints_processed"].astype(np.float32)
        kvalid = data["keypoint_valid"].astype(bool)
        counts = data["sampled_person_counts"].astype(np.int64)
        split = split_from_group(group)
        m = int(opts["max_persons"])

        row.update(rel_path=rel_path, group=group, split=split, class_label=class_label, fps=r(fps, 3),
                   width=width, height=height, total_frames=total_frames, sampled_frames=num_frames)

        frames_ge1 = int(np.count_nonzero(counts >= 1))
        frames_ge2 = int(np.count_nonzero(counts >= 2))
        det_rate_ge1 = frames_ge1 / num_frames if num_frames else 0.0
        det_rate_ge2 = frames_ge2 / num_frames if num_frames else 0.0

        # 1) Offline ByteTrack + mapping back to detection indices.
        track_ids, map_stats = run_bytetrack(bboxes, scores, offsets, cfg, fps)
        frame_of_det = np.repeat(np.arange(num_frames, dtype=np.int64), np.diff(offsets))
        geo = geometry(bboxes, kpts, kvalid)
        tracks = build_tracks(track_ids, frame_of_det)
        sidx, fstart = frame_index_structure(track_ids, frame_of_det, num_frames)

        # 2) Stability / proxy ID-switch metrics.
        stab = stability_metrics(tracks, track_ids, sidx, fstart, geo, bboxes, counts, num_frames,
                                 int(opts["reentry_gap"]))
        lengths = stab.pop("_lengths")

        # 3) Person selection + 5) sticky-slot dense tensors.
        selector = Selector(tracks, geo, kpts, kvalid, stab["active_frames"], width, height,
                            opts["selection"], int(opts["min_track_len"]))
        primaries = selector.select(m)
        det_map, slot_ids, handovers = assign_slots(selector, primaries, track_ids, sidx, fstart,
                                                    num_frames, m, int(opts["slot_hold_frames"]))
        filled = det_map >= 0
        safe = np.where(filled, det_map, 0)

        # Short-gap interpolation along slot_track_ids (before gather/saving).
        # No interpolation across slot handovers or different track IDs.
        gather_src = {
            "k": kpts, "kp": kpts_proc, "v": kvalid, "b": bboxes, "s": scores,
        }

        def _gather_raw(arr, fill_shape):
            if arr.shape[0] == 0:
                return np.zeros((num_frames, m) + fill_shape, dtype=arr.dtype)
            out = arr[safe]
            out[~filled] = 0
            return out

        raw_k = _gather_raw(gather_src["k"], (17, 3)).astype(np.float32)
        raw_kp = _gather_raw(gather_src["kp"], (17, 3)).astype(np.float32)
        raw_v = _gather_raw(gather_src["v"], (17,)).astype(bool)
        raw_b = _gather_raw(gather_src["b"], (4,)).astype(np.float32)
        raw_s = _gather_raw(gather_src["s"], ()).astype(np.float32)
        interp_mask = interpolate_slot_gaps(
            raw_k, raw_kp, raw_v, raw_b, raw_s, slot_ids, filled,
            max_gap=int(opts.get("interp_max_gap", 5)),
            min_kpts=int(opts.get("interp_min_kpts", 4)),
            kpt_conf=float(sc("kpt_conf", 0.25) or 0.25),
        )
        frames_interpolated = int(interp_mask.sum())
        filled = interp_mask | filled

        sel_k, sel_kp, sel_v, sel_b, sel_s = raw_k, raw_kp, raw_v, raw_b, raw_s
        n_sel = filled.sum(axis=1)

        # 4) Regime + split policy.
        regime = person_regime(frames_ge1, det_rate_ge1, frames_ge2, opts)
        elig = eligibility(split, regime)

        primary_ids = np.full((m,), -1, dtype=np.int32)
        primary_ids[: len(primaries)] = primaries
        n_tracked = int(np.count_nonzero(track_ids >= 0))
        row.update(
            status="saved" if out_path else "evaluated",
            frames_ge1=frames_ge1, frames_ge2=frames_ge2,
            det_rate_ge1=r(det_rate_ge1), det_rate_ge2=r(det_rate_ge2),
            max_persons_detected=int(counts.max()) if counts.size else 0,
            mean_persons_detected=r(stab["mean_persons_detected"], 4),
            total_detections=int(scores.shape[0]), tracked_detections=n_tracked,
            track_coverage=r(n_tracked / scores.shape[0]) if scores.shape[0] else 0.0,
            num_candidates=len(selector.candidates),
            num_tracks_gt_m=int(len(selector.candidates) > m),
            primary_track_ids=" ".join(str(int(x)) for x in primary_ids),
            primary_scores=" ".join(f"{selector.ind[t]:.4f}" for t in primaries),
            slot_handovers=handovers,
            frames_interpolated=frames_interpolated,
            frames_selected_0=int(np.count_nonzero(n_sel == 0)),
            frames_selected_1=int(np.count_nonzero(n_sel == 1)),
            frames_selected_ge2=int(np.count_nonzero(n_sel >= 2)),
            slot_fill_rate=r(filled.mean()) if filled.size else 0.0,
            person_regime=regime,
            **{k: v for k, v in elig.items()},
        )
        for k, v in stab.items():
            row[k] = r(v, 4) if isinstance(v, float) else v
        for k in ("mapping_outputs", "mapping_fallback", "mapping_unmatched"):
            row[k] = int(map_stats[k])
        row["mapping_idx_agree_rate"] = r(map_stats["mapping_idx_agree_rate"])
        row["mapping_mean_iou"] = r(map_stats["mapping_mean_iou"])
        row["elapsed_sec"] = r(time.time() - t0, 3)

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_name(out_path.stem + ".tmp.npz")
            np.savez_compressed(
                tmp,
                # Full tracked CSR (Phase 2 detections untouched, track IDs added).
                keypoints=kpts, keypoints_processed=kpts_proc, keypoint_valid=kvalid,
                keypoints_norm=data.get("keypoints_norm", np.zeros_like(kpts)),
                bboxes=bboxes, scores=scores, track_ids=track_ids,
                frame_indices=data["frame_indices"], frame_offsets=data["frame_offsets"],
                sampled_frame_indices=data["sampled_frame_indices"],
                sampled_person_counts=data["sampled_person_counts"],
                # Fixed-slot dense tensors.
                selected_keypoints=sel_k.astype(np.float32),
                selected_keypoints_processed=sel_kp.astype(np.float32),
                selected_keypoint_valid=sel_v.astype(bool),
                selected_bboxes=sel_b.astype(np.float32),
                selected_scores=sel_s.astype(np.float32),
                person_mask=filled,
                slot_track_ids=slot_ids,
                interpolated_mask=interp_mask,
                # Metadata.
                primary_track_ids=primary_ids,
                max_persons=np.int32(m),
                selection_method=np.str_(opts["selection"]),
                person_regime=np.str_(regime),
                train_eligible=np.bool_(elig["train_eligible"]),
                eval_eligible=np.bool_(elig["eval_eligible"]),
                has_valid_pose=np.bool_(elig["has_valid_pose"]),
                fallback_prediction=np.str_(elig["fallback_prediction"]),
                slot_handovers=np.int32(handovers),
                fps=np.float32(fps), width=np.int32(width), height=np.int32(height),
                total_frames=np.int32(total_frames), sampled_frames=np.int32(num_frames),
                rel_path=np.str_(rel_path), group=np.str_(group), class_label=np.str_(class_label),
                kpt_conf=data.get("kpt_conf", np.float32(0.25)),
                kpt_policy=data.get("kpt_policy", np.str_("mask")),
                tracker_config_json=np.str_(json.dumps(cfg)),
                summary_json=np.str_(json.dumps(row)),
                track_lengths_json=np.str_(json.dumps(lengths)),
            )
            os.replace(tmp, out_path)
        return {"row": row, "lengths": lengths}
    except Exception as exc:  # noqa: BLE001 - keep the batch running and report the failure
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["rel_path"] = row.get("rel_path") or str(npz_path)
        row["elapsed_sec"] = r(time.time() - t0, 3)
        return {"row": row, "lengths": []}


# --------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------

class Bucket:
    SUM_KEYS = ("sampled_frames", "active_frames", "total_detections", "tracked_detections",
                "unique_track_ids", "short_gap_reentries", "spatial_swaps", "sudden_jumps", "frames_interpolated",
                "proxy_id_switches", "slot_handovers", "frames_selected_0", "frames_selected_1",
                "frames_selected_ge2", "mapping_outputs", "mapping_fallback", "mapping_unmatched")

    def __init__(self) -> None:
        self.videos = 0
        self.sums = Counter()
        self.regimes = Counter()
        self.train_eligible = 0
        self.gt_m = 0
        self.rates: List[float] = []
        self.churn: List[float] = []
        self.birth: List[float] = []
        self.agree_weighted = 0.0
        self.lengths: List[int] = []

    def add(self, row: Dict, lengths: List[int]) -> None:
        self.videos += 1
        for k in self.SUM_KEYS:
            self.sums[k] += int(float(row.get(k) or 0))
        self.regimes[row["person_regime"]] += 1
        self.train_eligible += int(str(row["train_eligible"]) == "True")
        self.gt_m += int(row.get("num_tracks_gt_m") or 0)
        self.rates.append(float(row["proxy_id_switch_rate"]))
        self.churn.append(float(row["churn_ratio"]))
        self.birth.append(float(row["id_birth_rate"]))
        self.agree_weighted += float(row["mapping_idx_agree_rate"]) * int(row["mapping_outputs"] or 0)
        self.lengths.extend(lengths)

    def summary(self) -> Dict:
        s = self.sums
        act = max(s["active_frames"], 1)
        frames = max(s["sampled_frames"], 1)
        lens = np.asarray(self.lengths, dtype=np.float64)
        rates = np.asarray(self.rates)
        return {
            "videos": self.videos,
            "person_regime_counts": dict(sorted(self.regimes.items())),
            "train_eligible_videos": self.train_eligible,
            "videos_with_more_than_M_candidate_tracks": self.gt_m,
            "sampled_frames": s["sampled_frames"],
            "active_frames": s["active_frames"],
            "track_coverage": r(s["tracked_detections"] / max(s["total_detections"], 1)),
            "unique_track_ids": s["unique_track_ids"],
            "tracks_per_video_mean": r(s["unique_track_ids"] / max(self.videos, 1), 3),
            "id_switch_proxy": {
                "short_gap_reentries": s["short_gap_reentries"],
                "spatial_swaps": s["spatial_swaps"],
                "sudden_jumps": s["sudden_jumps"],
                "proxy_id_switches": s["proxy_id_switches"],
                "pooled_rate_per_100_active_frames": r(100.0 * s["proxy_id_switches"] / act, 4),
                "reentry_rate_per_100_active_frames": r(100.0 * s["short_gap_reentries"] / act, 4),
                "swap_rate_per_100_active_frames": r(100.0 * s["spatial_swaps"] / act, 4),
                "jump_rate_per_100_active_frames": r(100.0 * s["sudden_jumps"] / act, 4),
                "per_video_rate_mean": r(rates.mean(), 4) if rates.size else 0.0,
                "per_video_rate_p50": r(pct(rates, 50), 4),
                "per_video_rate_p90": r(pct(rates, 90), 4),
            },
            "churn_ratio_mean": r(np.mean(self.churn), 4) if self.churn else 0.0,
            "churn_ratio_p50": r(pct(np.asarray(self.churn), 50), 4),
            "id_birth_rate_mean": r(np.mean(self.birth), 4) if self.birth else 0.0,
            "track_length_frames": {
                "count": int(lens.size),
                "mean": r(lens.mean(), 2) if lens.size else 0.0,
                "p10": r(pct(lens, 10), 2), "p50": r(pct(lens, 50), 2),
                "p90": r(pct(lens, 90), 2), "max": r(lens.max(), 2) if lens.size else 0.0,
            },
            "selection": {
                "slot_handovers_total": s["slot_handovers"],
                "slot_handovers_per_video": r(s["slot_handovers"] / max(self.videos, 1), 3),
                "frames_interpolated_total": s["frames_interpolated"],
                "frac_frames_selected_0": r(s["frames_selected_0"] / frames),
                "frac_frames_selected_1": r(s["frames_selected_1"] / frames),
                "frac_frames_selected_ge2": r(s["frames_selected_ge2"] / frames),
            },
            "mapping": {
                "tracker_outputs": s["mapping_outputs"],
                "idx_agree_rate": r(self.agree_weighted / max(s["mapping_outputs"], 1)),
                "hungarian_fallback": s["mapping_fallback"],
                "unmatched": s["mapping_unmatched"],
            },
        }


def aggregate(results: List[Dict]) -> Dict:
    overall, by_group, by_class = Bucket(), defaultdict(Bucket), defaultdict(Bucket)
    for res in results:
        row = res["row"]
        if row["status"] == "error":
            continue
        overall.add(row, res["lengths"])
        by_group[row["group"]].add(row, res["lengths"])
        by_class[row["class_label"]].add(row, res["lengths"])
    return {
        "overall": overall.summary(),
        "by_group": {k: v.summary() for k, v in sorted(by_group.items())},
        "by_class": {k: v.summary() for k, v in sorted(by_class.items())},
    }


# --------------------------------------------------------------------------------------
# Visual checks
# --------------------------------------------------------------------------------------

def id_color(tid: int) -> Tuple[int, int, int]:
    rng = np.random.default_rng(tid * 7919 + 13)
    c = rng.integers(60, 256, size=3)
    return int(c[0]), int(c[1]), int(c[2])


def draw_pose(img, kpts, color, thick, kconf=0.25):
    for a, b in COCO_SKELETON:
        if kpts[a, 2] >= kconf and kpts[b, 2] >= kconf:
            cv2.line(img, (int(kpts[a, 0]), int(kpts[a, 1])), (int(kpts[b, 0]), int(kpts[b, 1])), color, thick,
                     cv2.LINE_AA)
    for j in range(17):
        if kpts[j, 2] >= kconf:
            cv2.circle(img, (int(kpts[j, 0]), int(kpts[j, 1])), thick + 1, color, -1)


def render_frame(d: Dict, f: int, canvas: np.ndarray, title: str) -> np.ndarray:
    img = canvas.copy()
    s, e = int(d["frame_offsets"][f]), int(d["frame_offsets"][f + 1])
    slot_ids = d["slot_track_ids"][f]
    for i in range(s, e):
        tid = int(d["track_ids"][i])
        x1, y1, x2, y2 = [int(v) for v in d["bboxes"][i]]
        sel = np.flatnonzero(slot_ids == tid) if tid >= 0 else np.array([], dtype=int)
        if sel.size:
            k = int(sel[0])
            color = SLOT_COLORS[k % len(SLOT_COLORS)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            draw_pose(img, d["keypoints"][i], color, 2)
            label = f"S{k} id:{tid}"
        else:
            color = id_color(tid) if tid >= 0 else (128, 128, 128)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
            draw_pose(img, d["keypoints"][i], color, 1)
            label = f"id:{tid}" if tid >= 0 else "untracked"
        cv2.putText(img, label, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.putText(img, f"{title} | f={f} | dets={e - s} | slots={slot_ids.tolist()}", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def save_visual(npz_path: Path, out_dir: Path, video_root: Optional[Path], max_frames: int, tag: str) -> Dict:
    with np.load(npz_path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    w, h = int(d["width"]), int(d["height"])
    num = int(d["frame_offsets"].shape[0]) - 1
    rel = str(d["rel_path"])
    cap = None
    if video_root is not None:
        vp = video_root / rel
        if vp.exists():
            cap = cv2.VideoCapture(str(vp))
    blank = np.zeros((h, w, 3), dtype=np.uint8)

    # Start the clip window at the densest part of the video for a meaningful check.
    counts = d["sampled_person_counts"].astype(np.float64)
    span = min(max_frames, num)
    if num > span:
        csum = np.concatenate([[0], np.cumsum(counts)])
        start = int(np.argmax(csum[span:] - csum[:-span]))
    else:
        start = 0
    stem = Path(rel).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4 = out_dir / f"{tag}_{stem}.mp4"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(d["fps"]) or 30.0, (w, h))
    frame_idx = d["sampled_frame_indices"]
    decoded_any_frame = False
    if cap is not None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx[start]))
    for f in range(start, start + span):
        canvas = blank
        if cap is not None:
            ok, frm = cap.read()
            if ok and frm.shape[:2] == (h, w):
                canvas = frm
                decoded_any_frame = True
        writer.write(render_frame(d, f, canvas, stem))
    writer.release()

    # Contact sheet: 8 frames evenly spread over the whole clip.
    picks = np.linspace(0, num - 1, 8).astype(int) if num else []
    tiles = []
    for f in picks:
        canvas = blank
        if cap is not None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx[f]))
            ok, frm = cap.read()
            if ok and frm.shape[:2] == (h, w):
                canvas = frm
                decoded_any_frame = True
        tiles.append(cv2.resize(render_frame(d, int(f), canvas, stem), (w // 2, h // 2)))
    if cap is not None:
        cap.release()
    png = out_dir / f"{tag}_{stem}_sheet.png"
    if tiles:
        rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
        cv2.imwrite(str(png), np.vstack(rows))
    return {"rel_path": rel, "reason": tag, "video": str(mp4), "sheet": str(png),
            "window": [int(start), int(start + span)],
            "overlay_on": "video" if decoded_any_frame else "black_canvas"}


def pick_visual_samples(results: List[Dict], n: int, seed: int) -> List[Tuple[Dict, str]]:
    rows = [res["row"] for res in results
            if res["row"]["status"] in ("saved", "skipped_existing")
            and res["row"]["group"].lower() == "val/fight"]
    if not rows or n <= 0:
        return []
    picked: List[Tuple[Dict, str]] = []
    seen = set()

    def take(cands, tag, k):
        for row in cands:
            if len([p for p in picked if p[1] == tag]) >= k or len(picked) >= n:
                break
            if row["rel_path"] not in seen:
                seen.add(row["rel_path"])
                picked.append((row, tag))

    n_switch = max(1, n * 3 // 10)
    n_crowd = max(1, n * 3 // 10)
    n_zero = max(1, n // 6)
    take(sorted(rows, key=lambda x: -float(x["proxy_id_switch_rate"])), "high_idswitch", n_switch)
    take(sorted([x for x in rows if int(x["max_persons_detected"]) > 6],
                key=lambda x: -int(x["max_persons_detected"])), "crowd_gt6", n_crowd)
    take(sorted([x for x in rows if x["person_regime"] == "0p"],
                key=lambda x: float(x["det_rate_ge1"])), "zero_person", n_zero)
    rest = rows[:]
    random.Random(seed).shuffle(rest)
    take(rest, "random", n)
    return picked


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------

def collect_inputs(keypoint_root: Path, groups, limit: int, per_group_limit: int) -> List[Tuple[Path, str, str]]:
    gfilter = None
    if groups:
        gfilter = {p.strip().replace("\\", "/").strip("/") for g in groups for p in g.split(",") if p.strip()}
    items, counts = [], Counter()
    for p in sorted(keypoint_root.rglob("*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        rel = p.relative_to(keypoint_root)
        group = Path(*rel.parts[:2]).as_posix() if len(rel.parts) > 2 else rel.parent.as_posix()
        if gfilter is not None and group not in gfilter:
            continue
        if per_group_limit > 0 and counts[group] >= per_group_limit:
            continue
        counts[group] += 1
        items.append((p, rel.with_suffix("").as_posix(), group))
    return items[:limit] if limit > 0 else items


def run_batch(items, out_root: Optional[Path], cfg: Dict, opts: Dict, workers: int, desc: str) -> List[Dict]:
    tasks = [{"npz": str(p), "out": str(out_root / "tracks" / f"{stem}.npz") if out_root else None,
              "tracker_cfg": cfg, "opts": opts} for p, stem, _ in items]
    results: List[Dict] = []
    if workers <= 1:
        for t in tqdm(tasks, desc=desc):
            results.append(process_video(t))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(process_video, t) for t in tasks]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=desc):
                results.append(fut.result())
    results.sort(key=lambda x: x["row"]["rel_path"])
    return results


def tune_on_val(items_all, out_root: Path, opts: Dict, args, workers: int) -> Tuple[str, Dict]:
    val_fight = [it for it in items_all if it[2].lower() == "val/fight"]
    if not val_fight:
        raise ValueError("No val/Fight clips found for --tune-val.")
    subset = val_fight
    if args.tune_limit > 0 and len(val_fight) > args.tune_limit:
        subset = sorted(random.Random(args.seed).sample(val_fight, args.tune_limit), key=lambda x: x[1])
    comparison = {}
    for name, cfg in TRACKER_PRESETS.items():
        t0 = time.time()
        res = run_batch(subset, None, cfg, opts, workers, f"tune {name}")
        agg = aggregate(res)["overall"]
        comparison[name] = {
            "config": cfg,
            "elapsed_sec": r(time.time() - t0, 2),
            "videos": agg["videos"],
            "track_coverage": agg["track_coverage"],
            "proxy_id_switch_rate": agg["id_switch_proxy"]["pooled_rate_per_100_active_frames"],
            "id_switch_proxy": agg["id_switch_proxy"],
            "tracks_per_video_mean": agg["tracks_per_video_mean"],
            "churn_ratio_mean": agg["churn_ratio_mean"],
            "id_birth_rate_mean": agg["id_birth_rate_mean"],
            "track_length_frames": agg["track_length_frames"],
            "slot_handovers_per_video": agg["selection"]["slot_handovers_per_video"],
            "mapping": agg["mapping"],
        }
    # Selection rule: among presets keeping >= 90% of the best detection coverage, pick the lowest
    # pooled proxy ID-switch rate; ties (within 2%) are broken by the longer median track length.
    best_cov = max(v["track_coverage"] for v in comparison.values())
    eligible = {k: v for k, v in comparison.items() if v["track_coverage"] >= 0.9 * best_cov}
    min_rate = min(v["proxy_id_switch_rate"] for v in eligible.values())
    near = {k: v for k, v in eligible.items() if v["proxy_id_switch_rate"] <= min_rate * 1.02 + 1e-9}
    best = max(near, key=lambda k: (near[k]["track_length_frames"]["p50"], -near[k]["proxy_id_switch_rate"]))
    payload = {
        "subset": {"group": "val/Fight", "videos": len(subset), "seed": args.seed,
                   "rel_stems": [s for _, s, _ in subset]},
        "selection_rule": ("presets with track_coverage >= 0.9 x best coverage; lowest pooled proxy ID-switch "
                           "rate per 100 active frames; ties within 2% broken by longer median track length"),
        "presets": comparison,
        "best_preset": best,
        "best_config": TRACKER_PRESETS[best],
        "test_split_touched": False,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    with (out_root / "tuning_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[tune] best preset: {best} -> {TRACKER_PRESETS[best]}")
    for k, v in comparison.items():
        print(f"  {k:18s} coverage={v['track_coverage']:.4f} proxy_rate={v['proxy_id_switch_rate']:.4f} "
              f"tracks/video={v['tracks_per_video_mean']:.1f} len_p50={v['track_length_frames']['p50']}")
    return best, payload


def build_checklist_block(report: Dict, cfg_name: str, cfg: Dict, opts: Dict, visuals: List[Dict],
                          tuning: Optional[Dict]) -> Dict:
    ov = report["overall"]
    by_class = report["by_class"]
    by_group = report["by_group"]
    fight = by_class.get("Fight", {})
    nonfight = by_class.get("NonFight", {})
    return {
        "1_tracker_and_id_consistency": {
            "tracker": "ByteTrack (offline, ultralytics BYTETracker on Phase 2 bboxes/scores)",
            "preset": cfg_name, "config": cfg,
            "track_buffer_scaling": "track_buffer * fps / 30",
            "tuned_on": "val/Fight subset (test split untouched)" if tuning else "not tuned (preset given)",
            "mapping_to_original_detections": ov["mapping"],
            "visual_checks": [v["video"] for v in visuals],
        },
        "2_id_switch_frequency": {
            "note": "No MOT ground truth: proxy = short-gap re-entries + spatial swaps + sudden jumps.",
            "Fight": fight.get("id_switch_proxy"), "NonFight": nonfight.get("id_switch_proxy"),
            "fight_groups": {g: v["id_switch_proxy"] for g, v in by_group.items() if g.endswith("/Fight")},
        },
        "3_max_persons_and_selection": {
            "max_persons": opts["max_persons"], "selection": opts["selection"],
            "individual_weights": W_IND if opts["selection"] == "fight_aware" else W_LENGTH_AREA,
            "pair_weights": W_PAIR if opts["selection"] == "fight_aware" else None,
            "min_track_len": opts["min_track_len"],
            "videos_with_more_than_M_candidate_tracks": ov["videos_with_more_than_M_candidate_tracks"],
        },
        "4_zero_and_one_person_policy": {
            "thresholds": {"0p": f"frames_ge1 < {opts['min_valid_frames']} or det_rate_ge1 < {opts['min_det_rate']}",
                           "1p": f"frames_ge2 < {opts['min_ge2_frames']}", "ge2p": "otherwise"},
            "regime_counts_by_group": {g: v["person_regime_counts"] for g, v in by_group.items()},
            "train_eligible_by_group": {g: v["train_eligible_videos"] for g, v in by_group.items()
                                        if g.startswith("train")},
            "policy": "train 0p -> train_eligible=False; val/test never dropped (0p -> fallback NonFight)",
        },
        "5_variable_person_counts": {
            "dense_shape": f"(F, {opts['max_persons']}, 17, 3)",
            "padding": "zeros + person_mask=False + slot_track_ids=-1",
            "sticky_slot_hold_frames": opts["slot_hold_frames"],
            "short_gap_interpolation": f"1..{opts.get('interp_max_gap', 5)} frames along same slot_track_ids, "
                                       f">= {opts.get('interp_min_kpts', 4)} confident kpts, "
                                       "marked in interpolated_mask",
            "frame_fill": ov["selection"],
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Phase 3: offline ByteTrack tracking + fight-aware person selection.")
    ap.add_argument("--input", default="pose_outputs/yolov8n-pose", help="Phase 2 model output dir (contains keypoints/).")
    ap.add_argument("--output", default="tracked_outputs/yolov8n-pose", help="Phase 3 output dir.")
    ap.add_argument("--max-persons", type=int, default=2, help="Fixed number of person slots M.")
    ap.add_argument("--selection", choices=("fight_aware", "length_area"), default="fight_aware")
    ap.add_argument("--tracker-preset", choices=sorted(TRACKER_PRESETS), default="adaptive_m080",
                    help="Base preset (ignored when --tune-val picks the best one).")
    ap.add_argument("--track-high-thresh", type=float, default=None)
    ap.add_argument("--track-low-thresh", type=float, default=None)
    ap.add_argument("--new-track-thresh", type=float, default=None)
    ap.add_argument("--track-buffer", type=int, default=None)
    ap.add_argument("--match-thresh", type=float, default=None)
    ap.add_argument("--slot-hold-frames", type=int, default=15)
    ap.add_argument("--min-track-len", type=int, default=5)
    ap.add_argument("--reentry-gap", type=int, default=5, help="Max frame gap for short-gap re-entry.")
    ap.add_argument("--interp-max-gap", type=int, default=5,
                    help="Fill 1..N frame detection drops along consistent slot_track_ids (0 = disable).")
    ap.add_argument("--interp-min-kpts", type=int, default=4,
                    help="Minimum confident keypoints required for an interpolated skeleton.")
    ap.add_argument("--min-valid-frames", type=int, default=10, help="0p if frames_ge1 below this.")
    ap.add_argument("--min-det-rate", type=float, default=0.02, help="0p if det_rate_ge1 below this.")
    ap.add_argument("--min-ge2-frames", type=int, default=5, help="1p if frames_ge2 below this.")
    ap.add_argument("--tune-val", action="store_true", help="Compare presets on val/Fight and use the best one.")
    ap.add_argument("--tune-only", action="store_true", help="Stop after --tune-val.")
    ap.add_argument("--tune-limit", type=int, default=50, help="val/Fight clips used for tuning (0 = all).")
    ap.add_argument("--save-visuals", action="store_true")
    ap.add_argument("--visual-samples", type=int, default=10)
    ap.add_argument("--visual-max-frames", type=int, default=300)
    ap.add_argument("--video-root", default=None, help="Optional dataset root to overlay on real frames.")
    ap.add_argument("--groups", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--per-group-limit", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    t_start = time.time()
    in_root = Path(args.input)
    kp_root = in_root / "keypoints" if (in_root / "keypoints").is_dir() else in_root
    out_root = Path(args.output)
    if args.max_persons < 1:
        print("Error: --max-persons must be >= 1", file=sys.stderr)
        return 2

    opts = {
        "max_persons": args.max_persons, "selection": args.selection,
        "slot_hold_frames": args.slot_hold_frames, "min_track_len": args.min_track_len,
        "reentry_gap": args.reentry_gap, "interp_max_gap": args.interp_max_gap,
        "interp_min_kpts": args.interp_min_kpts, "min_valid_frames": args.min_valid_frames,
        "min_det_rate": args.min_det_rate, "min_ge2_frames": args.min_ge2_frames,
        "skip_existing": args.skip_existing,
    }

    all_items = collect_inputs(kp_root, None, 0, 0)
    items = collect_inputs(kp_root, args.groups, args.limit, args.per_group_limit)
    if not items:
        print(f"No Phase 2 .npz files found under '{kp_root}'.", file=sys.stderr)
        return 1
    print(f"Found {len(items)} Phase 2 file(s) under '{kp_root}' | M={args.max_persons} | "
          f"selection={args.selection} | workers={args.workers}")

    tuning = None
    preset = args.tracker_preset
    if args.tune_val:
        preset, tuning = tune_on_val(all_items, out_root, opts, args, args.workers)
        if args.tune_only:
            return 0
    cfg = dict(TRACKER_PRESETS[preset])
    overrides = {"track_high_thresh": args.track_high_thresh, "track_low_thresh": args.track_low_thresh,
                 "new_track_thresh": args.new_track_thresh, "track_buffer": args.track_buffer,
                 "match_thresh": args.match_thresh}
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    if any(v is not None for v in overrides.values()):
        preset = f"{preset}+overrides"
    print(f"Tracker preset: {preset} -> {cfg}")

    results = run_batch(items, out_root, cfg, opts, args.workers, "tracking")
    rows = [res["row"] for res in results]
    out_root.mkdir(parents=True, exist_ok=True)
    with (out_root / "tracking_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    visuals: List[Dict] = []
    if args.save_visuals:
        vroot = Path(args.video_root) if args.video_root else None
        for row, tag in pick_visual_samples(results, args.visual_samples, args.seed):
            try:
                visuals.append(save_visual(Path(row["output_npz"]), out_root / "visual_checks", vroot,
                                           args.visual_max_frames, tag))
            except Exception as exc:  # noqa: BLE001
                print(f"[visual] failed for {row['rel_path']}: {exc}", file=sys.stderr)
        with (out_root / "visual_checks" / "index.json").open("w", encoding="utf-8") as f:
            json.dump(visuals, f, indent=2)

    report = aggregate(results)
    status_counts = Counter(r_["status"] for r_ in rows)
    report_payload = {
        "phase": 3,
        "input": str(kp_root), "output": str(out_root),
        "status_counts": dict(status_counts),
        "tracker": {"name": "ByteTrack", "preset": preset, "config": cfg},
        **report,
        "checklist_phase3": build_checklist_block(report, preset, cfg, opts, visuals, tuning),
    }
    with (out_root / "tracking_report.json").open("w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    try:
        import ultralytics
        ul_version = ultralytics.__version__
    except Exception:  # noqa: BLE001
        ul_version = "unknown"
    manifest = {
        "script": "track_and_select.py",
        "args": vars(args),
        "tracker": {"preset": preset, "config": cfg, "fuse_score": True,
                    "buffer_scaling": "track_buffer * fps / 30", "mapping_iou": MAPPING_IOU,
                    "idx_sanity_iou": IDX_SANITY_IOU},
        "selection": {"method": args.selection, "individual_weights": W_IND, "pair_weights": W_PAIR,
                      "length_area_weights": W_LENGTH_AREA, "pair_topk": PAIR_TOPK,
                      "proximity_sigma": PROXIMITY_SIGMA, "motion_step_clip": MOTION_STEP_CLIP},
        "id_switch_proxy": {"reentry_gap": args.reentry_gap, "reentry_iou": REENTRY_IOU,
                            "reentry_hip_frac": REENTRY_HIP_FRAC, "swap_ratio": SWAP_RATIO,
                            "swap_min_motion": SWAP_MIN_MOTION, "jump_frac": JUMP_FRAC},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "opencv": cv2.__version__,
                     "ultralytics": ul_version},
        "total_videos": len(items),
        "status_counts": dict(status_counts),
        "elapsed_sec": r(time.time() - t_start, 2),
    }
    with (out_root / "run_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    errors = [r_ for r_ in rows if r_["status"] == "error"]
    print(f"Done: {dict(status_counts)} in {manifest['elapsed_sec']}s -> {out_root}")
    for e in errors[:10]:
        print(f"  ERROR {e['rel_path']}: {e['error']}", file=sys.stderr)
    return 0 if not errors else 3


if __name__ == "__main__":
    raise SystemExit(main())

"""Phase 2 pose extraction (YOLOv8-pose) following ``Project Progress Checklist.txt``.

Checklist coverage (Phase 2):
  13. Model size & input resolution: defaults to ``n`` (``yolov8n-pose.pt``) and
      ``--imgsz 512``; recorded in ``run_manifest.json`` and ``detection_report.json``.
  14. Inference on all videos: every sampled frame is saved with raw COCO-17
      keypoints ``(x, y, confidence)`` in pixel coordinates, including frames with
      0 or 1 detected persons. Output is CSR-packed per video under
      ``<output-dir>/<model-tag>/keypoints/<rel_stem>.npz``.
  15. Detection rate: ``% frames with >=1 person`` and ``% frames with >=2 persons``
      in ``summary.csv``, aggregated overall / by group / by class in
      ``detection_report.json``.
  16. Keypoint confidence distribution: mean/std/percentiles/histogram overall,
      by split group and by class (``Fight`` vs ``NonFight``), so fight-segment
      confidence can be compared directly against non-fight clips.
  17. Failure-case inspection: ``--save-failure-cases`` exports annotated stills
      (missed persons in Fight clips, low-confidence poses, small boxes) plus
      ``failure_cases.csv``; ``--save-annotated`` exports full overlay videos.
  18. Low-confidence keypoint policy: ``--kpt-policy`` (``mask`` | ``zero`` |
      ``interpolate`` | ``raw``) applied above ``--kpt-conf``. Raw keypoints are
      always preserved; the policy result is stored in ``keypoints_processed``
      with a boolean ``keypoint_valid`` mask.
  19. (Phase 3 prep) Optional ``--track`` enables ByteTrack IDs in the raw output.

Outputs per model under ``<output-dir>/<model-tag>/``:
  - ``keypoints/<rel_stem>.npz``: CSR-packed raw + policy-processed pose arrays
  - ``json/<rel_stem>.json``: optional human-readable poses (``--save-json``)
  - ``annotated/<rel_stem>.mp4``: optional overlay videos (``--save-annotated``)
  - ``failure_cases/``: optional annotated failure stills (``--save-failure-cases``)
  - ``summary.csv``: per-video detection rates and keypoint confidence stats
  - ``failure_cases.csv``: index of flagged frames for visual review
  - ``detection_report.json``: Phase 2 aggregate report (checklist items 13-18)
  - ``run_manifest.json``: CLI config and run summary

Examples:
  # Default: YOLOv8n-pose @ 512, all frames, mask policy for conf < 0.25
  python pose_extractor.py --input dataset --output pose_outputs
  # Also export failure stills and human-readable JSON
  python pose_extractor.py --input dataset --output pose_outputs --save-failure-cases --save-json
  # Track persons with ByteTrack, stride 3, zero out low-confidence joints
  python pose_extractor.py --input dataset --output pose_outputs --track --stride 3 --kpt-policy zero
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

MODEL_ALIASES: Dict[str, str] = {
    "n": "yolov8n-pose.pt",
    "s": "yolov8s-pose.pt",
    "m": "yolov8m-pose.pt",
    "l": "yolov8l-pose.pt",
    "x": "yolov8x-pose.pt",
}

KPT_POLICIES = ("mask", "zero", "interpolate", "raw")
KPT_CONF_BINS = 100  # 0.01-wide histogram bins over [0, 1]
KPT_THRESHOLDS = (0.25, 0.50, 0.75, 0.90)

# Standard COCO-17 keypoint skeleton edges for visualization.
COCO_SKELETON: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)

PERSON_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (0, 255, 0),
    (255, 128, 0),
    (0, 200, 255),
    (255, 0, 255),
    (0, 255, 255),
    (128, 0, 255),
    (255, 255, 0),
    (0, 128, 255),
)

SUMMARY_FIELDNAMES = [
    "rel_path",
    "group",
    "class_label",
    "model",
    "imgsz",
    "status",
    "error",
    "width",
    "height",
    "fps",
    "total_frames",
    "sampled_frames",
    "zero_person_frames",
    "one_person_frames",
    "frames_ge1",
    "frames_ge2",
    "det_rate_ge1",
    "det_rate_ge2",
    "total_person_instances",
    "min_persons_in_detected",
    "max_persons_in_detected",
    "mean_persons",
    "mean_kpt_conf",
    "std_kpt_conf",
    "p10_kpt_conf",
    "p50_kpt_conf",
    "p90_kpt_conf",
    "frac_kpt_ge_0_25",
    "frac_kpt_ge_0_50",
    "frac_kpt_zero",
    "elapsed_sec",
    "output_npz",
]

FAILURE_FIELDNAMES = [
    "rel_path",
    "group",
    "class_label",
    "frame_index",
    "num_persons",
    "mean_kpt_conf",
    "min_box_area_ratio",
    "reasons",
    "image",
]


def resolve_models(raw_models: Sequence[str]) -> List[Tuple[str, str]]:
    """Resolve model shorthands or paths into unique ``(tag, weights)`` pairs."""
    resolved: List[Tuple[str, str]] = []
    seen = set()
    for item in raw_models:
        for token in item.split(","):
            tok = token.strip()
            if not tok:
                continue
            key = tok.lower()
            if key in MODEL_ALIASES:
                weights = MODEL_ALIASES[key]
            elif key.startswith("yolov8") and key.endswith("-pose"):
                weights = f"{key}.pt"
            else:
                weights = tok
            tag = Path(weights).stem
            if (tag, weights) not in seen:
                seen.add((tag, weights))
                resolved.append((tag, weights))
    if not resolved:
        raise ValueError("No valid models specified. Use e.g. --models n or --models n s.")
    return resolved


def resolve_device(device_arg: str) -> str:
    """Resolve ``auto`` device to CUDA index ``0`` if available, otherwise ``cpu``."""
    val = device_arg.strip().lower()
    if val == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return device_arg.strip()


def group_key(root: Path, path: Path, depth: int) -> str:
    """Match check_dataset_metadata.py grouping using POSIX separators."""
    try:
        rel = path.relative_to(root)
    except ValueError:
        return "."
    parts = rel.parts
    if len(parts) <= depth:
        return Path(*parts[:-1]).as_posix() if len(parts) > 1 else "."
    return Path(*parts[:depth]).as_posix()


def class_label_from_group(group: str) -> str:
    """Derive Fight/NonFight class from the dataset folder name (for fight-segment stats)."""
    for part in group.replace("\\", "/").split("/"):
        p = part.strip().lower()
        if p == "fight":
            return "Fight"
        if p in ("nonfight", "non_fight", "non-fight"):
            return "NonFight"
    return "unknown"


def normalize_group_filter(groups: Optional[Sequence[str]]) -> Optional[set]:
    if not groups:
        return None
    normalized = set()
    for g in groups:
        for part in g.split(","):
            clean = part.strip().replace("\\", "/").strip("/")
            if clean:
                normalized.add(clean)
    return normalized or None


def collect_videos(
    input_path: Path,
    depth: int = 2,
    groups: Optional[Sequence[str]] = None,
    limit: int = 0,
    per_group_limit: int = 0,
) -> Tuple[Path, List[Path]]:
    """Collect video files from a single file path or recursively from a directory."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    if input_path.is_file():
        if input_path.suffix.lower() not in VIDEO_EXTS:
            raise ValueError(f"Unsupported video extension: {input_path}")
        return input_path.parent, [input_path]

    group_filter = normalize_group_filter(groups)
    videos: List[Path] = []
    group_counts: Counter = Counter()
    for p in sorted(input_path.rglob("*")):
        if not (p.is_file() and p.suffix.lower() in VIDEO_EXTS):
            continue
        g = group_key(input_path, p, depth)
        if group_filter is not None and g not in group_filter:
            continue
        if per_group_limit > 0 and group_counts[g] >= per_group_limit:
            continue
        group_counts[g] += 1
        videos.append(p)

    if limit and limit > 0:
        videos = videos[:limit]
    return input_path, videos


class ConfidenceAccumulator:
    """Streaming keypoint-confidence statistics with a fixed-resolution histogram."""

    def __init__(self, num_bins: int = KPT_CONF_BINS) -> None:
        self.num_bins = num_bins
        self.count = 0
        self.total = 0.0
        self.total_sq = 0.0
        self.min = 1.0
        self.max = 0.0
        self.hist = np.zeros((num_bins,), dtype=np.int64)
        self.threshold_counts = np.zeros((len(KPT_THRESHOLDS),), dtype=np.int64)
        self.zero_count = 0

    def update(self, values: np.ndarray) -> None:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return
        arr = np.clip(arr, 0.0, 1.0)
        self.count += int(arr.size)
        self.total += float(arr.sum())
        self.total_sq += float(np.square(arr).sum())
        self.min = min(self.min, float(arr.min()))
        self.max = max(self.max, float(arr.max()))
        self.zero_count += int(np.count_nonzero(arr == 0.0))
        bins = np.minimum((arr * self.num_bins).astype(np.int64), self.num_bins - 1)
        self.hist += np.bincount(bins, minlength=self.num_bins)
        for i, thr in enumerate(KPT_THRESHOLDS):
            self.threshold_counts[i] += int(np.count_nonzero(arr >= thr))

    def merge(self, other: "ConfidenceAccumulator") -> None:
        if other.count == 0:
            return
        self.count += other.count
        self.total += other.total
        self.total_sq += other.total_sq
        self.min = min(self.min, other.min)
        self.max = max(self.max, other.max)
        self.hist += other.hist
        self.threshold_counts += other.threshold_counts
        self.zero_count += other.zero_count

    def percentiles(self, ps: Iterable[float] = (10, 25, 50, 75, 90, 95)) -> Dict[str, float]:
        if self.count == 0:
            return {}
        width = 1.0 / self.num_bins
        cum = np.cumsum(self.hist)
        out: Dict[str, float] = {}
        for p in ps:
            target = (p / 100.0) * self.count
            idx = int(np.searchsorted(cum, target, side="left"))
            idx = min(idx, self.num_bins - 1)
            before = int(cum[idx - 1]) if idx > 0 else 0
            in_bin = max(0, int(self.hist[idx]))
            frac = ((target - before) / in_bin) if in_bin > 0 else 0.0
            val = min(1.0, max(0.0, (idx + frac) * width))
            out[f"p{p}"] = round(val, 4)
        return out

    def summary(self, include_histogram: bool = True) -> Dict:
        if self.count == 0:
            return {"count": 0}
        mean = self.total / self.count
        var = max(0.0, (self.total_sq / self.count) - mean * mean)
        result: Dict = {
            "count": self.count,
            "mean": round(mean, 5),
            "std": round(float(np.sqrt(var)), 5),
            "min": round(self.min, 5),
            "max": round(self.max, 5),
            "percentiles": self.percentiles(),
            "frac_zero": round(self.zero_count / self.count, 5),
            "frac_above_thresholds": {
                f"{thr:.2f}": round(int(self.threshold_counts[i]) / self.count, 5)
                for i, thr in enumerate(KPT_THRESHOLDS)
            },
        }
        if include_histogram:
            result["histogram"] = {
                "bin_width": round(1.0 / self.num_bins, 4),
                "counts": [int(v) for v in self.hist],
            }
        return result


class DetectionAggregate:
    """Detection-rate counters for an overall/group/class bucket."""

    def __init__(self) -> None:
        self.videos = 0
        self.sampled_frames = 0
        self.frames_ge1 = 0
        self.frames_ge2 = 0
        self.zero_person_frames = 0
        self.person_instances = 0

    def update(self, counts: np.ndarray) -> None:
        arr = np.asarray(counts, dtype=np.int64).reshape(-1)
        self.sampled_frames += int(arr.size)
        self.frames_ge1 += int(np.count_nonzero(arr >= 1))
        self.frames_ge2 += int(np.count_nonzero(arr >= 2))
        self.zero_person_frames += int(np.count_nonzero(arr == 0))
        self.person_instances += int(arr.sum())

    def merge(self, other: "DetectionAggregate") -> None:
        self.videos += other.videos
        self.sampled_frames += other.sampled_frames
        self.frames_ge1 += other.frames_ge1
        self.frames_ge2 += other.frames_ge2
        self.zero_person_frames += other.zero_person_frames
        self.person_instances += other.person_instances

    def summary(self) -> Dict:
        n = self.sampled_frames
        return {
            "videos": self.videos,
            "sampled_frames": n,
            "frames_ge1_person": self.frames_ge1,
            "frames_ge2_persons": self.frames_ge2,
            "zero_person_frames": self.zero_person_frames,
            "total_person_instances": self.person_instances,
            "det_rate_ge1": round(self.frames_ge1 / n, 5) if n else 0.0,
            "det_rate_ge2": round(self.frames_ge2 / n, 5) if n else 0.0,
        }


class RunStats:
    """Aggregate detection and keypoint-confidence stats for one model run."""

    def __init__(self) -> None:
        self.det_overall = DetectionAggregate()
        self.det_by_group: Dict[str, DetectionAggregate] = {}
        self.det_by_class: Dict[str, DetectionAggregate] = {}
        self.kpt_overall = ConfidenceAccumulator()
        self.kpt_by_group: Dict[str, ConfidenceAccumulator] = {}
        self.kpt_by_class: Dict[str, ConfidenceAccumulator] = {}
        self.failure_reasons: Counter = Counter()
        self.failure_cases_count = 0

    def update(
        self,
        group: str,
        class_label: str,
        sampled_person_counts: np.ndarray,
        kpt_conf: np.ndarray,
    ) -> None:
        counts = np.asarray(sampled_person_counts, dtype=np.int64).reshape(-1)
        self.det_overall.videos += 1
        self.det_overall.update(counts)
        self.det_by_group.setdefault(group, DetectionAggregate()).videos += 1
        self.det_by_group[group].update(counts)
        self.det_by_class.setdefault(class_label, DetectionAggregate()).videos += 1
        self.det_by_class[class_label].update(counts)

        self.kpt_overall.update(kpt_conf)
        self.kpt_by_group.setdefault(group, ConfidenceAccumulator()).update(kpt_conf)
        self.kpt_by_class.setdefault(class_label, ConfidenceAccumulator()).update(kpt_conf)

    def to_report(self) -> Dict:
        return {
            "detection_rate": {
                "overall": self.det_overall.summary(),
                "by_group": {k: v.summary() for k, v in sorted(self.det_by_group.items())},
                "by_class": {k: v.summary() for k, v in sorted(self.det_by_class.items())},
            },
            "keypoint_confidence": {
                "overall": self.kpt_overall.summary(),
                "by_group": {k: v.summary() for k, v in sorted(self.kpt_by_group.items())},
                "by_class": {k: v.summary() for k, v in sorted(self.kpt_by_class.items())},
            },
            "failure_cases": {
                "total_flagged_frames": self.failure_cases_count,
                "by_reason": dict(sorted(self.failure_reasons.items())),
            },
        }


def reset_tracker(model: YOLO) -> None:
    """Reset Ultralytics tracker state between videos so track IDs do not leak."""
    predictor = getattr(model, "predictor", None)
    if predictor is None:
        return
    trackers = getattr(predictor, "trackers", None)
    if trackers:
        for tracker in trackers:
            if hasattr(tracker, "reset"):
                tracker.reset()
        try:
            delattr(predictor, "trackers")
        except AttributeError:
            predictor.trackers = None


def _to_numpy(tensor) -> np.ndarray:
    if hasattr(tensor, "detach"):
        tensor = tensor.detach()
    if hasattr(tensor, "cpu"):
        tensor = tensor.cpu()
    if hasattr(tensor, "numpy"):
        return tensor.numpy()
    return np.asarray(tensor)


def extract_persons_from_result(
    result,
    conf_thresh: float = 0.25,
    kpt_conf_thresh: float = 0.0,
    min_kpts: int = 0,
    max_persons: int = 0,
    use_track: bool = False,
) -> Dict[str, np.ndarray]:
    """Filter, sort, and return detected person poses for a single Ultralytics Result."""
    empty = {
        "keypoints": np.zeros((0, 17, 3), dtype=np.float32),
        "bboxes": np.zeros((0, 4), dtype=np.float32),
        "scores": np.zeros((0,), dtype=np.float32),
        "track_ids": np.zeros((0,), dtype=np.int32),
    }

    keypoints_obj = getattr(result, "keypoints", None)
    boxes_obj = getattr(result, "boxes", None)
    if keypoints_obj is None or boxes_obj is None:
        return empty
    if len(keypoints_obj) == 0 or len(boxes_obj) == 0:
        return empty

    kpts = _to_numpy(keypoints_obj.data).astype(np.float32, copy=False)
    if kpts.ndim != 3 or kpts.shape[0] == 0:
        return empty
    if kpts.shape[2] == 2:
        ones = np.ones((kpts.shape[0], kpts.shape[1], 1), dtype=np.float32)
        kpts = np.concatenate([kpts, ones], axis=2)

    xyxy = _to_numpy(boxes_obj.xyxy).astype(np.float32, copy=False)
    scores = _to_numpy(boxes_obj.conf).astype(np.float32, copy=False).reshape(-1)
    cls_raw = getattr(boxes_obj, "cls", None)
    ids_raw = getattr(boxes_obj, "id", None) if use_track else None

    n = min(kpts.shape[0], xyxy.shape[0], scores.shape[0])
    if n == 0:
        return empty
    kpts = kpts[:n]
    xyxy = xyxy[:n]
    scores = scores[:n]

    mask = scores >= conf_thresh
    if cls_raw is not None:
        cls_arr = _to_numpy(cls_raw).reshape(-1)[:n]
        mask &= cls_arr == 0

    if min_kpts > 0:
        valid_kpt_counts = np.sum(kpts[:, :, 2] >= kpt_conf_thresh, axis=1)
        mask &= valid_kpt_counts >= min_kpts

    keep_idx = np.nonzero(mask)[0]
    if keep_idx.size == 0:
        return empty

    kpts = kpts[keep_idx]
    xyxy = xyxy[keep_idx]
    scores = scores[keep_idx]

    if ids_raw is not None:
        all_ids = _to_numpy(ids_raw).reshape(-1)
        if all_ids.shape[0] >= n:
            track_ids = all_ids[:n][keep_idx].astype(np.int32)
        else:
            track_ids = np.full((keep_idx.size,), -1, dtype=np.int32)
    else:
        track_ids = np.full((keep_idx.size,), -1, dtype=np.int32)

    if use_track:
        order = sorted(
            range(len(scores)),
            key=lambda i: (track_ids[i] if track_ids[i] >= 0 else 10**9, -float(scores[i])),
        )
    else:
        order = sorted(range(len(scores)), key=lambda i: -float(scores[i]))

    if max_persons > 0:
        order = order[:max_persons]
    order_arr = np.asarray(order, dtype=np.int64)

    return {
        "keypoints": kpts[order_arr],
        "bboxes": xyxy[order_arr],
        "scores": scores[order_arr],
        "track_ids": track_ids[order_arr],
    }


def draw_frame_poses(
    frame: np.ndarray,
    persons: Dict[str, np.ndarray],
    min_persons: int,
    kpt_conf_thresh: float = 0.25,
    reasons: Optional[Sequence[str]] = None,
    model_tag: str = "",
    imgsz: int = 0,
) -> np.ndarray:
    """Draw bounding boxes, skeletons, track IDs, and detection/failure HUD on a frame."""
    vis = frame.copy()
    kpts_all = persons["keypoints"]
    bboxes = persons["bboxes"]
    scores = persons["scores"]
    track_ids = persons["track_ids"]
    count = int(scores.shape[0])
    is_valid = count >= min_persons

    for i in range(count):
        color = PERSON_COLORS[i % len(PERSON_COLORS)]
        x1, y1, x2, y2 = [int(round(v)) for v in bboxes[i]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        label = f"p{i}" if track_ids[i] < 0 else f"id:{track_ids[i]}"
        label = f"{label} {scores[i]:.2f}"
        cv2.putText(
            vis,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

        kpts = kpts_all[i]
        for a, b in COCO_SKELETON:
            if kpts[a, 2] >= kpt_conf_thresh and kpts[b, 2] >= kpt_conf_thresh:
                pt_a = (int(round(kpts[a, 0])), int(round(kpts[a, 1])))
                pt_b = (int(round(kpts[b, 0])), int(round(kpts[b, 1])))
                cv2.line(vis, pt_a, pt_b, color, 2)
        for j in range(kpts.shape[0]):
            if kpts[j, 2] >= kpt_conf_thresh:
                pt = (int(round(kpts[j, 0])), int(round(kpts[j, 1])))
                cv2.circle(vis, pt, 3, color, -1)

    hud_color = (0, 220, 0) if (is_valid and not reasons) else (0, 0, 255)
    status = "OK" if is_valid else "LOW"
    cv2.putText(
        vis,
        f"Persons: {count} (min>={min_persons}) [{status}] {model_tag}@{imgsz}",
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        hud_color,
        2,
        cv2.LINE_AA,
    )
    if reasons:
        cv2.putText(
            vis,
            "FAIL: " + ", ".join(reasons),
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return vis


def apply_low_confidence_policy(
    sampled_frames: List[Dict],
    kpt_conf: float,
    policy: str,
) -> List[np.ndarray]:
    """Apply the chosen low-confidence keypoint policy and return processed (P, 17, 3) arrays.

    The raw keypoints are never modified. ``mask`` and ``raw`` both keep raw
    coordinates (the ``keypoint_valid`` mask marks usable joints); ``zero`` sets
    low-confidence x/y to 0; ``interpolate`` fills low-confidence x/y from
    neighbouring frames of the same track (or same person rank when untracked).
    Confidence values are preserved in every mode.
    """
    processed: List[np.ndarray] = []
    for rec in sampled_frames:
        arr = rec["keypoints"].copy()
        if policy == "zero":
            invalid = arr[:, :, 2] < kpt_conf
            arr[invalid, 0:2] = 0.0
        processed.append(arr)

    if policy != "interpolate":
        return processed

    # Group per-person keypoints into temporal series keyed by track ID (or rank).
    series: Dict[Tuple[str, int], List[Tuple[int, int, int, np.ndarray]]] = defaultdict(list)
    for fi, rec in enumerate(sampled_frames):
        frame_index = int(rec["frame_index"])
        tids = rec["track_ids"]
        kpts = rec["keypoints"]
        for pi in range(int(rec["scores"].shape[0])):
            tid = int(tids[pi])
            key = ("track", tid) if tid >= 0 else ("rank", pi)
            series[key].append((frame_index, fi, pi, kpts[pi]))

    for items in series.values():
        if len(items) < 2:
            continue
        items.sort(key=lambda x: x[0])
        ts = np.asarray([x[0] for x in items], dtype=np.float64)
        confs = np.stack([x[3][:, 2] for x in items], axis=0)
        valid = confs >= kpt_conf
        for joint in range(17):
            good = valid[:, joint]
            if not np.any(good) or np.all(good):
                continue
            for coord in (0, 1):
                vals = np.asarray([items[k][3][joint, coord] for k in range(len(items))], dtype=np.float64)
                filled = np.interp(ts, ts[good], vals[good])
                for k in range(len(items)):
                    if not good[k]:
                        _, fi, pi, _ = items[k]
                        processed[fi][pi, joint, coord] = np.float32(filled[k])
    return processed


def pack_csr_records(
    sampled_frames: List[Dict],
    processed_kpts: List[np.ndarray],
    width: int,
    height: int,
    kpt_conf: float,
) -> Dict[str, np.ndarray]:
    """Pack every sampled frame (including 0-person frames) into CSR-indexed arrays."""
    num_sampled = len(sampled_frames)
    offsets = np.zeros((num_sampled + 1,), dtype=np.int32)
    sampled_frame_indices = np.zeros((num_sampled,), dtype=np.int32)
    sampled_person_counts = np.zeros((num_sampled,), dtype=np.int32)

    kpt_chunks: List[np.ndarray] = []
    proc_chunks: List[np.ndarray] = []
    valid_chunks: List[np.ndarray] = []
    bbox_chunks: List[np.ndarray] = []
    score_chunks: List[np.ndarray] = []
    tid_chunks: List[np.ndarray] = []
    fidx_chunks: List[np.ndarray] = []

    cursor = 0
    for i, rec in enumerate(sampled_frames):
        count = int(rec["scores"].shape[0])
        sampled_frame_indices[i] = int(rec["frame_index"])
        sampled_person_counts[i] = count
        kpt_chunks.append(rec["keypoints"])
        proc_chunks.append(processed_kpts[i])
        valid_chunks.append(rec["keypoints"][:, :, 2] >= kpt_conf)
        bbox_chunks.append(rec["bboxes"])
        score_chunks.append(rec["scores"])
        tid_chunks.append(rec["track_ids"])
        fidx_chunks.append(np.full((count,), int(rec["frame_index"]), dtype=np.int32))
        cursor += count
        offsets[i + 1] = cursor

    if cursor > 0:
        keypoints = np.concatenate(kpt_chunks, axis=0).astype(np.float32, copy=False)
        keypoints_processed = np.concatenate(proc_chunks, axis=0).astype(np.float32, copy=False)
        keypoint_valid = np.concatenate(valid_chunks, axis=0).astype(bool, copy=False)
        bboxes = np.concatenate(bbox_chunks, axis=0).astype(np.float32, copy=False)
        scores = np.concatenate(score_chunks, axis=0).astype(np.float32, copy=False)
        track_ids = np.concatenate(tid_chunks, axis=0).astype(np.int32, copy=False)
        frame_indices = np.concatenate(fidx_chunks, axis=0).astype(np.int32, copy=False)
    else:
        keypoints = np.zeros((0, 17, 3), dtype=np.float32)
        keypoints_processed = np.zeros((0, 17, 3), dtype=np.float32)
        keypoint_valid = np.zeros((0, 17), dtype=bool)
        bboxes = np.zeros((0, 4), dtype=np.float32)
        scores = np.zeros((0,), dtype=np.float32)
        track_ids = np.zeros((0,), dtype=np.int32)
        frame_indices = np.zeros((0,), dtype=np.int32)

    keypoints_norm = keypoints.copy()
    if width > 0:
        keypoints_norm[:, :, 0] /= float(width)
    if height > 0:
        keypoints_norm[:, :, 1] /= float(height)

    return {
        "keypoints": keypoints,
        "keypoints_processed": keypoints_processed,
        "keypoints_norm": keypoints_norm,
        "keypoint_valid": keypoint_valid,
        "bboxes": bboxes,
        "scores": scores,
        "track_ids": track_ids,
        "frame_indices": frame_indices,
        "frame_offsets": offsets,
        "sampled_frame_indices": sampled_frame_indices,
        "sampled_person_counts": sampled_person_counts,
    }


def save_video_json(
    json_path: Path,
    meta: Dict,
    sampled_frames: List[Dict],
) -> None:
    """Write extracted raw poses for all sampled frames to a human-readable JSON file."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    frames_out = []
    for rec in sampled_frames:
        persons_list = []
        for i in range(int(rec["scores"].shape[0])):
            persons_list.append(
                {
                    "track_id": int(rec["track_ids"][i]),
                    "score": round(float(rec["scores"][i]), 5),
                    "bbox": [round(float(v), 2) for v in rec["bboxes"][i]],
                    "keypoints": [
                        [round(float(x), 2), round(float(y), 2), round(float(c), 4)]
                        for x, y, c in rec["keypoints"][i]
                    ],
                }
            )
        frames_out.append(
            {
                "frame_index": int(rec["frame_index"]),
                "num_persons": len(persons_list),
                "persons": persons_list,
            }
        )
    payload = {"metadata": meta, "frames": frames_out}
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def _run_inference_batch(
    model: YOLO,
    frames: List[np.ndarray],
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    half: bool,
    use_track: bool,
    tracker: str,
):
    kwargs = {
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "device": device,
        "classes": [0],
        "verbose": False,
    }
    if half:
        kwargs["half"] = True
    if use_track:
        return model.track(source=frames[0], persist=True, tracker=tracker, **kwargs)
    return model.predict(source=frames, **kwargs)


def flag_failure_reasons(
    persons: Dict[str, np.ndarray],
    class_label: str,
    args: argparse.Namespace,
    width: int,
    height: int,
) -> Tuple[List[str], float, float]:
    """Return visual-inspection failure tags, mean keypoint confidence, and min box ratio."""
    count = int(persons["scores"].shape[0])
    kpts = persons["keypoints"]
    mean_kpt_conf = float(np.mean(kpts[:, :, 2])) if count > 0 else 0.0
    box_area_ratio = 0.0
    if count > 0 and width > 0 and height > 0:
        wh = persons["bboxes"][:, 2:4] - persons["bboxes"][:, 0:2]
        areas = np.maximum(0.0, wh[:, 0] * wh[:, 1]) / float(width * height)
        box_area_ratio = float(np.min(areas))

    reasons: List[str] = []
    if count == 0:
        reasons.append("no_person")
    elif class_label == "Fight" and count == 1:
        reasons.append("single_person_in_fight")
    if count > 0 and mean_kpt_conf < args.kpt_conf:
        reasons.append("low_kpt_conf")
    if count > 0 and box_area_ratio > 0.0 and box_area_ratio < args.small_box_ratio:
        reasons.append("small_person")
    return reasons, mean_kpt_conf, box_area_ratio


def stats_from_npz(npz_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read detection counts and keypoint confidences from an existing NPZ (resume support)."""
    with np.load(npz_path) as data:
        counts = data["sampled_person_counts"]
        conf = data["keypoints"][:, :, 2] if "keypoints" in data else np.zeros((0,))
    return counts, conf


def base_summary_row(
    rel_path: str,
    group: str,
    class_label: str,
    model_tag: str,
    imgsz: int,
) -> Dict:
    row: Dict = {k: "" for k in SUMMARY_FIELDNAMES}
    row.update(
        {
            "rel_path": rel_path,
            "group": group,
            "class_label": class_label,
            "model": model_tag,
            "imgsz": imgsz,
            "status": "",
            "error": "",
            "width": 0,
            "height": 0,
            "fps": 0.0,
            "total_frames": 0,
            "sampled_frames": 0,
            "zero_person_frames": 0,
            "one_person_frames": 0,
            "frames_ge1": 0,
            "frames_ge2": 0,
            "det_rate_ge1": 0.0,
            "det_rate_ge2": 0.0,
            "total_person_instances": 0,
            "min_persons_in_detected": 0,
            "max_persons_in_detected": 0,
            "mean_persons": 0.0,
            "mean_kpt_conf": 0.0,
            "std_kpt_conf": 0.0,
            "p10_kpt_conf": 0.0,
            "p50_kpt_conf": 0.0,
            "p90_kpt_conf": 0.0,
            "frac_kpt_ge_0_25": 0.0,
            "frac_kpt_ge_0_50": 0.0,
            "frac_kpt_zero": 0.0,
            "elapsed_sec": 0.0,
            "output_npz": "",
        }
    )
    return row


def fill_stats_into_row(row: Dict, counts: np.ndarray, kpt_conf_acc: ConfidenceAccumulator) -> None:
    n = int(counts.size)
    positive = counts[counts > 0]
    kpt_summary = kpt_conf_acc.summary(include_histogram=False)
    row.update(
        {
            "sampled_frames": n,
            "zero_person_frames": int(np.count_nonzero(counts == 0)),
            "one_person_frames": int(np.count_nonzero(counts == 1)),
            "frames_ge1": int(np.count_nonzero(counts >= 1)),
            "frames_ge2": int(np.count_nonzero(counts >= 2)),
            "det_rate_ge1": round(float(np.count_nonzero(counts >= 1)) / n, 5) if n else 0.0,
            "det_rate_ge2": round(float(np.count_nonzero(counts >= 2)) / n, 5) if n else 0.0,
            "total_person_instances": int(counts.sum()),
            "min_persons_in_detected": int(positive.min()) if positive.size else 0,
            "max_persons_in_detected": int(positive.max()) if positive.size else 0,
            "mean_persons": round(float(counts.mean()), 4) if n else 0.0,
            "mean_kpt_conf": kpt_summary.get("mean", 0.0),
            "std_kpt_conf": kpt_summary.get("std", 0.0),
            "p10_kpt_conf": kpt_summary.get("percentiles", {}).get("p10", 0.0),
            "p50_kpt_conf": kpt_summary.get("percentiles", {}).get("p50", 0.0),
            "p90_kpt_conf": kpt_summary.get("percentiles", {}).get("p90", 0.0),
            "frac_kpt_ge_0_25": kpt_summary.get("frac_above_thresholds", {}).get("0.25", 0.0),
            "frac_kpt_ge_0_50": kpt_summary.get("frac_above_thresholds", {}).get("0.50", 0.0),
            "frac_kpt_zero": kpt_summary.get("frac_zero", 0.0),
        }
    )


def process_video(
    model: YOLO,
    model_tag: str,
    video_path: Path,
    root: Path,
    model_out_dir: Path,
    args: argparse.Namespace,
    device: str,
    use_half: bool,
    stats: RunStats,
) -> Tuple[Dict, List[Dict]]:
    """Run pose extraction on one video, save all sampled frames, and return summary + failures."""
    t0 = time.perf_counter()
    rel_path = video_path.relative_to(root).as_posix()
    rel_stem = video_path.relative_to(root).with_suffix("")
    group = group_key(root, video_path, args.depth)
    class_label = class_label_from_group(group)

    npz_path = model_out_dir / "keypoints" / rel_stem.with_suffix(".npz")
    json_path = model_out_dir / "json" / rel_stem.with_suffix(".json")
    ann_path = model_out_dir / "annotated" / rel_stem.with_suffix(".mp4")
    failure_dir = model_out_dir / "failure_cases" / rel_stem

    row = base_summary_row(rel_path, group, class_label, model_tag, args.imgsz)
    failure_rows: List[Dict] = []

    if args.skip_existing and npz_path.exists():
        counts, conf = stats_from_npz(npz_path)
        acc = ConfidenceAccumulator()
        acc.update(conf)
        stats.update(group, class_label, counts, conf)
        fill_stats_into_row(row, counts, acc)
        row["status"] = "skipped_existing"
        row["output_npz"] = str(npz_path)
        return row, failure_rows

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        row["status"] = "error"
        row["error"] = "unreadable_video"
        row["elapsed_sec"] = round(time.perf_counter() - t0, 4)
        return row, failure_rows

    writer = None
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        row.update({"width": width, "height": height, "fps": round(fps, 4), "total_frames": total_frames})

        if args.save_annotated and width > 0 and height > 0:
            ann_path.parent.mkdir(parents=True, exist_ok=True)
            out_fps = (fps / args.stride) if fps > 0 else 10.0
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(ann_path), fourcc, max(1.0, out_fps), (width, height))

        if args.track:
            reset_tracker(model)

        batch_size = 1 if args.track else max(1, args.batch_size)
        batch_frames: List[np.ndarray] = []
        batch_indices: List[int] = []
        sampled_frames: List[Dict] = []

        sampled_frames_seen = 0
        frame_idx = 0
        saved_failures = 0

        def flush_batch() -> None:
            nonlocal saved_failures
            if not batch_frames:
                return
            results = _run_inference_batch(
                model=model,
                frames=batch_frames,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=device,
                half=use_half,
                use_track=args.track,
                tracker=args.tracker,
            )
            for idx, frame_img, res in zip(batch_indices, batch_frames, results):
                persons = extract_persons_from_result(
                    result=res,
                    conf_thresh=args.conf,
                    kpt_conf_thresh=args.kpt_conf,
                    min_kpts=args.min_kpts,
                    max_persons=args.max_persons,
                    use_track=args.track,
                )
                # Checklist item 14: keep every sampled frame, including 0/1-person frames.
                sampled_frames.append({"frame_index": idx, **persons})
                reasons, mean_kpt_conf, min_box_ratio = flag_failure_reasons(
                    persons, class_label, args, width, height
                )
                if reasons:
                    stats.failure_reasons.update(reasons)
                    stats.failure_cases_count += 1
                    if args.save_failure_cases and saved_failures < args.max_failure_cases:
                        vis = draw_frame_poses(
                            frame_img,
                            persons,
                            min_persons=args.min_persons,
                            kpt_conf_thresh=args.kpt_conf,
                            reasons=reasons,
                            model_tag=model_tag,
                            imgsz=args.imgsz,
                        )
                        failure_dir.mkdir(parents=True, exist_ok=True)
                        img_path = failure_dir / f"frame_{idx:06d}.jpg"
                        cv2.imwrite(str(img_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                        failure_rows.append(
                            {
                                "rel_path": rel_path,
                                "group": group,
                                "class_label": class_label,
                                "frame_index": idx,
                                "num_persons": int(persons["scores"].shape[0]),
                                "mean_kpt_conf": round(mean_kpt_conf, 4),
                                "min_box_area_ratio": round(min_box_ratio, 5),
                                "reasons": "|".join(reasons),
                                "image": str(img_path),
                            }
                        )
                        saved_failures += 1

                if writer is not None:
                    vis = draw_frame_poses(
                        frame_img,
                        persons,
                        min_persons=args.min_persons,
                        kpt_conf_thresh=max(0.25, args.kpt_conf),
                        reasons=reasons,
                        model_tag=model_tag,
                        imgsz=args.imgsz,
                    )
                    writer.write(vis)
            batch_frames.clear()
            batch_indices.clear()

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % args.stride == 0:
                if args.max_frames > 0 and sampled_frames_seen >= args.max_frames:
                    break
                if width == 0 or height == 0:
                    height, width = frame.shape[:2]
                    row["width"] = width
                    row["height"] = height
                batch_frames.append(frame)
                batch_indices.append(frame_idx)
                sampled_frames_seen += 1
                if len(batch_frames) >= batch_size:
                    flush_batch()
            frame_idx += 1

        flush_batch()

        if total_frames == 0:
            total_frames = frame_idx
            row["total_frames"] = total_frames

        counts = np.asarray([int(r["scores"].shape[0]) for r in sampled_frames], dtype=np.int32)
        kpt_conf_all = (
            np.concatenate([r["keypoints"][:, :, 2].reshape(-1) for r in sampled_frames])
            if sampled_frames
            else np.zeros((0,), dtype=np.float32)
        )
        acc = ConfidenceAccumulator()
        acc.update(kpt_conf_all)
        stats.update(group, class_label, counts, kpt_conf_all)
        fill_stats_into_row(row, counts, acc)

        min_ge1 = int(np.count_nonzero(counts >= 1))
        if args.min_valid_frames > 0 and min_ge1 < args.min_valid_frames:
            row["status"] = "skipped_insufficient_detections"
            row["elapsed_sec"] = round(time.perf_counter() - t0, 4)
            return row, failure_rows

        processed_kpts = apply_low_confidence_policy(sampled_frames, args.kpt_conf, args.kpt_policy)
        packed = pack_csr_records(
            sampled_frames,
            processed_kpts,
            width=width,
            height=height,
            kpt_conf=args.kpt_conf,
        )

        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_path,
            **packed,
            fps=np.float32(fps),
            width=np.int32(width),
            height=np.int32(height),
            total_frames=np.int32(total_frames),
            sampled_frames=np.int32(sampled_frames_seen),
            frame_step=np.int32(args.stride),
            min_persons=np.int32(args.min_persons),
            kpt_conf=np.float32(args.kpt_conf),
            kpt_policy=np.array(args.kpt_policy),
            model_name=np.array(model_tag),
            imgsz=np.int32(args.imgsz),
            rel_path=np.array(rel_path),
            group=np.array(group),
            class_label=np.array(class_label),
        )

        if args.save_json:
            meta = {
                "rel_path": rel_path,
                "group": group,
                "class_label": class_label,
                "model": model_tag,
                "imgsz": args.imgsz,
                "width": width,
                "height": height,
                "fps": round(fps, 4),
                "total_frames": total_frames,
                "sampled_frames": sampled_frames_seen,
                "frame_step": args.stride,
                "min_persons": args.min_persons,
                "kpt_conf": args.kpt_conf,
                "kpt_policy": args.kpt_policy,
            }
            save_video_json(json_path, meta, sampled_frames)

        row["status"] = "saved"
        row["output_npz"] = str(npz_path)
        row["elapsed_sec"] = round(time.perf_counter() - t0, 4)
        return row, failure_rows
    except Exception as exc:
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["elapsed_sec"] = round(time.perf_counter() - t0, 4)
        return row, failure_rows
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def write_summary_csv(rows: List[Dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def write_failure_csv(rows: List[Dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FAILURE_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def run_for_model(
    model_tag: str,
    weights: str,
    root: Path,
    videos: List[Path],
    args: argparse.Namespace,
    device: str,
) -> Dict:
    """Load one YOLOv8-pose model and process all collected videos."""
    use_half = bool(args.half and device.lower() != "cpu")
    model_out_dir = Path(args.output) / model_tag
    model_out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n[Model: {model_tag}] Loading '{weights}' on device='{device}' "
        f"(imgsz={args.imgsz}, half={use_half}, kpt_conf={args.kpt_conf}, "
        f"kpt_policy={args.kpt_policy}, track={args.track})"
    )
    model = YOLO(weights)

    t_start = time.perf_counter()
    rows: List[Dict] = []
    failure_rows: List[Dict] = []
    status_counts: Dict[str, int] = {}
    stats = RunStats()

    iterator = tqdm(videos, desc=f"{model_tag}@{args.imgsz}", unit="video")
    for video_path in iterator:
        row, failures = process_video(
            model=model,
            model_tag=model_tag,
            video_path=video_path,
            root=root,
            model_out_dir=model_out_dir,
            args=args,
            device=device,
            use_half=use_half,
            stats=stats,
        )
        rows.append(row)
        failure_rows.extend(failures)
        st = row["status"]
        status_counts[st] = status_counts.get(st, 0) + 1

    total_elapsed = round(time.perf_counter() - t_start, 3)
    summary_csv = model_out_dir / "summary.csv"
    write_summary_csv(rows, summary_csv)
    failure_csv = model_out_dir / "failure_cases.csv"
    write_failure_csv(failure_rows, failure_csv)

    report = stats.to_report()
    config = {
        "model_tag": model_tag,
        "weights": weights,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "kpt_conf": args.kpt_conf,
        "kpt_policy": args.kpt_policy,
        "min_kpts": args.min_kpts,
        "min_persons": args.min_persons,
        "stride": args.stride,
        "track": args.track,
        "tracker": args.tracker if args.track else "",
        "device": device,
        "half": use_half,
    }
    checklist = {
        "13_model_and_resolution": f"{model_tag} ({weights}) @ {args.imgsz}",
        "14_raw_keypoints_per_frame": "All sampled frames saved as CSR arrays (x, y, conf) in pixel coordinates.",
        "15_detection_rate": "Per-video in summary.csv; overall/by_group/by_class in detection_report.json.",
        "16_keypoint_confidence_distribution": "Overall/by_group/by_class (Fight vs NonFight) in detection_report.json.",
        "17_failure_case_inspection": f"--save-failure-cases={args.save_failure_cases}, --save-annotated={args.save_annotated}",
        "18_low_confidence_keypoint_policy": f"policy={args.kpt_policy} at conf<{args.kpt_conf}; raw keypoints preserved, keypoint_valid saved",
    }
    detection_report = {"checklist_phase2": checklist, "config": config, **report}
    detection_report_path = model_out_dir / "detection_report.json"
    write_json(detection_report_path, detection_report)

    manifest = {
        "model_tag": model_tag,
        "weights": weights,
        "imgsz": args.imgsz,
        "kpt_conf": args.kpt_conf,
        "kpt_policy": args.kpt_policy,
        "device": device,
        "half": use_half,
        "input": str(root.resolve()),
        "output_dir": str(model_out_dir.resolve()),
        "total_videos": len(videos),
        "status_counts": status_counts,
        "elapsed_sec": total_elapsed,
        "aggregate_detection_rate": report["detection_rate"]["overall"],
        "aggregate_keypoint_confidence": report["keypoint_confidence"]["overall"],
        "detection_report": str(detection_report_path),
        "args": {k: v for k, v in vars(args).items()},
    }
    manifest_path = model_out_dir / "run_manifest.json"
    write_json(manifest_path, manifest)

    det = report["detection_rate"]["overall"]
    print(
        f"[Model: {model_tag}] Done in {total_elapsed:.1f}s | counts={status_counts}\n"
        f"  Detection rate (>=1 person): {det['det_rate_ge1'] * 100:.2f}% | "
        f"(>=2 persons): {det['det_rate_ge2'] * 100:.2f}% | "
        f"frames={det['sampled_frames']}\n"
        f"  By class: "
        + ", ".join(
            f"{k}: >=1={v['det_rate_ge1'] * 100:.2f}%, >=2={v['det_rate_ge2'] * 100:.2f}%"
            for k, v in report["detection_rate"]["by_class"].items()
        )
        + f"\n  Report: {detection_report_path}"
    )
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Phase 2 YOLOv8-pose extraction (model n @ 512) with detection/confidence reports.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--input",
        default="dataset",
        help="Input video file or dataset root directory.",
    )
    ap.add_argument(
        "--output",
        default="pose_outputs",
        help="Output root directory (subdirectories created per model).",
    )
    ap.add_argument(
        "--models",
        "--model",
        dest="models",
        nargs="+",
        default=["n"],
        help="YOLOv8-pose model size(s) or weight paths: n, s, m, l, x (e.g. --models n s).",
    )
    ap.add_argument(
        "--imgsz",
        type=int,
        default=512,
        help="YOLO inference image size (checklist choice: 512).",
    )
    ap.add_argument(
        "--min-persons",
        type=int,
        default=2,
        help="Person count defining a valid/keep frame for detection rate and HUD (frames are never dropped).",
    )
    ap.add_argument(
        "--max-persons",
        type=int,
        default=0,
        help="Maximum persons to keep per frame (0 = keep all).",
    )
    ap.add_argument(
        "--min-valid-frames",
        type=int,
        default=0,
        help="Optional: skip saving videos with fewer than this many frames containing >=1 person (0 = save all).",
    )
    ap.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Person detection confidence threshold.",
    )
    ap.add_argument(
        "--iou",
        type=float,
        default=0.7,
        help="NMS IoU threshold.",
    )
    ap.add_argument(
        "--kpt-conf",
        type=float,
        default=0.25,
        help="Keypoint confidence threshold for validity mask and low-confidence policy.",
    )
    ap.add_argument(
        "--kpt-policy",
        choices=KPT_POLICIES,
        default="mask",
        help="Low-confidence keypoint policy (raw keypoints always kept; result in keypoints_processed).",
    )
    ap.add_argument(
        "--min-kpts",
        type=int,
        default=0,
        help="Minimum visible keypoints (conf >= --kpt-conf) per person (0 = disable).",
    )
    ap.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Process every Nth frame (1 = all frames).",
    )
    ap.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum sampled frames per video (0 = no limit).",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for predict mode (ignored when --track is set).",
    )
    ap.add_argument(
        "--device",
        default="auto",
        help="Inference device: auto, cpu, 0, 0,1, etc.",
    )
    ap.add_argument(
        "--half",
        action="store_true",
        help="Use FP16 inference on CUDA devices.",
    )
    ap.add_argument(
        "--track",
        action="store_true",
        help="Enable multi-object tracking to assign persistent person track IDs.",
    )
    ap.add_argument(
        "--tracker",
        default="bytetrack.yaml",
        help="Ultralytics tracker config when --track is enabled.",
    )
    ap.add_argument(
        "--depth",
        type=int,
        default=2,
        help="Folder grouping depth relative to dataset root (2 -> train/Fight).",
    )
    ap.add_argument(
        "--groups",
        nargs="+",
        default=None,
        help="Optional group names to include (e.g. train/Fight val/Fight).",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of videos processed (0 = all).",
    )
    ap.add_argument(
        "--per-group-limit",
        type=int,
        default=0,
        help="Max videos per group (e.g. 4 for a stratified sample across splits/classes; 0 = all).",
    )
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip videos whose output .npz already exists (stats read from existing file).",
    )
    ap.add_argument(
        "--save-json",
        action="store_true",
        help="Also export per-video poses for all sampled frames as JSON.",
    )
    ap.add_argument(
        "--save-annotated",
        action="store_true",
        help="Also save annotated MP4 videos with drawn skeletons and detection/failure HUD.",
    )
    ap.add_argument(
        "--save-failure-cases",
        action="store_true",
        help="Save annotated still frames of flagged failure cases for visual inspection.",
    )
    ap.add_argument(
        "--max-failure-cases",
        type=int,
        default=5,
        help="Maximum failure-case stills saved per video.",
    )
    ap.add_argument(
        "--small-box-ratio",
        type=float,
        default=0.02,
        help="Flag a person box smaller than this fraction of frame area as a failure case.",
    )
    return ap


def validate_args(args: argparse.Namespace) -> None:
    if args.imgsz < 64:
        raise ValueError("--imgsz must be >= 64.")
    if args.min_persons < 1:
        raise ValueError("--min-persons must be >= 1.")
    if args.max_persons < 0:
        raise ValueError("--max-persons must be >= 0.")
    if args.max_persons > 0 and args.max_persons < args.min_persons:
        raise ValueError("--max-persons cannot be less than --min-persons.")
    if args.min_valid_frames < 0:
        raise ValueError("--min-valid-frames must be >= 0.")
    if args.stride < 1:
        raise ValueError("--stride must be >= 1.")
    if args.per_group_limit < 0:
        raise ValueError("--per-group-limit must be >= 0.")
    if args.max_frames < 0:
        raise ValueError("--max-frames must be >= 0.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1.")
    if args.max_failure_cases < 0:
        raise ValueError("--max-failure-cases must be >= 0.")
    if not (0.0 <= args.conf <= 1.0):
        raise ValueError("--conf must be between 0.0 and 1.0.")
    if not (0.0 <= args.iou <= 1.0):
        raise ValueError("--iou must be between 0.0 and 1.0.")
    if not (0.0 <= args.kpt_conf <= 1.0):
        raise ValueError("--kpt-conf must be between 0.0 and 1.0.")
    if not (0 <= args.min_kpts <= 17):
        raise ValueError("--min-kpts must be between 0 and 17.")
    if not (0.0 <= args.small_box_ratio <= 1.0):
        raise ValueError("--small-box-ratio must be between 0.0 and 1.0.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    try:
        validate_args(args)
        models = resolve_models(args.models)
        root, videos = collect_videos(
            input_path=Path(args.input),
            depth=args.depth,
            groups=args.groups,
            limit=args.limit,
            per_group_limit=args.per_group_limit,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if not videos:
        print(f"No matching videos found under '{args.input}'.", file=sys.stderr)
        return 1

    device = resolve_device(args.device)
    print(
        f"Found {len(videos)} video(s) under '{root}' | "
        f"models={[t for t, _ in models]} | imgsz={args.imgsz} | "
        f"kpt_policy={args.kpt_policy} (conf<{args.kpt_conf})"
    )

    for model_tag, weights in models:
        run_for_model(
            model_tag=model_tag,
            weights=weights,
            root=root,
            videos=videos,
            args=args,
            device=device,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

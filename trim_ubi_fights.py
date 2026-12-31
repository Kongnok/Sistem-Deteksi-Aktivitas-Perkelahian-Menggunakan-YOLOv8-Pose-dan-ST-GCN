"""Trim untrimmed UBI-Fights videos into short 5s clips using frame-level CSV annotations.

Reads:
  - ``dataset/UBI-Fight/Fight/*.mp4`` and ``NonFight/*.mp4``
  - ``dataset/UBI-Fight/annotation/<stem>.csv`` (one 0/1 label per frame)

Writes (non-destructive; original videos untouched):
  - ``<output>/Fight/<stem>.mp4``     (longest contiguous fight segment, up to ``--clip-frames`` frames, 100% pure Fight)
  - ``<output>/NonFight/<stem>.mp4``  (``--clip-frames`` active NonFight window, chosen by motion energy or middle)
  - ``metadata/ubi_trimmed_manifest.csv`` (exact frame ranges, fight fraction, skip reasons)

By default, 1 clip per source video is extracted so clip counts and durations
match RWF-2000 (~150 frames @ 30 fps) with zero intra-video duplication.

Examples:
    python trim_ubi_fights.py
    python trim_ubi_fights.py --output dataset_ubi_trimmed --clip-frames 150 --nonfight-mode motion
    python trim_ubi_fights.py --dry-run
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def load_annotations(csv_path: Path) -> np.ndarray:
    lines = [l.strip() for l in csv_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return np.asarray([1 if float(l) > 0.5 else 0 for l in lines], dtype=np.int8)


def find_contiguous_segments(labels: np.ndarray) -> List[Tuple[int, int]]:
    """Return inclusive-exclusive ``(start, end)`` ranges where ``labels == 1``."""
    padded = np.concatenate(([0], labels, [0]))
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def choose_fight_window(
    labels: np.ndarray,
    clip_frames: int,
    min_fight_frames: int,
) -> Optional[Tuple[int, int, str]]:
    """Pick the best pure-Fight ``(start, end)`` window from contiguous positive segments."""
    segs = find_contiguous_segments(labels)
    if not segs:
        return None
    best_s, best_e = max(segs, key=lambda se: se[1] - se[0])
    seg_len = best_e - best_s
    if seg_len < min_fight_frames:
        return None
    if seg_len <= clip_frames:
        return best_s, best_e, "pure_short"
    # Center the clip_frames window inside the longest contiguous fight segment.
    start = best_s + (seg_len - clip_frames) // 2
    return start, start + clip_frames, "pure_centered"


def choose_nonfight_window(
    video_path: Path,
    total_frames: int,
    clip_frames: int,
    mode: str = "motion",
    sample_step: int = 10,
) -> Tuple[int, int, str]:
    """Pick a ``clip_frames`` NonFight window (highest motion energy or middle).

    Uses ``cap.grab()`` for skipped frames and caps very long videos to a
    deterministic 3000-frame evenly spaced probe span for speed.
    """
    if total_frames <= clip_frames:
        return 0, total_frames, "full_short"
    if mode == "middle":
        start = (total_frames - clip_frames) // 2
        return start, start + clip_frames, "middle"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        start = (total_frames - clip_frames) // 2
        return start, start + clip_frames, "middle_fallback"

    # For very long CCTV videos (>3600 frames = 2 min), probe evenly spaced
    # candidate frames across the video instead of decoding every frame.
    if total_frames > 3600:
        n_probes = 12
        starts = np.linspace(0, total_frames - clip_frames, n_probes).astype(int)
        best_s, best_e = int(starts[0]), -1.0
        for st in starts:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(st))
            ok1, f1 = cap.read()
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(st + min(clip_frames - 1, 60)))
            ok2, f2 = cap.read()
            if ok1 and ok2:
                g1 = cv2.resize(cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY), (96, 54)).astype(np.float32)
                g2 = cv2.resize(cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY), (96, 54)).astype(np.float32)
                sc = float(np.mean(np.abs(g2 - g1)))
                if sc > best_e:
                    best_e, best_s = sc, int(st)
        cap.release()
        return best_s, best_s + clip_frames, "motion_probe"

    prev = None
    energies: List[float] = []
    positions: List[int] = []
    idx = 0
    while idx < total_frames:
        if idx % sample_step == 0:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
            if prev is not None:
                energies.append(float(np.mean(np.abs(small - prev))))
                positions.append(idx)
            prev = small
        else:
            if not cap.grab():
                break
        idx += 1
    cap.release()

    if len(energies) < 2:
        start = (total_frames - clip_frames) // 2
        return start, start + clip_frames, "middle_fallback"

    win_samples = max(1, clip_frames // sample_step)
    arr = np.asarray(energies, dtype=np.float64)
    if arr.size <= win_samples:
        return 0, min(total_frames, clip_frames), "motion_full"
    csum = np.concatenate(([0.0], np.cumsum(arr)))
    sums = csum[win_samples:] - csum[:-win_samples]
    best_k = int(np.argmax(sums))
    start = max(0, min(total_frames - clip_frames, positions[best_k] - sample_step))
    return start, start + clip_frames, "motion_peak"


def write_trimmed_clip(src: Path, dst: Path, start: int, end: int) -> Tuple[int, float, int, int]:
    """Extract frames ``[start, end)`` from ``src`` into ``dst`` as mp4v. Returns (written, fps, w, h)."""
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {src}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if w <= 0 or h <= 0:
        cap.release()
        raise RuntimeError(f"Invalid dimensions for {src}: {w}x{h}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp), fourcc, fps if fps > 0 else 30.0, (w, h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open VideoWriter for {tmp}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    written = 0
    for _ in range(end - start):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        written += 1
    cap.release()
    writer.release()
    if written == 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Zero frames written for {src} [{start}:{end}]")
    tmp.replace(dst)
    return written, fps, w, h


def load_internal_dups(audit_json: Path) -> set:
    """Return second video stem from each UBI-internal exact-hash duplicate pair."""
    if not audit_json.is_file():
        return set()
    data = json.loads(audit_json.read_text(encoding="utf-8"))
    drop = set()
    for a, b in data.get("exact_hash_pairs", []):
        if a.startswith("UBI-Fight/") and b.startswith("UBI-Fight/"):
            drop.add(Path(b).stem)
    return drop


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Trim UBI-Fights videos using frame-level CSV annotations.")
    ap.add_argument("--input", default="dataset/UBI-Fight", help="Root containing Fight/, NonFight/, annotation/.")
    ap.add_argument("--output", default="dataset_ubi_trimmed", help="Output root for trimmed clips.")
    ap.add_argument("--manifest", default="metadata/ubi_trimmed_manifest.csv", help="Output CSV manifest path.")
    ap.add_argument("--audit-json", default="metadata/split_audit.json", help="Split audit JSON for dedup.")
    ap.add_argument("--clip-frames", type=int, default=150, help="Target clip length in frames (150 = 5s @ 30fps).")
    ap.add_argument("--min-fight-frames", type=int, default=64,
                    help="Skip Fight clips whose longest contiguous fight segment is shorter than this.")
    ap.add_argument("--nonfight-mode", choices=("motion", "middle"), default="motion",
                    help="Window selection strategy for NonFight videos.")
    ap.add_argument("--keep-dups", action="store_true", help="Do not skip internal UBI-Fight NonFight duplicates.")
    ap.add_argument("--balance-classes", action="store_true",
                    help="Trim majority class (dropping shortest windows first) for an exact 50/50 class split.")
    ap.add_argument("--split-ratios", default="",
                    help="Optional stratified train:test:Val ratio (e.g. 70:20:10). Empty = flat Fight/NonFight.")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for class-balance tie-breaking and splitting.")
    ap.add_argument("--dry-run", action="store_true", help="Compute manifest without writing video files.")
    args = ap.parse_args(argv)

    split_ratios: Optional[Tuple[float, float, float]] = None
    if args.split_ratios.strip():
        parts = [float(x.strip()) for x in args.split_ratios.split(":")]
        if len(parts) != 3 or any(p < 0 for p in parts) or sum(parts) <= 0:
            print(f"Error: invalid --split-ratios '{args.split_ratios}' (use e.g. 70:20:10)", file=sys.stderr)
            return 2
        total_r = sum(parts)
        split_ratios = (parts[0] / total_r, parts[1] / total_r, parts[2] / total_r)

    t0 = time.perf_counter()
    in_root = Path(args.input)
    ann_dir = in_root / "annotation"
    out_root = Path(args.output)
    if not ann_dir.is_dir():
        print(f"Error: annotation directory not found: {ann_dir}", file=sys.stderr)
        return 2

    dup_drop = set() if args.keep_dups else load_internal_dups(Path(args.audit_json))
    if dup_drop:
        print(f"Deduplicating {len(dup_drop)} UBI-internal exact-hash duplicate(s): {sorted(dup_drop)}")

    # Pass 1: select optimal windows for every eligible video (no video writes yet
    # so --balance-classes and --split-ratios can decide final keep/split cleanly).
    # Note: scan Fight first, then when --balance-classes is set, randomly
    # sample the NonFight pool down to len(Fight) (plus small reserve) BEFORE
    # running motion scans so we don't scan hundreds of excess long videos.
    candidates: Dict[str, List[Dict]] = {"Fight": [], "NonFight": []}
    rows: List[Dict] = []
    counts = {"saved": 0, "skipped": 0, "error": 0}
    rng = random.Random(args.seed)
    for cls in ("Fight", "NonFight"):
        cls_dir = in_root / cls
        if not cls_dir.is_dir():
            continue
        vids = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS)
        # Pre-filter duplicates and missing annotations cleanly.
        eligible_vids: List[Path] = []
        for vp in vids:
            if vp.stem in dup_drop:
                rows.append({
                    "source_rel": f"UBI-Fight/{cls}/{vp.name}", "class_label": cls, "split": "",
                    "status": "skipped", "reason": "internal_duplicate", "total_frames": 0,
                    "csv_frames": 0, "start_frame": "", "end_frame": "", "written_frames": 0,
                    "fight_frames_in_window": 0, "fight_frac": 0.0, "fps": 0.0,
                    "width": 0, "height": 0, "output_rel": "",
                })
                counts["skipped"] += 1
                continue
            if not (ann_dir / f"{vp.stem}.csv").is_file():
                rows.append({
                    "source_rel": f"UBI-Fight/{cls}/{vp.name}", "class_label": cls, "split": "",
                    "status": "skipped", "reason": "missing_annotation", "total_frames": 0,
                    "csv_frames": 0, "start_frame": "", "end_frame": "", "written_frames": 0,
                    "fight_frames_in_window": 0, "fight_frac": 0.0, "fps": 0.0,
                    "width": 0, "height": 0, "output_rel": "",
                })
                counts["skipped"] += 1
                continue
            eligible_vids.append(vp)

        if cls == "NonFight" and args.balance_classes and candidates["Fight"]:
            need = len(candidates["Fight"])
            if len(eligible_vids) > need:
                shuffled = eligible_vids[:]
                rng.shuffle(shuffled)
                keep_set = {p.name for p in shuffled[:need]}
                for vp in eligible_vids:
                    if vp.name not in keep_set:
                        rows.append({
                            "source_rel": f"UBI-Fight/{cls}/{vp.name}", "class_label": cls, "split": "",
                            "status": "skipped", "reason": "dropped_for_50_50_balance", "total_frames": 0,
                            "csv_frames": 0, "start_frame": "", "end_frame": "", "written_frames": 0,
                            "fight_frames_in_window": 0, "fight_frac": 0.0, "fps": 0.0,
                            "width": 0, "height": 0, "output_rel": "",
                        })
                        counts["skipped"] += 1
                eligible_vids = sorted(p for p in eligible_vids if p.name in keep_set)
                print(f"Pre-sampled {len(eligible_vids)} NonFight videos to match {need} Fight videos (50/50).")

        for vp in tqdm(eligible_vids, desc=f"plan UBI/{cls}", unit="vid"):
            row = {
                "source_rel": f"UBI-Fight/{cls}/{vp.name}",
                "class_label": cls,
                "split": "",
                "status": "",
                "reason": "",
                "total_frames": 0,
                "csv_frames": 0,
                "start_frame": "",
                "end_frame": "",
                "written_frames": 0,
                "fight_frames_in_window": 0,
                "fight_frac": 0.0,
                "fps": 0.0,
                "width": 0,
                "height": 0,
                "output_rel": "",
                "_src_path": str(vp),
            }
            csv_p = ann_dir / f"{vp.stem}.csv"
            try:
                labels = load_annotations(csv_p)
                cap = cv2.VideoCapture(str(vp))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                cap.release()
                row["total_frames"] = total_frames
                row["csv_frames"] = int(labels.size)
                row["fps"] = round(fps, 3)

                if cls == "Fight":
                    pick = choose_fight_window(labels, args.clip_frames, args.min_fight_frames)
                    if pick is None:
                        row["status"] = "skipped"
                        row["reason"] = "no_fight_segment_ge_min" if int(labels.sum()) > 0 else "zero_fight_annotation"
                        counts["skipped"] += 1
                        rows.append(row)
                        continue
                    s, e, reason = pick
                else:
                    s, e, reason = choose_nonfight_window(vp, total_frames, args.clip_frames, mode=args.nonfight_mode)

                e = min(e, total_frames if total_frames > 0 else e, int(labels.size))
                ff = int(labels[s:e].sum())
                row.update(
                    start_frame=s,
                    end_frame=e,
                    written_frames=e - s,
                    fight_frames_in_window=ff,
                    fight_frac=round(ff / max(1, e - s), 4),
                    reason=reason,
                )
                candidates[cls].append(row)
                rows.append(row)
            except Exception as exc:  # noqa: BLE001
                row["status"] = "error"
                row["reason"] = f"{type(exc).__name__}: {exc}"
                counts["error"] += 1
                rows.append(row)

    # Optional 50/50 class balancing: drop shortest clips first from the majority class.
    if args.balance_classes and candidates["Fight"] and candidates["NonFight"]:
        target_n = min(len(candidates["Fight"]), len(candidates["NonFight"]))
        for cls in ("Fight", "NonFight"):
            pool = candidates[cls]
            if len(pool) > target_n:
                # Sort longest first (tie-break deterministically by source_rel), drop tail.
                pool.sort(key=lambda r: (-int(r["written_frames"]), r["source_rel"]))
                for dropped in pool[target_n:]:
                    dropped["status"] = "skipped"
                    dropped["reason"] = "dropped_for_50_50_balance"
                    counts["skipped"] += 1
                candidates[cls] = pool[:target_n]
        print(f"Balanced 50/50 -> {target_n} Fight, {target_n} NonFight ({2 * target_n} total)")

    # Optional stratified split (e.g. 70:20:10 -> train:test:Val).
    rng = random.Random(args.seed)
    for cls in ("Fight", "NonFight"):
        pool = candidates[cls]
        if split_ratios is not None:
            names = sorted(pool, key=lambda r: r["source_rel"])
            rng.shuffle(names)
            n = len(names)
            n_train = round(n * split_ratios[0])
            n_test = round(n * split_ratios[1])
            for r_ in names[:n_train]:
                r_["split"] = "train"
            for r_ in names[n_train : n_train + n_test]:
                r_["split"] = "test"
            for r_ in names[n_train + n_test :]:
                r_["split"] = "Val"

    # Pass 2: write trimmed clips.
    to_write = candidates["Fight"] + candidates["NonFight"]
    for row in tqdm(to_write, desc="write UBI clips", unit="vid"):
        vp = Path(row["_src_path"])
        cls = row["class_label"]
        s, e = int(row["start_frame"]), int(row["end_frame"])
        out_rel = f"{row['split']}/{cls}/{vp.name}" if row["split"] else f"{cls}/{vp.name}"
        out_path = out_root / out_rel
        try:
            if args.dry_run:
                row["status"] = "dry_run"
                row["output_rel"] = out_rel
            else:
                written, fps_out, w, h = write_trimmed_clip(vp, out_path, s, e)
                row.update(status="saved", written_frames=written, fps=round(fps_out, 3),
                           width=w, height=h, output_rel=out_rel)
            counts["saved"] += 1
        except Exception as exc:  # noqa: BLE001
            row["status"] = "error"
            row["reason"] = f"{type(exc).__name__}: {exc}"
            counts["error"] += 1

    # Strip internal path key before writing CSV.
    for row in rows:
        row.pop("_src_path", None)

    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    elapsed = time.perf_counter() - t0
    fight_saved = sum(1 for r in rows if r["class_label"] == "Fight" and r["status"] in ("saved", "dry_run"))
    nonfight_saved = sum(1 for r in rows if r["class_label"] == "NonFight" and r["status"] in ("saved", "dry_run"))
    split_summary = dict(sorted(Counter((r["split"], r["class_label"]) for r in rows if r["status"] in ("saved", "dry_run")).items()))
    print(
        f"\nDone in {elapsed:.1f}s | counts={counts} | "
        f"Fight={fight_saved}, NonFight={nonfight_saved} -> {out_root}\n"
        f"Splits: {split_summary}\n"
        f"Manifest: {manifest_path}"
    )
    return 0 if counts["error"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

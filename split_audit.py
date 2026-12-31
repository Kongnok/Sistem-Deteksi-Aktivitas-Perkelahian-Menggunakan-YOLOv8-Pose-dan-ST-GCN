"""Dataset & split audit on the current frozen splits + UBI-Fights folder.

Run:
    python split_audit.py

Writes ``metadata/split_audit.json`` with:
  - rel_path overlap between train/val/test split folders
  - video count, frame count, FPS, resolution per group
  - exact and near perceptual-hash duplicate pairs (within/across splits,
    and cross-dataset against dataset/UBI-Fight)
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
SPLIT_FOLDERS = {"train": "train", "val": "Val", "test": "test"}
UBI_ROOT = Path("dataset/UBI-Fight")
OUT = Path("metadata/split_audit.json")


def dhash(frame: np.ndarray, hash_size: int = 8) -> int:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def video_hashes(path: Path) -> List[int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out = []
    for pos in sorted(set([0, n // 2, max(0, n - 1)])) if n > 0 else [0]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, frame = cap.read()
        if ok:
            out.append(dhash(frame))
    cap.release()
    return out


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def main() -> None:
    split_paths: Dict[str, set] = {}
    group_stats: Dict[str, Dict] = {}
    for split, folder in SPLIT_FOLDERS.items():
        paths = set()
        for cls in ("Fight", "NonFight"):
            d = Path("dataset") / folder / cls
            if not d.is_dir():
                continue
            key = f"{split}/{cls}"
            st = {"clips": 0, "frames_150": 0, "fps_30": 0, "bad": 0}
            for p in sorted(d.iterdir()):
                if p.suffix.lower() not in VIDEO_EXTS:
                    continue
                rel = f"{split}/{cls}/{p.name}"
                paths.add(rel)
                st["clips"] += 1
                cap = cv2.VideoCapture(str(p))
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                st["frames_150"] += int(n == 150)
                st["fps_30"] += int(abs(fps - 30.0) < 0.01)
                st["bad"] += int(not cap.isOpened() or n <= 0)
                cap.release()
            group_stats[key] = st
        split_paths[split] = paths

    overlaps = {}
    names = list(split_paths.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlaps[f"{a}__{b}"] = sorted(split_paths[a] & split_paths[b])

    # Perceptual hashes for all frozen split videos + UBI-Fight folder videos.
    hashes: Dict[str, List[int]] = {}
    source: Dict[str, str] = {}
    for split, rels in split_paths.items():
        for rel in sorted(rels):
            hashes[rel] = video_hashes(Path("dataset") / rel)
            source[rel] = "freeze_split"
    ubi_rels = []
    for cls in ("Fight", "NonFight"):
        d = UBI_ROOT / cls
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in VIDEO_EXTS:
                    rel = f"UBI-Fight/{cls}/{p.name}"
                    ubi_rels.append(rel)
                    hashes[rel] = video_hashes(p)
                    source[rel] = "UBI-Fights"

    # Duplicate criterion: >=2 of 3 sampled frames share the exact dHash
    # (single matching frames are common for static CCTV backgrounds).
    exact = set()
    near = set()
    rels = sorted(hashes.keys())
    for i in range(len(rels)):
        a = rels[i]
        ha = hashes[a]
        if not ha:
            continue
        for j in range(i + 1, len(rels)):
            b = rels[j]
            hb = hashes[b]
            if not hb:
                continue
            matches = sum(1 for x, y in zip(ha, hb) if x == y)
            if matches >= 2:
                exact.add((a, b))
            elif matches == 1 and hamming(ha[0], hb[0]) <= 4:
                near.add((a, b))

    cross_ubi = sorted((a, b) for a, b in exact if source[a] != source[b])
    split_dups = sorted((a, b) for a, b in exact
                        if source[a] == "freeze_split" and source[b] == "freeze_split")
    out = {
        "split_rel_path_overlap": overlaps,
        "group_stats": group_stats,
        "hashed_videos": len(hashes),
        "ubi_folder_clips": len(ubi_rels),
        "exact_hash_pair_count": len(exact),
        "exact_hash_pairs": sorted(exact)[:100],
        "exact_cross_dataset_pairs": cross_ubi[:100],
        "exact_cross_dataset_pair_count": len(cross_ubi),
        "exact_within_frozen_split_pairs": split_dups[:100],
        "exact_within_frozen_split_pair_count": len(split_dups),
        "near_first_frame_pair_count": len(near),
        "near_first_frame_pairs": sorted(near)[:100],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Split overlaps: { {k: len(v) for k, v in overlaps.items()} }")
    print(f"Group stats: {json.dumps(group_stats)}")
    print(f"Hashed videos: {len(hashes)} | exact dup pairs: {len(exact)} "
          f"(cross-dataset {len(cross_ubi)}, within frozen split {len(split_dups)}) | "
          f"near pairs: {len(near)}")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()

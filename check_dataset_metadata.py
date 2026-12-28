import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def get_video_meta(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "error": "unreadable",
            "frames": None,
            "fps": None,
            "width": None,
            "height": None,
            "duration_sec": None,
        }
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = (frame_count / fps) if fps > 0 else None
        return {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "error": "",
            "frames": frame_count,
            "fps": round(fps, 4),
            "width": width,
            "height": height,
            "duration_sec": round(duration, 4) if duration is not None else None,
        }
    finally:
        cap.release()


def summarize(items):
    ok = [x for x in items if not x.get("error")]
    bad = [x for x in items if x.get("error")]

    def stats(key):
        vals = [x[key] for x in ok if x.get(key) is not None]
        if not vals:
            return None
        return {
            "min": min(vals),
            "max": max(vals),
            "mean": round(sum(vals) / len(vals), 4),
        }

    res_counts = defaultdict(int)
    fps_counts = defaultdict(int)
    for x in ok:
        res_counts[f"{x['width']}x{x['height']}"] += 1
        fps_counts[str(round(x["fps"], 3))] += 1
    top_res = sorted(res_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    top_fps = sorted(
        fps_counts.items(),
        key=lambda kv: (-kv[1], float(kv[0]) if kv[0] else 0),
    )[:10]
    total_bytes = sum(x["size_bytes"] for x in ok)
    return {
        "total_files": len(items),
        "readable": len(ok),
        "unreadable": len(bad),
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "duration_sec": stats("duration_sec"),
        "frames": stats("frames"),
        "fps": stats("fps"),
        "width": stats("width"),
        "height": stats("height"),
        "top_resolutions": top_res,
        "top_fps": top_fps,
        "unreadable_files": [x["path"] for x in bad[:20]],
    }


def collect_videos(root: Path):
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            yield p


def group_key(root: Path, path: Path, depth: int):
    rel = path.relative_to(root)
    parts = rel.parts
    if len(parts) <= depth:
        return str(Path(*parts[:-1])) if len(parts) > 1 else "."
    return str(Path(*parts[:depth]))


def maybe_mark_long_video(path: Path, duration_sec, minutes_threshold: float, suffix: str, dry_run: bool):
    """Rename videos longer than threshold by appending suffix before extension.

    Returns (new_path, renamed_bool).
    """
    if not minutes_threshold or minutes_threshold <= 0 or duration_sec is None:
        return path, False
    if duration_sec <= minutes_threshold * 60:
        return path, False
    if path.stem.endswith(suffix):
        return path, False

    new_path = path.with_name(f"{path.stem}{suffix}{path.suffix}")
    if new_path.exists():
        i = 1
        while True:
            candidate = path.with_name(f"{path.stem}{suffix}_{i}{path.suffix}")
            if not candidate.exists():
                new_path = candidate
                break
            i += 1

    if not dry_run:
        path.rename(new_path)
    return new_path, True


def to_csv_row(root: Path, meta: dict, depth: int, marked_long: bool = False, original_path: str = ""):
    path = Path(meta["path"])
    try:
        rel_path = str(path.relative_to(root))
    except ValueError:
        rel_path = str(path)
    original_rel = ""
    if original_path:
        try:
            original_rel = str(Path(original_path).relative_to(root))
        except ValueError:
            original_rel = original_path
    return {
        "rel_path": rel_path,
        "group": group_key(root, path, depth),
        "file_name": path.name,
        "extension": path.suffix.lower(),
        "size_bytes": meta.get("size_bytes"),
        "size_mb": round((meta.get("size_bytes") or 0) / (1024 * 1024), 4),
        "readable": not bool(meta.get("error")),
        "error": meta.get("error") or "",
        "frames": meta.get("frames"),
        "fps": meta.get("fps"),
        "width": meta.get("width"),
        "height": meta.get("height"),
        "duration_sec": meta.get("duration_sec"),
        "duration_min": round(meta["duration_sec"] / 60, 4) if meta.get("duration_sec") is not None else None,
        "marked_long": marked_long,
        "original_rel_path": original_rel,
    }


def write_csv(rows, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "rel_path",
        "group",
        "file_name",
        "extension",
        "size_bytes",
        "size_mb",
        "readable",
        "error",
        "frames",
        "fps",
        "width",
        "height",
        "duration_sec",
        "duration_min",
        "marked_long",
        "original_rel_path",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Check video dataset metadata.")
    ap.add_argument("root", nargs="?", default="dataset", help="Dataset root directory")
    ap.add_argument("--depth", type=int, default=2, help="Grouping depth relative to root")
    ap.add_argument("--limit", type=int, default=0, help="Limit number of videos scanned (0 = all)")
    ap.add_argument("--json-out", default="", help="Write full per-file metadata JSON to this path")
    ap.add_argument("--csv-out", default="", help="Write per-file metadata CSV to this path")
    ap.add_argument("--per-file", action="store_true", help="Print per-file metadata lines as JSON")
    ap.add_argument("--no-summary", action="store_true", help="Skip printed summary (useful with --csv-out)")
    ap.add_argument(
        "--rename-longer-than-minutes",
        type=float,
        default=0,
        help="Rename videos longer than this many minutes by appending --long-suffix (e.g. 20). 0 disables renaming.",
    )
    ap.add_argument(
        "--long-suffix",
        default="_20+",
        help="Suffix appended to the filename stem when marking long videos (default: _20+).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be renamed without changing files.",
    )
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"Root not found: {root}", file=sys.stderr)
        sys.exit(2)

    videos = list(collect_videos(root))
    total_found = len(videos)
    if args.limit and args.limit > 0:
        videos = videos[: args.limit]

    groups = defaultdict(list)
    all_items = []
    csv_rows = []
    renamed_count = 0
    for i, path in enumerate(videos, 1):
        meta = get_video_meta(path)
        original_path = meta["path"]
        new_path, renamed = maybe_mark_long_video(
            path,
            meta.get("duration_sec"),
            args.rename_longer_than_minutes,
            args.long_suffix,
            args.dry_run,
        )
        if renamed:
            renamed_count += 1
            action = "Would rename" if args.dry_run else "Renamed"
            print(f"{action}: {path.name} -> {new_path.name}", file=sys.stderr)
            meta["path"] = str(new_path)

        all_items.append(meta)
        g = group_key(root, Path(meta["path"]), args.depth)
        groups[g].append(meta)
        csv_rows.append(to_csv_row(root, meta, args.depth, marked_long=renamed, original_path=original_path if renamed else ""))
        if args.per_file:
            print(json.dumps({**meta, "marked_long": renamed, "original_path": original_path if renamed else ""}, ensure_ascii=False))
        elif i % 200 == 0:
            print(f"Scanned {i}/{len(videos)}...", file=sys.stderr)

    report = {
        "root": str(root.resolve()),
        "total_videos_found": total_found,
        "scanned": len(videos),
        "rename_longer_than_minutes": args.rename_longer_than_minutes,
        "long_suffix": args.long_suffix,
        "dry_run": args.dry_run,
        "renamed_count": renamed_count,
        "overall": summarize(all_items),
        "groups": {k: summarize(v) for k, v in sorted(groups.items())},
    }

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump({"report": report, "files": all_items}, f, ensure_ascii=False, indent=2)
        print(f"Wrote JSON report to {out_path}", file=sys.stderr)

    if args.csv_out:
        out_path = Path(args.csv_out)
        write_csv(csv_rows, out_path)
        print(f"Wrote CSV to {out_path}", file=sys.stderr)

    if args.no_summary:
        return

    # Human-readable summary
    print(f"Dataset root: {report['root']}")
    print(f"Videos found: {report['total_videos_found']} (scanned: {report['scanned']})")
    if args.rename_longer_than_minutes and args.rename_longer_than_minutes > 0:
        mode = " (dry-run)" if args.dry_run else ""
        print(f"Renamed long videos (> {args.rename_longer_than_minutes} min){mode}: {renamed_count}")
    o = report["overall"]
    print("\n== Overall ==")
    print(f"  readable: {o['readable']}  unreadable: {o['unreadable']}")
    print(f"  total size: {o['total_size_mb']} MB")
    print(f"  duration_sec: {o['duration_sec']}")
    print(f"  frames: {o['frames']}")
    print(f"  fps: {o['fps']}")
    print(f"  width: {o['width']}")
    print(f"  height: {o['height']}")
    print(f"  top resolutions: {o['top_resolutions']}")
    print(f"  top fps: {o['top_fps']}")
    if o["unreadable_files"]:
        print(f"  unreadable (sample): {o['unreadable_files']}")

    print("\n== By group ==")
    for name, g in report["groups"].items():
        print(f"[{name}] count={g['total_files']} readable={g['readable']} unreadable={g['unreadable']} size_mb={g['total_size_mb']}")
        print(f"  duration_sec={g['duration_sec']}")
        print(f"  frames={g['frames']} fps={g['fps']}")
        w = g["width"]
        h = g["height"]
        print(
            f"  resolution WxH min=({w['min'] if w else None},{h['min'] if h else None}) "
            f"max=({w['max'] if w else None},{h['max'] if h else None})"
        )
        print(f"  top_resolutions={g['top_resolutions'][:5]}")
        print(f"  top_fps={g['top_fps'][:5]}")


if __name__ == "__main__":
    main()

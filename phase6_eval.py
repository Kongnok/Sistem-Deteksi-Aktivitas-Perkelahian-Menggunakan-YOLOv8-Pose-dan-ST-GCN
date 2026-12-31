"""Phase 6: Comprehensive evaluation, error analysis, and simple baselines.

Covers Project Progress Checklist items 40-45:
  40. Accuracy, precision, recall, F1, ROC-AUC on test (window & clip level).
  41. Confusion matrix & FN-vs-FP threshold trade-off table.
  42. Window-level & clip-level metrics (pooled, RWF-2000, UBI-Fights, regimes).
  43. Error analysis: categorizes every misclassified test clip into failure
      modes using Phase 3 tracking metrics (pose failure 0p, partial pose 1p,
      tracking instability, model failure on clean ge2p) + saves visual sheets.
  44. Cross-dataset matrix (loads phase5_runs/final424_cross_dataset_matrix.json).
  45. Simple baselines on the exact same test clips:
        - RGB motion-energy heuristic (frame-diff magnitude, threshold fit on val)
        - Skeleton mean-velocity heuristic (threshold fit on val)

Writes outputs under ``phase6_evaluation/``.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.getcwd())
from skeleton_preprocessor import CH_VALID, CH_VX, CH_VY
from stgcn_train import TrainConfig, WindowDataset, _infer_source_dataset, build_model, aggregate_clip_predictions

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


DATA_ROOT = Path("phase4_windows_yolov8s_424")
TRACK_SUMMARY = Path("tracked_outputs/yolov8s-pose_424/tracking_summary.csv")
OUT_DIR = Path("phase6_evaluation")
PRIMARY_CKPT = Path("phase5_runs/final424_combined/20261231_060330/best_checkpoint.pt")
SMALL_CKPT = Path("phase5_runs/small_reg_combined/20261231_064337/best_checkpoint.pt")
CROSS_MATRIX = Path("phase5_runs/final424_cross_dataset_matrix.json")


def metrics(ys: List[int], probs: List[float], thresh: float = 0.5) -> Dict:
    preds = [int(p >= thresh) for p in probs]
    cm = confusion_matrix(ys, preds, labels=[0, 1])
    return {
        "n": len(ys),
        "n_pos": int(sum(ys)),
        "threshold": round(float(thresh), 3),
        "accuracy": round(float(accuracy_score(ys, preds)), 4),
        "precision": round(float(precision_score(ys, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(ys, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(ys, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(ys, probs)) if len(set(ys)) > 1 else float("nan"), 4),
        "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
    }


def resolve_video_path(rel_path: str) -> Optional[Path]:
    rel = rel_path.replace("\\", "/")
    candidates = [
        Path("dataset") / rel,
        Path("dataset_ubi_trimmed") / rel,
    ]
    if rel.lower().startswith("val/"):
        candidates.append(Path("dataset") / ("Val/" + rel[4:]))
        candidates.append(Path("dataset_ubi_trimmed") / ("Val/" + rel[4:]))
    for c in candidates:
        if c.is_file():
            return c
    return None


def compute_motion_energy(video_path: Path, sample_step: int = 3) -> float:
    """Mean grayscale frame-difference energy (0..255) across a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.0
    prev = None
    diffs = []
    idx = 0
    while True:
        if idx % sample_step == 0:
            ok, frm = cap.read()
            if not ok:
                break
            g = cv2.resize(cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY), (96, 54)).astype(np.float32)
            if prev is not None:
                diffs.append(float(np.mean(np.abs(g - prev))))
            prev = g
        else:
            if not cap.grab():
                break
        idx += 1
    cap.release()
    return float(np.mean(diffs)) if diffs else 0.0


def fit_best_threshold(ys: List[int], scores: List[float]) -> float:
    lo, hi = float(np.min(scores)), float(np.max(scores))
    if hi <= lo:
        return lo
    grid = np.linspace(lo, hi, 101)
    best_th = max(grid, key=lambda th: f1_score(ys, [int(s >= th) for s in scores], zero_division=0))
    return float(best_th)


def get_logits(model, ds: WindowDataset, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(ds, batch_size=128, shuffle=False)
    outs, ys = [], []
    model.eval()
    with torch.no_grad():
        for x, y, _ in loader:
            outs.append(model(x.to(device)).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(outs, 0), np.concatenate(ys, 0)


def nll_temp(temp: float, logits: np.ndarray, ys: np.ndarray) -> float:
    s = logits / max(temp, 1e-3)
    s -= s.max(axis=1, keepdims=True)
    p = np.exp(s) / np.exp(s).sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(ys)), ys], 1e-7, 1.0))))


def softmax_p1(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    s = logits / temp
    s -= s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return (e / e.sum(axis=1, keepdims=True))[:, 1]


def clip_scores_with_meta(ys: np.ndarray, probs: np.ndarray, meta: List[Dict]) -> List[Dict]:
    by_clip: Dict[str, List[Tuple[int, float, Dict]]] = {}
    for y, p, row in zip(ys.tolist(), probs.tolist(), meta):
        by_clip.setdefault(str(row["rel_path"]), []).append((int(y), float(p), row))
    out = []
    for rel, items in sorted(by_clip.items()):
        pr = [it[1] for it in items]
        r0 = items[0][2]
        out.append({
            "rel_path": rel,
            "source_dataset": _infer_source_dataset(r0, rel),
            "person_regime": str(r0.get("person_regime", "")),
            "fallback_prediction": str(r0.get("fallback_prediction", "")),
            "y_true": items[0][0],
            "prob_mean": float(np.mean(pr)),
            "prob_topk": float(np.mean(sorted(pr, reverse=True)[: min(3, len(pr))])),
            "n_windows": len(items),
        })
    return out


def categorize_error(item: Dict, track_row: Dict) -> str:
    regime = item["person_regime"]
    if regime == "0p":
        return "pose_failure_0p"
    if regime == "1p":
        return "partial_pose_1p"
    det2 = float(track_row.get("det_rate_ge2") or 0.0)
    handovers = int(float(track_row.get("slot_handovers") or 0))
    sw = int(float(track_row.get("proxy_id_switches") or 0))
    if det2 < 0.30:
        return "pose_low_ge2_rate"
    if handovers >= 3 or sw >= 2:
        return "tracking_instability"
    return "model_failure_clean_ge2p"


def save_error_sheet(errors: List[Dict], out_path: Path, title: str, max_items: int = 8) -> None:
    tiles = []
    for item in errors[:max_items]:
        vp = resolve_video_path(item["rel_path"])
        if vp is None:
            continue
        cap = cv2.VideoCapture(str(vp))
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, nf // 2))
        ok, frm = cap.read()
        cap.release()
        if not ok:
            continue
        frm = cv2.resize(frm, (360, 202))
        label1 = f"{Path(item['rel_path']).stem} ({item['source_dataset'][:3]}) p={item['prob_mean']:.2f}"
        label2 = f"{item['error_type']} | true={item['y_true']} pred={item['y_pred']}"
        cv2.rectangle(frm, (0, 0), (360, 40), (0, 0, 0), -1)
        cv2.putText(frm, label1, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frm, label2, (6, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 220, 255), 1, cv2.LINE_AA)
        tiles.append(frm)
    if not tiles:
        return
    cols = 4
    while len(tiles) % cols != 0:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    canvas = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_ds = WindowDataset(DATA_ROOT, "val", use_velocity=True, persons=2, augment=False, load_ram=True)
    test_ds = WindowDataset(DATA_ROOT, "test", use_velocity=True, persons=2, augment=False, load_ram=True)

    # Load Phase 3 tracking metrics keyed by lowercase rel_path
    track_by_rel: Dict[str, Dict] = {}
    if TRACK_SUMMARY.is_file():
        with TRACK_SUMMARY.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                track_by_rel[row["rel_path"].replace("\\", "/").lower()] = row

    # Evaluate primary model (final424_combined) + compact flat-loss model (small_reg_combined)
    model_results = {}
    primary_clips = None
    for tag, ckpt_path in (("final424_combined", PRIMARY_CKPT), ("small_reg_combined", SMALL_CKPT)):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = TrainConfig(**ckpt["config"])
        model = build_model(cfg, 8).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        vl, vy = get_logits(model, val_ds, device)
        tl, ty = get_logits(model, test_ds, device)
        T = float(minimize_scalar(lambda t: nll_temp(t, vl, vy), bounds=(0.3, 10.0), method="bounded").x)
        vp_raw, tp_raw = softmax_p1(vl, 1.0), softmax_p1(tl, 1.0)
        vp_cal, tp_cal = softmax_p1(vl, T), softmax_p1(tl, T)
        vc = clip_scores_with_meta(vy, vp_cal, val_ds.meta)
        tc = clip_scores_with_meta(ty, tp_cal, test_ds.meta)
        tc_fb = [0.0 if c["person_regime"] == "0p" else c["prob_mean"] for c in tc]
        model_results[tag] = {
            "checkpoint": str(ckpt_path),
            "temperature": round(T, 4),
            "window_test": metrics(ty.tolist(), tp_cal.tolist(), 0.5),
            "clip_val": metrics([c["y_true"] for c in vc], [c["prob_mean"] for c in vc], 0.5),
            "clip_test_raw": metrics([c["y_true"] for c in tc], [c["prob_mean"] for c in tc], 0.5),
            "clip_test_fallback": metrics([c["y_true"] for c in tc], tc_fb, 0.5),
            "clip_test_rwf": metrics(
                [c["y_true"] for c in tc if c["source_dataset"] == "RWF-2000"],
                [c["prob_mean"] for c in tc if c["source_dataset"] == "RWF-2000"], 0.5,
            ),
            "clip_test_ubi": metrics(
                [c["y_true"] for c in tc if c["source_dataset"] == "UBI-Fights"],
                [c["prob_mean"] for c in tc if c["source_dataset"] == "UBI-Fights"], 0.5,
            ),
            "nll_raw_vs_cal": {"test_raw": round(nll_temp(1.0, tl, ty), 4), "test_cal": round(nll_temp(T, tl, ty), 4)},
        }
        if tag == "final424_combined":
            primary_clips = tc
            # Threshold trade-off table (FN vs FP priority) on calibrated clip probabilities
            ys_c = [c["y_true"] for c in tc]
            ps_c = [c["prob_mean"] for c in tc]
            model_results[tag]["threshold_tradeoff"] = [
                metrics(ys_c, ps_c, th) for th in (0.25, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70)
            ]

    # Error analysis on primary model (raw prob_mean @ 0.5, with 0p fallback noted separately)
    assert primary_clips is not None
    error_rows = []
    err_counts = Counter()
    for item in primary_clips:
        pred = int(item["prob_mean"] >= 0.5)
        item["y_pred"] = pred
        if pred != item["y_true"]:
            tr = track_by_rel.get(item["rel_path"].replace("\\", "/").lower(), {})
            etype = categorize_error(item, tr)
            kind = "FN" if item["y_true"] == 1 else "FP"
            err_counts[(kind, etype)] += 1
            error_rows.append({
                "rel_path": item["rel_path"],
                "source_dataset": item["source_dataset"],
                "kind": kind,
                "error_type": etype,
                "y_true": item["y_true"],
                "y_pred": pred,
                "prob_mean": round(item["prob_mean"], 4),
                "person_regime": item["person_regime"],
                "det_rate_ge1": tr.get("det_rate_ge1", ""),
                "det_rate_ge2": tr.get("det_rate_ge2", ""),
                "slot_handovers": tr.get("slot_handovers", ""),
                "proxy_id_switches": tr.get("proxy_id_switches", ""),
            })
    error_rows.sort(key=lambda r: (r["kind"], abs(r["prob_mean"] - 0.5) * -1))
    with (OUT_DIR / "error_analysis.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(error_rows[0].keys()) if error_rows else [])
        writer.writeheader()
        writer.writerows(error_rows)

    fns = [r for r in error_rows if r["kind"] == "FN"]
    fps = [r for r in error_rows if r["kind"] == "FP"]
    save_error_sheet(fns, OUT_DIR / "false_negatives_sheet.jpg", "False Negatives")
    save_error_sheet(fps, OUT_DIR / "false_positives_sheet.jpg", "False Positives")

    # Baseline 1: Skeleton mean-velocity heuristic (threshold fit on val)
    def window_mean_speed(ds: WindowDataset) -> List[Dict]:
        X = np.asarray(ds.X)
        v = X[:, CH_VALID] > 0.5
        spd = np.sqrt(X[:, CH_VX] ** 2 + X[:, CH_VY] ** 2)
        ws = (spd * v).sum(axis=(1, 2, 3)) / np.maximum(v.sum(axis=(1, 2, 3)), 1)
        by_clip: Dict[str, List[Tuple[int, float]]] = {}
        for i, row in enumerate(ds.meta):
            by_clip.setdefault(str(row["rel_path"]), []).append((int(ds.y[i]), float(ws[i])))
        return [{"rel_path": k, "y": items[0][0], "score": float(np.mean([s for _, s in items]))}
                for k, items in sorted(by_clip.items())]

    val_spd = window_mean_speed(val_ds)
    test_spd = window_mean_speed(test_ds)
    th_spd = fit_best_threshold([r["y"] for r in val_spd], [r["score"] for r in val_spd])
    skel_speed_metrics = metrics([r["y"] for r in test_spd], [r["score"] for r in test_spd], th_spd)

    # Baseline 2: Raw RGB motion-energy heuristic (threshold fit on val)
    def clip_motion_scores(ds: WindowDataset, desc: str) -> List[Dict]:
        seen = {}
        for i, row in enumerate(ds.meta):
            rel = str(row["rel_path"])
            if rel not in seen:
                seen[rel] = (int(ds.y[i]), _infer_source_dataset(row, rel))
        out = []
        for rel, (y, src) in tqdm(sorted(seen.items()), desc=desc, unit="vid"):
            vp = resolve_video_path(rel)
            sc = compute_motion_energy(vp, sample_step=3) if vp is not None else 0.0
            out.append({"rel_path": rel, "y": y, "source": src, "score": sc})
        return out

    val_me = clip_motion_scores(val_ds, "baseline motion_energy (val)")
    test_me = clip_motion_scores(test_ds, "baseline motion_energy (test)")
    th_me = fit_best_threshold([r["y"] for r in val_me], [r["score"] for r in val_me])
    motion_metrics_all = metrics([r["y"] for r in test_me], [r["score"] for r in test_me], th_me)
    motion_metrics_rwf = metrics(
        [r["y"] for r in test_me if r["source"] == "RWF-2000"],
        [r["score"] for r in test_me if r["source"] == "RWF-2000"], th_me,
    )
    motion_metrics_ubi = metrics(
        [r["y"] for r in test_me if r["source"] == "UBI-Fights"],
        [r["score"] for r in test_me if r["source"] == "UBI-Fights"], th_me,
    )

    cross = json.loads(CROSS_MATRIX.read_text(encoding="utf-8")) if CROSS_MATRIX.is_file() else {}
    report = {
        "models": model_results,
        "error_summary": {f"{k}_{t}": c for (k, t), c in sorted(err_counts.items())},
        "total_errors": len(error_rows),
        "baselines": {
            "rgb_motion_energy": {
                "val_threshold": round(th_me, 4),
                "test_pooled": motion_metrics_all,
                "test_rwf": motion_metrics_rwf,
                "test_ubi": motion_metrics_ubi,
            },
            "skeleton_mean_speed": {
                "val_threshold": round(th_spd, 6),
                "test_pooled": skel_speed_metrics,
            },
        },
        "cross_dataset_matrix_available": list(cross.keys()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "phase6_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Plot baseline vs ST-GCN bar chart
    if plt is not None:
        labels = ["RGB Motion\nEnergy", "Skeleton\nMean Speed", "ST-GCN\n(32ch x 3L)", "ST-GCN\n(64ch x 5L)"]
        aucs = [
            motion_metrics_all["roc_auc"],
            skel_speed_metrics["roc_auc"],
            model_results["small_reg_combined"]["clip_test_fallback"]["roc_auc"],
            model_results["final424_combined"]["clip_test_fallback"]["roc_auc"],
        ]
        f1s = [
            motion_metrics_all["f1"],
            skel_speed_metrics["f1"],
            model_results["small_reg_combined"]["clip_test_fallback"]["f1"],
            model_results["final424_combined"]["clip_test_fallback"]["f1"],
        ]
        x = np.arange(len(labels))
        w = 0.35
        fig, ax = plt.subplots(figsize=(8.2, 4.5))
        ax.bar(x - w / 2, aucs, w, label="ROC-AUC (fb)", color="#2b6cb0")
        ax.bar(x + w / 2, f1s, w, label="F1 (fb)", color="#38a169")
        for i, (a, f_) in enumerate(zip(aucs, f1s)):
            ax.text(i - w / 2, a + 0.012, f"{a:.3f}", ha="center", fontsize=8.5)
            ax.text(i + w / 2, f_ + 0.012, f"{f_:.3f}", ha="center", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score (pooled test, n=484)")
        ax.set_title("Simple Baselines vs. ST-GCN (RWF-2000 + Balanced UBI-Fights)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT_DIR / "baseline_comparison.png", dpi=150)
        plt.close(fig)

    print("\n=== PHASE 6 COMPLETE ===")
    print(json.dumps({
        "final424_combined": model_results["final424_combined"]["clip_test_fallback"],
        "small_reg_combined": model_results["small_reg_combined"]["clip_test_fallback"],
        "rgb_motion_energy": motion_metrics_all,
        "skeleton_mean_speed": skel_speed_metrics,
        "errors": report["error_summary"],
    }, indent=2))


if __name__ == "__main__":
    main()

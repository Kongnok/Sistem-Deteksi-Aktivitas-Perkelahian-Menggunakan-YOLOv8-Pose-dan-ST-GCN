import json
import os
import sys
sys.path.insert(0, os.getcwd())
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader

from stgcn_train import WindowDataset, build_model, TrainConfig, aggregate_clip_predictions

RUNS = [
    ("RWF-only", "phase5_runs/final424_rwf/20261231_053900"),
    ("UBI-only", "phase5_runs/final424_ubi/20261231_055816"),
    ("Combined", "phase5_runs/final424_combined/20261231_060330"),
]

DATA = "phase4_windows_yolov8s_424"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load full pooled val & test sets (plus subset loaders by source for own-val temp scaling).
val_all = WindowDataset(DATA, "val", use_velocity=True, persons=2, augment=False, load_ram=True)
test_all = WindowDataset(DATA, "test", use_velocity=True, persons=2, augment=False, load_ram=True)
val_loader_all = DataLoader(val_all, batch_size=128, shuffle=False)
test_loader_all = DataLoader(test_all, batch_size=128, shuffle=False)

def get_logits(model, loader):
    outs, ys = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            outs.append(model(x.to(device)).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(outs, 0), np.concatenate(ys, 0)

def nll(temp, logits, ys):
    s = logits / max(temp, 1e-3)
    s -= s.max(axis=1, keepdims=True)
    p = np.exp(s) / np.exp(s).sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(ys)), ys], 1e-7, 1.0))))

def ece(ys, probs, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    tot = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (probs >= a) & (probs < b if b < 1.0 else probs <= b)
        if np.any(m):
            tot += m.mean() * abs(ys[m].mean() - probs[m].mean())
    return float(tot)

def softmax_p1(logits, temp=1.0):
    s = logits / temp
    s -= s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return (e / e.sum(axis=1, keepdims=True))[:, 1]

print("=== Summary from result.json (own split) ===")
for name, folder in RUNS:
    d = json.loads((Path(folder) / "result.json").read_text(encoding="utf-8"))
    ov = d["test_clip_metrics"]["overall"]
    fb = d["test_clip_metrics"]["with_fallback"]
    print(f"  {name:10s} | ep={d['best_epoch']:2d} | val_loss={d['val_metrics']['loss']:.4f} "
          f"val_auc={d['best_val_clip_roc_auc']:.4f} | own test AUC={ov['roc_auc']:.4f} "
          f"(fb={fb['roc_auc']:.4f}) Acc={ov['accuracy']:.4f} F1={ov['f1']:.4f}")

print("\n=== Full Cross-Dataset Matrix (raw probs, clip-level mean agg) ===")
matrix = {}
for name, folder in RUNS:
    ckpt = torch.load(Path(folder) / "best_checkpoint.pt", map_location=device, weights_only=False)
    cfg = TrainConfig(**ckpt["config"])
    model = build_model(cfg, 8).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Own-val temperature scaling
    own_val = WindowDataset(DATA, "val", use_velocity=True, persons=2, augment=False, load_ram=True,
                            source_filter=cfg.source_filter)
    ovl, ovy = get_logits(model, DataLoader(own_val, batch_size=128, shuffle=False))
    T = float(minimize_scalar(lambda t: nll(t, ovl, ovy), bounds=(0.3, 10.0), method="bounded").x)
    ov_raw = softmax_p1(ovl, 1.0)
    ov_cal = softmax_p1(ovl, T)

    tl, ty = get_logits(model, test_loader_all)
    tp_raw = softmax_p1(tl, 1.0)
    tc = aggregate_clip_predictions(ty.tolist(), tp_raw.tolist(), test_all.meta, agg="mean")
    rwf = tc["by_source"]["RWF-2000"]
    ubi = tc["by_source"]["UBI-Fights"]
    pooled = tc["overall"]
    fb = tc["with_fallback"]
    matrix[name] = {"T": T, "own_val_nll_raw": nll(1.0, ovl, ovy), "own_val_nll_cal": nll(T, ovl, ovy),
                    "own_val_ece_raw": ece(ovy, ov_raw), "own_val_ece_cal": ece(ovy, ov_cal),
                    "test": tc}
    print(f"  {name:10s} | T={T:.2f} (val NLL {nll(1.0,ovl,ovy):.3f}->{nll(T,ovl,ovy):.3f}, ECE {ece(ovy,ov_raw):.3f}->{ece(ovy,ov_cal):.3f})")
    print(f"    -> RWF-2000 (n=400):   Acc={rwf['accuracy']:.4f}  F1={rwf['f1']:.4f}  AUC={rwf['roc_auc']:.4f}")
    print(f"    -> UBI-Fights (n=84):  Acc={ubi['accuracy']:.4f}  F1={ubi['f1']:.4f}  AUC={ubi['roc_auc']:.4f}")
    print(f"    -> Pooled (n=484):     Acc={pooled['accuracy']:.4f}  F1={pooled['f1']:.4f}  AUC={pooled['roc_auc']:.4f} (fb={fb['roc_auc']:.4f})")

out_p = Path("phase5_runs/final424_cross_dataset_matrix.json")
out_p.write_text(json.dumps(matrix, indent=2), encoding="utf-8")
print(f"\nSaved {out_p}")

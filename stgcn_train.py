"""Phase 5: baseline ST-GCN training + Optuna hyperparameter tuning.

Uses Phase 4 window datasets produced by `skeleton_preprocessor.py`:
  phase4_windows/windows/{train,val,test}.npy        (N, C, T, V, M)
  phase4_windows/windows/{train,val,test}_labels.npy (N,)
  phase4_windows/windows/{train,val,test}_meta.csv

Checklist coverage (Phase 5):
  32. Baseline ST-GCN model + training loop.
  33. Weighted cross-entropy (class weights) + per-window sample weights
      (Phase 4 `window_weight` downweights 0-person windows).
  34. Train/val curves (loss/acc/F1/AUC) logged to CSV for overfitting checks.
  35. Optuna hyperparameter tuning on validation only (test is never used).
  36. Ablations: with/without velocity channels, 1-person vs 2-person input,
      and different window sizes (by pointing to alternate Phase 4 outputs).
      No automated ablation mode: run these by hand with --mode train.
  37. Saves best checkpoint, full config, and random seeds.

Examples:
  python stgcn_train.py --mode train
  python stgcn_train.py --mode tune --n-trials 20 --tune-epochs 12
  python stgcn_train.py --mode train --params phase5_runs/tune_<tag>/best_params.json
  python stgcn_train.py --mode train --no-velocity --persons 1
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    import optuna
except Exception:  # pragma: no cover
    optuna = None

try:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
except Exception:  # pragma: no cover
    accuracy_score = confusion_matrix = f1_score = precision_score = recall_score = roc_auc_score = None

try:
    import matplotlib
    matplotlib.use("Agg")  # save to files; works on headless servers
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

from skeleton_preprocessor import (
    CH_VALID,
    COCO_SKELETON,
    augment_window,
    recompute_aux_channels,
    temporal_jitter_window,
)


# --------------------------------------------------------------------------------------
# Repro / utilities
# --------------------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def now_tag() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


# --------------------------------------------------------------------------------------
# Graph (COCO-17, ST-GCN spatial partitioning)
# --------------------------------------------------------------------------------------

class CocoGraph:
    """Spatial graph for COCO-17 used by ST-GCN.

    Produces adjacency tensor A with shape (K, V, V), where K is the number of
    spatial partitions:
      - uniform:  K=1 (A = normalized adjacency + self-loop)
      - distance: K=2 (self / neighbors)
      - spatial:  K=3 (self / centripetal / centrifugal), ST-GCN default
    """

    def __init__(self, num_node: int = 17, strategy: str = "spatial", max_hop: int = 1):
        self.num_node = num_node
        self.strategy = strategy
        self.max_hop = max_hop
        # COCO head joints are otherwise disconnected from the body; connect
        # nose (0) to both shoulders (5, 6) via the neck so the graph is fully connected.
        self.edges = list(COCO_SKELETON) + [(0, 5), (0, 6)]
        self.center = (5, 6, 11, 12)  # torso core (shoulders + hips), not the nose
        self.hop_dis = self._get_hop_distance(num_node, self.edges, max_hop)
        self.center_dist = np.min(self._center_distances(num_node, self.edges, self.center), axis=0)
        self.A = self._get_adjacency(strategy)

    @staticmethod
    def _get_hop_distance(num_node: int, edges: Sequence[Tuple[int, int]], max_hop: int) -> np.ndarray:
        """Exact all-pairs shortest-path hop distance (multi-source BFS)."""
        adj = [[] for _ in range(num_node)]
        for i, j in edges:
            adj[i].append(j)
            adj[j].append(i)
        hop_dis = np.full((num_node, num_node), np.inf, dtype=np.float32)
        for src in range(num_node):
            hop_dis[src, src] = 0.0
            queue = [src]
            for node in queue:
                if hop_dis[src, node] >= max_hop:
                    continue
                for nb in adj[node]:
                    if hop_dis[src, nb] == np.inf:
                        hop_dis[src, nb] = hop_dis[src, node] + 1.0
                        queue.append(nb)
        return hop_dis

    @staticmethod
    def _center_distances(num_node: int, edges: Sequence[Tuple[int, int]],
                          centers: Sequence[int]) -> np.ndarray:
        """Distance from every node to each torso-center node (shape len(centers), V)."""
        hop_dis = CocoGraph._get_hop_distance(num_node, edges, max_hop=num_node)
        return np.stack([hop_dis[:, c] for c in centers], axis=0)

    def _normalize_digraph(self, A: np.ndarray) -> np.ndarray:
        Dl = np.sum(A, axis=0)
        num_node = A.shape[0]
        Dn = np.zeros((num_node, num_node), dtype=np.float32)
        for i in range(num_node):
            if Dl[i] > 0:
                Dn[i, i] = Dl[i] ** (-1)
        return Dn @ A

    def _get_adjacency(self, strategy: str) -> np.ndarray:
        valid_hop = range(0, self.max_hop + 1, 1)
        adjacency = np.zeros((self.num_node, self.num_node), dtype=np.float32)
        for hop in valid_hop:
            adjacency[self.hop_dis == hop] = 1
        normalize_adjacency = self._normalize_digraph(adjacency)

        if strategy == "uniform":
            A = np.zeros((1, self.num_node, self.num_node), dtype=np.float32)
            A[0] = normalize_adjacency
            return A
        if strategy == "distance":
            A = np.zeros((2, self.num_node, self.num_node), dtype=np.float32)
            for hop in valid_hop:
                A[hop][self.hop_dis == hop] = normalize_adjacency[self.hop_dis == hop]
            return A
        if strategy == "spatial":
            A = []
            for hop in valid_hop:
                a_root = np.zeros((self.num_node, self.num_node), dtype=np.float32)
                a_close = np.zeros((self.num_node, self.num_node), dtype=np.float32)
                a_further = np.zeros((self.num_node, self.num_node), dtype=np.float32)
                for i in range(self.num_node):
                    for j in range(self.num_node):
                        if self.hop_dis[j, i] == hop:
                            if self.center_dist[j] == self.center_dist[i] or self.center_dist[j] == np.inf or self.center_dist[i] == np.inf:
                                a_root[j, i] = normalize_adjacency[j, i]
                            elif self.center_dist[j] < self.center_dist[i]:
                                a_close[j, i] = normalize_adjacency[j, i]
                            else:
                                a_further[j, i] = normalize_adjacency[j, i]
                if hop == 0:
                    A.append(a_root)
                else:
                    A.append(a_root + a_close)
                    A.append(a_further)
            return np.stack(A, axis=0)
        raise ValueError(f"Unknown graph strategy: {strategy}")


# --------------------------------------------------------------------------------------
# ST-GCN model
# --------------------------------------------------------------------------------------

class ConvTemporalGraphical(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, t_kernel_size: int = 1,
                 t_stride: int = 1, t_padding: int = 0, t_dilation: int = 1, bias: bool = True):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(in_channels, out_channels * kernel_size,
                              kernel_size=(t_kernel_size, 1), padding=(t_padding, 0),
                              stride=(t_stride, 1), dilation=(t_dilation, 1), bias=bias)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        assert A.size(0) == self.kernel_size
        x = self.conv(x)
        n, kc, t, v = x.size()
        x = x.view(n, self.kernel_size, kc // self.kernel_size, t, v)
        x = torch.einsum("nkctv,kvw->nctw", x, A)
        return x.contiguous()


class STGCNBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: Tuple[int, int],
                 stride: int = 1, dropout: float = 0.25, residual: bool = True):
        super().__init__()
        spatial_kernel, temporal_kernel = kernel_size
        self.gcn = ConvTemporalGraphical(in_channels, out_channels, spatial_kernel)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=(temporal_kernel, 1),
                      stride=(stride, 1), padding=((temporal_kernel - 1) // 2, 0)),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )
        if not residual:
            self.residual = lambda x: 0
        elif in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        res = self.residual(x)
        x = self.gcn(x, A)
        x = self.tcn(x) + res
        return self.relu(x)


class STGCNClassifier(nn.Module):
    def __init__(self, num_classes: int, in_channels: int, num_person: int = 2,
                 graph_strategy: str = "spatial", edge_importance: bool = True,
                 base_channels: int = 64, dropout: float = 0.25, temporal_kernel: int = 9,
                 num_layers: int = 4):
        super().__init__()
        graph = CocoGraph(strategy=graph_strategy)
        A = torch.tensor(graph.A, dtype=torch.float32, requires_grad=False)
        self.register_buffer("A", A)
        spatial_kernel = A.size(0)
        kernel_size = (spatial_kernel, temporal_kernel)

        # Shared BN across person slots: both slots have identical channel semantics,
        # so sharing avoids learning two separate normalizations for an arbitrary slot order.
        self.data_bn = nn.BatchNorm1d(in_channels * graph.num_node)
        channels = [base_channels, base_channels, base_channels * 2, base_channels * 2, base_channels * 4, base_channels * 4]
        strides = [1, 1, 2, 1, 2, 1]
        channels = channels[:num_layers]
        strides = strides[:num_layers]
        layers = []
        c_in = in_channels
        for c_out, stride in zip(channels, strides):
            layers.append(STGCNBlock(c_in, c_out, kernel_size, stride=stride, dropout=dropout))
            c_in = c_out
        self.st_gcn = nn.ModuleList(layers)
        if edge_importance:
            self.edge_importance = nn.ParameterList([nn.Parameter(torch.ones_like(A)) for _ in layers])
        else:
            self.edge_importance = [1.0 for _ in layers]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c_in, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, T, V, M); slots are zero-padded when a person is absent.
        n, c, t, v, m = x.shape
        valid_slot = x[:, CH_VALID:CH_VALID + 1] > 0.5  # (N, 1, T, V, M)
        # Per-slot activity weight (N, M): empty slots get 0 so 1p windows are not halved.
        p_active = valid_slot.float().mean(dim=(2, 3)).squeeze(1).clamp(min=0.0)  # (N, M)

        # (N, C, T, V, M) -> (N*M, V*C, T): BN shared across person slots.
        x = x.permute(0, 4, 3, 1, 2).contiguous().view(n * m, v * c, t)
        x = self.data_bn(x)
        x = x.view(n, m, v, c, t).permute(0, 1, 3, 4, 2).contiguous().view(n * m, c, t, v)
        # Re-zero invalid joints after BN so padded slots never leak activations.
        x = x * valid_slot.permute(0, 4, 1, 2, 3).reshape(n * m, 1, t, v).to(x.dtype)
        for gcn, importance in zip(self.st_gcn, self.edge_importance):
            x = gcn(x, self.A * importance)
        x = self.pool(x).view(n, m, -1)
        x = (x * p_active[..., None]).sum(dim=1) / p_active.sum(dim=1, keepdim=True).clamp(min=1e-6)
        x = self.drop(x)
        return self.fc(x)


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------

class WindowDataset(Dataset):
    def __init__(self, root: Path, split: str, use_velocity: bool = True, persons: int = 2,
                 augment: bool = False, seed: int = 42, load_ram: bool = False,
                 p_kpt_dropout: float = 0.0, kpt_dropout_rate: float = 0.05,
                 p_slot_dropout: float = 0.0, source_filter: str = "all"):
        self.root = Path(root)
        self.split = split
        self.use_velocity = use_velocity
        self.persons = persons
        self.augment = augment
        self.load_ram = load_ram
        self.p_kpt_dropout = p_kpt_dropout
        self.kpt_dropout_rate = kpt_dropout_rate
        self.p_slot_dropout = p_slot_dropout
        self.source_filter = source_filter
        self.rng = np.random.default_rng(seed)
        w_path = self.root / "windows" / f"{split}.npy"
        y_path = self.root / "windows" / f"{split}_labels.npy"
        m_path = self.root / "windows" / f"{split}_meta.csv"
        if not w_path.is_file():
            raise FileNotFoundError(f"Missing dataset file: {w_path}")
        if load_ram:
            self.X = np.load(w_path)  # full array in RAM (faster than memmap)
            self.y = np.load(y_path)
        else:
            self.X = np.load(w_path, mmap_mode="r")
            self.y = np.load(y_path, mmap_mode="r")
        self.meta = []
        if m_path.is_file():
            with m_path.open("r", encoding="utf-8", newline="") as f:
                self.meta = list(csv.DictReader(f))
        if len(self.meta) != len(self.y):
            self.meta = [{"window_weight": "1.0"} for _ in range(len(self.y))]
        if source_filter and source_filter.lower() != "all":
            want = source_filter.strip().lower()
            keep_idx = [
                i for i, r in enumerate(self.meta)
                if _infer_source_dataset(r, str(r.get("rel_path", ""))).lower() == want
            ]
            if not keep_idx:
                raise ValueError(f"No {split} samples match source_filter='{source_filter}'")
            idx_arr = np.asarray(keep_idx, dtype=np.int64)
            self.X = self.X[idx_arr]
            self.y = np.asarray(self.y)[idx_arr]
            self.meta = [self.meta[i] for i in keep_idx]
        self.weights = np.array([float(r.get("window_weight", 1.0) or 1.0) for r in self.meta], dtype=np.float32)
        self.aspects = np.array([float(r.get("aspect", 16.0 / 9.0) or 16.0 / 9.0) for r in self.meta],
                                dtype=np.float32)
        report_path = self.root / "preprocess_report.json"
        self.centered = True
        if report_path.is_file():
            try:
                cfg = json.loads(report_path.read_text(encoding="utf-8")).get("config", {})
                self.centered = cfg.get("spatial_norm", "centered") == "centered"
            except Exception:  # noqa: BLE001
                pass
        self.include_bones = self.X.shape[1] > 6
        self.include_proximity = self.X.shape[1] > 8
        self.keep_channels = self.get_keep_channels()

    def get_keep_channels(self) -> List[int]:
        # Keep all available channels (bones/proximity included) unless velocity is disabled.
        return list(range(self.X.shape[1])) if self.use_velocity else [0, 1, 2, 3] + list(range(6, self.X.shape[1]))

    def __len__(self) -> int:
        return len(self.y)

    def _select_channels(self, x: np.ndarray) -> np.ndarray:
        return x[self.keep_channels]

    def _select_persons(self, x: np.ndarray) -> np.ndarray:
        if self.persons >= x.shape[-1]:
            return x
        return x[..., : self.persons]

    def __getitem__(self, idx: int):
        x = np.array(self.X[idx], dtype=np.float32)  # (C,T,V,M)
        y = int(self.y[idx])
        w = float(self.weights[idx])
        if self.augment:
            x = augment_window(x, self.rng, aspect=float(self.aspects[idx]),
                               centered=self.centered,
                               p_kpt_dropout=self.p_kpt_dropout,
                               kpt_dropout_rate=self.kpt_dropout_rate,
                               p_slot_dropout=self.p_slot_dropout)
            x = temporal_jitter_window(x, self.rng, p_jitter=0.3, max_shift=1)
            x = recompute_aux_channels(x, include_bones=self.include_bones,
                                       include_proximity=self.include_proximity)
        x = self._select_channels(x)
        x = self._select_persons(x)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.tensor(y, dtype=torch.long), torch.tensor(w, dtype=torch.float32)


def worker_init_fn(worker_id: int) -> None:
    """Reseed per-worker numpy RNG so augmented windows differ across workers/epochs."""
    info = torch.utils.data.get_worker_info()
    if info is None or not hasattr(info.dataset, "rng"):
        return
    seed = int(torch.initial_seed()) % (2 ** 32 - 1)
    info.dataset.rng = np.random.default_rng(seed + worker_id)


def class_weights_from_dataset(ds: WindowDataset, num_classes: int = 2) -> torch.Tensor:
    y = np.asarray(ds.y)
    weights = ds.weights
    counts = np.array([float(weights[y == c].sum()) for c in range(num_classes)], dtype=np.float32)
    counts = np.where(counts == 0, 1.0, counts)
    w = counts.sum() / (num_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


# --------------------------------------------------------------------------------------
# Metrics / eval
# --------------------------------------------------------------------------------------

def _metrics_from_labels_probs(ys: Sequence[int], probs: Sequence[float]) -> Dict[str, float]:
    preds = [int(p > 0.5) for p in probs]
    out: Dict[str, float] = {"n": len(ys), "n_pos": int(sum(ys))}
    if not ys:
        return out
    if accuracy_score is None:
        out["accuracy"] = float(np.mean(np.asarray(ys) == np.asarray(preds)))
        return out
    out["accuracy"] = float(accuracy_score(ys, preds))
    out["precision"] = float(precision_score(ys, preds, zero_division=0))
    out["recall"] = float(recall_score(ys, preds, zero_division=0))
    out["f1"] = float(f1_score(ys, preds, zero_division=0))
    try:
        out["roc_auc"] = float(roc_auc_score(ys, probs)) if len(set(ys)) > 1 else float("nan")
    except Exception:
        out["roc_auc"] = float("nan")
    cm = confusion_matrix(ys, preds, labels=[0, 1])
    out["tn"], out["fp"], out["fn"], out["tp"] = [int(v) for v in (cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1])]
    return out


def _infer_source_dataset(row: Dict, rel: str) -> str:
    src = str(row.get("source_dataset") or "").strip()
    if src:
        return src
    # UBI-Fights clips are named F_<...>.mp4 / N_<...>.mp4 or live under UBI-Fight.
    stem = rel.rsplit("/", 1)[-1].split(".")[0]
    if "ubi-fight" in rel.lower() or stem.startswith(("F_", "N_")):
        return "UBI-Fights"
    return "RWF-2000"


def _clip_scores(ys: Sequence[int], probs: Sequence[float], meta: Sequence[Dict],
                 agg: str = "mean") -> Tuple[List[int], List[float], List[Dict]]:
    """Combine window probabilities into one score per ``rel_path``."""
    by_clip: Dict[str, List[Tuple[int, float, Dict]]] = {}
    for i, (y, p) in enumerate(zip(ys, probs)):
        row = meta[i] if i < len(meta) else {}
        rel = str(row.get("rel_path") or f"window_{i}")
        by_clip.setdefault(rel, []).append((int(y), float(p), row))

    clip_ys: List[int] = []
    clip_ps: List[float] = []
    clip_rows: List[Dict] = []
    for items in by_clip.values():
        pr = [it[1] for it in items]
        if agg == "max":
            score = float(max(pr))
        elif agg == "topk":
            score = float(np.mean(sorted(pr, reverse=True)[: min(3, len(pr))]))
        else:
            score = float(np.mean(pr))
        clip_ys.append(items[0][0])
        clip_ps.append(score)
        clip_rows.append(items[0][2])
    return clip_ys, clip_ps, clip_rows


def aggregate_clip_predictions(ys: Sequence[int], probs: Sequence[float], meta: Sequence[Dict],
                               agg: str = "mean") -> Dict[str, Dict]:
    """Aggregate window predictions to clip level per ``rel_path``, with subgroup breakdowns.

    This removes the window-count bias caused by long clips producing many more
    windows than short clips. ``agg`` selects how window probabilities combine:
    mean, topk (top-3 mean), or max.
    """
    clip_ys, clip_ps, clip_rows = _clip_scores(ys, probs, meta, agg=agg)
    source_ys: Dict[str, List[int]] = {}
    source_ps: Dict[str, List[float]] = {}
    regime_ys: Dict[str, List[int]] = {}
    regime_ps: Dict[str, List[float]] = {}
    clip_ps_fallback: List[float] = []
    for y, p, row in zip(clip_ys, clip_ps, clip_rows):
        src = _infer_source_dataset(row, str(row.get("rel_path", "")))
        regime = str(row.get("person_regime") or "unknown")
        fb = str(row.get("fallback_prediction") or "").strip().lower()
        clip_ps_fallback.append(0.0 if (regime == "0p" or fb == "nonfight") else p)
        source_ys.setdefault(src, []).append(y)
        source_ps.setdefault(src, []).append(p)
        regime_ys.setdefault(regime, []).append(y)
        regime_ps.setdefault(regime, []).append(p)

    return {
        "overall": _metrics_from_labels_probs(clip_ys, clip_ps),
        "with_fallback": _metrics_from_labels_probs(clip_ys, clip_ps_fallback),
        "by_source": {s: _metrics_from_labels_probs(source_ys[s], source_ps[s]) for s in sorted(source_ys)},
        "by_regime": {r: _metrics_from_labels_probs(regime_ys[r], regime_ps[r]) for r in sorted(regime_ys)},
    }


@torch.no_grad()
def _evaluate_impl(model: nn.Module, loader: DataLoader, device: torch.device,
                   criterion: Optional[nn.Module] = None,
                   meta: Optional[Sequence[Dict]] = None, clip_agg: str = "mean") -> Tuple[Dict, List[int], List[float]]:
    model.eval()
    ys, ps, probs, losses, losses_unweighted = [], [], [], [], []
    for x, y, w in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        w = w.to(device, non_blocking=True)
        logits = model(x)
        prob = torch.softmax(logits, dim=1)[:, 1]
        pred = logits.argmax(dim=1)
        if criterion is not None:
            loss_vec = criterion(logits, y)
            if loss_vec.ndim > 0:
                losses.append(float(((loss_vec * w).sum() / (w.sum() + 1e-8)).item()))
                losses_unweighted.append(float(loss_vec.mean().item()))
            else:
                losses.append(float(loss_vec.item()))
                losses_unweighted.append(float(loss_vec.item()))
        ys.extend(y.detach().cpu().numpy().tolist())
        ps.extend(pred.detach().cpu().numpy().tolist())
        probs.extend(prob.detach().cpu().numpy().tolist())

    out: Dict[str, float] = {
        "loss": float(np.mean(losses_unweighted)) if losses_unweighted else float("nan"),
        "loss_weighted": float(np.mean(losses)) if losses else float("nan"),
    }
    if not ys:
        return out, ys, probs
    out.update(_metrics_from_labels_probs(ys, probs))
    if meta is not None:
        clip = aggregate_clip_predictions(ys, probs, meta, agg=clip_agg)
        out["clip_roc_auc"] = clip["overall"].get("roc_auc", float("nan"))
        out["clip_f1"] = clip["overall"].get("f1", float("nan"))
        out["clip_accuracy"] = clip["overall"].get("accuracy", float("nan"))
        out["clip_metrics"] = clip
    return out, ys, probs


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion: Optional[nn.Module] = None,
             return_preds: bool = False,
             meta: Optional[Sequence[Dict]] = None, clip_agg: str = "mean"):
    """Return metrics; with return_preds=True also return (labels, class-1 probabilities)."""
    out, ys, probs = _evaluate_impl(model, loader, device, criterion, meta=meta, clip_agg=clip_agg)
    return (out, ys, probs) if return_preds else out


def make_criterion(class_weights: torch.Tensor, device: torch.device, label_smoothing: float = 0.0):
    cw = class_weights.to(device)

    def criterion(logits: torch.Tensor, y: torch.Tensor):
        return F.cross_entropy(logits, y, weight=cw, reduction="none", label_smoothing=label_smoothing)

    return criterion


# --------------------------------------------------------------------------------------
# Visualization
# --------------------------------------------------------------------------------------

def _save_fig(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history: List[Dict], best_epoch: int, out_dir: Path) -> None:
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    panels = [("loss", "Loss"), ("accuracy", "Accuracy"), ("f1", "F1"), ("roc_auc", "ROC AUC")]
    for ax, (key, title) in zip(axes.flat, panels):
        for split, label in (("train", "train (no aug)"), ("val", "val")):
            ax.plot(epochs, [r.get(f"{split}_{key}", np.nan) for r in history], marker=".", label=label)
        ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1, label="best epoch (val clip AUC)")
        ax.set(title=title, xlabel="epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    _save_fig(fig, out_dir / "curves.png")


def plot_confusion(evals: Dict[str, Tuple], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, len(evals), figsize=(5 * len(evals), 4.2), squeeze=False)
    for ax, (split, (y, probs)) in zip(axes[0], evals.items()):
        # >0.5 matches argmax for two classes (ties go to class 0)
        cm = np.zeros((2, 2), dtype=int)
        np.add.at(cm, (np.asarray(y), (np.asarray(probs) > 0.5).astype(int)), 1)
        frac = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{cm[r, c]}\n{frac[r, c]:.1%}", ha="center", va="center",
                        color="white" if frac[r, c] > 0.5 else "black")
        ax.set(title=f"{split} confusion matrix", xlabel="predicted", ylabel="true",
               xticks=[0, 1], yticks=[0, 1])
        fig.colorbar(im, ax=ax, label="fraction of true class")
    _save_fig(fig, out_dir / "confusion_matrix.png")


def plot_roc_pr(evals: Dict[str, Tuple], out_dir: Path) -> None:
    if accuracy_score is None:
        return
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.5))
    for split, (y, probs) in evals.items():
        if len(set(y)) < 2:  # curves are undefined with a single class
            continue
        fpr, tpr, _ = roc_curve(y, probs)
        line, = ax_roc.plot(fpr, tpr, label=f"{split} (AUC={roc_auc_score(y, probs):.3f})")
        precision, recall, _ = precision_recall_curve(y, probs)
        ax_pr.step(recall, precision, where="post", color=line.get_color(),
                   label=f"{split} (AP={average_precision_score(y, probs):.3f})")
        ax_pr.axhline(float(np.mean(y)), color=line.get_color(), linestyle=":", linewidth=1,
                      label=f"{split} chance")
    ax_roc.plot([0, 1], [0, 1], color="gray", linestyle=":", label="chance")
    ax_roc.set(title="ROC", xlabel="false positive rate", ylabel="true positive rate")
    ax_pr.set(title="Precision-recall", xlabel="recall", ylabel="precision", ylim=(0, 1.02))
    for ax in (ax_roc, ax_pr):
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    _save_fig(fig, out_dir / "roc_pr.png")


def save_plots(history: List[Dict], best_epoch: int, evals: Dict[str, Tuple], run_dir: Path) -> None:
    if plt is None:
        print("matplotlib not installed; skipping plots (pip install matplotlib)")
        return
    out_dir = ensure_dir(run_dir / "plots")
    if history:
        plot_history(history, best_epoch, out_dir)
    plot_confusion(evals, out_dir)
    plot_roc_pr(evals, out_dir)
    print(f"Plots saved to {out_dir}")


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

@dataclass
class TrainConfig:
    data_root: str = "phase4_windows"
    output_dir: str = "phase5_runs"
    mode: str = "train"  # train|tune
    epochs: int = 50
    tune_epochs: int = 50
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.25
    base_channels: int = 64
    num_layers: int = 4
    temporal_kernel: int = 9
    graph_strategy: str = "spatial"
    use_velocity: bool = True
    persons: int = 2
    augment: bool = True
    label_smoothing: float = 0.0
    grad_clip: float = 1.0
    seed: int = 42
    num_workers: int = 0
    device: str = "cuda"
    n_trials: int = 50
    study_name: str = "stgcn_phase5"
    patience: int = 12
    min_delta: float = 1e-4
    clip_agg: str = "mean"
    load_ram: bool = False
    persistent_workers: bool = False
    p_kpt_dropout: float = 0.0
    kpt_dropout_rate: float = 0.05
    p_slot_dropout: float = 0.0
    source_filter: str = "all"


def build_model(cfg: TrainConfig, in_channels: int) -> STGCNClassifier:
    return STGCNClassifier(
        num_classes=2,
        in_channels=in_channels,
        num_person=cfg.persons,
        graph_strategy=cfg.graph_strategy,
        base_channels=cfg.base_channels,
        dropout=cfg.dropout,
        temporal_kernel=cfg.temporal_kernel,
        num_layers=cfg.num_layers,
    )


def _flatten_clip_metrics(row: Dict, prefix: str) -> Dict:
    """Flatten nested clip_metrics into scalar history columns (CSV-friendly)."""
    flat = {}
    clip = row.pop(f"{prefix}clip_metrics", None)
    if isinstance(clip, dict):
        for key, val in clip.get("overall", {}).items():
            flat[f"{prefix}clip_{key}"] = val
        for group in ("by_source", "by_regime"):
            for name, vals in clip.get(group, {}).items():
                safe = name.replace(" ", "_").replace("-", "_")
                flat[f"{prefix}clip_{safe}_roc_auc"] = vals.get("roc_auc", float("nan"))
                flat[f"{prefix}clip_{safe}_n"] = vals.get("n", 0)
    return flat


def tune_threshold_on_clips(ys: Sequence[int], probs: Sequence[float]) -> Tuple[float, Dict[str, float]]:
    """Pick the decision threshold maximizing clip-level F1 on validation (reporting only)."""
    if not ys or len(set(ys)) < 2:
        return 0.5, {}
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(ys, [int(p >= th) for p in probs], zero_division=0) for th in grid]
    k = int(np.argmax(scores))
    th = float(grid[k])
    preds = [int(p >= th) for p in probs]
    return th, _metrics_from_labels_probs(ys, preds)


def train_one(cfg: TrainConfig, trial: Optional["optuna.trial.Trial"] = None, output_dir: Optional[Path] = None,
              eval_test: bool = True) -> Dict:
    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() and cfg.device.startswith("cuda") else "cpu")
    data_root = Path(cfg.data_root)
    run_dir = ensure_dir(output_dir or Path(cfg.output_dir) / now_tag())

    ds_kwargs = dict(use_velocity=cfg.use_velocity, persons=cfg.persons,
                     load_ram=cfg.load_ram, source_filter=cfg.source_filter)
    train_ds = WindowDataset(data_root, "train", augment=cfg.augment, seed=cfg.seed,
                             p_kpt_dropout=cfg.p_kpt_dropout,
                             kpt_dropout_rate=cfg.kpt_dropout_rate,
                             p_slot_dropout=cfg.p_slot_dropout, **ds_kwargs)
    train_eval_ds = WindowDataset(data_root, "train", augment=False, seed=cfg.seed, **ds_kwargs)
    val_ds = WindowDataset(data_root, "val", augment=False, seed=cfg.seed, **ds_kwargs)
    test_ds = WindowDataset(data_root, "test", augment=False, seed=cfg.seed, **ds_kwargs) if eval_test else None
    in_channels = len(train_ds.get_keep_channels())

    pin = device.type == "cuda"
    init_fn = worker_init_fn if cfg.num_workers > 0 else None
    persistent = cfg.persistent_workers and cfg.num_workers > 0
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=pin,
                              worker_init_fn=init_fn, persistent_workers=persistent)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=cfg.batch_size, shuffle=False,
                                   num_workers=cfg.num_workers, pin_memory=pin,
                                   worker_init_fn=init_fn, persistent_workers=persistent)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=pin,
                            worker_init_fn=init_fn, persistent_workers=persistent)
    test_loader = (DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                              num_workers=cfg.num_workers, pin_memory=pin,
                              worker_init_fn=init_fn, persistent_workers=persistent)
                   if test_ds is not None else None)

    class_w = class_weights_from_dataset(train_ds)
    model = build_model(cfg, in_channels).to(device)
    criterion = make_criterion(class_w, device, cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))

    history: List[Dict] = []
    best = {"epoch": -1, "val_clip_roc_auc": -1.0, "state": None, "metrics": None}
    bad_epochs = 0
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for x, y, w in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            w = w.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss_vec = criterion(logits, y)
            loss = (loss_vec * w).sum() / (w.sum() + 1e-8)
            loss.backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            losses.append(float(loss.item()))
        scheduler.step()

        # Evaluate train without augmentation so curves are comparable to val.
        train_metrics = evaluate(model, train_eval_loader, device, criterion,
                                 meta=train_eval_ds.meta, clip_agg=cfg.clip_agg)
        val_metrics = evaluate(model, val_loader, device, criterion,
                               meta=val_ds.meta, clip_agg=cfg.clip_agg)
        row = {"epoch": epoch, "lr": float(optimizer.param_groups[0]["lr"]),
               "train_loss_epoch": float(np.mean(losses))}
        row.update({f"train_{k}": v for k, v in train_metrics.items() if k != "clip_metrics"})
        row.update({f"val_{k}": v for k, v in val_metrics.items() if k != "clip_metrics"})
        row.update(_flatten_clip_metrics(train_metrics, "train_"))
        row.update(_flatten_clip_metrics(val_metrics, "val_"))
        history.append(row)
        print(
            f"[{epoch:03d}/{cfg.epochs}] loss={row['train_loss_epoch']:.4f} "
            f"val_clip_auc={row.get('val_clip_roc_auc', float('nan')):.4f} "
            f"val_f1={row.get('val_f1', float('nan')):.4f} "
            f"val_loss={row.get('val_loss', float('nan')):.4f}"
        )

        # Checkpoint / early stopping / Optuna optimize clip-level val ROC AUC.
        score = float(row.get("val_clip_roc_auc", float("nan")))
        if not np.isfinite(score):
            score = float(row.get("val_roc_auc", -1.0))
        improved = score > best["val_clip_roc_auc"] + cfg.min_delta
        if improved:
            best = {"epoch": epoch, "val_clip_roc_auc": score,
                    "state": copy.deepcopy(model.state_dict()), "metrics": row}
            bad_epochs = 0
            torch.save(
                {"model_state_dict": best["state"], "config": asdict(cfg),
                 "epoch": epoch, "val_clip_roc_auc": score},
                run_dir / "best_checkpoint.pt",
            )
        else:
            bad_epochs += 1

        if trial is not None:
            trial.report(score, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if bad_epochs >= cfg.patience:
            print(f"Early stopping at epoch {epoch} "
                  f"(best epoch {best['epoch']}, val_clip_auc={best['val_clip_roc_auc']:.4f})")
            break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    val_final, val_y, val_p = evaluate(model, val_loader, device, criterion,
                                       return_preds=True, meta=val_ds.meta, clip_agg=cfg.clip_agg)
    val_clip = aggregate_clip_predictions(val_y, val_p, val_ds.meta, agg=cfg.clip_agg)
    # Tune threshold once on validation clip probabilities (AUC-based selection is threshold-free).
    val_clip_y, val_clip_p, _ = _clip_scores(val_y, val_p, val_ds.meta, agg=cfg.clip_agg)
    best_th, th_metrics = tune_threshold_on_clips(val_clip_y, val_clip_p)

    test_final = None
    test_clip = None
    test_clip_at_threshold = None
    evals = {"val": (val_y, val_p)}
    if test_loader is not None and test_ds is not None:
        test_final, test_y, test_p = evaluate(model, test_loader, device, criterion,
                                              return_preds=True, meta=test_ds.meta, clip_agg=cfg.clip_agg)
        test_clip = test_final.get("clip_metrics")
        test_cy, test_cp, _ = _clip_scores(test_y, test_p, test_ds.meta, agg=cfg.clip_agg)
        test_clip_at_threshold = _metrics_from_labels_probs(test_cy, [int(p >= best_th) for p in test_cp])
        evals["test"] = (test_y, test_p)
    elapsed = time.time() - t0

    hist_path = run_dir / "history.csv"
    if history:
        with hist_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    result = {
        "config": asdict(cfg),
        "device": str(device),
        "in_channels": in_channels,
        "class_weights": class_w.tolist(),
        "best_epoch": best["epoch"],
        "best_val_clip_roc_auc": best["val_clip_roc_auc"],
        "val_metrics": val_final,
        "val_clip_metrics": val_clip,
        "val_threshold": best_th,
        "val_clip_metrics_at_threshold": th_metrics,
        "test_metrics": test_final,
        "test_clip_metrics": test_clip,
        "test_clip_metrics_at_threshold": test_clip_at_threshold,
        "elapsed_sec": round(elapsed, 2),
        "history_csv": str(hist_path),
        "checkpoint": str(run_dir / "best_checkpoint.pt"),
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_test": len(test_ds) if test_ds is not None else 0,
    }
    save_json(run_dir / "result.json", result)
    save_json(run_dir / "config.json", asdict(cfg))
    try:
        save_plots(history, best["epoch"], evals, run_dir)
    except Exception as e:
        print(f"Plotting failed: {e}")
    return result

TUNABLE = ("lr", "weight_decay", "dropout", "base_channels", "num_layers", "temporal_kernel")


def tune(cfg: TrainConfig) -> None:
    if optuna is None:
        raise SystemExit("Optuna failed to import: pip install optuna")
    root = ensure_dir(Path(cfg.output_dir) / f"tune_{now_tag()}")
    trials_csv = root / "trials.csv"
    fieldnames = ["trial", "state", "value", "epoch", "lr", "weight_decay", "dropout",
                  "base_channels", "num_layers", "temporal_kernel", "elapsed_sec", "error"]

    def log_trial(row: Dict) -> None:
        with trials_csv.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)

    def objective(trial):
        c = copy.copy(cfg)
        c.epochs = cfg.tune_epochs
        c.lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        c.weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        c.dropout = trial.suggest_float("dropout", 0.1, 0.5)
        c.base_channels = trial.suggest_categorical("base_channels", [32, 64])
        c.num_layers = trial.suggest_int("num_layers", 3, 6)
        c.temporal_kernel = trial.suggest_categorical("temporal_kernel", [5, 9])
        row = {"trial": trial.number, "state": "running", "value": "", "epoch": "",
               "lr": c.lr, "weight_decay": c.weight_decay, "dropout": c.dropout,
               "base_channels": c.base_channels, "num_layers": c.num_layers,
               "temporal_kernel": c.temporal_kernel, "elapsed_sec": "", "error": ""}
        try:
            res = train_one(c, trial=trial, output_dir=root / f"trial_{trial.number:03d}", eval_test=False)
            row.update(state="complete", value=res["best_val_clip_roc_auc"],
                       epoch=res["best_epoch"], elapsed_sec=res["elapsed_sec"])
            return res["best_val_clip_roc_auc"]
        except optuna.TrialPruned:
            row["state"] = "pruned"
            raise
        except Exception as exc:  # noqa: BLE001
            row.update(state="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            log_trial(row)

    study = optuna.create_study(
        direction="maximize",
        study_name=cfg.study_name,
        sampler=optuna.samplers.TPESampler(seed=cfg.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
    )
    study.optimize(objective, n_trials=cfg.n_trials)
    save_json(root / "best_params.json", study.best_params)
    print(f"Best val_clip_roc_auc={study.best_value:.4f} params={study.best_params}")
    print(f"Saved to {root / 'best_params.json'} | trial log: {trials_csv}")


def main() -> None:
    defaults = TrainConfig()
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "tune"], default=defaults.mode)
    p.add_argument("--data-root", default=defaults.data_root)
    p.add_argument("--output-dir", default=defaults.output_dir)
    p.add_argument("--epochs", type=int, default=defaults.epochs)
    p.add_argument("--tune-epochs", type=int, default=defaults.tune_epochs)
    p.add_argument("--batch-size", type=int, default=defaults.batch_size)
    p.add_argument("--lr", type=float, default=defaults.lr)
    p.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    p.add_argument("--dropout", type=float, default=defaults.dropout)
    p.add_argument("--base-channels", type=int, default=defaults.base_channels)
    p.add_argument("--num-layers", type=int, default=defaults.num_layers)
    p.add_argument("--temporal-kernel", type=int, default=defaults.temporal_kernel)
    p.add_argument("--graph-strategy", choices=["uniform", "distance", "spatial"],
                   default=defaults.graph_strategy)
    p.add_argument("--label-smoothing", type=float, default=defaults.label_smoothing)
    p.add_argument("--patience", type=int, default=defaults.patience)
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--num-workers", type=int, default=defaults.num_workers)
    p.add_argument("--clip-agg", choices=["mean", "topk", "max"], default=defaults.clip_agg)
    p.add_argument("--load-ram", action="store_true")
    p.add_argument("--persistent-workers", action="store_true")
    p.add_argument("--persons", type=int, choices=[1, 2], default=defaults.persons)
    p.add_argument("--no-velocity", action="store_true")
    p.add_argument("--p-kpt-dropout", type=float, default=defaults.p_kpt_dropout)
    p.add_argument("--kpt-dropout-rate", type=float, default=defaults.kpt_dropout_rate)
    p.add_argument("--p-slot-dropout", type=float, default=defaults.p_slot_dropout)
    p.add_argument("--source-filter", choices=["all", "RWF-2000", "UBI-Fights"],
                   default=defaults.source_filter)
    p.add_argument("--n-trials", type=int, default=defaults.n_trials)
    p.add_argument("--study-name", default=defaults.study_name)
    p.add_argument("--params", help="best_params.json from a tuning run (train mode)")
    a = p.parse_args()

    cfg = TrainConfig(
        data_root=a.data_root, output_dir=a.output_dir, mode=a.mode,
        epochs=a.epochs, tune_epochs=a.tune_epochs, batch_size=a.batch_size,
        lr=a.lr, weight_decay=a.weight_decay, dropout=a.dropout,
        base_channels=a.base_channels, num_layers=a.num_layers,
        temporal_kernel=a.temporal_kernel, graph_strategy=a.graph_strategy,
        label_smoothing=a.label_smoothing, patience=a.patience, seed=a.seed,
        num_workers=a.num_workers, clip_agg=a.clip_agg,
        load_ram=a.load_ram, persistent_workers=a.persistent_workers,
        persons=a.persons, use_velocity=not a.no_velocity,
        p_kpt_dropout=a.p_kpt_dropout, kpt_dropout_rate=a.kpt_dropout_rate,
        p_slot_dropout=a.p_slot_dropout, source_filter=a.source_filter,
        n_trials=a.n_trials, study_name=a.study_name,
    )
    if cfg.mode == "tune":
        tune(cfg)
        return
    if a.params:
        params = json.loads(Path(a.params).read_text(encoding="utf-8"))
        for key in TUNABLE:
            if key in params:
                setattr(cfg, key, params[key])
    result = train_one(cfg)
    print(json.dumps(result.get("test_clip_metrics"), indent=2))


if __name__ == "__main__":
    main()
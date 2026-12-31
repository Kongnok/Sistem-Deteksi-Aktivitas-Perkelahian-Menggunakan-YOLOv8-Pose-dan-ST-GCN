# Skeleton-Based Fight Detection — Paper Findings & Handoff Guide

This document consolidates the **final methodology, verified experimental results, error analysis, limitations, and artifact map** for writing the research paper. Every number below comes directly from the saved JSON/CSV logs in this workspace.

---

## 1. Environment & Reproducibility

| Component | Version / Hardware |
| :--- | :--- |
| **OS** | Windows |
| **GPU** | `NVIDIA GeForce RTX 2050` (`4 GB` VRAM) |
| **Python** | `3.14.8` |
| **PyTorch** | `2.14.1+cu126` (`cuda=True`) |
| **Ultralytics** | `8.4.204` (`yolov8s-pose.pt` @ `imgsz=640`, FP16; strictly `yolov8-pose` family) |
| **OpenCV** | `5.0.0` |
| **NumPy / SciPy** | `2.5.4` / `1.18.1` |
| **scikit-learn** | `1.9.1` |
| **Optuna** | `5.1.0` |
| **Default Seed** | `42` |

---

## 2. Dataset Construction & Integrity Audit

### Final Combined Dataset (`2,424` clips total; `2,415` after removing cross-split leaks)
1. **RWF-2000** (`2,000` clips, all `150` frames @ `30.0 fps`, `5.0 s`):
   - Split: `train`: `700/class` (`1,400`), `test`: `200/class` (`400`), `Val`: `100/class` (`200`) — **`70:20:10`**.
   - **Perceptual-hash audit** (`split_audit.py` → `metadata/split_audit.json`):
     - Zero `rel_path` overlaps across splits.
     - Zero exact cross-dataset duplicates between RWF-2000 and UBI-Fights.
     - **9 cross-split duplicate pairs** found inside RWF-2000 (`8/9` pixel-identical `mean_abs_diff = 0.0`, `1/9` re-encode `mean_abs_diff = 1.8`). Excluded the `train`/`Val` copies (keeping `test` frozen untouched) via `metadata/exclude_leaks.txt`.
     - **4 cross-class pairs** inside RWF-2000 `train` (`mean_abs_diff = 4.0–5.8`) were visually confirmed as legitimate hard negatives from the same static CCTV cameras and retained.
2. **UBI-Fights — Annotation-Trimmed, Deduplicated, `50/50` Balanced** (`424` clips; `trim_ubi_fights.py` → `dataset_ubi_trimmed/`, `metadata/ubi_trimmed_manifest.csv`):
   - Raw folder contained `414` files in `Fight/` and `784` in `NonFight/` with frame-level CSV annotations.
   - **Critical data-quality finding**: `198` `N_*` (Normal/NonFight) videos were present inside `Fight/` (plus `F_113_1_2_0_0.mp4` with zero annotated fight frames). All `199` were caught and excluded via frame-level annotations.
   - **`Fight` (`212` clips)**: longest contiguous positive segment, **`fight_frac = 1.0`** on every clip (`197` centered `150`-frame windows + `15` pure short `65–148`-frame clips; `3` videos `< 64` frames skipped; `1` duplicate skipped).
   - **`NonFight` (`212` clips)**: `150` frames each, **`fight_frac = 0.0`**, chosen by peak motion energy (active hard negatives instead of empty hallways; `9` exact-hash internal duplicates skipped; `563` excess videos dropped to match `50/50`).
   - **Stratified `70:20:10` split** (matching RWF-2000, seed `42`): `train`: `148/class` (`296`), `test`: `42/class` (`84`), `Val`: `22/class` (`44`).

> **Why trimming mattered**: In the original untrimmed UBI-Fights `Fight` videos, `76/179` (`42.5%`) of the initial subset did not even begin fighting until **after frame 300**. Uniformly sampling early frames yielded `0.336` AUC.

---

## 3. Final Pipeline Architecture

| Phase | Script | Key Configuration & Design Choices | Final Output |
| :---: | :--- | :--- | :--- |
| **2. Pose Extraction** | `pose_extractor.py` | **`yolov8s-pose.pt` @ `640`**, FP16, `stride=2`, `max_frames=150`, `conf=0.25`, `kpt_conf=0.25`, `min_kpts=4`, `kpt_policy=mask` (no untracked interpolation). | `pose_outputs/yolov8s-pose_424/keypoints/` (`2,424` CSR `.npz`) |
| **3. Tracking & Selection** | `track_and_select.py` | Offline Ultralytics **ByteTrack** (`adaptive_m085`: `high=0.35, low=0.10, new=0.45, buf=60*fps/30, match=0.85`), tuned on `Val/Fight` only (`test` untouched). Fight-aware top-`M=2` selection (duration + motion + scale + co-occurrence + proximity), sticky slots (`hold=15`), **short-gap interpolation (`1..5` frames along identical `slot_track_ids`, both endpoints valid)**. | `tracked_outputs/yolov8s-pose_424/` |
| **4. Preprocessing** | `skeleton_preprocessor.py` | FPS-aware resampling to `15 fps`, **`T=32`** frames (`~2.13 s`), `train_hop=8`, `eval_hop=6`, `max_windows_per_clip=8`, **`C=8` `float32`** (`x, y, conf, valid, vx, vy, bone_dx, bone_dy`). **Torso-centered aspect-preserving coords (`1/max(W,H)`)**, invalid joints/persons strictly zeroed, velocities zeroed across slot handovers (`slot_track_ids[t] != slot_track_ids[t-1]`). `0p` clips excluded from `train` (`train_eligible=False`), retained in `val`/`test` with explicit `NonFight` fallback. | `phase4_windows_yolov8s_424/` |
| **5. ST-GCN Training** | `stgcn_train.py` | Connected **COCO-17** graph (neck edges `(0,5),(0,6)` added; symmetric torso-core `(5,6,11,12)` multi-source BFS; balanced spatial partitions `A_sums=[6.1, 5.5, 5.4]`). Shared per-person `data_bn`, post-BN validity re-zeroing, **per-slot masked pooling** (`1p` windows not halved). All `C=8` channels used; bones recomputed **after** augmentation (slot swap, flip, aspect-aware rotate, crop/scale/shift, jitter, temporal jitter, keypoint/slot dropout). Weighted CE + `label_smoothing` + `window_weight=0.5` on `0p` windows. Checkpointing & early stopping on **clip-level `val_clip_roc_auc`**. | `phase5_runs/final424_combined/`, `phase5_runs/small_reg_combined/` |
| **6. Evaluation** | `phase6_eval.py` | Window & clip-level metrics, post-hoc temperature scaling (fit on `val`), FP/FN threshold sweep, failure-mode error analysis with visual sheets, cross-dataset matrix, RGB motion-energy & skeleton-speed baselines. | `phase6_evaluation/` |
| **7. Inference** | `infer_video.py` | End-to-end streaming pipeline (`YOLOv8s-pose` → `ByteTrack` → rolling `T=32` window → calibrated ST-GCN → EMA smoothing `α=0.30` + hysteresis `on=0.55/off=0.40` → annotated MP4 + JSON + latency benchmark). | `phase7_outputs/` |

### Key Pipeline Bugs Fixed (Important for Methodology / Reproducibility Notes)
1. **Disconnected `CocoGraph` & zeroed `A[0]`**: Original COCO-17 skeleton lacked neck edges `(0,5),(0,6)` and used nose (`0`) as center, collapsing `A[2]` on the body; additionally equal-distance pairs (`hop=0` and symmetric torso edges) fell into `a_further`, leaving `A[0]` all zeros. Fixed to connected multi-source BFS torso core (`A_sums=[6.1, 5.5, 5.4]`).
2. **Dropped bone channels**: Phase 5 previously hardcoded 6 channels, silently discarding `bone_dx, bone_dy`. Fixed to consume all `C=8` channels and recompute bones after augmentation.
3. **Zero-slot leakage in augmentation**: Empty padded slots leaked into non-zero coordinates under flip/rotate/crop/dropout. Fixed by enforcing `CH_VALID` masking on all channels after every transform.
4. **Teleport velocity spikes**: Velocities previously spanned track-ID handovers. Fixed by zeroing `vx, vy` whenever `slot_track_ids` changes or is `< 0`.
5. **Halved `1p` person pooling**: `p_active` averaged across `dim=(2,3,4)` including `M`, giving empty slots equal weight to occupied slots. Fixed to per-slot `dim=(2,3)` (`slot-swap diff = 0.00e+00`).
6. **Unaugmented train evaluation**: Separated `train_eval_loader` (`augment=False`) from `train_loader`.
7. **Other fixes**: FPS-aware resampling unit bug, centered-coordinate `hip_dist` fix, short-clip padding `UnboundLocalError`, Phase 3 case-sensitive `Val/Fight` bug, Phase 3 `frames_interpolated` duplicate column, Phase 3 `save_visual()` `decoded_any_frame` fix.

---

## 4. Key Quantitative Results

### 4.1 Phase 2 & Phase 3 Improvements (`yolov8n` vs. `yolov8s` @ `640`)
- **`yolov8n → yolov8s` @ `640`** on RWF-2000 `Fight` clips:
  - `train/Fight`: `det_rate_ge1` `80.60% → 83.81%`, `det_rate_ge2` `55.64% → 60.19%` (`+4.55 pp`)
  - `Val/Fight`: `det_rate_ge1` `82.44% → 87.49%`, `det_rate_ge2` `56.37% → 63.21%` (`+6.84 pp`)
  - `test/Fight`: `det_rate_ge1` `90.92% → 92.59%`, `det_rate_ge2` `72.28% → 74.54%` (`+2.26 pp`)
- **Balanced trimmed UBI-Fights (`424` clips)** with `yolov8s @ 640`:
  - Overall: `>=1 = 79.27%`, `>=2 = 57.28%` (`Fight: 87.38% / 69.28%`, `NonFight: 71.30% / 45.47%`).
- **Final Phase 3 (`tracked_outputs/yolov8s-pose_424`, `2,424` clips)**:
  - `track_coverage = 0.8351`, `slot_handovers/video = 0.586` *(down from `4.433` on original untrimmed run)*, `frames_interpolated = 11,348`.
  - Regimes: `0p = 297`, `1p = 312`, `ge2p = 1,815`.
- **Final Phase 4 (`phase4_windows_yolov8s_424`)**:
  - `train`: `8,946` windows (`1,493` clips; `82.6%` RWF / `17.4%` UBI; `valid_kpt=0.535`)
  - `val`: `1,932` windows (`242` clips; `82.0%` RWF / `18.0%` UBI; `valid_kpt=0.435`)
  - `test`: `3,856` windows (`484` clips; `83.0%` RWF / `17.0%` UBI; `valid_kpt=0.495`)
  - Zero cross-split overlaps, zero NaNs, zero padded windows, zero errors.

### 4.2 Final Models & Cross-Dataset Matrix (`phase4_windows_yolov8s_424`, clip-level `test`)

*(Source: `phase5_runs/final424_cross_dataset_matrix.json`, `phase6_evaluation/phase6_summary.json`)*

| Model (Trained On) | Arch | Best Ep | `val_loss` (ep 1 → best → last) | Cal. `T` | `RWF-2000` (`n=400`) Acc / F1 / AUC | `UBI-Fights` (`n=84`) Acc / F1 / AUC | Pooled (`n=484`) Acc / F1 / AUC (raw / `fb`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`final424_rwf`** (`RWF-only`) | `64ch × 5L` | 26 | `0.559 → 0.565 → 0.617` | `1.55` | `0.8250` / `0.8250` / `0.8812` *(fb `0.9016`)* | `0.7738` / `0.7532` / `0.8515` *(zero-shot)* | `0.8161` / `0.8134` / `0.8730` / `0.8869` |
| `final424_ubi` (`UBI-only`) | `64ch × 5L` | 29 | `0.935 → 0.769 → 0.902` | `2.70` | `0.7450` / `0.7792` / `0.8018` *(zero-shot)* | `0.6190` / `0.6190` / `0.7239` | `0.7231` / `0.7546` / `0.7862` / `0.8033` |
| **`final424_combined`** | **`64ch × 5L`** | **26** | `0.563 → 0.634 → 0.638` | `1.75` | `0.8125` / `0.8268` / **`0.8997`** | **`0.7976`** / **`0.7901`** / **`0.8532`** | `0.8099` / **`0.8210`** / **`0.8888` / `0.8930`** |
| **`small_reg_combined`** | **`32ch × 3L`** | **15** | **`0.586 → 0.574 → 0.608`** | **`1.06`** | **`0.8350`** / **`0.8350`** / `0.8822` | `0.7500` / `0.7042` / `0.7982` | **`0.8202`** / `0.8153` / `0.8654` / `0.8887` |
| `small_reg_ubi` (`UBI-only`) | `32ch × 3L` | 6 | `0.782 → 0.743 → 0.950` | — | — | `0.6071` / `0.5479` / `0.6871` | — |

- **Two complementary winners** on the final `2,424`-clip dataset:
  - **Best AUC & cross-dataset generalization**: **`final424_combined`** (`64ch × 5L`, `T=1.75`): calibrated fallback test **`AUC = 0.8941`**, **`F1 = 0.8265`**, **`Acc = 0.8161`** (`RWF AUC = 0.8981`, `UBI AUC = 0.8566`).
  - **Flattest training curve, native calibration & best accuracy**: **`small_reg_combined`** (`32ch × 3L`, `dropout=0.50, wd=0.01, ls=0.10, lr=5e-4`): **`T = 1.061`**, `val_loss` flat at `0.57–0.62`, pooled **`Acc = 0.8202`** (`RWF Acc = 0.8350, F1 = 0.8350`).
- **Training-loss drift note (good discussion point)**: In `64ch × 5L`, `val_loss` rises slightly (`0.517 → 0.634`) while `val_clip_auc` improves (`0.861 → 0.880`) — classic **logit overconfidence**, corrected post-hoc by temperature scaling (`test NLL: 0.5743 → 0.5046`). In `UBI-only` (`~243` eligible clips), both `64ch × 5L` and `32ch × 3L` genuinely overfit due to small dataset size, proving the value of joint training with `RWF-2000`.

### 4.3 Progression Summary (Historical Milestones)
- Original untrimmed UBI (`yolov8n @ 512`, broken pipeline): `val/UBI AUC = 0.3364`.
- Fixed pipeline + `yolov8n @ 640` (`RWF-2000` only, `n=400`): `test AUC = 0.8553` raw / `0.8727` `fb` (`F1 = 0.7906`).
- Upgraded to `yolov8s @ 640` + trimmed 347-clip UBI (`baseline_yolov8s`): `RWF AUC = 0.8793`, `UBI AUC = 0.7126`, pooled `fb AUC = 0.8711`.
- Optuna 20-trial sweep (`phase5_runs/tune_yolov8s/` on 347-clip split): converged tightly on **`64ch × 5L, k_t=9`** (`best val_clip_auc = 0.8863`; test `RWF AUC = 0.8985`, `UBI AUC = 0.7261`, pooled `fb AUC = 0.8814`).
- Regularization on 347-clip split: `reg_wd_dropout` (`wd=1e-3, drop=0.40`) hit `RWF AUC = 0.9026`, `UBI F1 = 0.7324`; `reg_occlusion` (`kpt+slot dropout`) cut `val_loss` `0.750 → 0.578` (`test Acc = 0.8017`); `reg_combined` hit `RWF AUC = 0.9031`; calibrated 3-model ensemble reached `pooled fb AUC = 0.8851`.
- Clean `50/50` balanced `424`-clip UBI + `lr=1e-3` + combined reg (**`final424_combined`**): **`UBI AUC = 0.8532`**, **`RWF AUC = 0.8997`**, **`pooled fb AUC = 0.8941` (calibrated)** — outperforming even the previous 3-model ensemble with a single model!

### 4.4 Ablation Study (`phase5_runs/abl_*`, run on intermediate 347-clip `phase4_windows_yolov8s` split)
| Variant | `val_clip_auc` | Pooled `test` AUC (raw / `fb`) | `test` F1 | `RWF` AUC | `UBI` AUC | Delta vs. Anchor (`0.8721` raw) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Anchor (`final_yolov8s`, `C=8, M=2`) | `0.8851` | `0.8721` / `0.8814` | `0.7960` | `0.8985` | `0.7261` | — |
| **No velocity** (`abl_no_velocity`, `C=6`) | `0.8460` | `0.8432` / `0.8698` | `0.7844` | `0.8665` | `0.7319` | **`-2.89 pp` AUC** (`-3.20 pp` RWF) |
| **1 person only** (`abl_1person`, `M=1`) | `0.8681` | `0.8331` / `0.8513` | `0.7611` | `0.8576` | `0.7092` | **`-3.90 pp` AUC** (`-4.09 pp` RWF) |

*Note for paper writer: explicitly footnote that the ablations and Optuna sweep were conducted on the intermediate `347`-clip trimmed UBI split before the final `424`-clip `50/50` re-trim.*

### 4.5 Simple Baselines vs. ST-GCN (`test`, `n=484`, thresholds fit on `val`)
| Method | Accuracy | Precision | Recall | F1 | ROC-AUC | `tn / fp / fn / tp` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| RGB Motion Energy (`thresh = 3.21`) | `0.6839` | `0.6996` | `0.6446` | `0.6710` | `0.7626` | `175 / 67 / 86 / 156` |
| Skeleton Mean Speed (`thresh = 0.002`) | `0.6467` | `0.5932` | `0.9339` | `0.7255` | `0.8189` | `87 / 155 / 16 / 226` |
| **ST-GCN `32ch × 3L` (cal. + `fb`)** | **`0.8202`** | **`0.8384`** | `0.7934` | `0.8153` | `0.8889` | `205 / 37 / 50 / 192` |
| **ST-GCN `64ch × 5L` (cal. + `fb`)** | `0.8161` | `0.7823` | **`0.8760`** | **`0.8265`** | **`0.8941`** | `183 / 59 / 30 / 212` |

- Outperforms raw RGB motion energy by **`+13.2 pp` Acc / `+15.6 pp` F1 / `+13.2 pp` ROC-AUC**.
- Outperforms naive skeleton speed by **`+16.9 pp` Acc / `+10.1 pp` F1 / `+7.5 pp` ROC-AUC** (false positives reduced from `155 → 37–59`).

### 4.6 Threshold Trade-off (`final424_combined`, calibrated raw `test`, `n=484`)
| Threshold | Accuracy | Precision | Recall | F1 | `FP / FN` | Use Case |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0.35` | `0.6550` | `0.5959` | **`0.9628`** | `0.7362` | `158 / 9` | Safety-critical (minimize missed fights) |
| `0.45` | `0.7934` | `0.7399` | `0.9050` | `0.8141` | `77 / 23` | High-recall alert |
| **`0.50`** | `0.8140` | `0.7794` | `0.8760` | **`0.8249`** | `60 / 30` | **Balanced (best F1)** |
| `0.60` | **`0.8161`** | **`0.8400`** | `0.7810` | `0.8094` | `36 / 53` | Low false-alarm rate |

### 4.7 Error Analysis (`90` raw errors / `484` test clips, `phase6_evaluation/error_analysis.csv`)
- **False Negatives (`30`)**: `16` clean-`ge2p` (including off-counter/occluded hotel fights `Fight_0181/0183/0184` and post-fight ground scenes like `F_166`), `6` `1p` partial pose, `5` `0p` pose failure, `2` low `>=2` det rate, `1` tracking instability.
- **False Positives (`60`)**: `32` clean-`ge2p` hard negatives (e.g., staged wrestling `NonFight_0006`, robbery-like crouching `NonFight_0172/0173`, crowded street `NonFight_0052`), `18` low `>=2` det rate (cluttered shops/offices), `7` `1p` partial pose, `2` tracking instability, `1` `0p` pose failure.

### 4.8 Phase 7 Real-Time Inference Benchmarks (`NVIDIA GeForce RTX 2050`, incl. MP4 rendering)
| Test Clip | Effective Video FPS | Pose (`ms`/samp) | ByteTrack (`ms`/samp) | ST-GCN (`ms`/call) | Peak / Mean Smooth Prob | Output |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `RWF/test/Fight/Fight_0001.mp4` | `25.74` | `53.4` | `0.85` | `9.12` | `0.911 / 0.890` | **`Fight`** (`22/22`) |
| `RWF/test/NonFight/NonFight_0001.mp4` | **`35.06`** | `54.6` | `0.18` | `0.00` *(0p fallback)* | `0.000 / 0.000` | **`NonFight`** (`0/22`) |
| `UBI/test/Fight/F_100_1_2_0_0.mp4` | **`33.94`** | `51.9` | `0.76` | `7.02` | `0.918 / 0.825` | **`Fight`** (`22/22`) |

---

## 5. Limitations (Honest Discussion for the Paper)
1. **Pose bottleneck in dark/distant/entangled scenes**: `YOLOv8s-pose` still misses fighters who are tiny in wide-angle street CCTV, heavily silhouetted in dark rooms, or tangled on the floor (`5` of `30` FNs are `0p`; `6` are `1p`).
2. **Label ambiguity in public CCTV benchmarks**: RWF-2000 includes clips where violence occurs partially behind counters or off-frame (`Fight_0181/0183/0184`), as well as dramatic non-fights (`NonFight_0006` staged wrestling, `NonFight_0172/0173` crouching).
3. **Dataset size for `UBI-Fights`**: Only `212` unique verified `Fight` clips exist after filtering out the `198` mislabeled `N_*` files inside `Fight/`, causing `UBI-only` training to overfit.
4. **Top-`M=2` cap in crowds**: Selecting two primary fighters simplifies the graph tensor and works well in 1v1/2v2 brawls, but can miss peripheral violence in large crowds.
5. **Untested external real-world footage**: Phase 7 was benchmarked on held-out `test` clips (`RWF-2000` & `UBI-Fights`); live unseen CCTV testing should be reported separately once collected.
6. **Hardware scope**: Restricted to `yolov8-pose` on an RTX 2050 (`4 GB` VRAM). `yolov8m-pose` or appearance-based trackers (e.g., BoT-SORT) remain future work.

---

## 6. Clean Workspace Map

- **Core Pipeline Scripts**:
  - `split_audit.py` — dataset overlap & perceptual-hash duplicate audit
  - `trim_ubi_fights.py` — annotation-guided `50/50` UBI-Fights trimmer & `70:20:10` splitter
  - `pose_extractor.py` — Phase 2 (`yolov8-pose`) extraction
  - `track_and_select.py` — Phase 3 ByteTrack + fight-aware selection + track-ID gap interpolation
  - `skeleton_preprocessor.py` — Phase 4 windowing, torso-centering, velocity guard, augmentations
  - `stgcn_train.py` — Phase 5 ST-GCN training & Optuna sweep
  - `eval_final424.py` — cross-dataset matrix & own-val temperature scaling
  - `phase6_eval.py` — Phase 6 evaluation, error analysis & baseline comparison
  - `infer_video.py` — Phase 7 end-to-end streaming inference & latency benchmark
- **Key Figures Ready for the Paper**:
  - `phase5_runs/final424_combined/20261231_060330/plots/{curves,confusion_matrix,roc_pr}.png`
  - `phase5_runs/small_reg_combined/20261231_064337/plots/{curves,confusion_matrix,roc_pr}.png`
  - `phase6_evaluation/baseline_comparison.png`
  - `phase6_evaluation/false_negatives_sheet.jpg`
  - `phase6_evaluation/false_positives_sheet.jpg`
  - `tracked_outputs/yolov8s-pose_424/visual_checks/`
  - `phase4_windows_yolov8s_424/visual_checks/`
  - `phase7_outputs/{rwf_fight_demo,rwf_nonfight_demo,ubi_fight_demo}.{mp4,json}`
- **Metadata & Reports**:
  - `metadata/split_audit.json`, `metadata/exclude_leaks.txt`, `metadata/ubi_trimmed_manifest.csv`
  - `pose_outputs/yolov8s-pose/detection_report.json`, `pose_outputs_ubi_424/yolov8s-pose/detection_report.json`
  - `tracked_outputs/yolov8s-pose_424/tracking_report.json`
  - `phase4_windows_yolov8s_424/preprocess_report.json`
  - `phase5_runs/final424_cross_dataset_matrix.json`
  - `phase6_evaluation/{phase6_summary.json,error_analysis.csv}`

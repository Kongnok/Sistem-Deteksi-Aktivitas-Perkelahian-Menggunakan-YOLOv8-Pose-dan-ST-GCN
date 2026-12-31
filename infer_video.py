"""Phase 7: End-to-end real-time inference pipeline.

Pipeline:
    video -> YOLOv8s-pose (@ imgsz=640) -> ByteTrack (adaptive_m085)
          -> rolling T=32 skeleton window (@ target 15 fps)
          -> torso-centered 8-ch features (track-ID guarded velocity + bones)
          -> ST-GCN (calibrated with val-fit temperature T)
          -> EMA temporal smoothing + hysteresis thresholding
          -> annotated MP4 + JSON event timeline + FPS/latency benchmark

Covers Project Progress Checklist items 47-50:
  47. End-to-end video -> pose -> tracking -> window -> ST-GCN -> prediction.
  48. Temporal smoothing (EMA) + hysteresis thresholding to suppress flicker.
  49. Per-stage latency (ms/frame) and FPS benchmark on target hardware.
  50. Ready for unseen real footage (any MP4/AVI/MOV/webcam index).

Examples:
    python infer_video.py --input dataset/test/Fight/Fight_0001.mp4 --output phase7_outputs/fight_demo.mp4
    python infer_video.py --input path/to/unseen_cctv.mp4 --output phase7_outputs/unseen.mp4 --json phase7_outputs/unseen.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, os.getcwd())
from skeleton_preprocessor import COCO_SKELETON, build_features
from stgcn_train import TrainConfig, build_model
from track_and_select import _Detections, effective_buffer, iou_matrix

DEFAULT_CKPT = "phase5_runs/final424_combined/20261231_060330/best_checkpoint.pt"
DEFAULT_WEIGHTS = "yolov8s-pose.pt"
SLOT_COLORS = ((0, 255, 0), (0, 140, 255))


class OnlineSlotTracker:
    """Lightweight sticky-slot wrapper around Ultralytics BYTETracker for streaming."""

    def __init__(self, fps: float, max_persons: int = 2, hold_frames: int = 15):
        from ultralytics.trackers.byte_tracker import BYTETracker

        args = SimpleNamespace(
            track_high_thresh=0.35,
            track_low_thresh=0.10,
            new_track_thresh=0.45,
            track_buffer=effective_buffer(60, fps),
            match_thresh=0.85,
            fuse_score=True,
        )
        self.tracker = BYTETracker(args)
        self.m = max_persons
        self.hold = hold_frames
        self.slot_tid = [-1] * max_persons
        self.slot_last = [-1] * max_persons
        self.step = 0

    def update(self, bboxes: np.ndarray, scores: np.ndarray, kpts: np.ndarray, kpt_conf: float = 0.25):
        empty_k = np.zeros((self.m, 17, 3), dtype=np.float32)
        empty_v = np.zeros((self.m, 17), dtype=bool)
        empty_pm = np.zeros((self.m,), dtype=bool)
        empty_s = np.zeros((self.m,), dtype=np.float32)
        empty_b = np.zeros((self.m, 4), dtype=np.float32)
        empty_id = np.full((self.m,), -1, dtype=np.int32)

        n = len(scores)
        dets = _Detections(bboxes, scores) if n > 0 else _Detections(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))
        out = self.tracker.update(dets)
        present: Dict[int, int] = {}
        if n > 0 and out is not None and len(out) > 0:
            out = np.asarray(out, dtype=np.float64).reshape(-1, 8)
            ious = iou_matrix(out[:, :4], bboxes)
            used = np.zeros((n,), dtype=bool)
            for k in range(out.shape[0]):
                j = int(round(out[k, 7]))
                if 0 <= j < n and not used[j] and ious[k, j] >= 0.30:
                    present[int(out[k, 4])] = j
                    used[j] = True

        # Release expired slots
        for s in range(self.m):
            if self.slot_tid[s] != -1 and self.slot_tid[s] not in present and (self.step - self.slot_last[s]) > self.hold:
                self.slot_tid[s] = -1

        # Refill free slots by highest detection score
        taken = {t for t in self.slot_tid if t != -1}
        free_cands = sorted((t for t in present if t not in taken), key=lambda t: -float(scores[present[t]]))
        for s in range(self.m):
            if self.slot_tid[s] == -1 and free_cands:
                self.slot_tid[s] = free_cands.pop(0)
                self.slot_last[s] = self.step

        for s in range(self.m):
            tid = self.slot_tid[s]
            if tid != -1 and tid in present:
                j = present[tid]
                empty_k[s] = kpts[j]
                empty_v[s] = kpts[j, :, 2] >= kpt_conf
                empty_pm[s] = True
                empty_s[s] = scores[j]
                empty_b[s] = bboxes[j]
                empty_id[s] = tid
                self.slot_last[s] = self.step

        self.step += 1
        return empty_k, empty_v, empty_pm, empty_s, empty_b, empty_id


class FightDetectorPipeline:
    def __init__(
        self,
        checkpoint: str = DEFAULT_CKPT,
        weights: str = DEFAULT_WEIGHTS,
        imgsz: int = 640,
        conf: float = 0.25,
        kpt_conf: float = 0.25,
        min_kpts: int = 4,
        temperature: float = 1.75,
        ema_alpha: float = 0.30,
        thresh_on: float = 0.55,
        thresh_off: float = 0.40,
        device: Optional[str] = None,
        T: int = 32,
        half: bool = True,
    ):
        self.device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(self.device_str)
        self.imgsz = imgsz
        self.conf = conf
        self.kpt_conf = kpt_conf
        self.min_kpts = min_kpts
        self.temperature = max(1e-3, float(temperature))
        self.ema_alpha = float(ema_alpha)
        self.thresh_on = float(thresh_on)
        self.thresh_off = float(thresh_off)
        self.T = T
        self.half = half and self.device.type == "cuda"

        self.pose_model = YOLO(weights)
        ckpt = torch.load(checkpoint, map_location=self.device, weights_only=False)
        self.stgcn_cfg = TrainConfig(**ckpt["config"])
        self.stgcn = build_model(self.stgcn_cfg, in_channels=8).to(self.device)
        self.stgcn.load_state_dict(ckpt["model_state_dict"])
        self.stgcn.eval()

    def _extract_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        res = self.pose_model.predict(
            source=frame, imgsz=self.imgsz, conf=self.conf, classes=[0],
            device=0 if self.device.type == "cuda" else "cpu",
            half=self.half, verbose=False,
        )[0]
        if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0, 17, 3), np.float32)
        xyxy = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        scores = res.boxes.conf.detach().cpu().numpy().astype(np.float32).reshape(-1)
        kpts = res.keypoints.data.detach().cpu().numpy().astype(np.float32)
        n = min(len(xyxy), len(scores), len(kpts))
        xyxy, scores, kpts = xyxy[:n], scores[:n], kpts[:n]
        valid = np.sum(kpts[:, :, 2] >= self.kpt_conf, axis=1) >= self.min_kpts
        return xyxy[valid], scores[valid], kpts[valid]

    def run_video(
        self,
        input_path: Path,
        output_path: Optional[Path] = None,
        json_path: Optional[Path] = None,
        target_fps: float = 15.0,
        max_frames: int = 0,
        eval_every: int = 2,
    ) -> Dict:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {input_path}")
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
        stride = max(1, int(round(src_fps / max(1.0, target_fps))))

        writer = None
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))

        tracker = OnlineSlotTracker(fps=src_fps / stride, max_persons=2, hold_frames=15)
        buf_k = deque(maxlen=self.T)
        buf_v = deque(maxlen=self.T)
        buf_pm = deque(maxlen=self.T)
        buf_s = deque(maxlen=self.T)
        buf_b = deque(maxlen=self.T)
        buf_id = deque(maxlen=self.T)

        t_pose = t_track = t_feat = t_stgcn = 0.0
        n_sampled = 0
        n_stgcn_calls = 0
        raw_prob = 0.0
        smooth_prob = 0.0
        state = "NonFight"
        timeline: List[Dict] = []

        t_wall0 = time.perf_counter()
        frame_idx = 0
        last_sel = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames > 0 and frame_idx >= max_frames:
                break

            if frame_idx % stride == 0:
                t0 = time.perf_counter()
                bboxes, scores, kpts = self._extract_frame(frame)
                t1 = time.perf_counter()
                sel_k, sel_v, sel_pm, sel_s, sel_b, sel_id = tracker.update(bboxes, scores, kpts, self.kpt_conf)
                t2 = time.perf_counter()
                t_pose += t1 - t0
                t_track += t2 - t1
                last_sel = (sel_k, sel_v, sel_pm, sel_b, sel_id)

                buf_k.append(sel_k)
                buf_v.append(sel_v)
                buf_pm.append(sel_pm)
                buf_s.append(sel_s)
                buf_b.append(sel_b)
                buf_id.append(sel_id)
                n_sampled += 1

                if len(buf_k) == self.T and (n_sampled % max(1, eval_every) == 0):
                    tf0 = time.perf_counter()
                    pm_arr = np.stack(buf_pm, axis=0)
                    if not np.any(pm_arr):
                        # 0-person fallback policy
                        raw_prob = 0.0
                        tf1 = time.perf_counter()
                        t_feat += tf1 - tf0
                    else:
                        feat, _ = build_features(
                            np.stack(buf_k, axis=0),
                            np.stack(buf_v, axis=0),
                            pm_arr,
                            np.stack(buf_s, axis=0),
                            np.stack(buf_b, axis=0),
                            w, h,
                            slot_track_ids=np.stack(buf_id, axis=0),
                            include_bones=True,
                            include_proximity=False,
                            spatial_norm="centered",
                        )
                        tf1 = time.perf_counter()
                        x = torch.from_numpy(feat[None]).to(self.device)
                        with torch.no_grad():
                            logits = self.stgcn(x)
                            probs = torch.softmax(logits / self.temperature, dim=1)
                            raw_prob = float(probs[0, 1].item())
                        tf2 = time.perf_counter()
                        t_feat += tf1 - tf0
                        t_stgcn += tf2 - tf1
                    n_stgcn_calls += 1

                    # EMA temporal smoothing + hysteresis thresholding (anti-flicker)
                    smooth_prob = (raw_prob if n_stgcn_calls == 1
                                   else self.ema_alpha * raw_prob + (1.0 - self.ema_alpha) * smooth_prob)
                    if state == "NonFight" and smooth_prob >= self.thresh_on:
                        state = "Fight"
                    elif state == "Fight" and smooth_prob <= self.thresh_off:
                        state = "NonFight"

                    timeline.append({
                        "frame": frame_idx,
                        "time_sec": round(frame_idx / max(src_fps, 1e-3), 3),
                        "raw_prob": round(raw_prob, 4),
                        "smooth_prob": round(smooth_prob, 4),
                        "state": state,
                    })

            if writer is not None:
                vis = frame.copy()
                if last_sel is not None:
                    sk, sv, spm, sb, sid = last_sel
                    for s in range(2):
                        if not spm[s]:
                            continue
                        col = SLOT_COLORS[s]
                        x1, y1, x2, y2 = [int(v) for v in sb[s]]
                        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                        for a, b in COCO_SKELETON:
                            if sv[s, a] and sv[s, b]:
                                cv2.line(vis, (int(sk[s, a, 0]), int(sk[s, a, 1])),
                                         (int(sk[s, b, 0]), int(sk[s, b, 1])), col, 2)
                        cv2.putText(vis, f"S{s} id:{sid[s]}", (x1, max(16, y1 - 5)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
                banner_col = (0, 0, 220) if state == "Fight" else (0, 170, 0)
                cv2.rectangle(vis, (0, 0), (w, 34), (0, 0, 0), -1)
                hud = f"{state.upper()} | smooth={smooth_prob:.2f} raw={raw_prob:.2f} (on={self.thresh_on:.2f}/off={self.thresh_off:.2f})"
                cv2.putText(vis, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, banner_col, 2, cv2.LINE_AA)
                writer.write(vis)
            frame_idx += 1

        cap.release()
        if writer is not None:
            writer.release()
        wall_sec = time.perf_counter() - t_wall0

        stats = {
            "input": str(input_path),
            "source_frames": frame_idx,
            "sampled_frames": n_sampled,
            "stride": stride,
            "src_fps": round(src_fps, 2),
            "stgcn_calls": n_stgcn_calls,
            "wall_sec": round(wall_sec, 3),
            "effective_video_fps": round(frame_idx / max(wall_sec, 1e-6), 2),
            "sampled_fps": round(n_sampled / max(t_pose + t_track + t_feat + t_stgcn, 1e-6), 2),
            "latency_ms_per_sampled_frame": {
                "pose_yolov8s": round(1000.0 * t_pose / max(n_sampled, 1), 2),
                "bytetrack": round(1000.0 * t_track / max(n_sampled, 1), 2),
                "features_per_call": round(1000.0 * t_feat / max(n_stgcn_calls, 1), 2),
                "stgcn_per_call": round(1000.0 * t_stgcn / max(n_stgcn_calls, 1), 2),
            },
            "peak_smooth_prob": round(max((t["smooth_prob"] for t in timeline), default=0.0), 4),
            "mean_smooth_prob": round(float(np.mean([t["smooth_prob"] for t in timeline])) if timeline else 0.0, 4),
            "fight_frames_flagged": sum(1 for t in timeline if t["state"] == "Fight"),
            "final_state": state,
            "timeline": timeline,
        }
        if json_path is not None:
            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 7: End-to-end fight detection inference pipeline.")
    ap.add_argument("--input", required=True, help="Input video file path.")
    ap.add_argument("--output", default=None, help="Optional annotated output MP4 path.")
    ap.add_argument("--json", default=None, help="Optional JSON timeline & benchmark output path.")
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--temperature", type=float, default=1.75)
    ap.add_argument("--ema-alpha", type=float, default=0.30)
    ap.add_argument("--thresh-on", type=float, default=0.55)
    ap.add_argument("--thresh-off", type=float, default=0.40)
    ap.add_argument("--target-fps", type=float, default=15.0)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    pipe = FightDetectorPipeline(
        checkpoint=args.checkpoint,
        weights=args.weights,
        imgsz=args.imgsz,
        temperature=args.temperature,
        ema_alpha=args.ema_alpha,
        thresh_on=args.thresh_on,
        thresh_off=args.thresh_off,
    )
    res = pipe.run_video(
        input_path=Path(args.input),
        output_path=Path(args.output) if args.output else None,
        json_path=Path(args.json) if args.json else None,
        target_fps=args.target_fps,
        max_frames=args.max_frames,
        eval_every=args.eval_every,
    )
    summary = {k: v for k, v in res.items() if k != "timeline"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

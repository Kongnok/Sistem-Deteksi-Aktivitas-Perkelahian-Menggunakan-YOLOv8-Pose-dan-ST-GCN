"""FastAPI web server for YOLOv8s-Pose + ST-GCN Fight Detection Demo."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

from infer_video import OnlineSlotTracker, SLOT_COLORS
from skeleton_preprocessor import COCO_SKELETON, build_features
from stgcn_train import TrainConfig, build_model

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
RUNTIME_DIR = BASE_DIR / "runtime_outputs"
UPLOAD_DIR = RUNTIME_DIR / "uploads"
OUTPUT_DIR = RUNTIME_DIR / "results"
SAMPLE_CACHE_DIR = RUNTIME_DIR / "samples_h264"

for d in (STATIC_DIR, UPLOAD_DIR, OUTPUT_DIR, SAMPLE_CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "final424_combined": {
        "name": "ST-GCN Final (Combined)",
        "description": "Model utama (1.20M params) — F1 82.5%, ROC-AUC 88.8%",
        "checkpoint": BASE_DIR / "phase5_runs/final424_combined/20261231_060330/best_checkpoint.pt",
        "temperature": 1.7549,
        "plots_dir": BASE_DIR / "phase5_runs/final424_combined/20261231_060330/plots",
    },
    "small_reg_combined": {
        "name": "ST-GCN Ringan (Small Reg)",
        "description": "Model ringan (72K params, lebih cepat di CPU) — F1 81.5%, ROC-AUC 86.6%",
        "checkpoint": BASE_DIR / "phase5_runs/small_reg_combined/20261231_064337/best_checkpoint.pt",
        "temperature": 1.0612,
        "plots_dir": BASE_DIR / "phase5_runs/small_reg_combined/20261231_064337/plots",
    },
}

DEMO_SAMPLES: List[Dict[str, str]] = [
    {
        "id": "rwf_fight_demo",
        "title": "RWF-2000 · Fight",
        "subtitle": "Rekaman CCTV perkelahian nyata",
        "video": "phase7_outputs/rwf_fight_demo.mp4",
        "json": "phase7_outputs/rwf_fight_demo.json",
    },
    {
        "id": "rwf_nonfight_demo",
        "title": "RWF-2000 · Non-Fight",
        "subtitle": "Aktivitas normal tanpa perkelahian",
        "video": "phase7_outputs/rwf_nonfight_demo.mp4",
        "json": "phase7_outputs/rwf_nonfight_demo.json",
    },
    {
        "id": "ubi_fight_demo",
        "title": "UBI-Fights · Fight",
        "subtitle": "Skenario perkelahian sudut berbeda",
        "video": "phase7_outputs/ubi_fight_demo.mp4",
        "json": "phase7_outputs/ubi_fight_demo.json",
    },
]

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

app = FastAPI(title="FightSense AI — YOLOv8s-Pose + ST-GCN")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ModelManager:
    """Thread-safe lazy loader & cache for YOLOv8s-pose and ST-GCN checkpoints."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._yolo: Optional[YOLO] = None
        self._stgcn_cache: Dict[str, torch.nn.Module] = {}

    def get_yolo(self) -> YOLO:
        with self._lock:
            if self._yolo is None:
                weights = BASE_DIR / "yolov8s-pose.pt"
                self._yolo = YOLO(str(weights))
            return self._yolo

    def get_stgcn(self, model_key: str) -> torch.nn.Module:
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_key}")
        with self._lock:
            if model_key not in self._stgcn_cache:
                ckpt_path = MODEL_REGISTRY[model_key]["checkpoint"]
                ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
                in_ch = ckpt.get("in_channels", 8)
                cfg_dict = {
                    k: v
                    for k, v in ckpt["config"].items()
                    if k in TrainConfig.__dataclass_fields__
                }
                cfg = TrainConfig(**cfg_dict)
                model = build_model(cfg, in_channels=in_ch).to(self.device)
                model.load_state_dict(ckpt["model_state_dict"])
                model.eval()
                self._stgcn_cache[model_key] = model
            return self._stgcn_cache[model_key]


model_manager = ModelManager()
jobs: Dict[str, Dict[str, Any]] = {}
jobs_lock = threading.Lock()
inference_lock = threading.Lock()


def transcode_to_h264(src: Path, dst: Path) -> Path:
    """Re-encode video to browser-compatible H.264 (yuv420p + faststart)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG_EXE,
        "-y",
        "-i",
        str(src),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(dst),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not dst.exists():
        return src
    return dst


def update_job(job_id: str, **kwargs: Any) -> None:
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(kwargs)


def run_inference_job(
    job_id: str,
    input_path: Path,
    model_key: str,
    thresh_on: float,
    thresh_off: float,
    target_fps: float,
) -> None:
    """Execute Phase 7 pipeline with live progress reporting and H.264 export."""
    try:
        update_job(
            job_id,
            status="running",
            stage="loading_models",
            stage_label="Memuat model YOLOv8s-Pose & ST-GCN...",
            progress=5,
        )

        with inference_lock:
            pose_model = model_manager.get_yolo()
            stgcn = model_manager.get_stgcn(model_key)
            temperature = float(MODEL_REGISTRY[model_key]["temperature"])
            device = model_manager.device
            half = device.type == "cuda"

            cap = cv2.VideoCapture(str(input_path))
            if not cap.isOpened():
                raise RuntimeError("Video tidak dapat dibuka atau format tidak didukung.")

            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
            stride = max(1, int(round(src_fps / max(1.0, target_fps))))

            raw_out_path = OUTPUT_DIR / f"{job_id}_raw.mp4"
            final_out_path = OUTPUT_DIR / f"{job_id}.mp4"
            json_out_path = OUTPUT_DIR / f"{job_id}.json"

            writer = cv2.VideoWriter(
                str(raw_out_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                src_fps,
                (w, h),
            )

            tracker = OnlineSlotTracker(fps=src_fps / stride, max_persons=2, hold_frames=15)
            T = 32
            eval_every = 2
            kpt_conf = 0.25
            min_kpts = 4
            ema_alpha = 0.30

            buf_k = deque(maxlen=T)
            buf_v = deque(maxlen=T)
            buf_pm = deque(maxlen=T)
            buf_s = deque(maxlen=T)
            buf_b = deque(maxlen=T)
            buf_id = deque(maxlen=T)

            t_pose = t_track = t_feat = t_stgcn = 0.0
            n_sampled = 0
            n_stgcn_calls = 0
            raw_prob = 0.0
            smooth_prob = 0.0
            state = "NonFight"
            timeline: List[Dict[str, Any]] = []

            update_job(
                job_id,
                stage="analyzing",
                stage_label="Mendeteksi pose tubuh & menganalisis gerakan...",
                progress=10,
                total_frames=total_frames,
                processed_frames=0,
            )

            t_wall0 = time.perf_counter()
            frame_idx = 0
            last_sel = None

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame_idx % stride == 0:
                    t0 = time.perf_counter()
                    res = pose_model.predict(
                        source=frame,
                        imgsz=640,
                        conf=0.25,
                        classes=[0],
                        device=0 if device.type == "cuda" else "cpu",
                        half=half,
                        verbose=False,
                    )[0]
                    if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
                        bboxes = np.zeros((0, 4), np.float32)
                        scores = np.zeros((0,), np.float32)
                        kpts = np.zeros((0, 17, 3), np.float32)
                    else:
                        xyxy = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
                        sc = res.boxes.conf.detach().cpu().numpy().astype(np.float32).reshape(-1)
                        kp = res.keypoints.data.detach().cpu().numpy().astype(np.float32)
                        n = min(len(xyxy), len(sc), len(kp))
                        xyxy, sc, kp = xyxy[:n], sc[:n], kp[:n]
                        valid = np.sum(kp[:, :, 2] >= kpt_conf, axis=1) >= min_kpts
                        bboxes, scores, kpts = xyxy[valid], sc[valid], kp[valid]
                    t1 = time.perf_counter()

                    sel_k, sel_v, sel_pm, sel_s, sel_b, sel_id = tracker.update(
                        bboxes, scores, kpts, kpt_conf
                    )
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

                    if len(buf_k) == T and (n_sampled % eval_every == 0):
                        tf0 = time.perf_counter()
                        pm_arr = np.stack(buf_pm, axis=0)
                        if not np.any(pm_arr):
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
                                w,
                                h,
                                slot_track_ids=np.stack(buf_id, axis=0),
                                include_bones=True,
                                include_proximity=False,
                                spatial_norm="centered",
                            )
                            tf1 = time.perf_counter()
                            x = torch.from_numpy(feat[None]).to(device)
                            with torch.no_grad():
                                logits = stgcn(x)
                                probs = torch.softmax(logits / max(1e-3, temperature), dim=1)
                                raw_prob = float(probs[0, 1].item())
                            tf2 = time.perf_counter()
                            t_feat += tf1 - tf0
                            t_stgcn += tf2 - tf1
                        n_stgcn_calls += 1

                        smooth_prob = (
                            raw_prob
                            if n_stgcn_calls == 1
                            else ema_alpha * raw_prob + (1.0 - ema_alpha) * smooth_prob
                        )
                        if state == "NonFight" and smooth_prob >= thresh_on:
                            state = "Fight"
                        elif state == "Fight" and smooth_prob <= thresh_off:
                            state = "NonFight"

                        timeline.append(
                            {
                                "frame": frame_idx,
                                "time_sec": round(frame_idx / max(src_fps, 1e-3), 3),
                                "raw_prob": round(raw_prob, 4),
                                "smooth_prob": round(smooth_prob, 4),
                                "state": state,
                            }
                        )

                # Draw skeleton & HUD banner on output frame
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
                                cv2.line(
                                    vis,
                                    (int(sk[s, a, 0]), int(sk[s, a, 1])),
                                    (int(sk[s, b, 0]), int(sk[s, b, 1])),
                                    col,
                                    2,
                                )
                        cv2.putText(
                            vis,
                            f"S{s} id:{sid[s]}",
                            (x1, max(16, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            col,
                            1,
                            cv2.LINE_AA,
                        )

                banner_col = (43, 62, 200) if state == "Fight" else (82, 165, 45)
                cv2.rectangle(vis, (0, 0), (w, 34), (18, 14, 12), -1)
                hud = (
                    f"{state.upper()} | prob={smooth_prob:.2f} (raw={raw_prob:.2f}) "
                    f"| on={thresh_on:.2f}/off={thresh_off:.2f}"
                )
                cv2.putText(
                    vis,
                    hud,
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    banner_col,
                    2,
                    cv2.LINE_AA,
                )
                writer.write(vis)
                frame_idx += 1

                if frame_idx % 5 == 0 or frame_idx == total_frames:
                    pct = 10 + int(78 * (frame_idx / max(total_frames, 1))) if total_frames > 0 else 50
                    update_job(
                        job_id,
                        progress=min(88, pct),
                        processed_frames=frame_idx,
                        current_state=state,
                        current_prob=round(smooth_prob, 4),
                    )

            cap.release()
            writer.release()

        wall_sec = time.perf_counter() - t_wall0

        update_job(
            job_id,
            stage="encoding",
            stage_label="Menyiapkan video hasil anotasi untuk browser...",
            progress=92,
        )
        encoded = transcode_to_h264(raw_out_path, final_out_path)
        if encoded == final_out_path and raw_out_path.exists():
            raw_out_path.unlink(missing_ok=True)
        elif encoded == raw_out_path:
            final_out_path = raw_out_path

        peak_prob = round(max((t["smooth_prob"] for t in timeline), default=0.0), 4)
        mean_prob = round(float(np.mean([t["smooth_prob"] for t in timeline])) if timeline else 0.0, 4)
        fight_flagged = sum(1 for t in timeline if t["state"] == "Fight")
        overall_state = "Fight" if fight_flagged > 0 else "NonFight"

        result = {
            "job_id": job_id,
            "filename": input_path.name,
            "model_key": model_key,
            "model_name": MODEL_REGISTRY[model_key]["name"],
            "thresh_on": thresh_on,
            "thresh_off": thresh_off,
            "source_frames": frame_idx,
            "sampled_frames": n_sampled,
            "stride": stride,
            "src_fps": round(src_fps, 2),
            "duration_sec": round(frame_idx / max(src_fps, 1e-3), 2),
            "stgcn_calls": n_stgcn_calls,
            "wall_sec": round(wall_sec, 2),
            "effective_video_fps": round(frame_idx / max(wall_sec, 1e-6), 2),
            "latency_ms_per_sampled_frame": {
                "pose_yolov8s": round(1000.0 * t_pose / max(n_sampled, 1), 2),
                "bytetrack": round(1000.0 * t_track / max(n_sampled, 1), 2),
                "features_per_call": round(1000.0 * t_feat / max(n_stgcn_calls, 1), 2),
                "stgcn_per_call": round(1000.0 * t_stgcn / max(n_stgcn_calls, 1), 2),
            },
            "peak_smooth_prob": peak_prob,
            "mean_smooth_prob": mean_prob,
            "fight_frames_flagged": fight_flagged,
            "final_state": overall_state,
            "timeline": timeline,
            "video_url": f"/api/results/{final_out_path.name}",
            "json_url": f"/api/results/{json_out_path.name}",
        }
        json_out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

        update_job(
            job_id,
            status="completed",
            stage="done",
            stage_label="Analisis selesai",
            progress=100,
            result=result,
        )
    except Exception as exc:
        update_job(
            job_id,
            status="failed",
            stage="error",
            stage_label=f"Gagal memproses video: {exc}",
            error=str(exc),
        )


@app.get("/", response_class=HTMLResponse)
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/info")
def get_app_info() -> Dict[str, Any]:
    return {
        "device": str(model_manager.device),
        "cpu_threads": torch.get_num_threads(),
        "models": [
            {
                "key": k,
                "name": v["name"],
                "description": v["description"],
                "temperature": v["temperature"],
            }
            for k, v in MODEL_REGISTRY.items()
        ],
    }


@app.post("/api/analyze")
async def analyze_video(
    file: UploadFile = File(...),
    model_key: str = Form("final424_combined"),
    thresh_on: float = Form(0.55),
    thresh_off: float = Form(0.40),
    target_fps: float = Form(15.0),
) -> Dict[str, Any]:
    if model_key not in MODEL_REGISTRY:
        raise HTTPException(status_code=400, detail="Model tidak dikenal.")

    orig_name = Path(file.filename or "upload.mp4").name
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Format file '{ext}' tidak didukung. Gunakan MP4, AVI, MOV, MKV, atau WEBM.",
        )

    job_id = uuid.uuid4().hex[:12]
    save_path = UPLOAD_DIR / f"{job_id}_{orig_name}"

    with save_path.open("wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)

    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "filename": orig_name,
            "status": "queued",
            "stage": "queued",
            "stage_label": "Menyiapkan pipeline analisis...",
            "progress": 2,
            "processed_frames": 0,
            "total_frames": 0,
            "result": None,
            "error": None,
        }

    worker = threading.Thread(
        target=run_inference_job,
        args=(job_id, save_path, model_key, thresh_on, thresh_off, target_fps),
        daemon=True,
    )
    worker.start()
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/status/{job_id}")
def get_job_status(job_id: str) -> Dict[str, Any]:
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job tidak ditemukan.")
        return dict(job)


@app.get("/api/results/{filename}")
def get_result_file(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    path = OUTPUT_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="File hasil tidak ditemukan.")
    media = "video/mp4" if path.suffix.lower() == ".mp4" else "application/json"
    return FileResponse(path, media_type=media, filename=safe_name)


@app.get("/api/samples")
def list_samples() -> List[Dict[str, Any]]:
    items = []
    for s in DEMO_SAMPLES:
        json_path = BASE_DIR / s["json"]
        if not json_path.exists():
            continue
        data = json.loads(json_path.read_text(encoding="utf-8"))
        items.append(
            {
                "id": s["id"],
                "title": s["title"],
                "subtitle": s["subtitle"],
                "final_state": data.get("final_state", "NonFight"),
                "peak_smooth_prob": data.get("peak_smooth_prob", 0.0),
            }
        )
    return items


@app.get("/api/samples/{sample_id}")
def get_sample_detail(sample_id: str) -> Dict[str, Any]:
    sample = next((s for s in DEMO_SAMPLES if s["id"] == sample_id), None)
    if not sample:
        raise HTTPException(status_code=404, detail="Sampel tidak ditemukan.")

    src_video = BASE_DIR / sample["video"]
    src_json = BASE_DIR / sample["json"]
    if not src_video.exists() or not src_json.exists():
        raise HTTPException(status_code=404, detail="File sampel tidak lengkap.")

    cached_mp4 = SAMPLE_CACHE_DIR / f"{sample_id}.mp4"
    if not cached_mp4.exists():
        transcode_to_h264(src_video, cached_mp4)

    data = json.loads(src_json.read_text(encoding="utf-8"))
    src_fps = float(data.get("src_fps", 30.0) or 30.0)
    frames = int(data.get("source_frames", 0))
    data["filename"] = f"{sample['title']} (Sampel Phase 7)"
    data["model_name"] = MODEL_REGISTRY["final424_combined"]["name"]
    data["thresh_on"] = 0.55
    data["thresh_off"] = 0.40
    data["duration_sec"] = round(frames / max(src_fps, 1e-3), 2)
    data["video_url"] = f"/api/samples/{sample_id}/video"
    data["json_url"] = f"/api/samples/{sample_id}/json"
    return data


@app.get("/api/samples/{sample_id}/video")
def get_sample_video(sample_id: str) -> FileResponse:
    cached_mp4 = SAMPLE_CACHE_DIR / f"{sample_id}.mp4"
    if not cached_mp4.exists():
        sample = next((s for s in DEMO_SAMPLES if s["id"] == sample_id), None)
        if not sample:
            raise HTTPException(status_code=404, detail="Sampel tidak ditemukan.")
        transcode_to_h264(BASE_DIR / sample["video"], cached_mp4)
    return FileResponse(cached_mp4, media_type="video/mp4", filename=f"{sample_id}.mp4")


@app.get("/api/samples/{sample_id}/json")
def get_sample_json(sample_id: str) -> FileResponse:
    sample = next((s for s in DEMO_SAMPLES if s["id"] == sample_id), None)
    if not sample:
        raise HTTPException(status_code=404, detail="Sampel tidak ditemukan.")
    return FileResponse(BASE_DIR / sample["json"], media_type="application/json", filename=f"{sample_id}.json")


@app.get("/api/evaluation")
def get_evaluation_summary() -> Dict[str, Any]:
    summary_path = BASE_DIR / "phase6_evaluation/phase6_summary.json"
    if not summary_path.exists():
        raise HTTPException(status_code=404, detail="phase6_summary.json tidak ditemukan.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["plots"] = {
        "baseline_comparison": "/api/plots/baseline_comparison",
        "confusion_matrix": "/api/plots/confusion_matrix",
        "curves": "/api/plots/curves",
        "roc_pr": "/api/plots/roc_pr",
    }
    return summary


@app.get("/api/plots/{plot_name}")
def get_evaluation_plot(plot_name: str) -> FileResponse:
    plot_map = {
        "baseline_comparison": BASE_DIR / "phase6_evaluation/baseline_comparison.png",
        "confusion_matrix": MODEL_REGISTRY["final424_combined"]["plots_dir"] / "confusion_matrix.png",
        "curves": MODEL_REGISTRY["final424_combined"]["plots_dir"] / "curves.png",
        "roc_pr": MODEL_REGISTRY["final424_combined"]["plots_dir"] / "roc_pr.png",
    }
    path = plot_map.get(plot_name)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail="Plot tidak ditemukan.")
    return FileResponse(path, media_type="image/png")

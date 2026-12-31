# Gelud Detector — Deteksi Aktivitas Perkelahian

Aplikasi web demo berbasis **Computer Vision** untuk mendeteksi aktivitas perkelahian secara otomatis pada rekaman video menggunakan **YOLOv8s-Pose**, **ByteTrack**, dan **ST-GCN** (*Spatial-Temporal Graph Convolutional Network*).

Dikembangkan oleh **Kelompok Heliocentrism** untuk Tugas Besar Mata Kuliah *Computer Vision*.

---

## Preview Aplikasi

### Halaman Utama
![Preview Halaman Utama Gelud Detector](docs/preview-home.jpg)

### Hasil Deteksi & Timeline Probabilitas
![Preview Hasil Deteksi Gelud Detector](docs/preview-result.jpg)

---

## Cara Menjalankan Aplikasi

Aplikasi ini berjalan mandiri tanpa database maupun Node.js (`npm start` tidak diperlukan). Cukup jalankan server Python lokal dengan langkah berikut:

### 1. Clone Repository
```bash
git clone -b app https://github.com/Kongnok/Sistem-Deteksi-Aktivitas-Perkelahian-Menggunakan-YOLOv8-Pose-dan-ST-GCN.git
cd Sistem-Deteksi-Aktivitas-Perkelahian-Menggunakan-YOLOv8-Pose-dan-ST-GCN
```

### 2. Buat Virtual Environment & Install Dependensi

**Windows (PowerShell) — CPU (AMD / Intel):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **Catatan GPU NVIDIA (CUDA):** Ganti baris instalasi PyTorch di atas dengan wheel CUDA sesuai versi driver NVIDIA dari [pytorch.org](https://pytorch.org/get-started/locally/).

### 3. Jalankan Server Web
```powershell
.\.venv\Scripts\uvicorn.exe app:app --host 127.0.0.1 --port 8000
```

### 4. Buka di Browser
Akses **http://127.0.0.1:8000**, lalu klik **Import video** (format `MP4`, `AVI`, `MOV`, `MKV`, atau `WEBM`) atau pilih salah satu **video sampel Phase 7** yang tersedia.

---

## Detail Project

### Alur Pipeline (*End-to-End Inference*)
1. **Pose Extraction (`YOLOv8s-Pose`):** Mendeteksi manusia dan mengekstrak 17 titik sendi tubuh (*COCO-17 keypoints*) per frame.
2. **Multi-Object Tracking (`ByteTrack`):** Menjaga konsistensi ID setiap subjek antar frame dan memilih maksimal 2 orang utama secara stabil.
3. **Skeleton Preprocessing & Windowing:** Mengelompokkan gerakan dalam *sliding window* `T = 32` frame (15 FPS) dengan normalisasi berpusat pada torso (*centered*) serta menghasilkan 8 channel fitur (`x_norm`, `y_norm`, `conf`, `valid`, `vx`, `vy`, `bone_dx`, `bone_dy`).
4. **Klasifikasi (`ST-GCN`):** Memprediksi probabilitas perkelahian menggunakan graf spatio-temporal dengan kalibrasi temperatur.
5. **Post-Processing (`EMA` + *Hysteresis Thresholding*):** Menghaluskan probabilitas mentah (*Raw*) dengan *Exponential Moving Average* ($\alpha = 0.30$) serta ambang batas `Fight ON` (0.55) dan `Fight OFF` (0.40) untuk mencegah kedipan status (*flicker*).
6. **Rendering H.264:** Video hasil anotasi skeleton & bounding box dikonversi otomatis ke MP4 H.264 via `imageio-ffmpeg` agar dapat diputar langsung di browser.

### Fitur Web Demo
- **Single-Screen UI:** Seluruh tampilan dirancang muat dalam satu layar tanpa *scrolling*.
- **Import Video & Progress Real-Time:** Mendukung klik maupun *drag & drop* dengan indikator tahapan (`1. Model` → `2. Analisis` → `3. Render`) dan jumlah frame.
- **Video Anotasi & Unduh MP4:** Memutar hasil deteksi lengkap dengan skeleton, ID tracking, serta status *real-time*.
- **Timeline Probabilitas Interaktif:** Grafik *EMA vs Raw* terhadap garis batas *threshold* serta 4 metrik ringkas (*Rata-rata Probabilitas*, *Window Fight*, *Waktu/FPS*, dan *Latensi Pose/ST-GCN*).
- **Menu Pengaturan:** Memilih model (`ST-GCN Final` vs `ST-GCN Ringan`), mengatur `Fight ON` / `Fight OFF`, dan `Sampling FPS`.
- **Menu Evaluasi:** Menampilkan metrik pengujian Phase 6, tabel perbandingan baseline, serta grafik *Confusion Matrix*, *ROC/PR Curve*, *Baseline Comparison*, dan *Training Curves*.

### Hasil Evaluasi Model (Test Set: 484 Klip RWF-2000 + UBI-Fights)

| Metode | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ST-GCN Final (Combined)** | **81.6%** | 78.2% | **87.6%** | **82.7%** | **89.4%** |
| ST-GCN Ringan (Small Reg) | 82.0% | 83.8% | 79.3% | 81.5% | 88.9% |
| Baseline: Skeleton Mean Speed | 64.7% | 59.3% | 93.4% | 72.5% | 81.9% |
| Baseline: RGB Motion Energy | 68.4% | 70.0% | 64.5% | 67.1% | 76.3% |

### Tech Stack & Struktur Utama
- **Backend:** FastAPI, Uvicorn, PyTorch, Ultralytics YOLOv8, OpenCV, SciPy, `imageio-ffmpeg`
- **Frontend:** HTML5, Tailwind CSS, Vanilla JavaScript, Chart.js

```text
app-deteksi-gelud/
├── app.py                        # FastAPI backend & worker pipeline inferensi
├── static/index.html             # Antarmuka web single-screen
├── infer_video.py                # Pipeline Phase 7 (OnlineSlotTracker & inferensi)
├── stgcn_train.py                # Arsitektur model ST-GCN
├── skeleton_preprocessor.py      # Normalisasi skeleton COCO-17 & fitur 8-channel
├── track_and_select.py           # Helper ByteTrack & seleksi subjek
├── yolov8s-pose.pt               # Bobot model YOLOv8s-Pose
├── phase5_runs/                  # Checkpoint ST-GCN Final & Small Reg + plot
├── phase6_evaluation/            # Ringkasan evaluasi Phase 6 & plot baseline
├── phase7_outputs/               # 3 video sampel demo siap putar + JSON
├── docs/                         # Screenshot preview aplikasi untuk README
└── requirements.txt              # Daftar dependensi Python
```

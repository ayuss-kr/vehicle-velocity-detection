<div align="center">

# 🚗 Vehicle Speed Detection System

### Detect · Track · Measure · Annotate

A computer vision pipeline that estimates vehicle speeds from uploaded video — with a clean web UI for upload, live progress, preview, and download.

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![YOLO](https://img.shields.io/badge/YOLO-Ultralytics-111F68?style=for-the-badge&logo=yolo&logoColor=white)](https://github.com/ultralytics/ultralytics)
[![Flask](https://img.shields.io/badge/Flask-Backend-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)

[![GitHub stars](https://img.shields.io/github/stars/ayuss-kr/vehicle-velocity-detection?style=flat-square&color=yellow)](https://github.com/ayuss-kr/vehicle-velocity-detection/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/ayuss-kr/vehicle-velocity-detection?style=flat-square)](https://github.com/ayuss-kr/vehicle-velocity-detection/network/members)
[![GitHub issues](https://img.shields.io/github/issues/ayuss-kr/vehicle-velocity-detection?style=flat-square)](https://github.com/ayuss-kr/vehicle-velocity-detection/issues)
[![Made with ❤️](https://img.shields.io/badge/Made%20with-%E2%9D%A4%EF%B8%8F-ff69b4?style=flat-square)](https://github.com/ayuss-kr)

**[Repository](https://github.com/ayuss-kr/vehicle-velocity-detection)** · **[Report Bug](https://github.com/ayuss-kr/vehicle-velocity-detection/issues)** · **[Request Feature](https://github.com/ayuss-kr/vehicle-velocity-detection/issues)**

</div>

---

## ✨ Overview

Users upload a roadside or traffic video. The system processes footage frame by frame with **YOLO** detection and **ByteTrack** multi-object tracking, then converts pixel motion into real-world speed using a configurable **pixels-per-meter** calibration.

Live progress and statistics appear in the browser. The annotated result can be previewed and downloaded — ideal for portfolio demos, research prototypes, and traffic-analysis experiments.

---

## 🌟 Features

| | Capability |
|---|---|
| 🎯 | **Vehicle detection** with Ultralytics YOLO (YOLOv11 + YOLOv8 fallback) |
| 🆔 | **Stable tracking IDs** via ByteTrack |
| 🏎️ | **Speed estimation** in km/h with moving-average smoothing |
| 🏷️ | **Real-time overlays** — box, ID, type, and speed |
| 📤 | **Upload → process → preview → download** workflow |
| ⚙️ | **Configurable** confidence & pixels-per-meter calibration |
| 📊 | **Live stats** — vehicle count, avg/max speed, FPS, elapsed time |
| 🎬 | **Browser-playable** H.264 output (Windows Media Foundation) |
| 💻 | **Minimal web UI** — clean, focused, and responsive |
| ⚡ | **GPU auto-detect** with seamless CPU fallback |

**Detects:** 🚙 Car · 🚚 Truck · 🚌 Bus · 🏍️ Motorcycle

---

## 🖼️ Demo

| 📥 Upload | ⏳ Processing | ✅ Results |
|-----------|---------------|------------|
| ![Upload page](docs/screenshots/upload.png) | ![Processing page](docs/screenshots/processing.png) | ![Results page](docs/screenshots/result.png) |

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A[📹 Input Video] --> B[🎯 Vehicle Detection<br/>YOLO]
    B --> C[🆔 Object Tracking<br/>ByteTrack]
    C --> D[📏 Distance Calculation<br/>pixels → meters]
    D --> E[🏎️ Speed Estimation<br/>distance / time → km/h]
    E --> F[🏷️ Overlay + Output Video]
```

```text
Input Video
    ↓
Vehicle Detection (YOLO)
    ↓
Object Tracking (ByteTrack)
    ↓
Distance Calculation (pixels → meters)
    ↓
Speed Estimation (distance / time → km/h)
    ↓
Overlay + Output Video
```

Pipeline modules live under `services/` and are orchestrated by `VideoProcessor`. Flask (`app.py`) handles upload, job status, preview, and download.

---

## 🧰 Technologies Used

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/YOLO-Ultralytics-111F68?style=for-the-badge" alt="YOLO" />
  <img src="https://img.shields.io/badge/ByteTrack-Tracking-0EA5E9?style=for-the-badge" alt="ByteTrack" />
  <img src="https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black" alt="JavaScript" />
  <img src="https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white" alt="HTML5" />
  <img src="https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white" alt="CSS3" />
</p>

| Layer | Stack |
|:------|:------|
| 🐍 Language | Python 3.9+ |
| 👁️ Detection | Ultralytics YOLO, PyTorch |
| 🔗 Tracking | ByteTrack (Supervision) |
| 🧮 Vision | OpenCV, NumPy |
| 🌐 Backend | Flask |
| 🎨 Frontend | HTML5, CSS3, JavaScript |
| 🧪 Testing | pytest |

---

## 📁 Project Structure

```text
vehicle-speed-detection-system/
├── 📄 app.py                 # Flask application & API
├── ⚙️ config.py              # Central configuration
├── 📦 requirements.txt
├── 📖 README.md
├── ⚖️ LICENSE
├── 🔐 .env.example
├── 📂 models/
│   └── job_store.py          # In-memory async job store
├── 📂 services/
│   ├── detection.py          # YOLO vehicle detector
│   ├── tracking.py           # Multi-object tracking
│   ├── speed_estimator.py    # Speed math & smoothing
│   ├── calibration.py        # Pixels-per-meter calibration
│   ├── overlay.py            # Boxes & labels
│   └── video_processor.py    # End-to-end pipeline
├── 📂 utils/                 # Logging, validation, video I/O
├── 📂 frontend/
│   ├── templates/            # HTML
│   └── static/               # CSS & JavaScript
├── 📂 uploads/               # Incoming videos (gitignored)
├── 📂 outputs/               # Processed videos (gitignored)
├── 📂 weights/               # YOLO weights (auto-download)
├── 📂 tests/
└── 📂 logs/
```

---

## 🚀 Installation

### 1️⃣ Clone the repository

```bash
git clone https://github.com/ayuss-kr/vehicle-velocity-detection.git
cd vehicle-velocity-detection
```

### 2️⃣ Create a virtual environment

```bash
python -m venv .venv
```

<details>
<summary><b>🪟 Windows (PowerShell)</b></summary>

```powershell
.\.venv\Scripts\Activate.ps1
```

</details>

<details>
<summary><b>🐧 macOS / Linux</b></summary>

```bash
source .venv/bin/activate
```

</details>

### 3️⃣ Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> 💡 **Optional (GPU):** Install a CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) that matches your driver.

YOLO weights download automatically on first run into `weights/`.

---

## ▶️ Running the Project

```bash
python app.py
```

Then open:

```text
http://localhost:5000
```

**Quick start flow**

1. 📤 Upload a video (`MP4` · `AVI` · `MOV` · `MKV` — up to 2 GB)
2. 🎚️ Adjust confidence and pixels-per-meter if needed
3. ▶️ Click **Process Video**
4. 📊 Watch live stats → preview → download

---

## ⚙️ Configuration

Primary settings live in [`config.py`](config.py) and can be overridden with environment variables (see [`.env.example`](.env.example)).

| Setting | Default | Description |
|:--------|:--------|:------------|
| `CONFIDENCE_THRESHOLD` | `0.40` | Minimum detection confidence |
| `IOU_THRESHOLD` | `0.45` | Non-maximum suppression IoU |
| `PIXELS_PER_METER` | `10.0` | Scale for distance conversion |
| `MODEL_PATH` | `weights/yolo11n.pt` | Primary YOLO weights |
| `DEVICE` | `auto` | `auto` · `cpu` · `cuda` |
| `MAX_VIDEO_SIZE` | 2 GB | Upload size limit |
| `SPEED_SMOOTHING_WINDOW` | `5` | Moving-average length |
| `UPLOAD_FOLDER` / `OUTPUT_FOLDER` | `uploads/` / `outputs/` | File paths |

### 📐 Calibration tip

Measure a known real-world length in the video (for example a lane width) in pixels, then set:

```text
pixels_per_meter = measured_pixels / real_world_meters
```

---

## 🧮 How Speed Estimation Works

1. 🎯 Detect each vehicle and track it with a stable ID  
2. 📏 Measure centroid movement in **pixels** between frames  
3. 🌍 Convert to metres: `distance_m = pixel_distance / pixels_per_meter`  
4. ⏱️ Convert frames to time: `time_s = frames_elapsed / fps`  
5. 🏎️ Compute speed: `speed_kmh = (distance_m / time_s) × 3.6`  
6. 📉 Smooth with a moving average and clamp outliers to reduce flicker  

---

## 🔌 API Endpoints

| Method | Path | Description |
|:------:|:-----|:------------|
| `GET` | `/` | 🖥️ Web dashboard |
| `POST` | `/api/upload` | 📤 Upload video and start a job |
| `GET` | `/api/status/<job_id>` | 📊 Progress & live stats |
| `GET` | `/api/preview/<job_id>` | ▶️ Stream processed video |
| `GET` | `/api/original/<job_id>` | 🎞️ Stream original video |
| `GET` | `/api/download/<job_id>` | 💾 Download processed video |
| `GET` | `/api/config` | ⚙️ Public runtime settings |

---

## 🧪 Testing

```bash
pytest
```

Covers speed calculation, calibration, video validation, tracking consistency, and helpers.

---

## ⚠️ Limitations

- 📷 Accuracy depends strongly on **camera calibration** (`PIXELS_PER_METER`)
- 📐 Different camera angles need different calibration
- 📌 Best results come from a **fixed** camera with a stable road view
- 🌫️ Tracking can briefly lose IDs under occlusion or motion blur
- ⚖️ Estimates are approximate — **not** for legal enforcement

---

## 🗺️ Future Improvements

- [ ] 📡 Live webcam / CCTV / RTSP support  
- [ ] 🧭 Automatic camera calibration (homography / landmarks)  
- [ ] 🔤 License plate recognition (ANPR)  
- [ ] 📈 Traffic counting and density analytics  
- [ ] 🚨 Speed-violation alerts and reporting  
- [ ] 🗄️ Database persistence and authentication  
- [ ] ☁️ Docker / cloud deployment  

---

## 🛠️ Troubleshooting

| Issue | Suggestion |
|:------|:-----------|
| ⬇️ Model download fails | Check internet on first run — YOLO weights fetch automatically |
| 🖥️ CUDA unavailable | Set `DEVICE=cpu` or install a matching CUDA PyTorch build |
| 📈 Unrealistic speeds | Recalibrate `PIXELS_PER_METER`; increase smoothing window |
| ▶️ Preview won't play | On Windows, H.264 via Media Foundation is used; otherwise download locally |
| 🎞️ Unsupported / empty video | Re-encode: `ffmpeg -i input.mov -c:v libx264 output.mp4` |

---

## 📄 License

This project is licensed under the **[MIT License](LICENSE)**.

---

## 👨‍💻 Author

<div align="center">

### ayuss-kr

[![GitHub](https://img.shields.io/badge/GitHub-ayuss--kr-181717?style=for-the-badge&logo=github)](https://github.com/ayuss-kr)
[![Repo](https://img.shields.io/badge/Repo-vehicle--velocity--detection-0EA5E9?style=for-the-badge&logo=github)](https://github.com/ayuss-kr/vehicle-velocity-detection)

<br />

⭐ **If this project helped you, consider giving it a star!** ⭐

</div>

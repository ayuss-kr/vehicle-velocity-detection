"""
Application configuration for the Vehicle Speed Detection System.

All tunable parameters live here (or in environment variables) so that
runtime behaviour can be adjusted without changing source code.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Set, Tuple

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent

UPLOAD_FOLDER: Path = Path(
    os.getenv("UPLOAD_FOLDER", str(BASE_DIR / "uploads"))
)
OUTPUT_FOLDER: Path = Path(
    os.getenv("OUTPUT_FOLDER", str(BASE_DIR / "outputs"))
)
WEIGHTS_FOLDER: Path = Path(
    os.getenv("WEIGHTS_FOLDER", str(BASE_DIR / "weights"))
)
LOGS_FOLDER: Path = Path(
    os.getenv("LOGS_FOLDER", str(BASE_DIR / "logs"))
)
FRONTEND_FOLDER: Path = BASE_DIR / "frontend"

# Ensure required directories exist at import time.
for _folder in (UPLOAD_FOLDER, OUTPUT_FOLDER, WEIGHTS_FOLDER, LOGS_FOLDER):
    _folder.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Upload / file validation
# ---------------------------------------------------------------------------
MAX_VIDEO_SIZE: int = int(os.getenv("MAX_VIDEO_SIZE", str(2 * 1024 ** 3)))  # 2 GB
ALLOWED_EXTENSIONS: Set[str] = {".mp4", ".avi", ".mov", ".mkv"}
ALLOWED_MIME_TYPES: Set[str] = {
    "video/mp4",
    "video/x-msvideo",
    "video/quicktime",
    "video/x-matroska",
    "video/avi",
    "application/octet-stream",  # some browsers send this for .mkv
}

# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------
# Prefer YOLOv11; Ultralytics will download on first use. Fall back to v8.
MODEL_PATH: str = os.getenv(
    "MODEL_PATH",
    str(WEIGHTS_FOLDER / "yolo11n.pt"),
)
FALLBACK_MODEL_PATH: str = os.getenv(
    "FALLBACK_MODEL_PATH",
    str(WEIGHTS_FOLDER / "yolov8n.pt"),
)

# COCO class IDs that correspond to vehicles we care about.
# 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASS_IDS: List[int] = [2, 3, 5, 7]
VEHICLE_CLASS_NAMES: Dict[int, str] = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.40"))
IOU_THRESHOLD: float = float(os.getenv("IOU_THRESHOLD", "0.45"))

# ---------------------------------------------------------------------------
# Device / performance
# ---------------------------------------------------------------------------
# "cuda", "cpu", or "auto" (detect CUDA if available).
DEVICE: str = os.getenv("DEVICE", "auto")
# Optional inference image size (YOLO imgsz).
INFERENCE_IMGSZ: int = int(os.getenv("INFERENCE_IMGSZ", "640"))

# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------
TRACKER_TYPE: str = os.getenv("TRACKER_TYPE", "bytetrack")
TRACKER_CONFIG: str = os.getenv("TRACKER_CONFIG", "bytetrack.yaml")

# ---------------------------------------------------------------------------
# Speed estimation / calibration
# ---------------------------------------------------------------------------
# Approximate pixels-per-meter for a typical roadside camera.
# Adjust via environment or the settings UI without editing code.
PIXELS_PER_METER: float = float(os.getenv("PIXELS_PER_METER", "10.0"))

# Default real-world dimensions (meters) for 4-point perspective calibration.
DEFAULT_REAL_WIDTH_M: float = float(os.getenv("DEFAULT_REAL_WIDTH_M", "7.0"))
DEFAULT_REAL_LENGTH_M: float = float(os.getenv("DEFAULT_REAL_LENGTH_M", "20.0"))

# Moving-average window (number of speed samples) to reduce flicker.
SPEED_SMOOTHING_WINDOW: int = int(os.getenv("SPEED_SMOOTHING_WINDOW", "5"))

# Minimum frames between speed samples for a track.
MIN_FRAMES_FOR_SPEED: int = int(os.getenv("MIN_FRAMES_FOR_SPEED", "3"))

# Clamp unrealistic speeds (km/h) caused by tracking jumps.
MAX_SPEED_KMH: float = float(os.getenv("MAX_SPEED_KMH", "250.0"))
MIN_SPEED_KMH: float = float(os.getenv("MIN_SPEED_KMH", "0.0"))

# ---------------------------------------------------------------------------
# Overlay / visualisation
# ---------------------------------------------------------------------------
# BGR colour coding per vehicle type.
VEHICLE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Car": (80, 200, 80),        # Green
    "Truck": (0, 140, 255),      # Orange
    "Bus": (255, 160, 50),       # Blue-ish (BGR)
    "Motorcycle": (200, 80, 200),  # Purple
}
DEFAULT_BOX_COLOR: Tuple[int, int, int] = (200, 200, 200)
LABEL_FONT_SCALE: float = float(os.getenv("LABEL_FONT_SCALE", "0.55"))
LABEL_THICKNESS: int = int(os.getenv("LABEL_THICKNESS", "2"))
BOX_THICKNESS: int = int(os.getenv("BOX_THICKNESS", "2"))

# ---------------------------------------------------------------------------
# Output video
# ---------------------------------------------------------------------------
OUTPUT_CODEC: str = os.getenv("OUTPUT_CODEC", "mp4v")
OUTPUT_QUALITY: int = int(os.getenv("OUTPUT_QUALITY", "90"))
OUTPUT_EXTENSION: str = os.getenv("OUTPUT_EXTENSION", ".mp4")

# ---------------------------------------------------------------------------
# Flask
# ---------------------------------------------------------------------------
SECRET_KEY: str = os.getenv("SECRET_KEY", "change-me-in-production")
FLASK_HOST: str = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT: int = int(os.getenv("FLASK_PORT", "5000"))
FLASK_DEBUG: bool = os.getenv("FLASK_DEBUG", "false").lower() in {"1", "true", "yes"}

# Progress polling / job store
JOB_CLEANUP_HOURS: int = int(os.getenv("JOB_CLEANUP_HOURS", "24"))

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE: Path = LOGS_FOLDER / "app.log"

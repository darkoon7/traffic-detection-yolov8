"""
TRAFFIQ Backend Configuration
Loads all settings from environment variables with sensible defaults.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent  # project root

MODEL_PATH: Path = Path(
    os.getenv(
        "MODEL_PATH",
        str(BASE_DIR / "runs" / "train" / "traffic_model" / "weights" / "best.pt"),
    )
)

UPLOAD_DIR: Path = Path(os.getenv("UPLOAD_DIR", str(BASE_DIR / "uploads")))
RESULTS_DIR: Path = Path(os.getenv("RESULTS_DIR", str(BASE_DIR / "results")))

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────
DEVICE: str = os.getenv("DEVICE", "0")          # "0" = first GPU, "cpu" = CPU
CONF_THRESHOLD: float = float(os.getenv("CONF_THRESHOLD", "0.25"))
IOU_THRESHOLD: float = float(os.getenv("IOU_THRESHOLD", "0.45"))
IMG_SIZE: int = int(os.getenv("IMG_SIZE", "640"))

# ──────────────────────────────────────────────
# Limits
# ──────────────────────────────────────────────
MAX_IMAGE_SIZE_MB: int = int(os.getenv("MAX_IMAGE_SIZE_MB", "20"))
MAX_VIDEO_SIZE_MB: int = int(os.getenv("MAX_VIDEO_SIZE_MB", "500"))
MAX_IMAGE_BYTES: int = MAX_IMAGE_SIZE_MB * 1024 * 1024
MAX_VIDEO_BYTES: int = MAX_VIDEO_SIZE_MB * 1024 * 1024

ALLOWED_IMAGE_TYPES: set[str] = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
ALLOWED_VIDEO_TYPES: set[str] = {"video/mp4", "video/avi", "video/x-msvideo", "video/quicktime", "video/webm", "video/x-matroska"}
ALLOWED_IMAGE_EXT: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXT: set[str] = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# ──────────────────────────────────────────────
# Traffic density thresholds
# ──────────────────────────────────────────────
DENSITY_LOW: int = int(os.getenv("DENSITY_LOW", "5"))
DENSITY_MODERATE: int = int(os.getenv("DENSITY_MODERATE", "15"))
DENSITY_HIGH: int = int(os.getenv("DENSITY_HIGH", "30"))
# CRITICAL = >= DENSITY_HIGH

# ──────────────────────────────────────────────
# History
# ──────────────────────────────────────────────
MAX_HISTORY_ENTRIES: int = int(os.getenv("MAX_HISTORY_ENTRIES", "1000"))

# ──────────────────────────────────────────────
# CORS
# ──────────────────────────────────────────────
CORS_ORIGINS: list[str] = os.getenv(
    "CORS_ORIGINS", "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173"
).split(",")

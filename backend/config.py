"""
TRAFFIQ Backend Configuration
Loads all settings from environment variables with sensible defaults.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(BACKEND_DIR / ".env")

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR = BACKEND_DIR.parent  # project root

# Make the project-root modules (vehicles.py, traffic_logic.py) importable.
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def _env_path(name: str, default: Path) -> Path:
    """Read a path from .env. Relative paths are relative to the backend folder
    (like the values in .env.example), not to wherever uvicorn was started."""
    value = os.getenv(name)
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else (BACKEND_DIR / path).resolve()


CUSTOM_MODEL_PATH = BASE_DIR / "runs" / "train" / "traffic_model" / "weights" / "best.pt"
TRAFFIQ_MODEL_PATH = BASE_DIR / "runs" / "train" / "traffic_model_v2" / "weights" / "best.pt"


def _resolve_model() -> Path:
    """MODEL=auto (default): traffiq if trained, otherwise general.
    MODEL=traffiq: the model trained on COCO + VisDrone (train_more_data.py).
    MODEL=general: pretrained YOLOv8s, works on any camera.
    MODEL=custom: the model trained in runs/train/traffic_model.
    MODEL=<path>: any other weights file.
    MODEL_PATH (older setting) is still honoured if MODEL is not set."""
    choice = (os.getenv("MODEL") or "").strip()
    if not choice and os.getenv("MODEL_PATH"):
        return _env_path("MODEL_PATH", CUSTOM_MODEL_PATH)
    choice = choice or "auto"
    key = choice.lower()
    if key == "auto":
        # The multi-dataset model when it has been trained, otherwise the general one.
        key = "traffiq" if TRAFFIQ_MODEL_PATH.exists() else "general"
    if key == "traffiq":
        return TRAFFIQ_MODEL_PATH
    if key == "general":
        return BASE_DIR / "yolov8s.pt"  # downloaded automatically if missing
    if key == "custom":
        return CUSTOM_MODEL_PATH
    path = Path(choice)
    return path if path.is_absolute() else (BACKEND_DIR / path).resolve()


MODEL_PATH: Path = _resolve_model()

UPLOAD_DIR: Path = _env_path("UPLOAD_DIR", BASE_DIR / "uploads")
RESULTS_DIR: Path = _env_path("RESULTS_DIR", BASE_DIR / "results")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────
def _resolve_device(requested: str) -> str:
    """Use the GPU when asked and available; otherwise fall back to CPU instead
    of failing to load the model on machines without CUDA."""
    requested = requested.strip().lower()
    auto = requested in ("", "auto")
    if auto:
        requested = "0"
    if requested == "cpu":
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            return requested
    except Exception:
        pass
    if auto:
        print("[TRAFFIQ] No CUDA GPU found; running on CPU.")
    else:
        print(f"[TRAFFIQ] DEVICE={requested} requested but CUDA is not available; using CPU.")
    return "cpu"


DEVICE: str = _resolve_device(os.getenv("DEVICE", "auto"))  # "0" = first GPU, "cpu" = CPU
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
CORS_ORIGINS: list[str] = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]

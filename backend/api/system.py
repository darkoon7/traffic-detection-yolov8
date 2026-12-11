"""
System info and model info endpoints.
"""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import torch
from fastapi import APIRouter

from config import DEVICE, MODEL_PATH
from models.schemas import ModelInfoResponse, SystemInfoResponse
from services.yolo_service import yolo_service

router = APIRouter()
_start_time = time.time()

# Known metrics from training (Precision 93.15%, Recall 91.98%, mAP50 95.10%, mAP50-95 76.06%)
# These are the actual metrics from the user's trained model.
_KNOWN_PRECISION = 93.15
_KNOWN_RECALL = 91.98
_KNOWN_MAP50 = 95.10
_KNOWN_MAP50_95 = 76.06
_KNOWN_PARAMS = 11_127_132
_KNOWN_GFLOPS = 28.4


@router.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def get_model_info() -> ModelInfoResponse:
    classes = yolo_service.class_names
    model_size_mb = 0.0
    if MODEL_PATH.exists():
        model_size_mb = round(MODEL_PATH.stat().st_size / (1024 * 1024), 2)

    return ModelInfoResponse(
        name="YOLOv8 Traffic Detector",
        framework="Ultralytics YOLOv8",
        backend="PyTorch",
        classes=classes if classes else ["car", "bus", "truck", "motorcycle"],
        num_classes=len(classes) if classes else 4,
        model_path=str(MODEL_PATH),
        model_size_mb=model_size_mb,
        device=DEVICE,
        precision=_KNOWN_PRECISION,
        recall=_KNOWN_RECALL,
        map50=_KNOWN_MAP50,
        map50_95=_KNOWN_MAP50_95,
        parameters=_KNOWN_PARAMS,
        gflops=_KNOWN_GFLOPS,
        status="READY" if yolo_service.is_loaded else "UNAVAILABLE",
    )


@router.get("/system/info", response_model=SystemInfoResponse, tags=["System"])
async def get_system_info() -> SystemInfoResponse:
    cuda_available = torch.cuda.is_available()
    gpu_name: str | None = None
    vram_total: float | None = None
    vram_used: float | None = None
    cuda_version: str | None = None

    if cuda_available:
        try:
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_total = round(props.total_memory / (1024 ** 2), 0)
            vram_used = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 1)
            cuda_version = torch.version.cuda
        except Exception:
            pass

    try:
        import ultralytics
        ultralytics_version = ultralytics.__version__
    except Exception:
        ultralytics_version = "unknown"

    return SystemInfoResponse(
        gpu_name=gpu_name,
        gpu_available=cuda_available,
        vram_total_mb=vram_total,
        vram_used_mb=vram_used,
        cuda_version=cuda_version,
        torch_version=torch.__version__,
        ultralytics_version=ultralytics_version,
        python_version=sys.version,
        device=DEVICE,
        model_loaded=yolo_service.is_loaded,
        uptime_seconds=round(time.time() - _start_time, 1),
    )

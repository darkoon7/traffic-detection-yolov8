"""
System info and model info endpoints.
"""

from __future__ import annotations

import sys
import time

import torch
from fastapi import APIRouter

from config import CUSTOM_MODEL_PATH, DEVICE, TRAFFIQ_MODEL_PATH
from models.schemas import ModelInfoResponse, SystemInfoResponse
from services.yolo_service import yolo_service

router = APIRouter()
_start_time = time.time()

def _pct(metrics: dict, key: str) -> float | None:
    value = metrics.get(key)
    return round(float(value) * 100, 2) if value is not None else None


@router.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def get_model_info() -> ModelInfoResponse:
    path = yolo_service.model_path
    model_size_mb = round(path.stat().st_size / (1024 * 1024), 2) if path.exists() else 0.0
    resolved = path.resolve()
    model_type = (
        "traffiq" if resolved == TRAFFIQ_MODEL_PATH.resolve()
        else "custom" if resolved == CUSTOM_MODEL_PATH.resolve()
        else "general"
    )
    is_custom = model_type != "general"
    meta = yolo_service.metadata
    metrics = meta.get("metrics", {}) if is_custom else {}
    classes = yolo_service.class_names

    return ModelInfoResponse(
        name={"traffiq": "TRAFFIQ multi-dataset model", "custom": "TRAFFIQ single-camera model"}.get(
            model_type, f"YOLOv8 general ({path.name})"
        ),
        model_type=model_type,
        framework="Ultralytics YOLO",
        backend="PyTorch",
        classes=classes,
        num_classes=len(classes),
        model_path=str(path),
        model_size_mb=model_size_mb,
        device=yolo_service.device,
        precision=_pct(metrics, "metrics/precision(B)"),
        recall=_pct(metrics, "metrics/recall(B)"),
        map50=_pct(metrics, "metrics/mAP50(B)"),
        map50_95=_pct(metrics, "metrics/mAP50-95(B)"),
        parameters=meta.get("parameters"),
        gflops=meta.get("gflops"),
        status="READY" if yolo_service.is_loaded else "UNAVAILABLE",
        load_error=yolo_service.load_error,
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

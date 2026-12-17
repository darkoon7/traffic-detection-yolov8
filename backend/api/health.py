"""Health check endpoint."""

from __future__ import annotations

import torch
from fastapi import APIRouter

from models.schemas import HealthResponse
from services.yolo_service import yolo_service
from config import DEVICE

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    cuda_available = torch.cuda.is_available()
    cuda_device_name: str | None = None
    if cuda_available:
        try:
            cuda_device_name = torch.cuda.get_device_name(0)
        except Exception:
            pass

    return HealthResponse(
        status="ok" if yolo_service.is_loaded else "degraded",
        model_loaded=yolo_service.is_loaded,
        model_path=str(yolo_service.model_path),
        device=DEVICE,
        cuda_available=cuda_available,
        cuda_device_name=cuda_device_name,
    )

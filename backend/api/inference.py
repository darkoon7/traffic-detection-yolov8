"""
Inference API routes.
Handles image and video inference via REST.
Video streaming is handled via WebSocket in ws/live.py.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from config import (
    ALLOWED_IMAGE_EXT,
    ALLOWED_VIDEO_EXT,
    CONF_THRESHOLD,
    MAX_IMAGE_BYTES,
    MAX_VIDEO_BYTES,
    UPLOAD_DIR,
)
from models.schemas import AnalyticsResponse, DetectionResponse, HistoryResponse
from services.history_service import history_service
from services.traffic_service import intersection
from services.video_service import process_video_frames
from services.yolo_service import yolo_service

router = APIRouter()


def _require_model() -> None:
    if not yolo_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=yolo_service.load_error or "YOLO model not loaded",
        )


# ──────────────────────────────────────────────
# Image inference
# ──────────────────────────────────────────────

@router.post("/predict/image", response_model=DetectionResponse, tags=["Inference"])
async def predict_image(
    file: UploadFile = File(...),
    conf: float = Form(default=CONF_THRESHOLD),
) -> DetectionResponse:
    """
    Upload an image and run YOLO inference.
    Returns detections, counts, confidence, and a base64-encoded annotated image.
    """
    _require_model()

    # Validate extension
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_IMAGE_EXT:
        raise HTTPException(400, f"Unsupported image format: {suffix}")

    # Read and validate size
    data = await file.read()
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image exceeds maximum allowed size")

    # Decode
    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "Could not decode image file")

    # Inference (in a worker thread so the server keeps answering other requests)
    try:
        detections, annotated, inference_ms = await run_in_threadpool(
            yolo_service.run_on_frame, frame, conf, True
        )
    except Exception as exc:
        raise HTTPException(500, f"Inference error: {exc}")

    counts = yolo_service.aggregate_counts(detections)
    total = yolo_service.vehicle_total(counts)
    confidence = yolo_service.mean_confidence(detections)
    density = yolo_service.traffic_density(total)
    annotated_b64 = yolo_service.frame_to_base64(annotated)

    # Record to history
    history_service.record(
        source="image",
        counts=counts,
        total=total,
        confidence=confidence,
        traffic_density=density,
        inference_ms=inference_ms,
    )

    # Update traffic controller
    intersection.update_detection(total, density)

    return DetectionResponse(
        detections=detections,
        counts=counts,
        total=total,
        confidence=confidence,
        inference_ms=round(inference_ms, 2),
        traffic_density=density,
        annotated_image=annotated_b64,
    )


# ──────────────────────────────────────────────
# Video inference (streaming via SSE)
# ──────────────────────────────────────────────

@router.post("/predict/video", tags=["Inference"])
async def predict_video(
    file: UploadFile = File(...),
    conf: float = Form(default=CONF_THRESHOLD),
    frame_skip: int = Form(default=2),
) -> StreamingResponse:
    """
    Upload a video and stream per-frame detection results as newline-delimited JSON (NDJSON).
    Each line is a JSON object containing detections, counts, fps, etc.
    """
    _require_model()

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXT:
        raise HTTPException(400, f"Unsupported video format: {suffix}")

    data = await file.read()
    if len(data) > MAX_VIDEO_BYTES:
        raise HTTPException(413, "Video exceeds maximum allowed size")

    # Save temporarily
    tmp_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    tmp_path.write_bytes(data)

    async def generate():
        try:
            async for result in process_video_frames(
                tmp_path, conf=conf, frame_skip=frame_skip
            ):
                if result.get("type") == "detection":
                    history_service.record(
                        source="video",
                        counts=result["counts"],
                        total=result["total"],
                        confidence=result["confidence"],
                        traffic_density=result["traffic_density"],
                        inference_ms=result["inference_ms"],
                        fps=result.get("fps"),
                    )
                    intersection.update_detection(
                        result["total"], result["traffic_density"]
                    )
                yield json.dumps(result) + "\n"
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass

    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
    )


# ──────────────────────────────────────────────
# History & Analytics
# ──────────────────────────────────────────────

@router.get("/detections/history", response_model=HistoryResponse, tags=["Analytics"])
async def get_history(limit: int = 100) -> HistoryResponse:
    return history_service.get_history(limit=min(limit, 500))


@router.get("/analytics", response_model=AnalyticsResponse, tags=["Analytics"])
async def get_analytics() -> AnalyticsResponse:
    return history_service.get_analytics()

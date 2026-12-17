"""
Pydantic schemas for TRAFFIQ API.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ──────────────────────────────────────────────
# Detection
# ──────────────────────────────────────────────

class BBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    cls: str = Field(..., description="Class name e.g. 'car'")
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: BBox


class DetectionResponse(BaseModel):
    detections: List[Detection]
    counts: Dict[str, int]
    total: int = Field(..., description="Motor vehicles (car, bus, truck, motorbike); bicycles excluded")
    confidence: float = Field(..., description="Mean confidence across all detections")
    inference_ms: float
    fps: Optional[float] = None
    traffic_density: str = Field(..., description="LOW | MODERATE | HIGH | CRITICAL")
    annotated_image: Optional[str] = Field(None, description="Base64-encoded annotated JPEG")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ──────────────────────────────────────────────
# Health
# ──────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    device: str
    cuda_available: bool
    cuda_device_name: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ──────────────────────────────────────────────
# Model info
# ──────────────────────────────────────────────

class ModelInfoResponse(BaseModel):
    name: str
    model_type: str = Field(..., description="traffiq | general | custom")
    framework: str
    backend: str
    classes: List[str]
    num_classes: int
    model_path: str
    model_size_mb: float
    device: str
    # Validation metrics stored in the checkpoint (percent). None for the
    # pretrained general model, which has no project-specific validation.
    precision: Optional[float] = None
    recall: Optional[float] = None
    map50: Optional[float] = None
    map50_95: Optional[float] = None
    parameters: Optional[int] = None
    gflops: Optional[float] = None
    status: str
    load_error: Optional[str] = None


# ──────────────────────────────────────────────
# System info
# ──────────────────────────────────────────────

class SystemInfoResponse(BaseModel):
    gpu_name: Optional[str]
    gpu_available: bool
    vram_total_mb: Optional[float]
    vram_used_mb: Optional[float]
    cuda_version: Optional[str]
    torch_version: str
    ultralytics_version: str
    python_version: str
    device: str
    model_loaded: bool
    uptime_seconds: float


# ──────────────────────────────────────────────
# History
# ──────────────────────────────────────────────

class HistoryEntry(BaseModel):
    id: str
    source: str  # "image" | "video" | "webcam"
    counts: Dict[str, int]
    total: int
    confidence: float
    traffic_density: str
    inference_ms: float
    fps: Optional[float] = None
    timestamp: datetime


class HistoryResponse(BaseModel):
    entries: List[HistoryEntry]
    total_count: int


# ──────────────────────────────────────────────
# Analytics
# ──────────────────────────────────────────────

class TimeSeriesPoint(BaseModel):
    timestamp: datetime
    value: float


class ClassDistributionItem(BaseModel):
    cls: str
    count: int
    percentage: float


class AnalyticsResponse(BaseModel):
    vehicle_over_time: List[TimeSeriesPoint]
    density_over_time: List[TimeSeriesPoint]
    confidence_over_time: List[TimeSeriesPoint]
    fps_over_time: List[TimeSeriesPoint]
    class_distribution: List[ClassDistributionItem]
    total_detections: int
    avg_confidence: float
    avg_fps: float
    avg_inference_ms: float
    peak_vehicles: int


# ──────────────────────────────────────────────
# Camera
# ──────────────────────────────────────────────

class CameraStatus(BaseModel):
    id: str
    name: str
    location: str
    source: str
    online: bool
    fps: Optional[float] = None
    vehicle_count: Optional[int] = None
    traffic_density: Optional[str] = None
    is_demo: bool = False


class CameraListResponse(BaseModel):
    cameras: List[CameraStatus]


class AddCameraRequest(BaseModel):
    name: str
    location: str
    source: str  # "0" for webcam, RTSP URL, file path
    is_demo: bool = False


# ──────────────────────────────────────────────
# Traffic Control
# ──────────────────────────────────────────────

class TrafficDirection(BaseModel):
    direction: str  # NORTH | SOUTH | EAST | WEST
    vehicle_count: int
    traffic_density: str
    light_state: str  # GREEN | YELLOW | RED
    timer_remaining: int
    priority: bool


class TrafficControlResponse(BaseModel):
    directions: List[TrafficDirection]
    active_phase: str  # e.g. "NORTH/SOUTH"
    ai_decision: str
    cycle_count: int
    last_updated: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ──────────────────────────────────────────────
# WebSocket messages
# ──────────────────────────────────────────────

class WSFrameMessage(BaseModel):
    type: str = "frame"
    data: str  # base64 JPEG
    conf: float = 0.25


class WSDetectionMessage(BaseModel):
    type: str = "detection"
    detections: List[Detection]
    counts: Dict[str, int]
    total: int
    confidence: float
    inference_ms: float
    fps: float
    traffic_density: str


class WSErrorMessage(BaseModel):
    type: str = "error"
    message: str

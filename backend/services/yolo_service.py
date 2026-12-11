"""
YOLO inference service.

Loads best.pt once at startup and exposes a single run_inference() method.
All YOLO-related code is isolated here — routes never touch the model directly.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import (
    CONF_THRESHOLD,
    DENSITY_HIGH,
    DENSITY_LOW,
    DENSITY_MODERATE,
    DEVICE,
    IMG_SIZE,
    IOU_THRESHOLD,
    MODEL_PATH,
)
from models.schemas import BBox, Detection


class YOLOService:
    """Singleton-style YOLO inference service."""

    def __init__(self) -> None:
        self._model = None
        self._model_path = MODEL_PATH
        self._device = DEVICE
        self._load_error: Optional[str] = None
        self._load_attempt = False

    # ──────────────────────────────────────────
    # Lifecycle
    # ──────────────────────────────────────────

    def load(self) -> None:
        """Load the YOLO model. Called once at app startup."""
        self._load_attempt = True
        if not self._model_path.exists():
            self._load_error = f"Model file not found: {self._model_path}"
            return

        try:
            from ultralytics import YOLO
            self._model = YOLO(str(self._model_path))
            # Warm up
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self._model.predict(dummy, verbose=False, device=self._device)
            self._load_error = None
        except Exception as exc:
            self._load_error = str(exc)
            self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @property
    def class_names(self) -> List[str]:
        if self._model is None:
            return []
        return list(self._model.names.values())

    @property
    def model_path(self) -> Path:
        return self._model_path

    # ──────────────────────────────────────────
    # Inference
    # ──────────────────────────────────────────

    def run_on_frame(
        self,
        frame: np.ndarray,
        conf: float = CONF_THRESHOLD,
        draw: bool = True,
    ) -> Tuple[List[Detection], np.ndarray, float]:
        """
        Run YOLO inference on a single BGR frame.

        Returns:
            detections: List of Detection objects
            annotated_frame: BGR frame with boxes drawn (or original if draw=False)
            inference_ms: Time taken for inference in milliseconds
        """
        if self._model is None:
            raise RuntimeError(self._load_error or "YOLO model not loaded")

        t0 = time.perf_counter()
        results = self._model.predict(
            frame,
            conf=conf,
            iou=IOU_THRESHOLD,
            imgsz=IMG_SIZE,
            verbose=False,
            device=self._device,
        )
        inference_ms = (time.perf_counter() - t0) * 1000.0

        result = results[0]
        detections: List[Detection] = []

        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                cls_name = self._model.names.get(cls_id, str(cls_id))
                conf_val = float(boxes.conf[i].item())
                xyxy = boxes.xyxy[i].cpu().numpy()
                detections.append(
                    Detection(
                        cls=cls_name,
                        confidence=round(conf_val, 4),
                        bbox=BBox(
                            x1=float(xyxy[0]),
                            y1=float(xyxy[1]),
                            x2=float(xyxy[2]),
                            y2=float(xyxy[3]),
                        ),
                    )
                )

        annotated = result.plot() if draw else frame
        return detections, annotated, inference_ms

    # ──────────────────────────────────────────
    # Aggregation helpers
    # ──────────────────────────────────────────

    def aggregate_counts(self, detections: List[Detection]) -> Dict[str, int]:
        """Count detections per class."""
        counts: Dict[str, int] = {name: 0 for name in self.class_names}
        for d in detections:
            counts[d.cls] = counts.get(d.cls, 0) + 1
        return counts

    def mean_confidence(self, detections: List[Detection]) -> float:
        if not detections:
            return 0.0
        return round(sum(d.confidence for d in detections) / len(detections), 4)

    def traffic_density(self, total_vehicles: int) -> str:
        """
        Adaptive Traffic Density Engine.

        Translates raw vehicle count into a density category.
        Thresholds are configurable via environment variables.

        LOW      : < DENSITY_LOW vehicles
        MODERATE : < DENSITY_MODERATE vehicles
        HIGH     : < DENSITY_HIGH vehicles
        CRITICAL : >= DENSITY_HIGH vehicles
        """
        if total_vehicles < DENSITY_LOW:
            return "LOW"
        if total_vehicles < DENSITY_MODERATE:
            return "MODERATE"
        if total_vehicles < DENSITY_HIGH:
            return "HIGH"
        return "CRITICAL"

    # ──────────────────────────────────────────
    # Utility
    # ──────────────────────────────────────────

    @staticmethod
    def frame_to_base64(frame: np.ndarray) -> str:
        """Encode a BGR frame as base64 JPEG string."""
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError("Failed to encode frame to JPEG")
        return base64.b64encode(buf.tobytes()).decode("utf-8")

    @staticmethod
    def base64_to_frame(data: str) -> np.ndarray:
        """Decode a base64 JPEG/PNG string to a BGR frame."""
        raw = base64.b64decode(data)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode base64 image data")
        return frame


# Global singleton — imported by routes
yolo_service = YOLOService()

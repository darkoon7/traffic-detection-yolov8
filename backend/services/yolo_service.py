"""
YOLO inference service.

Loads the model once at startup and exposes run_on_frame().
All YOLO-related code is isolated here; routes never touch the model directly.
"""

from __future__ import annotations

import base64
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from vehicles import VEHICLE_CLASSES, count_by_class, motor_vehicle_total, vehicle_class_map


class YOLOService:
    """Singleton-style YOLO inference service."""

    def __init__(self, model_path: Path = MODEL_PATH, device: str = DEVICE) -> None:
        self._model = None
        self._model_path = Path(model_path)
        self._device = device
        self._load_error: Optional[str] = None
        self._class_map: Dict[int, str] = {}
        self._metadata: Dict[str, Any] = {}
        # One model shared by REST, video and WebSocket requests that run in
        # worker threads; Ultralytics predict() is not thread-safe.
        self._lock = threading.Lock()

    # ──────────────────────────────────────────
    # Lifecycle
    # ──────────────────────────────────────────

    def load(self) -> None:
        """Load the YOLO model. Called once at app startup."""
        # An official model name (e.g. yolov8s.pt) that isn't on disk yet is
        # downloaded by Ultralytics; anything else must exist.
        weights = str(self._model_path)
        if not self._model_path.exists():
            if self._model_path.name.startswith("yolo") and self._model_path.suffix == ".pt":
                weights = self._model_path.name
            else:
                self._load_error = f"Model file not found: {self._model_path}"
                return

        try:
            from ultralytics import YOLO

            model = YOLO(weights)
            class_map = vehicle_class_map(model.names)
            if not class_map:
                raise ValueError(f"Model has no vehicle classes: {list(model.names.values())}")
            # Warm up
            dummy = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            model.predict(dummy, verbose=False, device=self._device)

            self._model = model
            self._class_map = class_map
            self._metadata = self._read_metadata(model, weights)
            self._load_error = None
        except Exception as exc:
            self._load_error = str(exc)
            self._model = None

    @staticmethod
    def _read_metadata(model, weights: str) -> Dict[str, Any]:
        """Read real metrics/size from the checkpoint instead of hard-coding them."""
        meta: Dict[str, Any] = {"metrics": {}, "parameters": None, "gflops": None}
        try:
            from ultralytics.utils.torch_utils import get_flops, get_num_params

            meta["parameters"] = int(get_num_params(model.model))
            meta["gflops"] = round(float(get_flops(model.model, 640)), 1) or None
        except Exception:
            pass
        try:
            import torch

            ckpt_path = Path(getattr(model, "ckpt_path", None) or weights)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            meta["metrics"] = dict(ckpt.get("train_metrics") or {})
        except Exception:
            pass
        return meta

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @property
    def class_names(self) -> List[str]:
        """Canonical vehicle classes this model can detect."""
        found = set(self._class_map.values())
        return [c for c in VEHICLE_CLASSES if c in found]

    @property
    def model_path(self) -> Path:
        return self._model_path

    @property
    def metadata(self) -> Dict[str, Any]:
        return self._metadata

    @property
    def device(self) -> str:
        return self._device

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
        Run YOLO inference on a single BGR frame (vehicle classes only).

        Returns:
            detections: List of Detection objects (canonical class names)
            annotated_frame: BGR frame with boxes drawn (or original if draw=False)
            inference_ms: Time taken for inference in milliseconds
        """
        if self._model is None:
            raise RuntimeError(self._load_error or "YOLO model not loaded")

        conf = min(max(float(conf), 0.01), 1.0)
        with self._lock:
            t0 = time.perf_counter()
            results = self._model.predict(
                frame,
                conf=conf,
                iou=IOU_THRESHOLD,
                imgsz=IMG_SIZE,
                classes=sorted(self._class_map),
                verbose=False,
                device=self._device,
            )
            inference_ms = (time.perf_counter() - t0) * 1000.0

        result = results[0]
        detections: List[Detection] = []

        if result.boxes is not None and len(result.boxes) > 0:
            for cls_id, conf_val, xyxy in zip(
                result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()
            ):
                name = self._class_map.get(int(cls_id))
                if name is None:
                    continue
                detections.append(
                    Detection(
                        cls=name,
                        confidence=round(float(conf_val), 4),
                        bbox=BBox(x1=xyxy[0], y1=xyxy[1], x2=xyxy[2], y2=xyxy[3]),
                    )
                )

        annotated = result.plot() if draw else frame
        return detections, annotated, inference_ms

    # ──────────────────────────────────────────
    # Aggregation helpers
    # ──────────────────────────────────────────

    def aggregate_counts(self, detections: List[Detection]) -> Dict[str, int]:
        """Count detections per vehicle class (only classes this model knows)."""
        counts = count_by_class(d.cls for d in detections)
        known = set(self.class_names)
        return {k: v for k, v in counts.items() if k in known or v > 0}

    @staticmethod
    def vehicle_total(counts: Dict[str, int]) -> int:
        """Vehicles that count for traffic density (bicycles excluded)."""
        return motor_vehicle_total(counts)

    def mean_confidence(self, detections: List[Detection]) -> float:
        if not detections:
            return 0.0
        return round(sum(d.confidence for d in detections) / len(detections), 4)

    def traffic_density(self, total_vehicles: int) -> str:
        """
        Translate a vehicle count into a density category.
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
        """Decode a base64 JPEG/PNG string (or data URL) to a BGR frame."""
        if data.startswith("data:") and "," in data:
            data = data.split(",", 1)[1]
        raw = base64.b64decode(data)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode base64 image data")
        return frame


# Global singleton — imported by routes
yolo_service = YOLOService()

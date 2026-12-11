"""
WebSocket endpoint for real-time webcam/video detection.

Protocol:
  Client → Server: {"type": "frame", "data": "<base64 JPEG>", "conf": 0.25}
  Server → Client: {"type": "detection", "detections": [...], "counts": {...}, ...}
  Server → Client: {"type": "error", "message": "..."}
  Server → Client: {"type": "ping"}  (keepalive)
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import List

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from services.history_service import history_service
from services.traffic_service import intersection
from services.yolo_service import yolo_service

router = APIRouter()

_fps_window: List[float] = []
_t_prev: float = 0.0


@router.websocket("/ws/live")
async def websocket_live(websocket: WebSocket) -> None:
    await websocket.accept()

    global _fps_window, _t_prev
    _fps_window = []
    _t_prev = time.perf_counter()

    try:
        while True:
            try:
                raw = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "ping"})
                continue

            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "message": "Invalid JSON"})
                continue

            if msg.get("type") != "frame":
                continue

            b64_data = msg.get("data", "")
            conf = float(msg.get("conf", 0.25))

            if not b64_data:
                await websocket.send_json({"type": "error", "message": "Empty frame data"})
                continue

            if not yolo_service.is_loaded:
                await websocket.send_json(
                    {"type": "error", "message": yolo_service.load_error or "Model not loaded"}
                )
                continue

            # Decode frame
            try:
                frame = yolo_service.base64_to_frame(b64_data)
            except Exception as exc:
                await websocket.send_json({"type": "error", "message": f"Frame decode error: {exc}"})
                continue

            # Inference (run in thread pool to avoid blocking event loop)
            try:
                loop = asyncio.get_event_loop()
                detections, annotated, inference_ms = await loop.run_in_executor(
                    None,
                    lambda: yolo_service.run_on_frame(frame, conf=conf, draw=True),
                )
            except Exception as exc:
                await websocket.send_json({"type": "error", "message": f"Inference error: {exc}"})
                continue

            # FPS
            t_now = time.perf_counter()
            dt = t_now - _t_prev
            _t_prev = t_now
            if dt > 0:
                _fps_window.append(1.0 / dt)
                if len(_fps_window) > 30:
                    _fps_window.pop(0)
            fps = round(sum(_fps_window) / len(_fps_window), 1) if _fps_window else 0.0

            counts = yolo_service.aggregate_counts(detections)
            total = sum(counts.values())
            confidence = yolo_service.mean_confidence(detections)
            density = yolo_service.traffic_density(total)

            # Record to history (every 5th frame to avoid flooding)
            if len(_fps_window) % 5 == 0:
                history_service.record(
                    source="webcam",
                    counts=counts,
                    total=total,
                    confidence=confidence,
                    traffic_density=density,
                    inference_ms=inference_ms,
                    fps=fps,
                )
                intersection.update_detection(total, density)

            response = {
                "type": "detection",
                "detections": [d.model_dump() for d in detections],
                "counts": counts,
                "total": total,
                "confidence": round(confidence, 4),
                "inference_ms": round(inference_ms, 2),
                "fps": fps,
                "traffic_density": density,
                "annotated_frame": yolo_service.frame_to_base64(annotated),
            }

            await websocket.send_json(response)

    except WebSocketDisconnect:
        pass
    except Exception:
        pass

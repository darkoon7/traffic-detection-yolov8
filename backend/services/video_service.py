"""
Video processing service.
Handles frame extraction, processing, and result streaming for uploaded videos.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import AsyncGenerator, Dict, List, Optional

import cv2

from services.yolo_service import yolo_service


async def process_video_frames(
    video_path: Path,
    conf: float = 0.25,
    max_frames: Optional[int] = None,
    frame_skip: int = 2,
) -> AsyncGenerator[Dict, None]:
    """
    Async generator that yields per-frame detection results for a video file.

    Yields dicts matching WSDetectionMessage structure so WebSocket and
    REST endpoints can share the same logic.

    Args:
        video_path: Path to the video file
        conf: YOLO confidence threshold
        max_frames: Stop after this many frames (None = process all)
        frame_skip: Process every Nth frame (reduces CPU load)
    """
    frame_skip = max(1, int(frame_skip))  # 0 would crash with ZeroDivisionError

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        # The HTTP response has already started streaming, so report the error
        # as a message instead of raising.
        cap.release()
        yield {"type": "error", "message": f"Cannot open video: {video_path.name}"}
        return

    loop = asyncio.get_running_loop()

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx = 0
    processed = 0
    fps_window: List[float] = []
    t_prev = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            if (frame_idx - 1) % frame_skip != 0:  # always process the first frame
                continue

            if max_frames is not None and processed >= max_frames:
                break

            try:
                # Run in a worker thread so the event loop isn't blocked.
                detections, annotated, inference_ms = await loop.run_in_executor(
                    None, yolo_service.run_on_frame, frame, conf, True
                )
            except Exception as exc:
                yield {"type": "error", "message": str(exc)}
                break

            # FPS calculation (rolling window)
            t_now = time.perf_counter()
            dt = t_now - t_prev
            t_prev = t_now
            if dt > 0:
                fps_window.append(1.0 / dt)
                if len(fps_window) > 30:
                    fps_window.pop(0)
            current_fps = round(sum(fps_window) / len(fps_window), 1) if fps_window else 0.0

            counts = yolo_service.aggregate_counts(detections)
            total = yolo_service.vehicle_total(counts)
            confidence = yolo_service.mean_confidence(detections)
            density = yolo_service.traffic_density(total)
            annotated_b64 = yolo_service.frame_to_base64(annotated)

            processed += 1
            progress = min(round(frame_idx / total_frames * 100, 1), 100.0) if total_frames > 0 else 0.0

            yield {
                "type": "detection",
                "detections": [d.model_dump() for d in detections],
                "counts": counts,
                "total": total,
                "confidence": confidence,
                "inference_ms": round(inference_ms, 2),
                "fps": current_fps,
                "traffic_density": density,
                "annotated_frame": annotated_b64,
                "frame_index": frame_idx,
                "total_frames": total_frames,
                "progress": progress,
            }

            # Yield control to event loop
            await asyncio.sleep(0)
    finally:
        cap.release()

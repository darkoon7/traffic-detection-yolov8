"""
In-memory detection history service.
Stores recent detection results and provides analytics aggregation.
"""

from __future__ import annotations

import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Deque, Dict, List, Optional

from config import MAX_HISTORY_ENTRIES
from models.schemas import (
    AnalyticsResponse,
    ClassDistributionItem,
    HistoryEntry,
    HistoryResponse,
    TimeSeriesPoint,
)


def _has_detections(entry: HistoryEntry) -> bool:
    return any(entry.counts.values())


class HistoryService:
    """
    Thread-safe (GIL-protected) in-memory ring buffer for detection history.
    Provides analytics aggregation over stored entries.
    """

    def __init__(self) -> None:
        self._buffer: Deque[HistoryEntry] = deque(maxlen=MAX_HISTORY_ENTRIES)

    # ──────────────────────────────────────────
    # Write
    # ──────────────────────────────────────────

    def record(
        self,
        source: str,
        counts: Dict[str, int],
        total: int,
        confidence: float,
        traffic_density: str,
        inference_ms: float,
        fps: Optional[float] = None,
    ) -> HistoryEntry:
        entry = HistoryEntry(
            id=str(uuid.uuid4()),
            source=source,
            counts=counts,
            total=total,
            confidence=round(confidence, 4),
            traffic_density=traffic_density,
            inference_ms=round(inference_ms, 2),
            fps=round(fps, 1) if fps is not None else None,
            timestamp=datetime.now(timezone.utc),
        )
        self._buffer.append(entry)
        return entry

    # ──────────────────────────────────────────
    # Read
    # ──────────────────────────────────────────

    def get_history(self, limit: int = 100) -> HistoryResponse:
        entries = list(self._buffer)[-limit:]
        return HistoryResponse(entries=list(reversed(entries)), total_count=len(self._buffer))

    def get_analytics(self) -> AnalyticsResponse:
        entries = list(self._buffer)

        if not entries:
            return AnalyticsResponse(
                vehicle_over_time=[],
                density_over_time=[],
                confidence_over_time=[],
                fps_over_time=[],
                class_distribution=[],
                total_detections=0,
                avg_confidence=0.0,
                avg_fps=0.0,
                avg_inference_ms=0.0,
                peak_vehicles=0,
            )

        # Time series (last 100 entries)
        series = entries[-100:]
        density_map = {"LOW": 1, "MODERATE": 2, "HIGH": 3, "CRITICAL": 4}

        vehicle_ts = [
            TimeSeriesPoint(timestamp=e.timestamp, value=float(e.total)) for e in series
        ]
        density_ts = [
            TimeSeriesPoint(
                timestamp=e.timestamp, value=float(density_map.get(e.traffic_density, 0))
            )
            for e in series
        ]
        # Frames with no detections have no confidence; leave them out instead
        # of counting them as 0%, which dragged the average down.
        confidence_ts = [
            TimeSeriesPoint(timestamp=e.timestamp, value=round(e.confidence * 100, 2))
            for e in series
            if _has_detections(e)
        ]

        # Aggregate class distribution
        class_totals: Dict[str, int] = {}
        total_all = 0
        for entry in entries:
            for cls, cnt in entry.counts.items():
                class_totals[cls] = class_totals.get(cls, 0) + cnt
                total_all += cnt

        distribution: List[ClassDistributionItem] = []
        for cls, cnt in sorted(class_totals.items(), key=lambda x: -x[1]):
            pct = round((cnt / total_all * 100) if total_all > 0 else 0, 1)
            distribution.append(ClassDistributionItem(cls=cls, count=cnt, percentage=pct))

        with_detections = [e for e in entries if _has_detections(e)]
        avg_conf = (
            sum(e.confidence for e in with_detections) / len(with_detections)
            if with_detections
            else 0.0
        )
        avg_inf = (
            sum(e.inference_ms for e in entries) / len(entries) if entries else 0.0
        )
        peak = max((e.total for e in entries), default=0)

        # FPS is only known for video/webcam entries.
        fps_ts = [
            TimeSeriesPoint(timestamp=e.timestamp, value=e.fps) for e in series if e.fps is not None
        ]
        fps_values = [e.fps for e in entries if e.fps is not None]
        avg_fps = sum(fps_values) / len(fps_values) if fps_values else 0.0

        return AnalyticsResponse(
            vehicle_over_time=vehicle_ts,
            density_over_time=density_ts,
            confidence_over_time=confidence_ts,
            fps_over_time=fps_ts,
            class_distribution=distribution,
            total_detections=len(entries),
            avg_confidence=round(avg_conf * 100, 2),
            avg_fps=round(avg_fps, 1),
            avg_inference_ms=round(avg_inf, 2),
            peak_vehicles=peak,
        )

    @property
    def count(self) -> int:
        return len(self._buffer)


# Global singleton
history_service = HistoryService()

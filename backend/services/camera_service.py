"""
Camera registry service.
Manages configured camera sources (webcam index, RTSP URL, file path).
"""

from __future__ import annotations

import uuid
from typing import Dict, List, Optional

from models.schemas import AddCameraRequest, CameraStatus


class CameraService:
    """In-memory camera registry. Extend with DB persistence later."""

    def __init__(self) -> None:
        self._cameras: Dict[str, CameraStatus] = {}

    def list_cameras(self) -> List[CameraStatus]:
        return list(self._cameras.values())

    def add_camera(self, req: AddCameraRequest) -> CameraStatus:
        cam_id = str(uuid.uuid4())[:8].upper()
        cam = CameraStatus(
            id=cam_id,
            name=req.name,
            location=req.location,
            source=req.source,
            online=False,  # Will be determined when stream is opened
            is_demo=req.is_demo,
        )
        self._cameras[cam_id] = cam
        return cam

    def remove_camera(self, camera_id: str) -> Optional[CameraStatus]:
        return self._cameras.pop(camera_id, None)

    def get_camera(self, camera_id: str) -> Optional[CameraStatus]:
        return self._cameras.get(camera_id)

    def update_status(
        self,
        camera_id: str,
        online: bool,
        fps: Optional[float] = None,
        vehicle_count: Optional[int] = None,
        traffic_density: Optional[str] = None,
    ) -> None:
        cam = self._cameras.get(camera_id)
        if cam:
            cam.online = online
            if fps is not None:
                cam.fps = fps
            if vehicle_count is not None:
                cam.vehicle_count = vehicle_count
            if traffic_density is not None:
                cam.traffic_density = traffic_density


# Global singleton
camera_service = CameraService()

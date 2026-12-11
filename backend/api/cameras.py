"""Camera management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from models.schemas import AddCameraRequest, CameraListResponse, CameraStatus
from services.camera_service import camera_service
from services.traffic_service import intersection

router = APIRouter()


@router.get("/cameras", response_model=CameraListResponse, tags=["Cameras"])
async def list_cameras() -> CameraListResponse:
    return CameraListResponse(cameras=camera_service.list_cameras())


@router.post("/cameras", response_model=CameraStatus, tags=["Cameras"])
async def add_camera(req: AddCameraRequest) -> CameraStatus:
    return camera_service.add_camera(req)


@router.delete("/cameras/{camera_id}", tags=["Cameras"])
async def remove_camera(camera_id: str) -> dict:
    cam = camera_service.remove_camera(camera_id)
    if cam is None:
        raise HTTPException(404, f"Camera {camera_id} not found")
    return {"removed": camera_id}


@router.get("/traffic/control", tags=["Traffic"])
async def get_traffic_control():
    """Return current intersection state."""
    return intersection.tick()

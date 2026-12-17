"""
TRAFFIQ FastAPI application entry point.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.cameras import router as cameras_router
from api.health import router as health_router
from api.inference import router as inference_router
from api.system import router as system_router
from config import CORS_ORIGINS
from services.yolo_service import yolo_service
from ws.live import router as ws_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, clean up on shutdown."""
    print(f"[TRAFFIQ] Loading model: {yolo_service.model_path.name} (device: {yolo_service.device})")
    yolo_service.load()
    if yolo_service.is_loaded:
        print(f"[TRAFFIQ] Model loaded. Classes: {yolo_service.class_names}")
    else:
        print(f"[TRAFFIQ] WARNING: Model failed to load: {yolo_service.load_error}")
    yield
    print("[TRAFFIQ] Shutting down.")


app = FastAPI(
    title="TRAFFIQ API",
    description="AI-powered traffic intelligence backend. Powered by YOLOv8.",
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS ────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ──────────────────────────────────────
app.include_router(health_router, prefix="/api")
app.include_router(inference_router, prefix="/api")
app.include_router(system_router, prefix="/api")
app.include_router(cameras_router, prefix="/api")
app.include_router(ws_router)


@app.get("/", tags=["Root"])
async def root():
    return {
        "service": "TRAFFIQ AI Backend",
        "version": "1.0.0",
        "model_loaded": yolo_service.is_loaded,
        "docs": "/docs",
    }

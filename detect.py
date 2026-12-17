"""
Inference script for TRAFFIQ vehicle detection with the smart traffic-light overlay.

Examples:
    python detect.py --source 0                       # webcam
    python detect.py --source sample.mp4              # video file
    python detect.py --source bus.jpg                 # one image
    python detect.py --source C:/path/to/images       # folder of images
    python detect.py --source bus.jpg --model custom  # your trained model

Models:
    auto (default)     traffiq if it exists, otherwise general
    traffiq            runs/train/traffic_model_v2/weights/best.pt (COCO + VisDrone, see train_more_data.py)
    general            pretrained YOLOv8s (COCO). Works on any camera, also detects trucks.
    custom             runs/train/traffic_model/weights/best.pt (trained on one CCTV camera)
    <path>             any other .pt file
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from traffic_logic import TrafficLightController
from utils import draw_detection_overlay
from vehicles import MOTOR_VEHICLES, vehicle_class_map

BASE_DIR = Path(__file__).resolve().parent
CUSTOM_MODEL = BASE_DIR / "runs" / "train" / "traffic_model" / "weights" / "best.pt"
TRAFFIQ_MODEL = BASE_DIR / "runs" / "train" / "traffic_model_v2" / "weights" / "best.pt"
GENERAL_MODEL = "yolov8s.pt"
DEFAULT_MODEL = "auto"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
OUTPUT_DIR = BASE_DIR / "runs" / "detect" / "traffic_output"


def resolve_model_path(model: str | Path) -> str:
    """Turn 'general', 'custom' or a path into something YOLO() can load."""
    name = str(model)
    if name == "auto":
        # The multi-dataset model when it exists, otherwise the general one.
        name = "traffiq" if TRAFFIQ_MODEL.exists() else "general"
    if name == "traffiq":
        name = str(TRAFFIQ_MODEL)
    if name == "general":
        local = BASE_DIR / GENERAL_MODEL
        return str(local) if local.exists() else GENERAL_MODEL  # Ultralytics downloads it
    if name == "custom":
        name = str(CUSTOM_MODEL)

    path = Path(name)
    if not path.is_absolute() and not path.exists():
        path = BASE_DIR / path
    if path.exists():
        return str(path)

    if name.endswith(".pt") and "/" not in name and "\\" not in name:
        return name  # official model name, e.g. yolov8m.pt: Ultralytics downloads it
    raise FileNotFoundError(
        f"Model weights not found: {path}\n"
        "Use --model general, train one with: python train.py, or pass a valid path."
    )


class VehicleDetector:
    """A YOLO model restricted to vehicle classes, with canonical class names."""

    def __init__(self, model: str | Path = DEFAULT_MODEL, conf: float = 0.25) -> None:
        self.model = YOLO(resolve_model_path(model))
        self.conf = conf
        self.class_map = vehicle_class_map(self.model.names)
        if not self.class_map:
            raise ValueError(f"Model has no vehicle classes: {self.model.names}")

    def predict(self, frame):
        """Return (Ultralytics result, number of motor vehicles)."""
        result = self.model.predict(
            frame, conf=self.conf, classes=sorted(self.class_map), verbose=False
        )[0]
        ids = [] if result.boxes is None else result.boxes.cls.cpu().numpy().astype(int).tolist()
        count = sum(1 for i in ids if self.class_map.get(i) in MOTOR_VEHICLES)
        return result, count


def run_inference(source: str, model_path: str | Path = DEFAULT_MODEL, conf: float = 0.25) -> None:
    detector = VehicleDetector(model_path, conf)
    controller = TrafficLightController()
    source_path = Path(source)

    # Image mode (single file) or folder of images.
    images: list[Path] = []
    if source_path.is_dir():
        images = sorted(p for p in source_path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            raise RuntimeError(f"No images found in folder: {source}")
    elif source_path.is_file() and source_path.suffix.lower() in IMAGE_EXTENSIONS:
        images = [source_path]

    if images:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        for image_path in images:
            frame = cv2.imread(str(image_path))
            if frame is None:
                print(f"[WARNING] Cannot read image, skipping: {image_path}")
                continue
            result, vehicle_count = detector.predict(frame)
            plotted = result.plot()
            state, timer = controller.update(vehicle_count)
            draw_detection_overlay(plotted, vehicle_count, state, timer)

            output_file = OUTPUT_DIR / f"{image_path.stem}_annotated.jpg"
            cv2.imwrite(str(output_file), plotted)
            print(f"[INFO] {image_path.name}: {vehicle_count} vehicles -> {output_file}")
        return

    if not source.isdigit() and "://" not in source and not source_path.exists():
        raise FileNotFoundError(f"Source not found: {source}")

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    print("[INFO] Press 'q' to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result, vehicle_count = detector.predict(frame)
            plotted = result.plot()
            state, timer = controller.update(vehicle_count)
            draw_detection_overlay(plotted, vehicle_count, state, timer)
            cv2.imshow("Traffic Detection + Smart Signal", plotted)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Always release the camera, even after an error or Ctrl+C.
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TRAFFIQ vehicle detection")
    parser.add_argument("--source", type=str, default="0", help="Webcam index, video path, image, or image folder")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="auto (default), traffiq, general, custom, or a path to a .pt file")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(source=args.source, model_path=args.model, conf=args.conf)

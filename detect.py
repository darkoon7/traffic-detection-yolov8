"""
Inference script for YOLOv8 traffic detection with smart traffic light overlay.

Examples:
    python detect.py --source 0
    python detect.py --source "sample.mp4"
    python detect.py --source "C:/path/to/images"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from traffic_logic import TrafficLightController
from utils import count_vehicles_from_boxes, draw_detection_overlay, get_vehicle_class_ids, load_data_config


def run_inference(
    source: str,
    model_path: str = "runs/train/traffic_model/weights/best.pt",
    conf: float = 0.25,
) -> None:
    config = load_data_config("data.yaml")  # Enforce data.yaml as dataset reference.
    vehicle_ids = get_vehicle_class_ids(config)

    model_file = Path(model_path)
    if not model_file.exists():
        fallback = Path("runs/detect/runs/train/traffic_model/weights/best.pt")
        if fallback.exists():
            model_file = fallback
    if not model_file.exists():
        raise FileNotFoundError(
            f"Model weights not found: {model_file.resolve()}\n"
            "Train first with: python train.py"
        )

    model = YOLO(str(model_file))
    controller = TrafficLightController()

    # Image mode (single file).
    source_path = Path(source)
    if source_path.exists() and source_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = cv2.imread(str(source_path))
        if frame is None:
            raise RuntimeError(f"Cannot read image: {source}")
        result = model.predict(frame, conf=conf, verbose=False)[0]
        plotted = result.plot()
        class_ids = result.boxes.cls.cpu().numpy().astype(int).tolist() if result.boxes is not None else []
        vehicle_count = count_vehicles_from_boxes(class_ids, allowed_ids=vehicle_ids)
        state, timer = controller.update(vehicle_count)
        draw_detection_overlay(plotted, vehicle_count, state, timer)

        output_dir = Path("runs/detect/traffic_output")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"{source_path.stem}_annotated.jpg"
        cv2.imwrite(str(output_file), plotted)
        print(f"[INFO] Saved annotated image: {output_file.resolve()}")
        return

    cap_source = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    print("[INFO] Press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        result = model.predict(frame, conf=conf, verbose=False)[0]
        plotted = result.plot()

        class_ids = result.boxes.cls.cpu().numpy().astype(int).tolist() if result.boxes is not None else []
        vehicle_count = count_vehicles_from_boxes(class_ids, allowed_ids=vehicle_ids)
        state, timer = controller.update(vehicle_count)

        draw_detection_overlay(plotted, vehicle_count, state, timer)
        cv2.imshow("Traffic Detection + Smart Signal", plotted)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLOv8 traffic detection inference")
    parser.add_argument("--source", type=str, default="0", help="Webcam index, video path, or image/video folder")
    parser.add_argument("--model", type=str, default="runs/train/traffic_model/weights/best.pt", help="Path to best.pt")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(source=args.source, model_path=args.model, conf=args.conf)

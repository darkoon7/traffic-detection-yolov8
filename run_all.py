"""
AFK pipeline runner for the full traffic project.

Usage examples:
    py run_all.py --epochs 1 --source bus.jpg
    py run_all.py --skip-train --source 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from detect import run_inference
from train import train_model
from utils import ensure_yolo_dataset_structure, load_data_config


def main() -> None:
    args = parse_args()

    config = load_data_config("data.yaml")
    ensure_yolo_dataset_structure(config)
    print("[INFO] Dataset validation and preparation complete.")

    if not args.skip_train:
        print("[INFO] Starting training stage...")
        train_model(epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)
    else:
        print("[INFO] Training skipped by user flag.")

    model_path = Path(args.model)
    if not model_path.exists():
        fallback = Path("runs/detect/runs/train/traffic_model/weights/best.pt")
        if fallback.exists():
            model_path = fallback

    print("[INFO] Starting inference stage...")
    run_inference(source=args.source, model_path=str(model_path), conf=args.conf)
    print("[INFO] Pipeline finished successfully.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full YOLO traffic pipeline")
    parser.add_argument("--skip-train", action="store_true", help="Skip model training and only run inference")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Training batch size")
    parser.add_argument("--source", type=str, default="0", help="Inference source (0, video path, or image path)")
    parser.add_argument("--model", type=str, default="runs/train/traffic_model/weights/best.pt", help="Model weights path")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    return parser.parse_args()


if __name__ == "__main__":
    main()

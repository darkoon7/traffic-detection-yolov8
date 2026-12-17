"""
AFK pipeline runner for the full traffic project.

Usage examples:
    py run_all.py --epochs 1 --source bus.jpg
    py run_all.py --skip-train --source 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from detect import DEFAULT_MODEL, run_inference
from train import train_model
from utils import ensure_yolo_dataset_structure, load_data_config

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    args = parse_args()

    if not args.skip_train:
        # The dataset is only needed for training; --skip-train works without it.
        config = load_data_config(BASE_DIR / "data.yaml")
        ensure_yolo_dataset_structure(config)
        print("[INFO] Dataset validation and preparation complete.")

        print("[INFO] Starting training stage...")
        train_model(
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            model_name=args.base_model,
            run_name="traffic_model",
            cache=False,
        )
        if args.model == DEFAULT_MODEL:
            args.model = "custom"  # use the model that was just trained
    else:
        print("[INFO] Training skipped by user flag.")

    print("[INFO] Starting inference stage...")
    run_inference(source=args.source, model_path=args.model, conf=args.conf)
    print("[INFO] Pipeline finished successfully.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full YOLO traffic pipeline")
    parser.add_argument("--skip-train", action="store_true", help="Skip model training and only run inference")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Training batch size")
    parser.add_argument("--source", type=str, default="0", help="Inference source (0, video path, or image path)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Model for inference: general, custom, or a .pt path")
    parser.add_argument("--base-model", type=str, default="yolov8s.pt", help="Pretrained model to start training from")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    return parser.parse_args()


if __name__ == "__main__":
    main()

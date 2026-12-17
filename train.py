"""
YOLOv8 Traffic Detection Training Script
-----------------------------------------
Optimized training configuration for traffic detection.

Features:
- YOLOv8s by default
- 50 epochs by default
- Early stopping
- Cosine learning-rate schedule
- Strong but controlled augmentation
- Automatic GPU/CPU selection
- Automatic best.pt handling
- Validation metrics after training
- Training results saved in runs/train/
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

from utils import ensure_yolo_dataset_structure, load_data_config


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_YAML = BASE_DIR / "data.yaml"

RUNS_DIR = BASE_DIR / "runs" / "train"



# ============================================================
# COPY BEST MODEL
# ============================================================

def copy_best_weights(run_name: str = "traffic_model", trainer_save_dir: Path | None = None) -> Path:
    """
    Return the best.pt produced by the run that just finished.

    Ultralytics sometimes nests outputs (runs/detect/runs/train/...), so if the
    weights are not where we expect, copy them there.
    """
    expected_best = RUNS_DIR / run_name / "weights" / "best.pt"

    candidates = []
    if trainer_save_dir is not None:
        candidates.append(Path(trainer_save_dir) / "weights" / "best.pt")
    candidates += [
        expected_best,
        BASE_DIR / "runs" / "detect" / "runs" / "train" / run_name / "weights" / "best.pt",
    ]

    for candidate in candidates:
        if not candidate.exists():
            continue
        if candidate.resolve() != expected_best.resolve():
            expected_best.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidate, expected_best)
            print(f"[INFO] Copied best.pt to: {expected_best.resolve()}")
        else:
            print(f"[INFO] Best model found: {expected_best.resolve()}")
        return expected_best

    print("[WARNING] best.pt was not found.")
    return expected_best


# ============================================================
# TRAINING
# ============================================================

def train_model(
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    model_name: str = "yolov8s.pt",
    run_name: str = "traffic_model",
    cache: bool = False,
    data_yaml: str | Path = DATA_YAML,
):

    print("\n" + "=" * 60)
    print("TRAFFIQ - YOLOv8 TRAFFIC DETECTION TRAINING")
    print("=" * 60)

    data_yaml = Path(data_yaml)
    if not data_yaml.is_absolute() and not data_yaml.exists():
        data_yaml = BASE_DIR / data_yaml

    # --------------------------------------------------------
    # Verify dataset
    # --------------------------------------------------------

    if not data_yaml.exists():
        raise FileNotFoundError(
            f"data.yaml not found at: {data_yaml}"
        )

    print("\n[INFO] Dataset config:")
    print(data_yaml.resolve())

    config = load_data_config(data_yaml)

    ensure_yolo_dataset_structure(config)

    print(
        f"[INFO] Classes: "
        f"{config.get('names')}"
    )

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    if torch.cuda.is_available():

        device = "0"

        print("\n[INFO] CUDA GPU detected.")

        print(
            f"[INFO] GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

        print(
            f"[INFO] CUDA version: "
            f"{torch.version.cuda}"
        )

    else:

        device = "cpu"

        print(
            "\n[WARNING] CUDA GPU not detected."
        )

        print(
            "[WARNING] Training will run on CPU."
        )

    # --------------------------------------------------------
    # Workers
    # --------------------------------------------------------

    workers = 4 if device != "cpu" else 0

    # --------------------------------------------------------
    # Training information
    # --------------------------------------------------------

    print("\n" + "-" * 60)

    print(f"Model       : {model_name}")
    print(f"Epochs      : {epochs}")
    print(f"Image size  : {imgsz}")
    print(f"Batch size  : {batch}")
    print(f"Device      : {device}")
    print(f"Workers     : {workers}")
    print(f"Cache       : {cache}")
    print(f"Run name    : {run_name}")

    print("-" * 60)

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print(
        f"\n[INFO] Loading model: {model_name}"
    )

    model = YOLO(model_name)

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    print("\n[INFO] Starting training...\n")

    results = model.train(

        # Dataset
        data=str(data_yaml),

        # Training duration
        epochs=epochs,

        # Image resolution
        imgsz=imgsz,

        # Batch
        batch=batch,

        # GPU / CPU
        device=device,

        # Output
        project=str(RUNS_DIR),
        name=run_name,

        # Allow overwriting same run
        exist_ok=True,

        # Data loading
        workers=workers,

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        patience=25,

        # ----------------------------------------------------
        # Save best model
        # ----------------------------------------------------

        save=True,

        save_period=10,

        # ----------------------------------------------------
        # Cache
        # ----------------------------------------------------

        cache=cache,

        # ----------------------------------------------------
        # Learning rate
        # ----------------------------------------------------

        cos_lr=True,

        # ----------------------------------------------------
        # Augmentation
        # ----------------------------------------------------

        mosaic=1.0,

        close_mosaic=10,

        mixup=0.1,

        copy_paste=0.1,

        degrees=5.0,

        translate=0.1,

        scale=0.5,

        fliplr=0.5,

        hsv_h=0.015,

        hsv_s=0.7,

        hsv_v=0.4,

        # ----------------------------------------------------
        # Reproducibility
        # ----------------------------------------------------

        seed=42,

        deterministic=True,

        # ----------------------------------------------------
        # Performance
        # ----------------------------------------------------

        amp=device != "cpu",  # AMP only helps on GPU

        # ----------------------------------------------------
        # Output
        # ----------------------------------------------------

        plots=True,

        verbose=True,
    )

    # ========================================================
    # TRAINING COMPLETE
    # ========================================================

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    # --------------------------------------------------------
    # Find best model
    # --------------------------------------------------------

    save_dir = getattr(getattr(model, "trainer", None), "save_dir", None)
    best_path = copy_best_weights(run_name, save_dir)

    print(
        "\n[INFO] Best model:"
    )

    print(
        best_path.resolve()
    )

    # ========================================================
    # VALIDATION
    # ========================================================

    print("\n" + "=" * 60)
    print("FINAL VALIDATION")
    print("=" * 60)

    print("\n[INFO] Running validation...")

    # Validate the best checkpoint, not whatever weights are left in memory.
    eval_model = YOLO(str(best_path)) if best_path.exists() else model

    val_metrics = eval_model.val(

        data=str(data_yaml),

        device=device,

        imgsz=imgsz,

        batch=batch,

        plots=True,

        verbose=True,
    )

    metrics = val_metrics.results_dict

    # --------------------------------------------------------
    # Extract metrics
    # --------------------------------------------------------

    precision = metrics.get(
        "metrics/precision(B)",
        0
    )

    recall = metrics.get(
        "metrics/recall(B)",
        0
    )

    map50 = metrics.get(
        "metrics/mAP50(B)",
        0
    )

    map50_95 = metrics.get(
        "metrics/mAP50-95(B)",
        0
    )

    # ========================================================
    # DISPLAY FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 60)
    print("FINAL MODEL METRICS")
    print("=" * 60)

    print(
        f"\nPrecision : {precision:.4f}"
        f"  ({precision * 100:.2f}%)"
    )

    print(
        f"Recall    : {recall:.4f}"
        f"  ({recall * 100:.2f}%)"
    )

    print(
        f"mAP50     : {map50:.4f}"
        f"  ({map50 * 100:.2f}%)"
    )

    print(
        f"mAP50-95  : {map50_95:.4f}"
        f"  ({map50_95 * 100:.2f}%)"
    )

    print("\n" + "=" * 60)

    # ========================================================
    # BASIC PERFORMANCE INTERPRETATION
    # ========================================================

    print("\nMODEL PERFORMANCE")

    if map50 >= 0.85:
        print("Excellent mAP50.")

    elif map50 >= 0.75:
        print("Good mAP50.")

    elif map50 >= 0.65:
        print("Decent mAP50. More optimization may help.")

    else:
        print("mAP50 is low. Dataset/training may need improvement.")

    if recall < 0.70:
        print(
            "WARNING: Recall is below 70%. "
            "The model may be missing vehicles."
        )

    if precision < 0.70:
        print(
            "WARNING: Precision is below 70%. "
            "The model may produce false detections."
        )

    # ========================================================
    # FILE LOCATIONS
    # ========================================================

    print("\n" + "=" * 60)
    print("OUTPUT FILES")
    print("=" * 60)

    print(
        f"\nTraining results:"
        f"\n{RUNS_DIR / run_name}"
    )

    print(
        f"\nBest model:"
        f"\n{best_path}"
    )

    print(
        "\nLook for:"
        "\n- results.csv"
        "\n- results.png"
        "\n- confusion_matrix.png"
        "\n- PR_curve.png"
        "\n- F1_curve.png"
        "\n- weights/best.pt"
    )

    print("\nTraining finished successfully.\n")

    return results


# ============================================================
# COMMAND LINE ARGUMENTS
# ============================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Train YOLOv8 traffic detector"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs"
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image size"
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="yolov8s.pt",
        help="Base YOLO model"
    )

    parser.add_argument(
        "--data",
        type=str,
        default=str(DATA_YAML),
        help="Dataset config (e.g. the data.yaml written by merge_datasets.py)"
    )

    parser.add_argument(
        "--name",
        type=str,
        default="traffic_model",
        help="Training run name"
    )

    parser.add_argument(
        "--cache",
        action="store_true",
        help="Cache dataset in RAM"
    )

    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable dataset caching"
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    args = parse_args()

    # Cache handling
    use_cache = args.cache and not args.no_cache

    train_model(

        epochs=args.epochs,

        imgsz=args.imgsz,

        batch=args.batch,

        model_name=args.model,

        run_name=args.name,

        cache=use_cache,

        data_yaml=args.data,
    )

"""
Download more traffic datasets, merge them, and train a TRAFFIQ model that
works on many cameras, not just one.

Run on the PC with the GPU (double-click train_more_data.bat, or):
    python train_more_data.py

What it does:
1. Downloads (no account needed):
   - COCO 2017: only the photos that contain vehicles (street scenes from all
     over the world). Default 6000 train + all vehicle photos from val.
   - VisDrone 2019: traffic seen from above (drones/high cameras), with cars,
     vans, trucks, buses, motorbikes and bicycles.
   Optional:
   - your original intersection dataset (--original PATH)
   - any Roboflow Universe dataset (--roboflow workspace/project/version,
     needs a free API key in the ROBOFLOW_API_KEY environment variable)
2. Converts everything to the TRAFFIQ classes:
   0 bicycle, 1 bus, 2 car, 3 motorbike, 4 truck
3. Merges them with merge_datasets.py (augmented copies of one frame never
   end up in both train and validation; each source is capped so no single
   camera dominates).
4. Fine-tunes YOLOv8s (already pretrained on COCO) on the merged data.
5. Compares the new model with the general pretrained model on the
   validation set and tells you which one is better.

Downloads are cached in datasets/ next to this script, so re-running skips
anything already downloaded. Use --skip-train to only prepare the data.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import yaml

from merge_datasets import TARGET_IDS, TARGET_NAMES, merge

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets"

# ---------------------------------------------------------------------------
# Class mappings to TRAFFIQ ids
# ---------------------------------------------------------------------------

# COCO category id -> TRAFFIQ class id
COCO_TO_TRAFFIQ = {
    2: TARGET_IDS["bicycle"],
    3: TARGET_IDS["car"],
    4: TARGET_IDS["motorbike"],  # "motorcycle" in COCO
    6: TARGET_IDS["bus"],
    8: TARGET_IDS["truck"],
}

# VisDrone category (1-based) -> TRAFFIQ class id. 1 pedestrian, 2 people,
# 7 tricycle and 8 awning-tricycle are left out.
VISDRONE_TO_TRAFFIQ = {
    3: TARGET_IDS["bicycle"],
    4: TARGET_IDS["car"],
    5: TARGET_IDS["car"],  # van
    6: TARGET_IDS["truck"],
    9: TARGET_IDS["bus"],
    10: TARGET_IDS["motorbike"],  # "motor"
}

COCO_ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
VISDRONE_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-{split}.zip"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def download(url: str, dest: Path, quiet: bool = False) -> Path:
    """Download url to dest (skipped when dest already exists)."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if not quiet:
        print(f"[DOWNLOAD] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "TRAFFIQ/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total and not quiet:
                print(f"\r           {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    if total and not quiet:
        print()
    tmp.replace(dest)
    return dest


def write_source_yaml(root: Path) -> None:
    """Every source is converted straight to TRAFFIQ ids, so they share one names map."""
    (root / "data.yaml").write_text(
        yaml.safe_dump({"names": TARGET_NAMES}, sort_keys=False), encoding="utf-8"
    )


def is_ready(root: Path) -> bool:
    return (root / "data.yaml").exists() and (root / ".done").exists()


def yolo_line(cls_id: int, x: float, y: float, w: float, h: float, img_w: float, img_h: float) -> Optional[str]:
    """Pixel box (top-left x, y, width, height) -> normalized YOLO line, or None if degenerate."""
    if w <= 1 or h <= 1 or img_w <= 0 or img_h <= 0:
        return None
    x1, y1 = max(x, 0.0), max(y, 0.0)
    x2, y2 = min(x + w, img_w), min(y + h, img_h)
    if x2 <= x1 or y2 <= y1:
        return None
    cx, cy = (x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h
    return f"{cls_id} {cx:.6f} {cy:.6f} {(x2 - x1) / img_w:.6f} {(y2 - y1) / img_h:.6f}"


# ---------------------------------------------------------------------------
# COCO (vehicle photos only)
# ---------------------------------------------------------------------------

def coco_vehicle_images(annotations: dict, limit: Optional[int], min_box_area: float = 0.0005) -> List[dict]:
    """Pick images that contain at least one vehicle; return [{file_name, url, lines}]."""
    images = {img["id"]: img for img in annotations["images"]}
    lines: Dict[int, List[str]] = defaultdict(list)
    for ann in annotations["annotations"]:
        cls_id = COCO_TO_TRAFFIQ.get(ann["category_id"])
        if cls_id is None or ann.get("iscrowd"):
            continue
        img = images[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        if w * h < min_box_area * img["width"] * img["height"]:
            continue  # skip tiny far-away boxes that are mostly noise
        line = yolo_line(cls_id, x, y, w, h, img["width"], img["height"])
        if line:
            lines[img["id"]].append(line)

    # Images with more vehicles first (more traffic-like), deterministic order.
    picked = sorted(lines, key=lambda i: (-len(lines[i]), i))
    if limit:
        picked = picked[:limit]
    return [
        {"file_name": images[i]["file_name"], "url": images[i]["coco_url"], "lines": lines[i]}
        for i in picked
    ]


def prepare_coco(max_train: int, max_val: Optional[int], workers: int = 16) -> Path:
    root = DATA_DIR / "coco_vehicles"
    if is_ready(root):
        print(f"[COCO] Already prepared: {root}")
        return root

    zip_path = download(COCO_ANNOTATIONS_URL, DATA_DIR / "_downloads" / "coco_annotations_2017.zip")
    for split, limit in (("train", max_train), ("val", max_val)):
        with zipfile.ZipFile(zip_path) as zf:
            annotations = json.loads(zf.read(f"annotations/instances_{split}2017.json"))
        items = coco_vehicle_images(annotations, limit)
        del annotations
        out_split = "train" if split == "train" else "valid"
        img_dir, lbl_dir = root / out_split / "images", root / out_split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        print(f"[COCO] Downloading {len(items)} {split} photos with vehicles...")

        def fetch(item: dict) -> bool:
            try:
                download(item["url"], img_dir / item["file_name"], quiet=True)
            except Exception as exc:  # one failed photo shouldn't stop the run
                print(f"\n[WARNING] Skipped {item['file_name']}: {exc}")
                return False
            (lbl_dir / f"{Path(item['file_name']).stem}.txt").write_text("\n".join(item["lines"]), encoding="utf-8")
            return True

        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for ok in pool.map(fetch, items):
                done += ok
                if done % 200 == 0:
                    print(f"\r       {done} / {len(items)}", end="", flush=True)
        print(f"\r       {done} / {len(items)} done")

    write_source_yaml(root)
    (root / ".done").write_text("ok")
    return root


# ---------------------------------------------------------------------------
# VisDrone
# ---------------------------------------------------------------------------

def convert_visdrone_annotation(text: str, img_w: int, img_h: int) -> List[str]:
    """VisDrone row: left,top,width,height,score,category,truncation,occlusion."""
    lines = []
    for row in text.strip().splitlines():
        parts = row.strip().rstrip(",").split(",")
        if len(parts) < 6:
            continue
        left, top, w, h, score, category = (int(float(p)) for p in parts[:6])
        if score == 0:  # "ignored region"
            continue
        cls_id = VISDRONE_TO_TRAFFIQ.get(category)
        if cls_id is None:
            continue
        line = yolo_line(cls_id, left, top, w, h, img_w, img_h)
        if line:
            lines.append(line)
    return lines


def prepare_visdrone(splits: Iterable[str] = ("train", "val")) -> Path:
    import cv2

    root = DATA_DIR / "visdrone"
    if is_ready(root):
        print(f"[VisDrone] Already prepared: {root}")
        return root

    for split in splits:
        zip_path = download(VISDRONE_URL.format(split=split), DATA_DIR / "_downloads" / f"VisDrone2019-DET-{split}.zip")
        extract_dir = DATA_DIR / "_downloads" / f"VisDrone2019-DET-{split}"
        if not extract_dir.exists():
            print(f"[VisDrone] Extracting {split}...")
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(DATA_DIR / "_downloads")

        out_split = "train" if split == "train" else "valid"
        img_out, lbl_out = root / out_split / "images", root / out_split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        images = sorted((extract_dir / "images").glob("*.jpg"))
        print(f"[VisDrone] Converting {len(images)} {split} images...")
        for image in images:
            ann = extract_dir / "annotations" / f"{image.stem}.txt"
            if not ann.exists():
                continue
            img = cv2.imread(str(image))
            if img is None:
                continue
            h, w = img.shape[:2]
            lines = convert_visdrone_annotation(ann.read_text(encoding="utf-8"), w, h)
            shutil.copy2(image, img_out / image.name)
            (lbl_out / f"{image.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    write_source_yaml(root)
    (root / ".done").write_text("ok")
    return root


# ---------------------------------------------------------------------------
# Optional sources
# ---------------------------------------------------------------------------

def prepare_roboflow(spec: str) -> Path:
    """spec = workspace/project/version, e.g. my-team/traffic-abc/3."""
    api_key = os.getenv("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit(
            "--roboflow needs a free API key: create a Roboflow account, copy the key from "
            "Settings > API Keys, then run:  set ROBOFLOW_API_KEY=your_key"
        )
    workspace, project, version = spec.strip("/").split("/")
    root = DATA_DIR / f"roboflow_{project}_v{version}"
    if not (root / "data.yaml").exists():
        try:
            from roboflow import Roboflow
        except ImportError:
            raise SystemExit("Install the Roboflow package first:  pip install roboflow")
        rf = Roboflow(api_key=api_key)
        rf.workspace(workspace).project(project).version(int(version)).download("yolov8", location=str(root))
    return root


def find_original_dataset(path: Optional[str]) -> Optional[Path]:
    """The original single-camera dataset, from --original or data.yaml's path."""
    candidates = [Path(path)] if path else []
    try:
        cfg = yaml.safe_load((BASE_DIR / "data.yaml").read_text(encoding="utf-8"))
        candidates.append(Path(cfg.get("path", "")))
    except Exception:
        pass
    for c in candidates:
        if c and (c / "data.yaml").exists() and any((c / s / "images").is_dir() for s in ("train", "valid", "val")):
            return c
        if c and any((c / s / "images").is_dir() for s in ("train", "valid", "val")):
            # data.yaml lives in the project folder, not the dataset: copy it in.
            shutil.copy2(BASE_DIR / "data.yaml", c / "data.yaml")
            return c
    if path:
        raise SystemExit(f"Original dataset not found or not in YOLO layout: {path}")
    return None


# ---------------------------------------------------------------------------
# Train + compare
# ---------------------------------------------------------------------------

def compare_models(new_weights: Path, data_yaml: Path, device: str) -> None:
    """Validate the new model and the general pretrained model on the same data."""
    from ultralytics import YOLO

    print("\n" + "=" * 60)
    print("COMPARISON on the merged validation set (vehicle classes)")
    print("=" * 60)

    settings = dict(device=device, imgsz=640, batch=16, conf=0.001, iou=0.7, verbose=False, plots=False)
    new = YOLO(str(new_weights)).val(data=str(data_yaml), **settings)
    new_map = float(new.box.map50)

    # The general model uses COCO class ids, so score it per class name instead.
    general = YOLO(str(BASE_DIR / "yolov8s.pt") if (BASE_DIR / "yolov8s.pt").exists() else "yolov8s.pt")
    # TRAFFIQ id -> COCO class index (0-based, as YOLO uses; COCO category ids are 1-based)
    coco_ids = {v: k - 1 for k, v in COCO_TO_TRAFFIQ.items()}
    print(f"  New TRAFFIQ model   mAP50 = {new_map:.3f}")
    try:
        g = general.val(data=str(_coco_id_yaml(data_yaml, coco_ids)), classes=sorted(coco_ids.values()), **settings)
        general_map = float(g.box.map50)
        print(f"  General YOLOv8s     mAP50 = {general_map:.3f}")
        winner = "the NEW model" if new_map > general_map else "the GENERAL model"
        print(f"\n  Better on this data: {winner}.")
    except Exception as exc:
        print(f"  (Could not score the general model: {exc})")

    print("\nTo use the new model:")
    print(f"  python detect.py --source 0 --model \"{new_weights}\"")
    print(f"  or in backend\\.env:  MODEL={new_weights}")


def _coco_id_yaml(data_yaml: Path, coco_ids: Dict[int, int]) -> Path:
    """A copy of the merged validation set with labels renumbered to COCO ids,
    so the general model can be scored with the same images and boxes."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    src = Path(cfg["path"]) / "valid"
    dst = Path(cfg["path"]) / "_valid_coco_ids"
    if not dst.exists():
        (dst / "labels").mkdir(parents=True)
        (dst / "images").mkdir(parents=True)
        for label in (src / "labels").glob("*.txt"):
            rows = []
            for line in label.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if parts:
                    rows.append(" ".join([str(coco_ids[int(parts[0])])] + parts[1:]))
            (dst / "labels" / label.name).write_text("\n".join(rows), encoding="utf-8")
        for image in (src / "images").iterdir():
            target = dst / "images" / image.name
            try:
                os.link(image, target)  # hard link: no extra disk space
            except OSError:
                shutil.copy2(image, target)
    out = Path(cfg["path"]) / "data_coco_ids.yaml"
    coco_names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane", 5: "bus", 6: "train", 7: "truck"}
    names = {i: coco_names.get(i, f"class{i}") for i in range(80)}
    out.write_text(yaml.safe_dump({"path": str(dst.parent).replace("\\", "/"), "train": "_valid_coco_ids/images",
                                   "val": "_valid_coco_ids/images", "names": names}, sort_keys=False), encoding="utf-8")
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download more datasets and train TRAFFIQ on them")
    p.add_argument("--coco-train", type=int, default=6000, help="COCO vehicle photos for training (0 = skip COCO)")
    p.add_argument("--coco-val", type=int, default=1000, help="COCO vehicle photos for validation")
    p.add_argument("--no-visdrone", action="store_true", help="Skip VisDrone (1.6 GB download)")
    p.add_argument("--original", help="Folder of your original intersection dataset (YOLO layout)")
    p.add_argument("--roboflow", action="append", default=[], help="Roboflow dataset workspace/project/version (repeatable)")
    p.add_argument("--max-per-source", type=int, default=6000, help="Cap images per source in the merged set")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=16, help="Lower to 8 if the GPU runs out of memory")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--model", default="yolov8s.pt", help="Starting weights (COCO-pretrained recommended)")
    p.add_argument("--name", default="traffic_model_v2", help="Run name under runs/train/")
    p.add_argument("--skip-train", action="store_true", help="Only download and merge the data")
    return p.parse_args()


class _Tee:
    """Write output to the console and to a log file at the same time."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, data):
        self.stream.write(data)
        self.log.write(data)
        self.log.flush()
        return len(data)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _start_log() -> Path:
    log_path = BASE_DIR / "train_log.txt"
    log = open(log_path, "a", encoding="utf-8", errors="replace")
    sys.stdout, sys.stderr = _Tee(sys.stdout, log), _Tee(sys.stderr, log)
    return log_path


def _keep_awake() -> None:
    """Stop Windows from sleeping while this script runs (no setting is changed;
    normal sleep returns as soon as the script ends)."""
    if sys.platform == "win32":
        import ctypes

        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main() -> None:
    args = parse_args()
    log_path = _start_log()
    _keep_awake()
    import datetime

    print(f"\n===== TRAFFIQ train_more_data started {datetime.datetime.now():%Y-%m-%d %H:%M} =====")
    print(f"[INFO] Log file: {log_path}")
    DATA_DIR.mkdir(exist_ok=True)

    sources: List[Path] = []
    if args.coco_train > 0:
        sources.append(prepare_coco(args.coco_train, args.coco_val))
    if not args.no_visdrone:
        sources.append(prepare_visdrone())
    original = find_original_dataset(args.original)
    if original:
        print(f"[Original] Using {original}")
        sources.append(original)
    else:
        print("[Original] Not found (use --original PATH to include it). Continuing without it.")
    for spec in args.roboflow:
        sources.append(prepare_roboflow(spec))
    if not sources:
        raise SystemExit("No datasets selected.")

    merged = DATA_DIR / "traffiq_merged"
    if merged.exists():
        shutil.rmtree(merged)  # always rebuild so the source list can change between runs
    print(f"\n[MERGE] {len(sources)} sources -> {merged}")
    stats = merge(sources, merged, val_fraction=0.12, max_per_source=args.max_per_source)
    for key in sorted(stats):
        print(f"  {key:15s} {dict(stats[key])}")
    data_yaml = merged / "data.yaml"

    if args.skip_train:
        print(f"\n[INFO] Data ready. Train later with: python train.py --data \"{data_yaml}\" --name {args.name}")
        return

    from train import train_model

    train_model(
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        model_name=args.model,
        run_name=args.name,
        cache=False,
        data_yaml=data_yaml,
    )

    weights = BASE_DIR / "runs" / "train" / args.name / "weights" / "best.pt"
    if weights.exists():
        import torch

        compare_models(weights, data_yaml, "0" if torch.cuda.is_available() else "cpu")
    print("\n===== TRAFFIQ train_more_data finished =====")


if __name__ == "__main__":
    sys.exit(main())

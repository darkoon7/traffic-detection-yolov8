"""
Merge several YOLO-format datasets into one training set for TRAFFIQ.

Why: the original model was trained on frames from a single CCTV camera, so it
only works on that camera. Training on several sources (different cameras,
angles, cities, weather) is what makes a model generalize.

What it does:
- reads each source's data.yaml to learn its class names
- maps names to the TRAFFIQ classes (e.g. "motorcycle" -> motorbike) and drops
  everything else (person, traffic light, ...)
- re-splits train/valid so augmented copies of the same frame (Roboflow names
  them "frame_jpg.rf.<hash>.jpg") always land in the SAME split. Otherwise
  near-identical images sit in both train and valid and the validation score
  looks much better than real-world performance.
- can hold out a whole source as the validation set (--holdout), which is the
  honest test: "does it work on a camera it has never seen?"

Usage:
    python merge_datasets.py --sources C:/datasets/aguanambi C:/datasets/vehicles_coco ^
        --out C:/datasets/traffiq_merged
    python train.py --data C:/datasets/traffiq_merged/data.yaml

Each source folder must contain a data.yaml and images/labels in YOLO layout:
    <source>/train/images, <source>/train/labels, and valid (or val) and/or test.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from vehicles import CANONICAL_NAMES

# Class IDs 0-3 match the original data.yaml so old labels/models stay
# compatible; truck is added as 4.
TARGET_NAMES: Dict[int, str] = {0: "bicycle", 1: "bus", 2: "car", 3: "motorbike", 4: "truck"}
TARGET_IDS = {name: i for i, name in TARGET_NAMES.items()}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_DIRS = ("train", "valid", "val", "test")
ROBOFLOW_SUFFIX = re.compile(r"(_(jpg|jpeg|png|bmp|webp))?\.rf\.[0-9a-f]+$", re.IGNORECASE)


def frame_group(stem: str) -> str:
    """'aguanambi-1105_png.rf.ab12' -> 'aguanambi-1105' (all augmented copies share it)."""
    return ROBOFLOW_SUFFIX.sub("", stem)


def assign_split(group: str, val_fraction: float, seed: str) -> str:
    digest = hashlib.sha1(f"{seed}:{group}".encode()).hexdigest()
    return "valid" if int(digest[:8], 16) / 0xFFFFFFFF < val_fraction else "train"


def load_class_map(source: Path) -> Dict[int, int]:
    """Source class id -> TRAFFIQ class id, for vehicle classes only."""
    yaml_path = source / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"{source} has no data.yaml (needed to read its class names)")
    names = yaml.safe_load(yaml_path.read_text(encoding="utf-8")).get("names", {})
    items = names.items() if isinstance(names, dict) else enumerate(names)
    mapping = {}
    for src_id, name in items:
        canonical = CANONICAL_NAMES.get(str(name).strip().lower())
        if canonical in TARGET_IDS:
            mapping[int(src_id)] = TARGET_IDS[canonical]
    if not mapping:
        raise ValueError(f"{source}: no vehicle classes found in {names}")
    return mapping


def convert_label(text: str, class_map: Dict[int, int]) -> List[str]:
    lines = []
    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) < 5:
            continue
        try:
            src_id = int(float(tokens[0]))
            coords = [float(t) for t in tokens[1:]]
        except ValueError:
            continue
        if src_id not in class_map:
            continue
        if len(coords) > 4:  # segmentation polygon -> bounding box
            xs, ys = coords[0::2], coords[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            coords = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
        x, y, w, h = coords[:4]
        if w <= 0 or h <= 0:
            continue
        lines.append(f"{class_map[src_id]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    return lines


def find_images(source: Path) -> List[Path]:
    images = []
    for split in SPLIT_DIRS:
        image_dir = source / split / "images"
        if image_dir.is_dir():
            images += [p for p in sorted(image_dir.rglob("*")) if p.suffix.lower() in IMAGE_EXTENSIONS]
    return images


def label_for(image: Path) -> Path:
    # .../<split>/images/x.jpg -> .../<split>/labels/x.txt
    return image.parent.parent / "labels" / f"{image.stem}.txt"


def merge(
    sources: List[Path],
    out: Path,
    val_fraction: float = 0.15,
    holdout: Optional[str] = None,
    max_per_source: Optional[int] = None,
    seed: str = "traffiq",
) -> Dict[str, Counter]:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {out}")
    for split in ("train", "valid"):
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)

    stats: Dict[str, Counter] = defaultdict(Counter)
    for source in sources:
        tag = re.sub(r"[^A-Za-z0-9]+", "_", source.name).strip("_") or "src"
        class_map = load_class_map(source)
        images = find_images(source)
        if max_per_source:
            # Keep whole frame groups so the limit doesn't split augmented copies.
            groups: Dict[str, List[Path]] = defaultdict(list)
            for image in images:
                groups[frame_group(image.stem)].append(image)
            ordered = sorted(groups, key=lambda g: hashlib.sha1(f"{seed}:{g}".encode()).hexdigest())
            images = []
            for g in ordered:
                if len(images) >= max_per_source:
                    break
                images += groups[g]

        for image in images:
            if holdout is not None:
                split = "valid" if source.name == holdout else "train"
            else:
                split = assign_split(f"{tag}/{frame_group(image.stem)}", val_fraction, seed)

            label_path = label_for(image)
            text = label_path.read_text(encoding="utf-8") if label_path.exists() else ""
            lines = convert_label(text, class_map)

            name = f"{tag}__{image.stem}"
            shutil.copy2(image, out / split / "images" / f"{name}{image.suffix.lower()}")
            (out / split / "labels" / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")

            stats[f"{split}:images"][tag] += 1
            for line in lines:
                stats[f"{split}:boxes"][TARGET_NAMES[int(line.split()[0])]] += 1

    data_yaml = {
        "path": str(out.resolve()).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "nc": len(TARGET_NAMES),
        "names": TARGET_NAMES,
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge YOLO datasets for TRAFFIQ")
    parser.add_argument("--sources", nargs="+", required=True, help="Dataset folders (each with data.yaml)")
    parser.add_argument("--out", required=True, help="Output folder (must be empty or not exist)")
    parser.add_argument("--val-fraction", type=float, default=0.15, help="Share of frame groups used for validation")
    parser.add_argument("--holdout", help="Use this source folder name as the whole validation set")
    parser.add_argument("--max-per-source", type=int, help="Cap images per source so one camera doesn't dominate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sources = [Path(s) for s in args.sources]
    missing = [s for s in sources if not s.is_dir()]
    if missing:
        raise FileNotFoundError(f"Source folders not found: {missing}")
    if args.holdout and args.holdout not in {s.name for s in sources}:
        raise ValueError(f"--holdout must be one of: {[s.name for s in sources]}")

    stats = merge(sources, Path(args.out), args.val_fraction, args.holdout, args.max_per_source)
    for key in sorted(stats):
        print(f"{key:15s} {dict(stats[key])}")
    print(f"\n[INFO] Done. Train with: python train.py --data {Path(args.out) / 'data.yaml'}")


if __name__ == "__main__":
    main()

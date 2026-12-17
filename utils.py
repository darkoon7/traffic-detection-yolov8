"""
Utility functions for YOLOv8 traffic detection project.
"""

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import yaml


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Matches Roboflow export class names for VOC/COCO conversion helpers.
TARGET_CLASSES = {"bicycle": 0, "bus": 1, "car": 2, "motorbike": 3, "motorcycle": 3}


def get_vehicle_class_ids(config: Dict) -> Tuple[int, ...]:
    """Return class IDs used for traffic vehicle counting (excludes bicycle)."""
    from vehicles import motor_vehicle_ids

    return motor_vehicle_ids(config.get("names", {}))


def load_data_config(data_yaml_path: str | Path = "data.yaml") -> Dict:
    """Load the required project dataset config."""
    data_yaml_path = Path(data_yaml_path)
    if not data_yaml_path.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml_path.resolve()}")

    with data_yaml_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    required = {"path", "train", "val", "names"}
    missing = required.difference(config or {})
    if missing:
        raise ValueError(f"Missing keys in data.yaml: {sorted(missing)}")
    return config


def resolve_dataset_paths(config: Dict) -> Dict[str, Path]:
    """Resolve train/valid images and labels directories from data.yaml."""
    dataset_root = Path(config["path"])
    train_images = dataset_root / config["train"]
    val_images = dataset_root / config["val"]

    # YOLO convention: labels folder mirrors images folder.
    # Only swap the LAST "images" component, so a parent folder that happens to be
    # called "images" doesn't get renamed too.
    train_labels = _images_to_labels_dir(train_images)
    val_labels = _images_to_labels_dir(val_images)

    return {
        "root": dataset_root,
        "train_images": train_images,
        "train_labels": train_labels,
        "val_images": val_images,
        "val_labels": val_labels,
    }


def _images_to_labels_dir(images_dir: Path) -> Path:
    parts = list(images_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    return images_dir.parent / "labels"


def ensure_yolo_dataset_structure(config: Dict) -> None:
    """
    Ensure dataset follows YOLO structure required by this project.

    If folders are missing, the function attempts reorganization and label conversion.
    """
    paths = resolve_dataset_paths(config)
    root = paths["root"]
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {root}\n"
            "Download the dataset and set 'path' in data.yaml to its folder."
        )

    # Reorganize BEFORE creating the target folders: _reorganize_files_if_needed
    # skips itself when the folders already exist, so creating them first meant
    # it never ran.
    _reorganize_files_if_needed(root)

    for split in ("train", "valid"):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)

    _convert_non_yolo_annotations(root)
    _sync_labels_for_images(root)
    _sanitize_yolo_label_ids(root, config)


def _sanitize_yolo_label_ids(root: Path, config: Dict) -> None:
    """
    Drop label rows whose class ID is outside the classes defined in data.yaml.
    Never remap IDs — wrong mappings were the main cause of weak metrics.
    """
    names = config.get("names", {})
    if isinstance(names, dict):
        valid_ids = {int(k) for k in names.keys()}
    else:
        valid_ids = set(range(len(names)))

    for label_file in root.rglob("*.txt"):
        parts = {part.lower() for part in label_file.parts}
        if "labels" not in parts:
            continue

        original = label_file.read_text(encoding="utf-8")
        cleaned: List[str] = []

        for line in original.splitlines():
            tokens = line.strip().split()
            if len(tokens) < 5:
                continue
            try:
                cls_id = int(float(tokens[0]))
                [float(t) for t in tokens[1:]]
            except ValueError:
                continue
            if cls_id not in valid_ids:
                continue
            # Keep every coordinate. Cutting to tokens[1:5] turned segmentation
            # polygons (x1 y1 x2 y2 ...) into wrong bounding boxes.
            cleaned.append(" ".join([str(cls_id)] + tokens[1:]))

        new_text = "\n".join(cleaned)
        if new_text != original.strip():
            label_file.write_text(new_text, encoding="utf-8")


def _reorganize_files_if_needed(root: Path) -> None:
    """
    Reorganize common dataset layouts into:
    train/images, train/labels, valid/images, valid/labels
    """
    expected_dirs = [
        root / "train" / "images",
        root / "train" / "labels",
        root / "valid" / "images",
        root / "valid" / "labels",
    ]
    if all(directory.exists() for directory in expected_dirs):
        return

    split_aliases = {
        "train": "train",
        "training": "train",
        "tr": "train",
        "valid": "valid",
        "val": "valid",
        "validation": "valid",
    }

    for child in root.iterdir():
        if not child.is_dir():
            continue

        split_name = split_aliases.get(child.name.lower())
        if not split_name:
            continue

        for file_path in child.rglob("*"):
            if not file_path.is_file():
                continue
            suffix = file_path.suffix.lower()
            if suffix in SUPPORTED_IMAGE_EXTENSIONS:
                _safe_copy(file_path, root / split_name / "images" / file_path.name)
            elif suffix == ".txt":
                _safe_copy(file_path, root / split_name / "labels" / file_path.name)


def _convert_non_yolo_annotations(root: Path) -> None:
    """
    Convert VOC XML and COCO JSON annotations into YOLO txt labels.
    Existing YOLO txt labels are kept as is.
    """
    # VOC XML -> YOLO
    for xml_path in root.rglob("*.xml"):
        split = _infer_split_from_path(xml_path)
        if not split:
            continue
        image_path = _find_matching_image(xml_path.with_suffix(""), root / split / "images")
        if image_path is None:
            continue

        yolo_label_path = root / split / "labels" / f"{image_path.stem}.txt"
        if yolo_label_path.exists():
            continue
        yolo_lines = _convert_voc_xml_to_yolo_lines(xml_path, image_path)
        yolo_label_path.write_text("\n".join(yolo_lines), encoding="utf-8")

    # COCO JSON -> YOLO
    for json_path in root.rglob("*.json"):
        if "coco" not in json_path.name.lower() and "annotations" not in json_path.name.lower():
            continue
        _convert_coco_json_to_yolo_labels(json_path, root)


def _sync_labels_for_images(root: Path) -> None:
    """
    Guarantee every image has a label file (empty file when no box exists).
    This avoids dataloader errors and keeps dataset consistent.
    """
    for split in ("train", "valid"):
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        for image_path in image_dir.rglob("*"):
            if image_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                continue
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                label_path.write_text("", encoding="utf-8")


def _convert_voc_xml_to_yolo_lines(xml_path: Path, image_path: Path) -> List[str]:
    image = cv2.imread(str(image_path))
    if image is None:
        return []
    h, w = image.shape[:2]

    tree = ET.parse(xml_path)
    root = tree.getroot()
    lines: List[str] = []

    for obj in root.findall("object"):
        name_tag = obj.find("name")
        bndbox = obj.find("bndbox")
        if name_tag is None or bndbox is None:
            continue

        class_name = name_tag.text.strip().lower()
        if class_name not in TARGET_CLASSES:
            continue
        cls_id = TARGET_CLASSES[class_name]

        xmin = float(bndbox.findtext("xmin", default="0"))
        ymin = float(bndbox.findtext("ymin", default="0"))
        xmax = float(bndbox.findtext("xmax", default="0"))
        ymax = float(bndbox.findtext("ymax", default="0"))

        x_center, y_center, bw, bh = _xyxy_to_yolo(xmin, ymin, xmax, ymax, w, h)
        lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}")

    return lines


def _convert_coco_json_to_yolo_labels(json_path: Path, dataset_root: Path) -> None:
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return

    images = {item["id"]: item for item in payload.get("images", []) if "id" in item}
    categories = {cat["id"]: cat.get("name", "").lower() for cat in payload.get("categories", [])}

    annotations_by_image: Dict[int, List[Dict]] = {}
    for ann in payload.get("annotations", []):
        image_id = ann.get("image_id")
        if image_id is None:
            continue
        annotations_by_image.setdefault(image_id, []).append(ann)

    for image_id, image_info in images.items():
        file_name = image_info.get("file_name", "")
        split = _infer_split_from_path(Path(file_name)) or _infer_split_from_path(json_path)
        if split is None:
            split = "train"

        image_stem = Path(file_name).stem
        width = float(image_info.get("width", 1))
        height = float(image_info.get("height", 1))

        label_dir = dataset_root / split / "labels"
        label_dir.mkdir(parents=True, exist_ok=True)
        label_path = label_dir / f"{image_stem}.txt"
        if label_path.exists():
            continue

        lines = []
        for ann in annotations_by_image.get(image_id, []):
            coco_cat = categories.get(ann.get("category_id"), "")
            if coco_cat not in TARGET_CLASSES:
                continue
            cls_id = TARGET_CLASSES[coco_cat]
            bbox = ann.get("bbox", [])
            if len(bbox) != 4:
                continue
            x, y, bw, bh = map(float, bbox)
            x_center = (x + bw / 2.0) / width
            y_center = (y + bh / 2.0) / height
            lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {bw/width:.6f} {bh/height:.6f}")

        label_path.write_text("\n".join(lines), encoding="utf-8")


def _xyxy_to_yolo(
    xmin: float, ymin: float, xmax: float, ymax: float, width: float, height: float
) -> Tuple[float, float, float, float]:
    bw = max(0.0, xmax - xmin) / width
    bh = max(0.0, ymax - ymin) / height
    x_center = (xmin + xmax) / 2.0 / width
    y_center = (ymin + ymax) / 2.0 / height
    return x_center, y_center, bw, bh


def _infer_split_from_path(path: Path) -> str | None:
    parts = [p.lower() for p in path.parts]
    if any(part in {"valid", "val", "validation"} for part in parts):
        return "valid"
    if any(part in {"train", "training", "tr"} for part in parts):
        return "train"
    return None


def _find_matching_image(stem_path: Path, image_root: Path) -> Path | None:
    # Try direct sibling first.
    for ext in SUPPORTED_IMAGE_EXTENSIONS:
        candidate = stem_path.with_suffix(ext)
        if candidate.exists():
            return candidate
    # Then search inside split image directory by stem.
    for ext in SUPPORTED_IMAGE_EXTENSIONS:
        candidate = image_root / f"{stem_path.stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def _safe_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copy2(source, target)


def count_vehicles_from_boxes(class_ids: Sequence[int], allowed_ids: Iterable[int] = (1, 2, 3)) -> int:
    allowed_set = set(allowed_ids)
    return sum(1 for class_id in class_ids if class_id in allowed_set)


def draw_detection_overlay(
    frame,
    vehicle_count: int,
    traffic_state: str,
    countdown: int,
) -> None:
    """
    Draw count and traffic-light status overlay on frame in-place.
    """
    cv2.rectangle(frame, (10, 10), (360, 130), (0, 0, 0), -1)
    cv2.putText(frame, f"Vehicles: {vehicle_count}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(frame, f"Light: {traffic_state}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, _state_color(traffic_state), 2)
    cv2.putText(frame, f"Timer: {countdown}s", (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)


def _state_color(state: str) -> Tuple[int, int, int]:
    mapping = {
        "GREEN": (0, 255, 0),
        "YELLOW": (0, 255, 255),
        "RED": (0, 0, 255),
    }
    return mapping.get(state.upper(), (255, 255, 255))

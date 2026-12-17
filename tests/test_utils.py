from pathlib import Path

import pytest

from utils import (
    _images_to_labels_dir,
    _sanitize_yolo_label_ids,
    ensure_yolo_dataset_structure,
    get_vehicle_class_ids,
)

CONFIG = {"path": "", "train": "train/images", "val": "valid/images", "names": {0: "bicycle", 1: "bus", 2: "car", 3: "motorbike"}}


def test_labels_dir_only_replaces_last_images_component():
    assert _images_to_labels_dir(Path("/data/images/train/images")) == Path("/data/images/train/labels")


def test_vehicle_ids_exclude_bicycle():
    assert get_vehicle_class_ids(CONFIG) == (1, 2, 3)


def test_sanitize_drops_unknown_classes_and_keeps_polygons(tmp_path):
    labels = tmp_path / "train" / "labels"
    labels.mkdir(parents=True)
    f = labels / "a.txt"
    f.write_text("2 0.5 0.5 0.1 0.1\n9 0.5 0.5 0.1 0.1\n1 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\nbad line\n")
    _sanitize_yolo_label_ids(tmp_path, CONFIG)
    assert f.read_text().splitlines() == ["2 0.5 0.5 0.1 0.1", "1 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2"]


def test_missing_dataset_raises_instead_of_creating_empty_folders(tmp_path):
    missing = tmp_path / "nope"
    with pytest.raises(FileNotFoundError):
        ensure_yolo_dataset_structure({**CONFIG, "path": str(missing)})
    assert not missing.exists()


def test_reorganizes_val_folder_into_valid(tmp_path):
    """Regression: folders were created first, so reorganizing never ran."""
    (tmp_path / "val").mkdir()
    (tmp_path / "val" / "x.jpg").write_bytes(b"jpg")
    (tmp_path / "val" / "x.txt").write_text("2 0.5 0.5 0.1 0.1")
    ensure_yolo_dataset_structure({**CONFIG, "path": str(tmp_path)})
    assert (tmp_path / "valid" / "images" / "x.jpg").exists()
    assert (tmp_path / "valid" / "labels" / "x.txt").read_text() == "2 0.5 0.5 0.1 0.1"

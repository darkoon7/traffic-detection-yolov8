import yaml

import train_more_data as t


def test_coco_keeps_vehicles_drops_people_and_tiny_boxes():
    ann = {
        "images": [{"id": 1, "file_name": "a.jpg", "coco_url": "u", "width": 100, "height": 100}],
        "annotations": [
            {"image_id": 1, "category_id": 3, "bbox": [10, 10, 20, 20], "iscrowd": 0},   # car
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 50, 50], "iscrowd": 0},     # person
            {"image_id": 1, "category_id": 4, "bbox": [0, 0, 0.1, 0.1], "iscrowd": 0},   # tiny motorcycle
            {"image_id": 1, "category_id": 8, "bbox": [90, 90, 20, 20], "iscrowd": 0},   # truck, clipped at edge
        ],
    }
    [item] = t.coco_vehicle_images(ann, None)
    assert item["lines"] == ["2 0.200000 0.200000 0.200000 0.200000", "4 0.950000 0.950000 0.100000 0.100000"]


def test_visdrone_maps_classes_and_skips_ignored_regions():
    text = "\n".join([
        "10,10,20,20,1,4,0,0",   # car
        "10,10,20,20,1,5,0,0",   # van -> car
        "10,10,20,20,1,10,0,0",  # motor -> motorbike
        "10,10,20,20,1,1,0,0",   # pedestrian -> dropped
        "10,10,20,20,0,6,0,0",   # score 0 = ignored region
        "10,10,20,20,1,9,0,0,",  # bus, trailing comma
    ])
    lines = t.convert_visdrone_annotation(text, 100, 100)
    assert [l.split()[0] for l in lines] == ["2", "2", "3", "1"]


def test_general_model_comparison_uses_zero_based_coco_indices(tmp_path):
    """Regression: 1-based COCO category ids dropped bicycles, buses and trucks from the score."""
    root = tmp_path / "merged"
    (root / "valid" / "labels").mkdir(parents=True)
    (root / "valid" / "images").mkdir(parents=True)
    (root / "valid" / "images" / "x.jpg").write_bytes(b"jpg")
    rows = [f"{i} 0.5 0.5 0.1 0.1" for i in range(5)]  # bicycle, bus, car, motorbike, truck
    (root / "valid" / "labels" / "x.txt").write_text("\n".join(rows))
    (root / "data.yaml").write_text(yaml.safe_dump({"path": str(root)}))

    coco_ids = {v: k - 1 for k, v in t.COCO_TO_TRAFFIQ.items()}
    out = t._coco_id_yaml(root / "data.yaml", coco_ids)
    labels = (root / "_valid_coco_ids" / "labels" / "x.txt").read_text().splitlines()
    assert [l.split()[0] for l in labels] == ["1", "5", "2", "3", "7"]
    names = yaml.safe_load(out.read_text())["names"]
    assert [names[i] for i in (1, 5, 2, 3, 7)] == ["bicycle", "bus", "car", "motorcycle", "truck"]

import yaml

from merge_datasets import convert_label, frame_group, merge


def make_source(root, names, files):
    root.mkdir()
    (root / "data.yaml").write_text(yaml.safe_dump({"names": names}))
    for split, stem, label in files:
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        (root / split / "images" / f"{stem}.jpg").write_bytes(b"jpg")
        (root / split / "labels" / f"{stem}.txt").write_text(label)


def test_frame_group_strips_roboflow_suffix():
    assert frame_group("aguanambi-1105_png.rf.ab12cd") == "aguanambi-1105"
    assert frame_group("street_01") == "street_01"


def test_convert_label_remaps_and_turns_polygons_into_boxes():
    lines = convert_label("0 0.5 0.5 0.2 0.2\n3 0.1 0.1 0.3 0.1 0.3 0.3\n5 0.5 0.5 0.1 0.1", {0: 2, 3: 4})
    assert lines[0] == "2 0.500000 0.500000 0.200000 0.200000"
    assert lines[1] == "4 0.200000 0.200000 0.200000 0.200000"
    assert len(lines) == 2  # class 5 (not a vehicle) dropped


def test_merge_keeps_augmented_copies_in_one_split(tmp_path):
    files = [("train", f"cam-{i}_jpg.rf.{h}", "0 0.5 0.5 0.1 0.1") for i in range(40) for h in ("aa", "bb", "cc")]
    make_source(tmp_path / "camA", {0: "car"}, files)
    make_source(tmp_path / "coco", {0: "person", 1: "motorcycle", 2: "truck"},
                [("valid", f"img{i}", "1 0.5 0.5 0.1 0.1\n2 0.4 0.4 0.1 0.1\n0 0.1 0.1 0.1 0.1") for i in range(10)])
    out = tmp_path / "merged"
    merge([tmp_path / "camA", tmp_path / "coco"], out, val_fraction=0.3)

    splits = {}
    for split in ("train", "valid"):
        for img in (out / split / "images").iterdir():
            splits.setdefault(frame_group(img.stem), set()).add(split)
    assert all(len(s) == 1 for s in splits.values())
    assert any(img.name.startswith("coco__") for img in (out / "train" / "images").iterdir()) or \
        any(img.name.startswith("coco__") for img in (out / "valid" / "images").iterdir())

    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["names"] == {0: "bicycle", 1: "bus", 2: "car", 3: "motorbike", 4: "truck"}
    coco_labels = [p.read_text() for p in out.rglob("coco__*.txt")]
    assert all(sorted(l.split()[0] for l in t.splitlines()) == ["3", "4"] for t in coco_labels)


def test_holdout_uses_whole_source_for_validation(tmp_path):
    make_source(tmp_path / "a", {0: "car"}, [("train", f"a{i}", "0 0.5 0.5 0.1 0.1") for i in range(5)])
    make_source(tmp_path / "b", {0: "bus"}, [("train", f"b{i}", "0 0.5 0.5 0.1 0.1") for i in range(5)])
    out = tmp_path / "m"
    merge([tmp_path / "a", tmp_path / "b"], out, holdout="b")
    assert {p.name.split("__")[0] for p in (out / "valid" / "images").iterdir()} == {"b"}
    assert {p.name.split("__")[0] for p in (out / "train" / "images").iterdir()} == {"a"}

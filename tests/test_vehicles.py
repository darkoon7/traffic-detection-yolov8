from vehicles import count_by_class, motor_vehicle_ids, motor_vehicle_total, vehicle_class_map

COCO_SUBSET = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 9: "traffic light"}
CUSTOM = {0: "bicycle", 1: "bus", 2: "car", 3: "motorbike"}


def test_coco_model_maps_to_canonical_names():
    assert vehicle_class_map(COCO_SUBSET) == {1: "bicycle", 2: "car", 3: "motorbike", 5: "bus", 7: "truck"}


def test_custom_model_and_list_names():
    assert vehicle_class_map(CUSTOM) == CUSTOM
    assert vehicle_class_map(["bicycle", "bus", "car", "motorbike"]) == CUSTOM


def test_motor_vehicles_exclude_bicycles_and_people():
    assert motor_vehicle_ids(COCO_SUBSET) == (2, 3, 5, 7)
    counts = count_by_class(["car", "car", "bicycle", "truck"])
    assert counts["car"] == 2 and motor_vehicle_total(counts) == 3

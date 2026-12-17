"""
Vehicle class handling shared by the CLI scripts and the backend.

Works with any YOLO model:
- the general pretrained COCO model (yolov8s.pt: 80 classes, uses "motorcycle")
- the custom TRAFFIQ model (bicycle, bus, car, motorbike)
- a retrained model that adds "truck"

Every model's class names are mapped to one canonical set so counts, history
and the dashboard always use the same names.
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Sequence

# Model class name -> canonical name used everywhere in TRAFFIQ.
CANONICAL_NAMES: Dict[str, str] = {
    "bicycle": "bicycle",
    "bike": "bicycle",
    "bus": "bus",
    "car": "car",
    "motorbike": "motorbike",
    "motorcycle": "motorbike",
    "truck": "truck",
}

# Display order for the dashboard and reports.
VEHICLE_CLASSES: tuple[str, ...] = ("car", "bus", "truck", "motorbike", "bicycle")

# Vehicles that count towards traffic density / green-light time.
# Bicycles are detected and reported, but don't extend the green light.
MOTOR_VEHICLES: frozenset[str] = frozenset({"car", "bus", "truck", "motorbike"})


def _as_mapping(names: Mapping[int, str] | Sequence[str]) -> Dict[int, str]:
    if isinstance(names, Mapping):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(n) for i, n in enumerate(names)}


def vehicle_class_map(names: Mapping[int, str] | Sequence[str]) -> Dict[int, str]:
    """Return {model class id: canonical vehicle name} for the vehicle classes
    a model knows. Other classes (person, traffic light, ...) are left out."""
    result: Dict[int, str] = {}
    for class_id, name in _as_mapping(names).items():
        canonical = CANONICAL_NAMES.get(name.strip().lower())
        if canonical:
            result[class_id] = canonical
    return result


def motor_vehicle_ids(names: Mapping[int, str] | Sequence[str]) -> tuple[int, ...]:
    return tuple(i for i, n in sorted(vehicle_class_map(names).items()) if n in MOTOR_VEHICLES)


def count_by_class(canonical_names: Iterable[str]) -> Dict[str, int]:
    counts = {name: 0 for name in VEHICLE_CLASSES}
    for name in canonical_names:
        counts[name] = counts.get(name, 0) + 1
    return counts


def motor_vehicle_total(counts: Mapping[str, int]) -> int:
    return sum(n for name, n in counts.items() if name in MOTOR_VEHICLES)

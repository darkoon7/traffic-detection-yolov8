"""API tests with a fake model, so they run fast and without GPU or weights."""

import base64
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

COCO_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class FakeBoxes:
    def __init__(self, rows):
        arr = np.array(rows, dtype=float).reshape(-1, 6)
        self.xyxy, self.conf, self.cls = arr[:, :4], arr[:, 4], arr[:, 5]

    def __len__(self):
        return len(self.cls)


class FakeResult:
    def __init__(self, frame, rows):
        self.frame, self.boxes = frame, FakeBoxes(rows)

    def plot(self):
        return self.frame.copy()


class FakeModel:
    names = COCO_NAMES
    # 3 cars, 1 truck, 1 bicycle, 1 person -> 4 motor vehicles
    rows = [[0, 0, 10, 10, 0.9, 2]] * 3 + [[0, 0, 10, 10, 0.8, 7], [0, 0, 5, 5, 0.7, 1], [0, 0, 5, 5, 0.95, 0]]

    def predict(self, frame, classes=None, **kwargs):
        rows = [r for r in self.rows if classes is None or int(r[5]) in classes]
        return [FakeResult(frame, rows)]


@pytest.fixture()
def client(monkeypatch):
    from services.yolo_service import yolo_service
    from vehicles import vehicle_class_map

    def fake_load():
        from config import BASE_DIR

        yolo_service._model_path = BASE_DIR / "yolov8s.pt"  # the general model, whatever is trained
        yolo_service._model = FakeModel()
        yolo_service._class_map = vehicle_class_map(COCO_NAMES)
        yolo_service._metadata = {"metrics": {}, "parameters": 1, "gflops": 1.0}
        yolo_service._load_error = None

    monkeypatch.setattr(yolo_service, "load", fake_load)
    import main

    with TestClient(main.app) as c:
        yield c


def jpeg_bytes():
    ok, buf = cv2.imencode(".jpg", np.zeros((64, 64, 3), np.uint8))
    return buf.tobytes()


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_image_counts_vehicles_not_people(client):
    r = client.post("/api/predict/image", files={"file": ("a.jpg", jpeg_bytes(), "image/jpeg")})
    body = r.json()
    assert r.status_code == 200
    assert body["counts"] == {"car": 3, "bus": 0, "truck": 1, "motorbike": 0, "bicycle": 1}
    assert body["total"] == 4  # bicycle and person excluded
    assert body["traffic_density"] == "LOW"
    assert {d["cls"] for d in body["detections"]} == {"car", "truck", "bicycle"}


def test_image_rejects_bad_input(client):
    assert client.post("/api/predict/image", files={"file": ("a.gif", b"x", "image/gif")}).status_code == 400
    assert client.post("/api/predict/image", files={"file": ("a.jpg", b"notjpeg", "image/jpeg")}).status_code == 400


def make_video(path, frames=6):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 64))
    for i in range(frames):
        writer.write(np.full((64, 64, 3), i * 20, np.uint8))
    writer.release()


def test_video_stream_with_frame_skip_zero(client, tmp_path):
    """Regression: frame_skip=0 crashed with ZeroDivisionError."""
    make_video(tmp_path / "v.mp4")
    r = client.post("/api/predict/video", files={"file": ("v.mp4", (tmp_path / "v.mp4").read_bytes(), "video/mp4")},
                    data={"frame_skip": "0"})
    lines = [json.loads(l) for l in r.text.strip().splitlines()]
    assert len(lines) == 6 and all(l["type"] == "detection" for l in lines)
    assert lines[-1]["progress"] <= 100


def test_broken_video_reports_error_message(client):
    r = client.post("/api/predict/video", files={"file": ("v.mp4", b"not a video", "video/mp4")})
    assert json.loads(r.text.strip().splitlines()[0])["type"] == "error"


def test_websocket_and_history_every_fifth_frame(client):
    data = base64.b64encode(jpeg_bytes()).decode()
    before = client.get("/api/detections/history").json()["total_count"]
    with client.websocket_connect("/ws/live") as ws:
        for _ in range(40):
            ws.send_json({"type": "frame", "data": data})
            msg = ws.receive_json()
        assert msg["type"] == "detection" and msg["total"] == 4
    after = client.get("/api/detections/history").json()["total_count"]
    assert after - before == 8  # 40 frames / 5 (used to record every frame once the FPS window filled)
    analytics = client.get("/api/analytics").json()
    assert analytics["avg_fps"] > 0 and analytics["fps_over_time"]


def test_model_info_has_no_fake_metrics_for_general_model(client):
    body = client.get("/api/model/info").json()
    assert body["model_type"] == "general"
    assert body["map50"] is None
    assert body["classes"] == ["car", "bus", "truck", "motorbike", "bicycle"]


def test_cameras_crud(client):
    cam = client.post("/api/cameras", json={"name": "Cam", "location": "Main St", "source": "0"}).json()
    assert any(c["id"] == cam["id"] for c in client.get("/api/cameras").json()["cameras"])
    assert client.delete(f"/api/cameras/{cam['id']}").status_code == 200
    assert client.delete(f"/api/cameras/{cam['id']}").status_code == 404


def test_intersection_alternates_directions():
    """Regression: EAST/WEST never got a green light."""
    from services.traffic_service import IntersectionController

    ctl = IntersectionController()
    ctl.update_detection(8, "MODERATE")
    greens = []
    for _ in range(12):
        ctl._phase_start -= 1000  # jump to the end of the current phase
        ctl.tick()
        if ctl._phase_state == "GREEN":
            greens.append(ctl.PHASES[ctl._current_phase_idx][0])
    assert "EAST" in greens and "NORTH" in greens


def test_busier_direction_gets_at_most_two_greens_in_a_row():
    from services.traffic_service import IntersectionController

    ctl = IntersectionController()
    for d, n in {"NORTH": 20, "SOUTH": 20, "EAST": 1, "WEST": 1}.items():
        ctl._states[d].vehicle_count = n
    phases = []
    for _ in range(18):
        ctl._phase_start -= 1000
        ctl.tick()
        if ctl._phase_state == "GREEN":
            phases.append(ctl._current_phase_idx)
    assert 1 in phases
    assert "000" not in "".join(map(str, phases))


def test_average_confidence_ignores_empty_frames():
    from services.history_service import HistoryService

    h = HistoryService()
    h.record("image", {"car": 2}, 2, 0.9, "LOW", 10)
    h.record("webcam", {"car": 0}, 0, 0.0, "LOW", 10)
    analytics = h.get_analytics()
    assert analytics.avg_confidence == 90.0
    assert len(analytics.confidence_over_time) == 1

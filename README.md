# TRAFFIQ — AI Traffic Detection & Smart Traffic Light Control

Real-time vehicle detection with **YOLOv8** that adapts traffic-light timing to live traffic density. It includes a training pipeline, a **FastAPI** backend with REST and WebSocket endpoints, and a TypeScript dashboard frontend.

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-111F68)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)

<p align="center">
  <img src="docs/demo_detection.jpg" alt="Detection demo" width="600">
  <br>
  <sub>Demo: bus detected with pretrained YOLOv8s, with the smart traffic-light overlay (RED phase).</sub>
</p>

## Highlights

- **Custom-trained YOLOv8s model** for 4 vehicle classes: **95.1% mAP50**.
- **Adaptive traffic lights:** green-light duration scales with the number of vehicles detected.
- **Works on any source:** images, video files, or a live webcam.
- **Production-style backend:** FastAPI with image/video inference, detection history, analytics, and a live WebSocket stream.
- **One-command pipeline:** `run_all.py` trains and runs detection end to end.

## Results

Trained 50 epochs on a custom traffic dataset (YOLOv8s, 640px, batch 16):

| Metric     | Score     |
|------------|-----------|
| Precision  | **0.931** |
| Recall     | **0.920** |
| mAP50      | **0.951** |
| mAP50-95   | **0.761** |

<p align="center">
  <img src="docs/training_results.png" alt="Training curves" width="49%">
  <img src="docs/confusion_matrix.png" alt="Confusion matrix" width="49%">
</p>

The trained weights are in `runs/train/traffic_model/weights/best.pt`.

## Classes

| ID | Class     |
|----|-----------|
| 0  | bicycle   |
| 1  | bus       |
| 2  | car       |
| 3  | motorbike |

## Smart Traffic Light Logic

| Vehicles detected | Green duration |
|-------------------|----------------|
| < 5               | 10 s           |
| < 15              | 20 s           |
| < 30              | 30 s           |
| ≥ 30              | 45 s           |

Cycle: **GREEN → YELLOW (3 s) → RED (5 s) → GREEN**. The live overlay shows bounding boxes, confidence scores, the vehicle count, the light state, and a countdown.

## Project Structure

```
├── train.py                  # YOLOv8 training
├── detect.py                 # Inference on image / video / webcam
├── traffic_logic.py          # Traffic-light timing rules
├── utils.py                  # Dataset prep, counting, overlay drawing
├── run_all.py                # Full pipeline (train + detect)
├── data.yaml                 # Dataset config
├── traffic_yolo_colab_style.ipynb  # Step-by-step notebook
├── backend/                  # FastAPI service (TRAFFIQ API)
│   ├── api/                  # REST routes
│   ├── services/             # YOLO, traffic, video, history services
│   ├── ws/                   # Live WebSocket stream
│   └── models/               # Pydantic schemas
└── frontend/                 # Vite + TypeScript dashboard (in progress)
```

## Getting Started

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Dataset

Point `path` in `data.yaml` to your dataset folder, which should use the YOLO layout:

```
traffic_dataset/
├── train/{images,labels}
└── valid/{images,labels}
```

If your dataset is in another format, `utils.py` reorganizes it and converts the annotations to YOLO format.

### 3. Train

```bash
python train.py --epochs 50 --imgsz 640 --batch 16
```

Training uses the GPU when one is available and falls back to the CPU otherwise.

### 4. Detect

```bash
python detect.py --source 0                 # webcam
python detect.py --source path/to/image.jpg # image
python detect.py --source path/to/video.mp4 # video
```

Press `q` to stop live detection.

### 5. Full pipeline

```bash
python run_all.py --epochs 50 --source 0
python run_all.py --skip-train --source bus.jpg
```

## Backend API

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload
```

Interactive docs are at `http://localhost:8000/docs`.

| Method | Endpoint                    | Description                       |
|--------|-----------------------------|-----------------------------------|
| GET    | `/api/health`               | Service health                    |
| POST   | `/api/predict/image`        | Detect vehicles in an image       |
| POST   | `/api/predict/video`        | Detect vehicles in a video        |
| GET    | `/api/detections/history`   | Recent detection history          |
| GET    | `/api/analytics`            | Aggregated traffic analytics      |
| GET    | `/api/traffic/control`      | Current traffic-light state       |
| GET    | `/api/cameras`              | List cameras (POST/DELETE to manage) |
| GET    | `/api/model/info`           | Loaded model details              |
| GET    | `/api/system/info`          | Hardware / runtime info           |
| WS     | `/ws/live`                  | Live detection stream             |

## Frontend

```bash
cd frontend
npm install
npm run dev
```

## Tech Stack

**ML:** Ultralytics YOLOv8, PyTorch, OpenCV · **Backend:** FastAPI, Uvicorn, Pydantic, WebSockets · **Frontend:** TypeScript, Vite, Axios, Recharts

## Notebook

`traffic_yolo_colab_style.ipynb` walks through the whole workflow: installing dependencies, checking the dataset, training, validation, and image and live inference.

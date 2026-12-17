# TRAFFIQ — AI Traffic Detection & Smart Traffic Light Control

Real-time vehicle detection with **YOLOv8** that adapts traffic-light timing to live traffic density. It includes a training pipeline, a **FastAPI** backend with REST and WebSocket endpoints, and a **React** dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-111F68)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)

<p align="center">
  <img src="docs/demo_detection.jpg" alt="Detection demo" width="600">
  <br>
  <sub>Demo: the TRAFFIQ model finds 22 vehicles on a street it never saw in training, and the light gives a 30 s green.</sub>
</p>

<p align="center">
  <img src="docs/dashboard.jpg" alt="TRAFFIQ dashboard: detection stats, vehicles over time and the 4-way intersection" width="900">
  <br>
  <sub>The React dashboard, running the TRAFFIQ model on an RTX 5070.</sub>
</p>

## Highlights

- **Works on any camera:** a model trained on 10,575 COCO + VisDrone images, 76% better than plain YOLOv8s on traffic scenes (mAP50 0.539 vs 0.306).
- **Adaptive traffic lights:** green-light duration scales with the number of vehicles detected.
- **Any source:** images, image folders, video files, or a live webcam.
- **Backend:** FastAPI with image/video inference, detection history, analytics, and a live WebSocket stream.
- **Dashboard:** detection (image, video, live camera), 4-way intersection control, analytics, system info.
- **Retraining pipeline:** merge several datasets, add a truck class, and validate without data leakage.
- **Tested:** `python -m pytest` runs the automated test suite.

## Models

| Model | How to select | Use it for |
|-------|---------------|------------|
| **TRAFFIQ** (`runs/train/traffic_model_v2`, COCO + VisDrone) | default when trained (`--model auto` / `traffiq`, `MODEL=auto`) | Any camera; best on traffic scenes |
| **General** (pretrained YOLOv8s, COCO) | `--model general`, `MODEL=general`; default if TRAFFIQ isn't trained | Any camera |
| **Custom** (`runs/train/traffic_model`) | `--model custom`, `MODEL=custom` | Only the intersection camera it was trained on |

### TRAFFIQ model results

Trained on 10,575 images (COCO vehicle photos + VisDrone traffic footage) for 60 epochs on an RTX 5070 (1.3 hours). Scores on 1,425 held-out images from both sources:

| Model | mAP50 | mAP50-95 |
|-------|-------|----------|
| TRAFFIQ | **0.539** | **0.335** |
| General YOLOv8s | 0.306 | 0.203 |

| Class | mAP50 |
|-------|-------|
| car | 0.783 |
| bus | 0.679 |
| truck | 0.506 |
| motorbike | 0.476 |
| bicycle | 0.253 |

The validation set includes many tiny vehicles filmed from drones, so absolute scores are lower than on a single-camera set; the comparison with the general model is the meaningful number. On `bus.jpg` both find the bus (TRAFFIQ 87%, general 92%).

<p align="center">
  <img src="docs/training_results.png" alt="TRAFFIQ training curves" width="49%">
  <img src="docs/confusion_matrix.png" alt="TRAFFIQ normalized confusion matrix" width="49%">
</p>

### About the custom model's scores

The custom model was trained for 50 epochs (YOLOv8s, 640px, batch 16):

| Metric     | Score |
|------------|-------|
| Precision  | 0.931 |
| Recall     | 0.920 |
| mAP50      | 0.951 |
| mAP50-95   | 0.761 |

These numbers are **only valid for that one camera**. Every training and validation image came from the same fixed CCTV view, and augmented copies of the same frame were split across train and validation. On a different scene (for example `bus.jpg`) the custom model detects nothing, while the general model finds the bus at 92% confidence. To get a custom model that generalizes, retrain on several sources (see [Retraining](#retraining-properly)).


## Classes

| ID | Class     | Counts toward traffic density |
|----|-----------|-------------------------------|
| 0  | bicycle   | no (shown, not counted)       |
| 1  | bus       | yes                           |
| 2  | car       | yes                           |
| 3  | motorbike | yes                           |
| 4  | truck     | yes (general model and retrained models) |

## Smart Traffic Light Logic

**Single camera (`detect.py`)**

| Vehicles detected | Green duration |
|-------------------|----------------|
| < 5               | 10 s           |
| < 15              | 20 s           |
| < 30              | 30 s           |
| ≥ 30              | 45 s           |

Cycle: **GREEN → YELLOW (3 s) → RED (5 s) → GREEN**. The green time is set when green starts and can be extended if traffic builds up, but never shortened, so a single missed detection can't cut the green phase short.

**4-way intersection (backend / dashboard)**

North/South and East/West take turns. The busier pair can keep green for at most two cycles in a row, so no direction waits forever. Green time follows density (LOW 15 s, MODERATE 25 s, HIGH 40 s, CRITICAL 55 s), then YELLOW 3 s and ALL-RED 2 s.

## Project Structure

```
├── detect.py                 # Inference on image / folder / video / webcam
├── train.py                  # YOLOv8 training
├── merge_datasets.py         # Merge datasets for retraining (class mapping, leak-free split)
├── train_more_data.py        # Download COCO + VisDrone, merge, train, compare (one click)
├── traffic_logic.py          # Traffic-light timing rules
├── vehicles.py               # Vehicle classes shared by CLI and backend
├── utils.py                  # Dataset prep and overlay drawing
├── run_all.py                # Full pipeline (train + detect)
├── data.yaml                 # Dataset config (original single-camera dataset)
├── tests/                    # Automated tests (pytest)
├── backend/                  # FastAPI service (TRAFFIQ API)
│   ├── api/                  # REST routes
│   ├── services/             # YOLO, traffic, video, history services
│   ├── ws/                   # Live WebSocket stream
│   └── models/               # Pydantic schemas
└── frontend/                 # React + TypeScript dashboard (Vite)
```

## Getting Started

### 1. Install

```bash
pip install -r requirements.txt
```

For a GPU, install the CUDA build of PyTorch first (see pytorch.org). Everything also runs on CPU.

### 2. Detect

```bash
python detect.py --source 0                        # webcam
python detect.py --source path/to/image.jpg        # image
python detect.py --source path/to/folder           # every image in a folder
python detect.py --source path/to/video.mp4        # video
python detect.py --source bus.jpg --model custom   # use your trained model
```

Press `q` to stop live detection. Annotated images are saved to `runs/detect/traffic_output/`.

### 3. Backend API

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
uvicorn main:app --reload
```

Interactive docs are at `http://localhost:8000/docs`. Settings live in `backend/.env` (`MODEL`, `DEVICE`, thresholds, CORS).

| Method | Endpoint                    | Description                       |
|--------|-----------------------------|-----------------------------------|
| GET    | `/api/health`               | Service health                    |
| POST   | `/api/predict/image`        | Detect vehicles in an image       |
| POST   | `/api/predict/video`        | Detect vehicles in a video (NDJSON stream) |
| GET    | `/api/detections/history`   | Recent detection history          |
| GET    | `/api/analytics`            | Aggregated traffic analytics      |
| GET    | `/api/traffic/control`      | Current intersection state        |
| GET    | `/api/cameras`              | List cameras (POST/DELETE to manage) |
| GET    | `/api/model/info`           | Loaded model and its real metrics |
| GET    | `/api/system/info`          | Hardware / runtime info           |
| WS     | `/ws/live`                  | Live detection stream             |

### 4. Dashboard

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The backend must be running. To point the dashboard at another backend, copy `frontend/.env.example` to `frontend/.env` and edit the URLs.

### 5. Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests use a fake model, so they run in seconds without a GPU or weights.

## Training on more data (one click)

`train_more_data.py` downloads more traffic data, merges it, trains on your GPU, and tells you whether the new model beats the general one. Double-click `train_more_data.bat`, or run:

```bash
python train_more_data.py
```

| Source | What it adds | Account needed |
|--------|--------------|----------------|
| COCO 2017 (vehicle photos only, default 6,000 + 1,000) | Street scenes from all over the world | No |
| VisDrone 2019 (about 7,000 images) | Traffic seen from above, like a pole-mounted camera | No |
| Your original intersection dataset (`--original PATH`) | The aguanambi camera | No |
| Any Roboflow Universe dataset (`--roboflow workspace/project/version`) | e.g. UA-DETRAC | Free API key in `ROBOFLOW_API_KEY` |

The first run downloads about 2 GB into `datasets/` (re-runs reuse it). The new model is saved to `runs/train/traffic_model_v2/weights/best.pt`. Your existing custom model is not touched. Useful options: `--epochs 80`, `--batch 8` if the GPU runs out of memory, `--skip-train` to only prepare the data.

## Retraining properly

A model only generalizes if it sees many cameras, angles, and lighting conditions during training.

1. Download several YOLO-format datasets, each with its own `data.yaml`. Good sources:
   - your original intersection dataset,
   - **UA-DETRAC** (100 traffic videos from 24 locations; car, bus, truck; available in YOLOv8 format on Roboflow Universe),
   - a **COCO vehicles** subset from Roboflow Universe (adds motorbikes and bicycles from everyday scenes).
2. Merge them. Class names are mapped automatically (e.g. `motorcycle` → `motorbike`), non-vehicle classes are dropped, and augmented copies of the same frame are kept in the same split:

   ```bash
   python merge_datasets.py --sources D:/datasets/aguanambi D:/datasets/ua_detrac D:/datasets/vehicles_coco --out D:/datasets/traffiq_merged --max-per-source 4000
   ```

   Add `--holdout <folder name>` to keep one whole source for validation. That is the honest test of whether the model works on a camera it has never seen.
3. Train:

   ```bash
   python train.py --data D:/datasets/traffiq_merged/data.yaml --epochs 80
   ```

   Training uses the GPU when one is available and falls back to the CPU otherwise.
4. Check the new model on images from places that were not in the training data, then use it with `--model custom` or `MODEL=custom`.

`run_all.py` runs training and detection in one go:

```bash
python run_all.py --epochs 50 --source 0
python run_all.py --skip-train --source bus.jpg
```

## Notebook

`traffic_yolo_colab_style.ipynb` walks through the original workflow: installing dependencies, checking the dataset, training, validation, and image and live inference.

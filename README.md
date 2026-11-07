# DeepGuard AI — Deepfake & Synthetic Voice Detection Platform

**Academic Context:** Master M2I — Cybersecurity & CEH Mini-Project (Group 9)  
**Project Members:**
- **Amine Genin**
- **Aymane Bensaadoun**

---

## 1. Overview

**DeepGuard AI** is a full-stack, AI-powered cybersecurity and digital forensics platform designed to detect manipulated facial images, deepfake videos, and synthetic/cloned voice recordings. It combines deep neural network architectures in **PyTorch** with physical signal-processing forensics (**Error Level Analysis, 2D DCT frequency analysis, facial blending boundary seam detection, and Librosa Log-Mel / MFCC prosodic spoofing analysis**).

> **Important Probabilistic Disclaimer:** AI-based deepfake and synthetic voice detection is inherently probabilistic. DeepGuard AI provides forensic decision support, suspicion scores, and explainable indicators, but cannot guarantee absolute media authenticity.

---

## 2. Core Features

### A. Deepfake Image Detection (`POST /api/v1/detection/image`)
- Validates binary magic bytes (`PNG`, `JPEG`, `WEBP`, `BMP`) and enforces size limits (`15 MB`).
- Detects and crops facial regions via OpenCV Haar Cascade localization.
- Generates an **Error Level Analysis (ELA)** compression residual heatmap and extracts an **8-D physical forensic feature vector**.
- Runs real PyTorch inference using **EfficientNet-B0** (`efficientnet_b0_v1`) or **ResNet50** (`resnet50_v1`) fused with the forensic feature branch.
- Outputs classification (`REAL`, `FAKE`, `UNCERTAIN`), suspicion score (`0–100%`), model confidence, bounding-box preview, ELA heatmap, and downloadable JSON report.

### B. Deepfake Video Detection (`POST /api/v1/detection/video`)
- Validates `MP4`, `AVI`, and `MOV` container headers and enforces size/duration limits (`100 MB`).
- Uniformly samples frames using OpenCV, localizes faces per frame, and runs frame-level neural + forensic inference.
- Computes the **Temporal Flicker Index** across consecutive frames and aggregates frame predictions into a video-level verdict.
- Displays an interactive frame suspicion timeline, suspicious timestamp alerts, and frame-level telemetry.

### C. Synthetic Voice Detection (`POST /api/v1/detection/audio`)
- Validates `WAV`, `MP3`, `FLAC`, and `OGG` magic bytes (`30 MB` limit).
- Standardizes audio to **16 kHz mono** via Librosa and computes **64-band Log-Mel Spectrograms**, **20 MFCCs**, delta flux, and a **10-D acoustic spoofing vector**.
- Evaluates recordings using **SpecCNN-2D** (`speccnn_2d_v1`) or **AudioResNet-1D** (`audioresnet_1d_v1`).
- Classifies audio as `REAL VOICE`, `SYNTHETIC VOICE`, or `UNCERTAIN`, rendering the Log-Mel Spectrogram and spectral band energy profile.

---

## 3. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide React, React Router v6 |
| **Backend** | Python 3.10+, FastAPI, Pydantic v2, Uvicorn, SQLAlchemy 2.0 ORM, Alembic |
| **Machine Learning** | PyTorch, TorchVision, TorchAudio, OpenCV, Librosa, SoundFile, SciPy, Scikit-Learn, NumPy |
| **Database** | SQLite (`backend/deepguard.db`) |
| **Testing & DevOps** | Pytest, Vitest, React Testing Library, Docker, Docker Compose, GitHub Actions CI |

---

## 4. Repository Structure

```text
DeepGuard-AI/
├── frontend/                  # React + TypeScript + Tailwind CSS Cybersecurity Dashboard
│   ├── src/
│   │   ├── components/        # VerdictBadge, SuspicionGauge
│   │   ├── layouts/           # DashboardLayout
│   │   ├── pages/             # Dashboard, DetectionCenter, AnalysisResults, History, Evaluation, Settings
│   │   ├── services/          # REST API client
│   │   ├── types/             # TypeScript interfaces
│   │   ├── utils/             # Formatting & in-browser sample generators
│   │   └── __tests__/         # Vitest + React Testing Library suite
│   ├── Dockerfile
│   └── package.json
├── backend/                   # FastAPI REST API + Security Middleware + SQLAlchemy DB
│   ├── app/
│   │   ├── api/               # /api/v1 endpoints
│   │   ├── core/              # Config, magic-byte validation, rate limiter, ephemeral storage
│   │   ├── database/          # SQLAlchemy session & engine
│   │   ├── models/            # AnalysisRecord & SystemSettingRecord ORM entities
│   │   ├── schemas/           # Pydantic schemas
│   │   ├── services/          # Unified DetectionService
│   │   └── main.py            # FastAPI entrypoint
│   ├── migrations/            # Alembic migrations
│   ├── tests/                 # Backend API & security Pytest suite
│   ├── Dockerfile
│   └── requirements.txt
├── ml/                        # Modular PyTorch Machine Learning & Forensics Engine
│   ├── image/                 # EfficientNet-B0, ResNet50, ELA/DCT forensics, train/eval/inference
│   ├── video/                 # OpenCV frame extraction & temporal aggregation
│   ├── audio/                 # Librosa Log-Mel/MFCC extraction, SpecCNN-2D, AudioResNet-1D
│   ├── evaluation/            # Full benchmark runner (run_full_benchmark.py)
│   └── configs/               # Hyperparameter and threshold configuration
├── datasets/                  # Dataset documentation, identity-disjoint splits & sample media
├── models/                    # Saved PyTorch checkpoints (.pt) & evaluation_metrics.json
├── docs/                      # Architecture, dataset, model docs & 19-section Academic Report
├── scripts/                   # Reproducible dataset preparation (prepare_datasets.py)
├── tests/                     # ML pipeline unit & anti-leakage tests
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## 5. Installation & Quick Start

### Step 1 — Prepare Calibration Dataset & Train/Evaluate Models
```bash
# From the repository root:
python -m ml.evaluation.run_full_benchmark
```
This script:
1. Generates identity-disjoint `train`, `val`, and `test` splits in `datasets/processed/` and sample media in `datasets/samples/`.
2. Trains all 4 models (`efficientnet_b0`, `resnet50`, `speccnn_2d`, `audioresnet_1d`) and saves checkpoints to `models/checkpoints/`.
3. Evaluates all 4 models on the held-out test set and writes `models/evaluation_metrics.json`.

### Step 2 — Start the Backend API Server
```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
- **API Base URL:** `http://127.0.0.1:8000/api/v1`
- **Interactive Swagger UI:** `http://127.0.0.1:8000/docs`

### Step 3 — Start the Frontend Application
```bash
cd frontend
npm install
npm run dev
```
- **Web Interface:** `http://localhost:5173`

### Step 4 — Run with Docker Compose (Optional)
```bash
docker compose up --build
```

---

## 6. Running Automated Tests

```bash
# Run Backend API, Security, and ML Pytest Suites
python -m pytest backend/tests tests -v

# Run Frontend Vitest & React Testing Library Suite
cd frontend
npm run test -- --run
```

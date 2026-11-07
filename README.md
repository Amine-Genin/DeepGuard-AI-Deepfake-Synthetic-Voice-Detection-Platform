# DeepGuard AI — Deepfake & Synthetic Voice Detection Platform

**Academic Context:** Master M2I — Cybersecurity & CEH Mini-Project (Group 9)  
**Project Members:**
- **Amine Genin** (Full-Stack Platform, Security Controls, Preprocessing & ML Pipelines)
- **Aymane Bensaadoun** (Dataset Preparation, Model Training & Evaluation)

---

## 1. Project Overview & Training Handover Architecture

**DeepGuard AI** is a complete, cybersecurity-hardened web platform designed to detect manipulated facial images, deepfake videos, and synthetic/cloned voices.

The project is architected for **clean separation between platform development and model training**:
- **Ready Out-of-the-Box:** The frontend, backend API, SQLite database, binary file validation, OpenCV face/frame preprocessing, Librosa spectrogram/MFCC extraction, PyTorch model architectures (`EfficientNet-B0`, `ResNet50`, `SpecCNN-2D`, `AudioResNet-1D`), training scripts, evaluation scripts, and automated test suites are 100% implemented and operational **without requiring pre-trained weights**.
- **Two Operating Modes:**
  1. **Production / Real Inference Mode:** Checks `models/{image,video,audio}/best_model.pth`. If trained weights are not yet placed in `models/`, detection endpoints return a clear `HTTP 503` message explaining that the model is not trained yet—**never fabricating predictions or suspicion scores**. Once Aymane places `best_model.pth` in `models/{modality}/`, real PyTorch inference activates automatically.
  2. **Development Mode (Simulated Inference):** Allows testing file uploads, OpenCV face cropping, ELA heatmaps, video frame extraction, Librosa spectrogram rendering, and database history before model training is run. All results in this mode are explicitly tagged as `SIMULATED (DEV MODE)`.

---

## 2. Repository Structure

```text
DeepGuard-AI/
├── frontend/                  # React 18 + TypeScript + Vite + Tailwind CSS + Recharts
│   ├── src/
│   │   ├── components/        # VerdictBadge, SuspicionGauge
│   │   ├── layouts/           # DashboardLayout (Sidebar with 8 navigation items)
│   │   ├── pages/             # Dashboard, DetectionCenter (Image/Video/Audio), Results,
│   │   │                      # History, ModelEvaluation, ModelStatus, Settings
│   │   ├── services/          # REST API client
│   │   ├── types/             # TypeScript interfaces
│   │   └── __tests__/         # Vitest + React Testing Library suite
├── backend/                   # FastAPI + SQLAlchemy 2.0 + Alembic + Security Middleware
│   ├── app/
│   │   ├── api/               # /api/v1 endpoints
│   │   ├── core/              # Magic-byte validator, filename sanitizer, rate limiter
│   │   ├── database/          # SQLite session & engine
│   │   ├── models/            # ORM entities
│   │   ├── schemas/           # Pydantic schemas
│   │   ├── services/          # DetectionService (checkpoint loader & mode controller)
│   │   └── main.py            # FastAPI application entrypoint
│   └── tests/                 # Backend API & security Pytest suite
├── ml/                        # Modular PyTorch Pipelines (Prepared for Training)
│   ├── image/                 # dataset.py, preprocessing.py, model.py, train.py, evaluate.py, inference.py, config.yaml
│   ├── video/                 # dataset.py, preprocessing.py, model.py, train.py, evaluate.py, inference.py, config.yaml
│   ├── audio/                 # dataset.py, preprocessing.py, model.py, train.py, evaluate.py, inference.py, config.yaml
│   └── configs/               # image.yaml, video.yaml, audio.yaml
├── models/                    # Drop-in integration directory for Aymane's trained weights
│   ├── image/                 # config.yaml, README.md (awaiting best_model.pth)
│   ├── video/                 # config.yaml, README.md (awaiting best_model.pth)
│   └── audio/                 # config.yaml, README.md (awaiting best_model.pth)
├── datasets/                  # Dataset documentation & processed split directory
├── docs/                      # Complete Architecture, API, Training & Integration Handover Docs
│   ├── ARCHITECTURE.md
│   ├── DATASETS.md
│   ├── MODEL_TRAINING.md
│   ├── TRAINING_HANDOVER.md
│   ├── INTEGRATION_HANDOVER.md
│   ├── API_DOCUMENTATION.md
│   └── PROJECT_REPORT.md
├── scripts/
│   └── prepare_datasets.py    # Dataset organization, face cropping & identity-disjoint splitting
├── tests/
│   └── test_ml_pipeline.py    # ML preprocessing, architecture & checkpoint loading tests
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 3. Running the Application (Without Trained Models)

### Backend Server (PowerShell)
```powershell
$env:PYTHONPATH = "."
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
- **API Base:** `http://127.0.0.1:8000/api/v1`
- **Swagger UI:** `http://127.0.0.1:8000/docs`

### Frontend Server (PowerShell)
```powershell
cd frontend
npm install
npm run dev
```
- **Dashboard URL:** `http://localhost:5173`

---

## 4. Running Automated Tests (Without Model Training)

```powershell
# 1. Backend API, Security, Missing-Model Handling & ML Preprocessing Tests
$env:PYTHONPATH = "."
python -m pytest backend/tests tests -v

# 2. Frontend Component & Upload Workflow Tests
cd frontend
npm run test -- --run
```

---

## 5. Handover to Aymane Bensaadoun

- **For Model Training Instructions:** See [`docs/TRAINING_HANDOVER.md`](docs/TRAINING_HANDOVER.md).
- **For Checkpoint Integration Instructions:** See [`docs/INTEGRATION_HANDOVER.md`](docs/INTEGRATION_HANDOVER.md).

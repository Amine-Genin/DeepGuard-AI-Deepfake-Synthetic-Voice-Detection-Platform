# DeepGuard AI — System Architecture

**Project:** DeepGuard AI — Deepfake & Synthetic Voice Detection Platform  
**Context:** Master M2I — Cybersecurity & CEH (Group 9)  
**Members:** Amine Genin & Aymane Bensaadoun

---

## 1. Layered System Topology

```mermaid
flowchart TD
    subgraph Client["React + TypeScript Cybersecurity Frontend (frontend/)"]
        P_Dash["Dashboard Page (/)"]
        P_Img["Image Detection (/detect/image)"]
        P_Vid["Video Detection (/detect/video)"]
        P_Aud["Audio Detection (/detect/audio)"]
        P_Hist["Analysis History (/history)"]
        P_Eval["Model Evaluation (/evaluation)"]
        P_Stat["Model Status (/models-status)"]
        P_Set["Settings (/settings)"]
    end

    subgraph Backend["FastAPI Security & Orchestration Layer (backend/)"]
        SecGate["Security Middleware (Magic Bytes, Size Caps, Path Sanitizer, IP Rate Limiter)"]
        Routes["REST API v1 (/api/v1/*)"]
        Svc["DetectionService (Checkpoint Loader & Mode Controller)"]
        DB[("SQLite + SQLAlchemy 2.0 + Alembic")]
    end

    subgraph ML["PyTorch ML & Signal Forensics Engine (ml/)"]
        ImgMod["ml/image: Haar Face Crop + 8-D ELA/DCT Forensics + EfficientNet-B0 / ResNet50"]
        VidMod["ml/video: OpenCV Frame Extraction + Per-Frame Face Detection + Temporal Aggregator"]
        AudMod["ml/audio: Librosa 16kHz Resampling + Log-Mel Spectrogram / MFCC + SpecCNN-2D / AudioResNet-1D"]
    end

    subgraph Weights["Checkpoint Integration Directory (models/)"]
        W_Img["models/image/best_model.pth"]
        W_Vid["models/video/best_model.pth"]
        W_Aud["models/audio/best_model.pth"]
    end

    Client <-->|"JSON / Multipart Form"| SecGate
    SecGate --> Routes
    Routes --> DB
    Routes --> Svc
    Svc --> ImgMod
    Svc --> VidMod
    Svc --> AudMod
    W_Img -.->|"Loaded when present"| ImgMod
    W_Vid -.->|"Loaded when present"| VidMod
    W_Aud -.->|"Loaded when present"| AudMod
```

---

## 2. Two Operating Modes

1. **Production / Real Inference Mode (Default):**
   - Checks whether trained checkpoints (`models/{image,video,audio}/best_model.pth`) exist and pass validation.
   - If trained weights are present, runs real PyTorch inference.
   - If trained weights are missing, returns a clear `HTTP 503 Service Unavailable` response explaining that the model is not trained yet—never fabricating predictions or suspicion scores.
2. **Development Mode (Simulated Inference for UI Testing):**
   - Enabled via `/models-status`, `/settings`, or `?mock=true`.
   - Executes real media validation and preprocessing (OpenCV face cropping, ELA heatmap generation, video frame sampling, Librosa Log-Mel spectrogram rendering) and returns a clearly tagged `SIMULATED (DEV MODE)` result so the frontend, backend, and database can be tested end-to-end before Aymane completes model training.

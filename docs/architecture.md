# DeepGuard AI — System Architecture Documentation

**Authors:** Amine Genin & Aymane Bensaadoun  
**Program:** Master M2I — Cybersecurity & CEH (Group 9)

---

## 1. Architectural Overview

DeepGuard AI follows a layered, defense-in-depth architecture separating the presentation layer (`frontend/`), the API & security enforcement layer (`backend/`), and the machine learning & forensic signal processing engine (`ml/`).

```mermaid
flowchart LR
    User["Security Analyst / User"] --> UI["React + TypeScript SPA"]
    UI -->|"Multipart Upload + REST"| SecGate["Security Middleware & Magic-Byte Validator"]
    SecGate --> Ephemeral["UUID Ephemeral Storage (/tmp)"]
    SecGate --> API["FastAPI REST Controllers"]
    API --> DB[("SQLite + SQLAlchemy + Alembic")]
    API --> VisualEngine["Visual Engine (OpenCV + EfficientNet-B0 / ResNet50)"]
    API --> VideoEngine["Video Engine (Frame Sampling + Temporal Aggregator)"]
    API --> AudioEngine["Audio Engine (Librosa + SpecCNN-2D / AudioResNet-1D)"]
```

---

## 2. Component Responsibilities

1. **Frontend (`frontend/src/`):**
   - Built with React 18, TypeScript, Vite, Tailwind CSS, Recharts, and Lucide Icons.
   - Communicates exclusively with `/api/v1/*` endpoints.
   - Displays real database statistics, interactive frame timelines, ELA heatmaps, Log-Mel spectrograms, and test-set evaluation matrices.
2. **Security Layer (`backend/app/core/security.py`):**
   - Inspects the first 64 bytes of every upload to verify binary magic signatures (`PNG`, `JPEG`, `WEBP`, `BMP`, `MP4/MOV ftyp`, `AVI RIFF`, `WAV RIFF`, `MP3 ID3/sync`, `FLAC`, `OGG`).
   - Actively blocks disguised executables (`MZ`, `\x7fELF`, `#!/`, `<?php`, `<script`).
   - Enforces per-modality size limits and cleans up temporary files inside a `finally` block.
3. **Machine Learning Engine (`ml/`):**
   - Combines deep neural representations with explicit physical/signal-level forensic indicators so predictions are both accurate and explainable.


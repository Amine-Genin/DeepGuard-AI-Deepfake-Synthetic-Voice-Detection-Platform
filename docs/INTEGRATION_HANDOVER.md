# DeepGuard AI — Checkpoint Integration Handover Guide

**Project:** DeepGuard AI — Deepfake & Synthetic Voice Detection Platform  
**Authors:** Amine Genin & Aymane Bensaadoun (Master M2I — Cybersecurity & CEH, Group 9)

---

## 1. Purpose

Because trained PyTorch weights (`*.pth`) can range from `15 MB` to `100+ MB` per model, they must **not** be committed directly to the standard Git repository history. This document explains how to package, transfer, verify, and integrate the trained checkpoints from Aymane's training machine to the main project repository.

---

## 2. Files to Transfer from Aymane's Computer

After Aymane completes training and evaluation (`docs/TRAINING_HANDOVER.md`), collect the following files from his `models/` directory:

```text
models/
├── image/
│   ├── best_model.pth
│   ├── training_metrics.json
│   ├── evaluation_metrics.json
│   └── config.yaml
├── video/
│   ├── best_model.pth
│   ├── training_metrics.json
│   ├── evaluation_metrics.json
│   └── config.yaml
└── audio/
    ├── best_model.pth
    ├── training_metrics.json
    ├── evaluation_metrics.json
    └── config.yaml
```

### Packaging Command (On Aymane's Machine — PowerShell)

```powershell
Compress-Archive -Path models\image\*, models\video\*, models\audio\* -DestinationPath deepguard_trained_models_bundle.zip -Force
```

> **Recommended Transfer Channels:** Google Drive, OneDrive, institutional cloud storage, GitHub Releases attachment, or USB drive (verify SHA-256 hash after transfer).

---

## 3. Extracting & Integrating Checkpoints (On Main Machine — PowerShell)

Place the transferred files into their exact target folders:

```powershell
# Verify target directories exist
New-Item -ItemType Directory -Force -Path models\image, models\video, models\audio | Out-Null

# Copy each modality's best_model.pth and evaluation_metrics.json into its corresponding folder:
# - models\image\best_model.pth
# - models\video\best_model.pth
# - models\audio\best_model.pth
```

Alternatively, if you store checkpoints in a custom location on disk, set the environment variables in `.env`:

```ini
IMAGE_CHECKPOINT_PATH="D:/DeepGuardWeights/image/best_model.pth"
VIDEO_CHECKPOINT_PATH="D:/DeepGuardWeights/video/best_model.pth"
AUDIO_CHECKPOINT_PATH="D:/DeepGuardWeights/audio/best_model.pth"
```

---

## 4. Verification Checklist After Integration

1. **Check Model Readiness via API:**
   ```powershell
   curl http://127.0.0.1:8000/api/v1/models/status
   ```
   Confirm that `"all_checkpoints_ready": true` and every model entry shows `"trained": true` and `"status_label": "Trained"`.
2. **Check Frontend Model Status Page:**
   Open `http://localhost:5173/models-status` and confirm all three cards display green **`Trained`** badges.
3. **Disable Development Mock Mode:**
   In `/settings` or `/models-status`, ensure the platform is set to **Production / Real Inference Mode** (`allow_mock_inference: false`).
4. **Verify Evaluation Page:**
   Open `http://localhost:5173/evaluation` and confirm that real test-set Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrices are rendered.


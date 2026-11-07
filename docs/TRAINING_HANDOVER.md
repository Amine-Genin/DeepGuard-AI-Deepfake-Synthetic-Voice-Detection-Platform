# DeepGuard AI — Model Training Handover Guide (For Aymane Bensaadoun)

**Project:** DeepGuard AI — Deepfake & Synthetic Voice Detection Platform  
**Context:** Master M2I — Cybersecurity & CEH (Group 9)  
**Prepared by:** Amine Genin  
**Recipient:** Aymane Bensaadoun

---

## Overview

The entire **DeepGuard AI** platform (React frontend, FastAPI backend, SQLite database, preprocessing pipelines, model architectures, training scripts, evaluation scripts, and automated tests) has been implemented and verified.

Your responsibility is to **prepare the datasets, execute the training scripts on your computer, run the evaluation scripts, and return the resulting checkpoints (`best_model.pth`) and evaluation JSON files** for integration.

---

## 1. Required Python Version

- **Python 3.10, 3.11, 3.12, or 3.14** (64-bit Windows recommended).

---

## 2. Required Dependencies

Open **PowerShell** at the root of the `DeepGuard-AI` repository and execute:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Optional GPU Acceleration (NVIDIA CUDA):** If your machine has an NVIDIA GPU, install the CUDA-enabled PyTorch build before or after `requirements.txt`:
> ```powershell
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
> ```

---

## 3. Recommended Hardware

- **GPU (Recommended for full datasets):** NVIDIA RTX 3060 / 4060 or higher (8 GB+ VRAM).
- **CPU (Supported for small subsets):** Modern multi-core Intel Core i7 / AMD Ryzen 7 with 16 GB+ RAM. All scripts automatically detect `cuda` vs `cpu` (`device: auto`).

---

## 4. Dataset Download Instructions

Do **not** commit raw datasets to Git. Place downloaded datasets in `datasets/raw/`:

1. **FaceForensics++ (Image & Video Deepfake Detection):**
   - Official Repository: https://github.com/ondyari/FaceForensics
   - Request access via the official FaceForensics++ form and download the `c23` (or `c40`) videos into `datasets/raw/image/real/` and `datasets/raw/image/fake/` (or `datasets/raw/video/{real,fake}/`).
2. **Deepfake Detection Challenge — DFDC (Video Deepfake Detection):**
   - Official Source: https://ai.meta.com/datasets/dfdc/
   - Download the preview or training split and place real/manipulated clips into `datasets/raw/video/real/` and `datasets/raw/video/fake/`.
3. **ASVspoof 2019 / 2021 (Synthetic Voice Detection):**
   - Official Source: https://www.asvspoof.org/
   - Download the Logical Access (`LA`) partition and place bonafide (`.flac`/`.wav`) files in `datasets/processed/audio/{train,val,test}/real/` and spoofed files in `datasets/processed/audio/{train,val,test}/fake/`.

---

## 5. Dataset Preparation Commands

Run `scripts/prepare_datasets.py` from PowerShell (set `PYTHONPATH=.` so internal imports resolve cleanly):

```powershell
$env:PYTHONPATH = "."

# Prepare Image dataset splits (datasets/processed/image/{train,val,test}/{real,fake})
python scripts/prepare_datasets.py --modality image

# Prepare Video dataset splits (datasets/processed/video/{train,val,test}/{real,fake})
python scripts/prepare_datasets.py --modality video

# Prepare Audio dataset splits (datasets/processed/audio/{train,val,test}/{real,fake})
python scripts/prepare_datasets.py --modality audio
```

- If raw videos exist in `datasets/raw/{image|video}/{real,fake}/`, the script extracts frames with OpenCV, crops faces via Haar cascades, and splits them by `identity_id` (70% train, 15% val, 15% test) with zero identity leakage.
- If `datasets/raw/` is empty, the script generates a small calibration split so you can smoke-test the training pipeline immediately before running on large datasets.

---

## 6. Training Commands for Image Detection

```powershell
$env:PYTHONPATH = "."
python ml/image/train.py --config ml/configs/image.yaml
```

---

## 7. Training Commands for Video Detection

```powershell
$env:PYTHONPATH = "."
python ml/video/train.py --config ml/configs/video.yaml
```

---

## 8. Training Commands for Audio Detection

```powershell
$env:PYTHONPATH = "."
python ml/audio/train.py --config ml/configs/audio.yaml
```

---

## 9. Configuration Instructions

Training hyperparameters are controlled via YAML files in `ml/configs/`:
- `ml/configs/image.yaml`: Set `architecture` (`efficientnet_b0` or `resnet50`), `epochs`, `batch_size`, `learning_rate`, `pretrained_backbone`, and `device` (`auto`, `cuda`, or `cpu`).
- `ml/configs/video.yaml`: Set frame classifier `architecture`, `max_frames`, `epochs`, and `batch_size`.
- `ml/configs/audio.yaml`: Set `architecture` (`speccnn_2d` or `audioresnet_1d`), `sample_rate` (`16000`), `n_mels` (`64`), `epochs`, and `batch_size`.

---

## 10. Expected Output Checkpoints

After executing the three training scripts, verify that the following files have been created:

```text
models/
├── image/
│   ├── best_model.pth          # Best validation checkpoint for Image Detection
│   ├── training_metrics.json   # Epoch-by-epoch train/val loss and accuracy
│   └── config.yaml             # Saved configuration snapshot
├── video/
│   ├── best_model.pth          # Best validation checkpoint for Video Detection
│   ├── training_metrics.json
│   └── config.yaml
└── audio/
    ├── best_model.pth          # Best validation checkpoint for Audio Detection
    ├── training_metrics.json
    └── config.yaml
```

---

## 11. Evaluation Commands

Run the evaluation scripts on the held-out test set to generate `evaluation_metrics.json` for the web application's **Model Evaluation** page:

```powershell
$env:PYTHONPATH = "."

python ml/image/evaluate.py --checkpoint models/image/best_model.pth
python ml/video/evaluate.py --checkpoint models/video/best_model.pth
python ml/audio/evaluate.py --checkpoint models/audio/best_model.pth
```

This generates:
- `models/image/evaluation_metrics.json`
- `models/video/evaluation_metrics.json`
- `models/audio/evaluation_metrics.json`

---

## 12. Model Integration Instructions

Once `best_model.pth` and `evaluation_metrics.json` exist inside `models/image/`, `models/video/`, and `models/audio/`, **no code changes are required**. The backend's `DetectionService` automatically detects and validates those files. See `docs/INTEGRATION_HANDOVER.md` for file transfer instructions.

---

## 13. How to Test Real Inference After Training

Start the backend and frontend servers:

```powershell
# Terminal 1 — Start FastAPI Backend
$env:PYTHONPATH = "."
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — Start React Frontend
cd frontend
npm install
npm run dev
```

1. Open `http://localhost:5173/models-status` — verify that **Image Model**, **Video Model**, and **Audio Model** all display **`Trained`** (green badge) and **`Checkpoint Available: YES`**.
2. Ensure the platform is in **Production / Real Inference Mode**.
3. Navigate to `/detect/image`, `/detect/video`, and `/detect/audio`, upload sample files, and verify that real predictions are returned (`inference_mode: "production_trained_model"`).
4. Open `/evaluation` to inspect the confusion matrices and accuracy/F1/ROC-AUC charts.

---

## 14. Troubleshooting Guide

| Symptom | Cause | Solution |
| :--- | :--- | :--- |
| `ModuleNotFoundError: No module named 'ml'` | `PYTHONPATH` not set to project root | Run `$env:PYTHONPATH = "."` in PowerShell before running `python ml/...`. |
| `RuntimeError: Dataset splits at 'datasets/processed/...' are empty` | Dataset preparation script not run yet | Run `python scripts/prepare_datasets.py --modality all`. |
| `CUDA out of memory` during training | `batch_size` too large for GPU VRAM | Lower `batch_size` to `8` or `4` in `ml/configs/{image,video,audio}.yaml`. |
| Backend returns `HTTP 503 Service Unavailable` | `best_model.pth` missing in `models/{modality}/` | Verify the checkpoint filename is `best_model.pth` inside `models/image/`, `models/video/`, or `models/audio/`. |


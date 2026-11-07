# DeepGuard AI — Machine Learning Architecture & Training Reference

**Authors:** Amine Genin & Aymane Bensaadoun (Group 9)

---

## 1. Modality Module Structure

Each modality (`ml/image/`, `ml/video/`, `ml/audio/`) implements seven standardized modules:

| File | Responsibility |
| :--- | :--- |
| `dataset.py` | PyTorch `Dataset` implementation and identity-disjoint split utilities. |
| `preprocessing.py` | Signal/image normalization, OpenCV face/frame extraction, Librosa spectral features. |
| `model.py` | Neural network architecture definitions and checkpoint validation (`validate_and_load_*_checkpoint`). |
| `train.py` | Configurable training loop supporting CPU/GPU, reproducible seeds, and best checkpoint saving. |
| `evaluate.py` | Held-out test set evaluation computing Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix. |
| `inference.py` | Production & Development mode inference engine with uncertainty threshold band. |
| `config.yaml` | Default architecture, threshold, and training hyperparameters. |

---

## 2. Implemented Neural Architectures

1. **Image & Video Models (`ml/image/model.py`, `ml/video/model.py`):**
   - `DeepfakeEfficientNetB0`: EfficientNet-B0 backbone fused with an 8-D physical forensic feature branch (ELA mean/std/p95, boundary seam anomaly, 2D DCT high-frequency ratio, Laplacian sharpness, chromatic gradient mismatch, noise residual discrepancy).
   - `DeepfakeResNet50`: ResNet50 backbone fused with the 8-D forensic feature branch.
2. **Audio Models (`ml/audio/model.py`):**
   - `SpecCNN2D`: 2D Convolutional Neural Network operating on `(1, 64, 251)` 64-band Log-Mel Spectrograms fused with a 10-D acoustic spoofing feature vector (MFCC temporal variance, syllabic envelope CV, high-frequency vocoder energy ratio, spectral flatness, ZCR).
   - `AudioResNet1D`: 1D Residual Temporal Convolutional Network operating across the 64 frequency bands over 251 time frames, fused with the 10-D acoustic vector.

---

## 3. Training & Evaluation Workflow

Training is **not** executed during application development. See `docs/TRAINING_HANDOVER.md` for the exact PowerShell commands Aymane Bensaadoun will execute to generate `models/{image,video,audio}/best_model.pth`.


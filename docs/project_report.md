# DeepGuard AI — Academic Project Report
## Deepfake Visual Media & Synthetic Voice Detection Platform

**Course / Module:** Master M2I — Cybersecurity & Certified Ethical Hacker (CEH) Mini-Project  
**Group:** Group 9  
**Authors:**
- **Amine Genin** (Full-Stack Architecture, Cybersecurity Controls, Preprocessing & ML Pipelines, Handover Engineering)
- **Aymane Bensaadoun** (Dataset Acquisition, Model Training Execution, Hyperparameter Tuning & Checkpoint Evaluation)

---

## 1. Introduction

Generative artificial intelligence—including autoencoder face swaps, Generative Adversarial Networks (GANs), diffusion models, and neural Text-to-Speech (TTS) / Voice Conversion (VC) vocoders—has lowered the barrier to creating realistic synthetic media. In cybersecurity, these capabilities are increasingly weaponized for executive voice-cloning fraud (vishing), biometric eKYC bypass, and disinformation. **DeepGuard AI** is a full-stack forensic detection platform designed to analyze images, videos, and audio recordings for evidence of AI manipulation.

---

## 2. Problem Statement & Division of Responsibilities

Developing a trustworthy deepfake detection system requires both rigorous software/security engineering and computationally intensive deep learning training. Within Group 9:
- **Phase A (Completed in this Repository by Amine Genin):** Complete design, implementation, and automated testing of the React + TypeScript frontend, FastAPI + SQLAlchemy backend, binary upload security controls, OpenCV/Librosa preprocessing pipelines, PyTorch model architectures (`EfficientNet-B0`, `ResNet50`, `SpecCNN-2D`, `AudioResNet-1D`), training/evaluation scripts, and checkpoint integration loaders.
- **Phase B (Prepared for Execution by Aymane Bensaadoun):** Execution of the dataset preparation, model training, and test-set evaluation workflows on dedicated training hardware, followed by drop-in integration of the resulting `models/{image,video,audio}/best_model.pth` checkpoints (`docs/TRAINING_HANDOVER.md`).

---

## 3. State of the Art & Theoretical Foundations

1. **Visual Deepfake Forensics:**
   - **FaceForensics++** (Rössler et al., ICCV 2019) and **DFDC** (Dolhansky et al., 2020) demonstrate that facial manipulations introduce localized compression inconsistencies (detectable via Error Level Analysis), perimeter mask blending seams, and high-frequency 2D Discrete Cosine Transform (DCT) roll-off anomalies (Durall et al., CVPR 2020).
2. **Synthetic Voice Forensics:**
   - **ASVspoof 2019 / 2021** (Todisco et al., Interspeech 2019) establishes that TTS and Voice Conversion algorithms leave spectral artifacts in Log-Mel Spectrograms and Mel-Frequency Cepstral Coefficients (MFCCs), notably over-smoothed higher-order cepstral trajectories, uniform syllabic envelopes, and high-frequency vocoder phase anomalies above 5.5 kHz.

---

## 4. Proposed System Architecture

DeepGuard AI separates concerns across three decoupled tiers:
1. **Frontend (`frontend/`):** React 18, TypeScript, Vite, Tailwind CSS, Recharts, and Lucide React providing 8 specialized views (`Dashboard`, `Image Detection`, `Video Detection`, `Audio Detection`, `Analysis History`, `Model Evaluation`, `Model Status`, and `Settings`).
2. **Backend (`backend/`):** FastAPI REST service enforcing binary magic-byte inspection, path traversal sanitization, sliding-window rate limiting, ephemeral temporary file disposal, and SQLite persistence via SQLAlchemy 2.0.
3. **Machine Learning Engine (`ml/`):** Modular `image`, `video`, and `audio` packages with dynamic checkpoint discovery (`models/{modality}/best_model.pth`).

---

## 5. Data Preprocessing & Feature Engineering

- **Image Pipeline (`ml/image/preprocessing.py`):** OpenCV Haar Cascade face localization with a 22% boundary margin, $224 \times 224$ normalization, Error Level Analysis (ELA) heatmap generation, and extraction of an **8-D forensic vector** (`ela_mean`, `ela_std`, `ela_p95`, `boundary_seam_anomaly`, `hf_dct_ratio`, `laplacian_sharpness`, `chroma_gradient_mismatch`, `noise_residual_discrepancy`).
- **Video Pipeline (`ml/video/preprocessing.py`):** Uniform OpenCV frame sampling (`extract_video_frames`), per-frame face localization, frame-level inference, and temporal aggregation with suspicious timestamp flagging.
- **Audio Pipeline (`ml/audio/preprocessing.py`):** Librosa resampling to **16 kHz mono**, peak normalization, `(1, 64, 251)` 64-band **Log-Mel Spectrogram** extraction, 20 MFCCs, and a **10-D acoustic spoofing vector**.

---

## 6. Machine Learning Methodology & Checkpoint Integration

- **Prepared Architectures:**
  - Visual: `DeepfakeEfficientNetB0` and `DeepfakeResNet50` fusing CNN spatial features with the 8-D forensic branch.
  - Audio: `SpecCNN2D` and `AudioResNet1D` fusing spectral convolutions with the 10-D acoustic branch.
- **Honest Pre-Training Behavior:**
  - Until Aymane places trained checkpoints (`models/{image,video,audio}/best_model.pth`), the platform reports **`Not trained`** on the **Model Status** page.
  - In **Production Mode**, detection requests return `HTTP 503 Service Unavailable` when weights are absent—never fabricating suspicion scores.
  - In **Development Mode**, developers can test uploads, preprocessing, and UI visualizations with results explicitly tagged as `SIMULATED (DEV MODE)`.

---

## 7. Cybersecurity & Privacy Controls

1. **Magic-Byte File Signature Verification (`verify_magic_bytes`):** Rejects disguised executables (`MZ`, `\x7fELF`, scripts) regardless of file extension.
2. **Path Traversal Protection (`sanitize_filename`):** Strips directory separators, null bytes, and `..` sequences.
3. **Biometric Privacy & Ephemeral Storage (`ephemeral_media_file`):** Uploaded media is written to a random UUID temporary file and deleted inside a `finally` block immediately after analysis; only the cryptographic **SHA-256 hash** and metadata are stored in SQLite.
4. **Probabilistic Disclaimer:** Every report explicitly states that AI detection is probabilistic and cannot guarantee absolute authenticity.

---

## 8. References

1. Rössler, A., et al. (2019). *FaceForensics++: Learning to Detect Manipulated Facial Images*. ICCV 2019.
2. Dolhansky, B., et al. (2020). *The DeepFake Detection Challenge (DFDC) Dataset*. arXiv:2006.07397.
3. Todisco, M., et al. (2019). *ASVspoof 2019: Future Horizons in Spoofed and Fake Audio Detection*. Interspeech 2019.
4. Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML 2019.
5. He, K., et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016.
6. Durall, R., et al. (2020). *Watch Your Up-Convolution: CNN Based Generative Deep Neural Networks Are Failing to Reproduce Spectral Distributions*. CVPR 2020.

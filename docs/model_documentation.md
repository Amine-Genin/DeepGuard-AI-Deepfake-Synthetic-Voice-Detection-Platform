# DeepGuard AI — Machine Learning Models & Forensic Feature Engineering

**Authors:** Amine Genin & Aymane Bensaadoun (Group 9)

---

## 1. Visual Deepfake Detection (`ml/image/`)

### 1.1 Dual-Branch Hybrid Architecture
Each visual model fuses a deep convolutional spatial backbone with an 8-dimensional explicit physical forensic feature vector:
- **Model A (`DeepfakeEfficientNetB0`):** Uses `torchvision.models.efficientnet_b0` (`1280`-D penultimate embedding) concatenated with a `32`-D forensic MLP embedding $\rightarrow$ `128`-D fusion layer with BatchNorm, SiLU, Dropout (`p=0.3`), and binary logit head.
- **Model B (`DeepfakeResNet50`):** Uses `torchvision.models.resnet50` (`2048`-D penultimate embedding) concatenated with the `32`-D forensic MLP embedding for architectural comparison.

### 1.2 8-D Visual Forensic Feature Vector
1. `ela_mean`: Mean JPEG Error Level Analysis residual at quality 90.
2. `ela_std`: Standard deviation of ELA residual across the facial crop.
3. `ela_p95`: 95th percentile ELA spike indicator (captures localized splicing).
4. `boundary_seam_anomaly`: Ratio of Laplacian edge energy on the facial perimeter blending ring versus the inner facial core.
5. `hf_dct_ratio`: High-frequency 2D Discrete Cosine Transform energy ratio.
6. `laplacian_sharpness`: Normalized variance of the spatial Laplacian operator.
7. `chroma_gradient_mismatch`: Cross-channel RGB Sobel gradient decorrelation.
8. `noise_residual_discrepancy`: High-pass sensor noise discrepancy between the inner face and background.

---

## 2. Video Deepfake Detection (`ml/video/`)

- Uniformly samples up to $N$ frames (default $16$, configurable up to $48$) across the video stream via OpenCV (`cv2.VideoCapture`).
- Runs face localization and visual model inference on every sampled frame.
- Computes the **Temporal Flicker Index** $\frac{1}{T-1}\sum_{t=1}^{T-1} |s_{t+1} - s_t|$ and aggregates frame scores using a weighted combination of the mean frame score ($55\%$), top-quartile frame score ($45\%$), and temporal flicker penalty.

---

## 3. Synthetic Voice Detection (`ml/audio/`)

### 3.1 Acoustic Standardization & Features
- Standardizes all incoming audio to **16 kHz mono**, peak-normalized, 4.0-second windows (`64,000` samples).
- Computes a `(1, 64, 251)` normalized **Log-Mel Spectrogram** (`n_fft=1024`, `hop_length=256`, `n_mels=64`) and `20` MFCCs with first-order delta coefficients.
- Extracts a **10-D Acoustic Spoofing Vector**: spectral flatness mean/std, spectral centroid mean/std, high-frequency vocoder energy ratio ($>5.5\text{ kHz}$ vs $<3\text{ kHz}$), syllabic envelope coefficient of variation, higher-order MFCC temporal standard deviation, MFCC delta flux, and zero-crossing rate mean/std.

### 3.2 Comparative Audio Architectures
- **Model A (`SpecCNN2D`):** 3-stage 2D Convolutional Neural Network (`24 -> 48 -> 96` channels) over the `(1, 64, 251)` Log-Mel Spectrogram fused with the 10-D acoustic spoofing branch.
- **Model B (`AudioResNet1D`):** 1D Residual Temporal Convolutional Network operating across the 64 frequency channels over 251 time steps, fused with the 10-D acoustic branch.

---

## 4. Probabilistic Decision & Uncertainty Band

Raw uncalibrated neural scores should not force binary decisions when evidence is ambiguous. DeepGuard AI applies a configurable uncertainty interval $[T_{\text{low}}, T_{\text{high}}]$ (default $[38\%, 62\%]$):
- $\text{Score} \le T_{\text{low}} \implies \texttt{REAL}$ (or $\texttt{REAL VOICE}$)
- $T_{\text{low}} < \text{Score} < T_{\text{high}} \implies \texttt{UNCERTAIN}$
- $\text{Score} \ge T_{\text{high}} \implies \texttt{FAKE}$ (or $\texttt{SYNTHETIC VOICE}$)


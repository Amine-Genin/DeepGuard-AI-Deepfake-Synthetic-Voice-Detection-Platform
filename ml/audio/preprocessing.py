"""
Audio Standardization, Feature Extraction (Librosa), and Spectrogram Visualization
for Synthetic Voice Detection (ASVspoof 2019 / 2021 compatible).
"""

import base64
import io
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import librosa
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


TARGET_SR = 16000
TARGET_DURATION_SEC = 4.0
TARGET_SAMPLES = int(TARGET_SR * TARGET_DURATION_SEC)
N_MELS = 64
N_MFCC = 20
N_FFT = 1024
HOP_LENGTH = 256
TIME_STEPS = 251  # For 64000 samples with hop_length=256


def load_and_standardize_audio(
    audio_path: Path,
    target_sr: int = TARGET_SR,
    max_duration_sec: float = 120.0,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Load an audio file (WAV, MP3, FLAC, OGG) using Librosa, resample to 16 kHz mono,
    normalize peak amplitude, and produce a standardized fixed-length waveform for model input.
    Returns (standardized_waveform, audio_metadata).
    """
    y, orig_sr = librosa.load(str(audio_path), sr=target_sr, mono=True)
    if y is None or len(y) == 0:
        raise ValueError(f"Uploaded audio file {audio_path.name} contains no readable audio samples.")

    duration_sec = float(len(y) / target_sr)
    if duration_sec > max_duration_sec:
        raise ValueError(
            f"Audio duration ({duration_sec:.1f}s) exceeds maximum allowed limit ({max_duration_sec:.1f}s)."
        )

    # Peak normalization
    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y_norm = y / peak
    else:
        y_norm = y.copy()

    # Pad or center-crop to TARGET_SAMPLES (4.0 seconds = 64,000 samples) for tensor batching
    if len(y_norm) < TARGET_SAMPLES:
        repeats = int(np.ceil(TARGET_SAMPLES / max(1, len(y_norm))))
        y_fixed = np.tile(y_norm, repeats)[:TARGET_SAMPLES]
    elif len(y_norm) > TARGET_SAMPLES:
        start = (len(y_norm) - TARGET_SAMPLES) // 2
        y_fixed = y_norm[start : start + TARGET_SAMPLES]
    else:
        y_fixed = y_norm

    rms_energy = float(np.sqrt(np.mean(y_norm**2)))
    metadata = {
        "sample_rate": target_sr,
        "original_duration_sec": round(duration_sec, 2),
        "analyzed_window_sec": TARGET_DURATION_SEC,
        "num_samples": int(len(y)),
        "rms_energy": round(rms_energy, 4),
        "peak_amplitude": round(peak, 4),
    }
    return y_fixed.astype(np.float32), metadata


def extract_audio_features(
    y: np.ndarray,
    sr: int = TARGET_SR,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Extract:
      1. Normalized Log-Mel Spectrogram of shape (1, N_MELS, TIME_STEPS)
      2. 10-dimensional acoustic spoofing feature vector
      3. Named dictionary of interpretable acoustic metrics
    """
    # 1. Log-Mel Spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmax=sr // 2,
    )
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)
    # Ensure exact time dimension TIME_STEPS
    if log_mel.shape[1] < TIME_STEPS:
        pad_w = TIME_STEPS - log_mel.shape[1]
        log_mel = np.pad(log_mel, ((0, 0), (0, pad_w)), mode="edge")
    else:
        log_mel = log_mel[:, :TIME_STEPS]

    # Normalize log_mel from [-80, 0] dB to [0, 1]
    log_mel_norm = np.clip((log_mel + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)

    # 2. MFCCs (20 coefficients) & Delta MFCCs
    mfccs = librosa.feature.mfcc(S=librosa.power_to_db(mel_spec), sr=sr, n_mfcc=N_MFCC)
    mfcc_delta = librosa.feature.delta(mfccs)

    # 3. Acoustic Spoofing Indicators (ASVspoof physical cues)
    # a) Spectral Flatness (neural vocoders / Griffin-Lim / phase artifacts)
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=N_FFT, hop_length=HOP_LENGTH)[0]
    flatness_mean = float(np.mean(flatness))
    flatness_std = float(np.std(flatness))

    # b) Spectral Centroid & Roll-off
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)[0]
    centroid_norm = float(np.mean(centroid) / (sr * 0.5))
    centroid_var = float(np.std(centroid) / (sr * 0.5))

    # c) High-Frequency Vocoder Cutoff / Oversmoothing Ratio (above 5.5 kHz vs below 3 kHz)
    low_band_energy = float(np.mean(mel_spec[:36, :]) + 1e-7)
    high_band_energy = float(np.mean(mel_spec[48:, :]) + 1e-7)
    hf_energy_ratio = float(np.clip(high_band_energy / low_band_energy, 0.0, 2.0))

    # d) Temporal Envelope Modulation Variance (natural speech has syllabic pauses; synthetic buzz or over-regular TTS has low/abnormal modulation)
    rms_frames = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    envelope_cv = float(np.std(rms_frames) / (np.mean(rms_frames) + 1e-6))

    # e) MFCC Temporal Smoothness (TTS / VC often over-smooths higher-order MFCC trajectories)
    high_mfcc_temp_std = float(np.mean(np.std(mfccs[6:, :], axis=1)))
    mfcc_delta_energy = float(np.mean(np.abs(mfcc_delta[4:, :])))

    # f) Zero-Crossing Rate stability
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    zcr_mean = float(np.mean(zcr))
    zcr_std = float(np.std(zcr))

    acoustic_vec = np.array(
        [
            flatness_mean * 10.0,
            flatness_std * 10.0,
            centroid_norm,
            centroid_var,
            hf_energy_ratio,
            envelope_cv,
            high_mfcc_temp_std / 15.0,
            mfcc_delta_energy / 5.0,
            zcr_mean * 5.0,
            zcr_std * 5.0,
        ],
        dtype=np.float32,
    )

    named_metrics = {
        "spectral_flatness_mean": round(flatness_mean, 5),
        "spectral_flatness_std": round(flatness_std, 5),
        "spectral_centroid_hz": round(float(np.mean(centroid)), 1),
        "spectral_centroid_std_hz": round(float(np.std(centroid)), 1),
        "hf_vocoder_energy_ratio": round(hf_energy_ratio, 4),
        "syllabic_envelope_cv": round(envelope_cv, 4),
        "high_mfcc_temporal_std": round(high_mfcc_temp_std, 4),
        "mfcc_delta_flux": round(mfcc_delta_energy, 4),
        "zcr_mean": round(zcr_mean, 4),
        "zcr_std": round(zcr_std, 4),
    }

    return log_mel_norm[np.newaxis, :, :], acoustic_vec, named_metrics


def render_spectrogram_base64(log_mel_2d: np.ndarray) -> str:
    """
    Render a 2D Log-Mel Spectrogram (values in [0, 1]) into a sleek cybersecurity
    viridis/magma colorized image encoded as Base64 PNG for the UI.
    """
    # Flip vertically so low frequencies are at the bottom
    flipped = np.flipud(log_mel_2d)
    uint8_map = np.clip(flipped * 255.0, 0, 255).astype(np.uint8)
    resized = cv2.resize(uint8_map, (560, 200), interpolation=cv2.INTER_CUBIC)
    color_bgr = cv2.applyColorMap(resized, cv2.COLORMAP_INFERNO)
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

    pil_img = Image.fromarray(color_rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class ASVspoofAudioDataset(Dataset):
    """
    PyTorch Dataset for loading real (`bonafide` / `real`) and synthetic (`spoof` / `fake`)
    audio recordings from ASVspoof or the local calibration dataset structure:
      root_dir/
        {split}/
          real/*.wav
          fake/*.wav
    """

    def __init__(self, split_dir: Path):
        self.split_dir = Path(split_dir)
        self.samples: List[Tuple[Path, int]] = []
        self._cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        for label_name, label_idx in [("real", 0), ("fake", 1)]:
            class_dir = self.split_dir / label_name
            if class_dir.exists():
                for ext in ("*.wav", "*.mp3", "*.flac", "*.ogg"):
                    for audio_path in sorted(class_dir.glob(ext)):
                        self.samples.append((audio_path, label_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if idx not in self._cache:
            audio_path, label = self.samples[idx]
            y, _ = load_and_standardize_audio(audio_path)
            log_mel_tensor_np, acoustic_vec, _ = extract_audio_features(y)

            mel_t = torch.from_numpy(log_mel_tensor_np).float()
            acoustic_t = torch.from_numpy(acoustic_vec).float()
            label_t = torch.tensor(float(label), dtype=torch.float32)
            self._cache[idx] = (mel_t, acoustic_t, label_t)
        return self._cache[idx]

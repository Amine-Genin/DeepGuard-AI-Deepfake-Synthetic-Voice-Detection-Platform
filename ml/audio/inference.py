"""
Audio Synthetic Voice Inference Engine for DeepGuard AI.
Enforces strict separation between:
  1. Production / Real Inference Mode (requires trained checkpoint `models/audio/best_model.pth`;
     raises ModelNotTrainedError if weights are missing).
  2. Development Mode (runs real Librosa 16 kHz resampling, Log-Mel Spectrogram & MFCC extraction,
     and returns a clearly labeled `SIMULATED (DEV MODE)` prediction for UI/integration testing).
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import torch

from ml.audio.model import ModelNotTrainedError, validate_and_load_audio_checkpoint
from ml.audio.preprocessing import (
    extract_audio_features,
    load_and_standardize_audio,
    render_spectrogram_base64,
)


class AudioDeepfakeDetector:
    """
    Model loader and inference engine for Synthetic Voice Detection.
    """

    def __init__(
        self,
        checkpoint_path: Path = Path("models/audio/best_model.pth"),
        architecture: str = "speccnn_2d",
        device_str: str = "auto",
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.architecture = architecture
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device_str == "auto"
            else torch.device(device_str)
        )
        self.model: Optional[torch.nn.Module] = None
        self.checkpoint_meta: Dict[str, Any] = {}
        self.is_trained: bool = False
        self.load_error: Optional[str] = None
        self.reload_checkpoint()

    def reload_checkpoint(self) -> bool:
        if not self.checkpoint_path.exists():
            self.model = None
            self.is_trained = False
            self.load_error = (
                f"Checkpoint not found at {self.checkpoint_path.as_posix()} (awaiting training by Aymane)."
            )
            return False

        try:
            model, ckpt = validate_and_load_audio_checkpoint(
                self.checkpoint_path, default_arch=self.architecture, device=self.device
            )
            self.model = model
            self.architecture = str(ckpt.get("architecture", self.architecture))
            self.checkpoint_meta = {
                "version": ckpt.get("version", "1.0.0"),
                "epoch": ckpt.get("epoch"),
                "val_acc": ckpt.get("val_acc"),
                "val_loss": ckpt.get("val_loss"),
            }
            self.is_trained = True
            self.load_error = None
            return True
        except Exception as exc:
            self.model = None
            self.is_trained = False
            self.load_error = f"Audio checkpoint validation failed: {str(exc)}"
            return False

    def get_status(self) -> Dict[str, Any]:
        self.reload_checkpoint()
        return {
            "modality": "audio",
            "model_name": "DeepGuard-Audio-Spoof-Classifier",
            "architecture": self.architecture,
            "trained": self.is_trained,
            "status_label": "Trained" if self.is_trained else "Not trained",
            "checkpoint_available": self.checkpoint_path.exists(),
            "checkpoint_path": self.checkpoint_path.as_posix(),
            "version": self.checkpoint_meta.get("version", "1.0.0-untrained"),
            "device": str(self.device),
            "inference_ready": self.is_trained,
            "message": (
                "Trained weights loaded and verified for production inference."
                if self.is_trained
                else self.load_error
            ),
        }

    def predict_file(
        self,
        audio_path: Path,
        low_threshold: float = 38.0,
        high_threshold: float = 62.0,
        allow_dev_mock: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.reload_checkpoint()

        if not self.is_trained and not allow_dev_mock:
            raise ModelNotTrainedError(
                f"Audio synthetic voice model is not trained yet (missing '{self.checkpoint_path.as_posix()}'). "
                "Train the model using docs/TRAINING_HANDOVER.md or enable Development Mode (Mock Inference) in Settings."
            )

        # Always execute real Librosa audio standardization and Log-Mel/MFCC extraction
        y, audio_meta = load_and_standardize_audio(audio_path)
        log_mel_np, acoustic_vec, acoustic_metrics = extract_audio_features(y)

        if self.is_trained and self.model is not None:
            mel_tensor = torch.from_numpy(log_mel_np).unsqueeze(0).float().to(self.device)
            acoustic_tensor = torch.from_numpy(acoustic_vec).unsqueeze(0).float().to(self.device)

            with torch.no_grad():
                logit = self.model(mel_tensor, acoustic_tensor)
                prob = float(torch.sigmoid(logit).item())

            suspicion_score = round(float(np.clip(prob * 100.0, 0.0, 100.0)), 2)
            inference_mode = "production_trained_model"
            model_id = f"{self.architecture}_v1"
        else:
            suspicion_score = 50.0
            inference_mode = "development_simulated"
            model_id = f"{self.architecture}_dev_simulated"

        if suspicion_score >= high_threshold:
            prediction_label = "SYNTHETIC VOICE"
            margin = (suspicion_score - high_threshold) / max(1.0, 100.0 - high_threshold)
            confidence = round(float(np.clip(60.0 + margin * 39.0, 55.0, 99.5)), 2)
        elif suspicion_score <= low_threshold:
            prediction_label = "REAL VOICE"
            margin = (low_threshold - suspicion_score) / max(1.0, low_threshold)
            confidence = round(float(np.clip(60.0 + margin * 39.0, 55.0, 99.5)), 2)
        else:
            prediction_label = "UNCERTAIN"
            confidence = 50.0

        spectrogram_b64 = render_spectrogram_base64(log_mel_np[0])
        band_means = np.mean(log_mel_np[0], axis=1)
        spectral_profile = [
            {
                "mel_band": int(b_idx + 1),
                "approx_freq_hz": int((b_idx + 1) * (8000 / 64)),
                "energy_db_norm": round(float(band_means[b_idx] * 100.0), 1),
            }
            for b_idx in range(0, 64, 2)
        ]

        findings: List[str] = []
        if not self.is_trained:
            findings.append(
                "[DEVELOPMENT MODE — SIMULATED INFERENCE] Audio model weights (models/audio/best_model.pth) are not loaded yet. Librosa 16 kHz standardization, MFCC, and Log-Mel spectrogram extraction ran normally; classification is simulated."
            )
        findings.append(
            f"Extracted 64-band Log-Mel Spectrogram and 20 MFCCs (spectral flatness={acoustic_metrics['spectral_flatness_mean']:.4f}, syllabic CV={acoustic_metrics['syllabic_envelope_cv']:.3f})."
        )

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "prediction_label": prediction_label,
            "suspicion_score": suspicion_score,
            "confidence": confidence,
            "uncertainty_threshold_low": low_threshold,
            "uncertainty_threshold_high": high_threshold,
            "processing_duration_ms": duration_ms,
            "model_id": model_id,
            "inference_mode": inference_mode,
            "is_simulated": not self.is_trained,
            "audio_metadata": audio_meta,
            "acoustic_metrics": acoustic_metrics,
            "findings": findings,
            "spectrogram_base64": spectrogram_b64,
            "spectral_profile": spectral_profile,
        }

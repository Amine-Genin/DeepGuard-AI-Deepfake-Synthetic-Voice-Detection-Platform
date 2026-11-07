"""
Real-time PyTorch Inference Engine for Synthetic Voice Detection.
Combines trained SpecCNN-2D / AudioResNet-1D models with Librosa spectral analysis
and spectrogram visualization.
"""

import time
from pathlib import Path
from typing import Dict, List, Literal, Optional
import numpy as np
import torch

from ml.audio.models import build_audio_model
from ml.audio.preprocessing import (
    extract_audio_features,
    load_and_standardize_audio,
    render_spectrogram_base64,
)


class AudioDeepfakeDetector:
    """
    Production inference engine for synthetic speech and voice spoofing detection.
    """

    def __init__(
        self,
        checkpoint_dir: Path = Path("models/checkpoints"),
        architecture: Literal["speccnn_2d", "audioresnet_1d"] = "speccnn_2d",
        device_str: str = "auto",
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.architecture: Literal["speccnn_2d", "audioresnet_1d"] = architecture
        if device_str == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_str)

        self.models: Dict[str, torch.nn.Module] = {}
        self.checkpoint_loaded: Dict[str, bool] = {}
        self._load_models()

    def _load_models(self) -> None:
        for arch in ("speccnn_2d", "audioresnet_1d"):
            model = build_audio_model(architecture=arch).to(self.device)
            ckpt_path = self.checkpoint_dir / f"{arch}_best.pt"
            if ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                model.load_state_dict(ckpt["model_state_dict"])
                self.checkpoint_loaded[arch] = True
            else:
                self.checkpoint_loaded[arch] = False
            model.eval()
            self.models[arch] = model

    def reload_checkpoints(self) -> None:
        self._load_models()

    @staticmethod
    def compute_acoustic_heuristic_score(metrics: Dict[str, float]) -> float:
        """
        Compute an interpretable acoustic spoofing anomaly score in [0, 1] from
        physical vocoder / TTS artifacts (over-smoothed MFCC trajectories, low syllabic
        modulation, abnormal high-frequency vocoder cutoff or phase flatness).
        """
        score = 0.16
        # Low temporal variation in higher-order MFCCs indicates neural TTS over-smoothing
        if metrics["high_mfcc_temporal_std"] < 4.8:
            score += min(0.32, (4.8 - metrics["high_mfcc_temporal_std"]) * 0.12)
        # Low syllabic envelope coefficient of variation indicates robotic/stationary cadence
        if metrics["syllabic_envelope_cv"] < 0.36:
            score += min(0.28, (0.36 - metrics["syllabic_envelope_cv"]) * 0.95)
        # Abnormal high-frequency vocoder ratio (either strong cutoff < 0.008 or metallic buzz > 0.35)
        if metrics["hf_vocoder_energy_ratio"] < 0.008 or metrics["hf_vocoder_energy_ratio"] > 0.32:
            score += 0.22
        if metrics["mfcc_delta_flux"] < 0.72:
            score += 0.14
        return float(np.clip(score, 0.02, 0.98))

    @staticmethod
    def build_acoustic_explanation(
        metrics: Dict[str, float],
        suspicion_score: float,
    ) -> List[str]:
        """Generate detailed acoustic explanations of detected voice characteristics."""
        explanations: List[str] = []

        if metrics["high_mfcc_temporal_std"] < 4.8:
            explanations.append(
                f"Detected over-smoothed higher-order MFCC trajectories (std={metrics['high_mfcc_temporal_std']:.2f}), a signature of neural TTS/vocoder synthesis."
            )
        else:
            explanations.append(
                f"Natural formant and MFCC micro-modulation observed across time frames (std={metrics['high_mfcc_temporal_std']:.2f})."
            )

        if metrics["syllabic_envelope_cv"] < 0.36:
            explanations.append(
                f"Low syllabic amplitude modulation variance (CV={metrics['syllabic_envelope_cv']:.2f}) suggests synthetic prosody or uniform vocoder excitation."
            )
        else:
            explanations.append(
                f"Dynamic syllabic breathing and cadence envelope (CV={metrics['syllabic_envelope_cv']:.2f}) consistent with human vocal tract production."
            )

        if metrics["hf_vocoder_energy_ratio"] < 0.008:
            explanations.append(
                f"Steep high-frequency spectral attenuation above 5.5 kHz (ratio={metrics['hf_vocoder_energy_ratio']:.4f}), typical of band-limited speech synthesis."
            )
        elif metrics["hf_vocoder_energy_ratio"] > 0.32:
            explanations.append(
                f"Elevated high-frequency harmonic buzz above 5.5 kHz (ratio={metrics['hf_vocoder_energy_ratio']:.4f}), indicative of neural vocoder phase artifacts."
            )
        else:
            explanations.append(
                f"Balanced high-to-low frequency harmonic energy distribution (ratio={metrics['hf_vocoder_energy_ratio']:.4f})."
            )

        if suspicion_score >= 62.0:
            explanations.append("Conclusion: Strong acoustic evidence of synthetic or cloned voice generation.")
        elif suspicion_score <= 38.0:
            explanations.append("Conclusion: Acoustic and spectral characteristics match authentic human speech.")
        else:
            explanations.append("Conclusion: Ambiguous spectral signature; secondary verification recommended.")

        return explanations

    def predict_file(
        self,
        audio_path: Path,
        architecture: Optional[Literal["speccnn_2d", "audioresnet_1d"]] = None,
        low_threshold: float = 38.0,
        high_threshold: float = 62.0,
    ) -> Dict[str, object]:
        """Run synthetic voice detection on an uploaded audio file."""
        t0 = time.perf_counter()
        arch = architecture or self.architecture
        if arch not in self.models:
            arch = "speccnn_2d"

        model = self.models[arch]
        has_ckpt = self.checkpoint_loaded.get(arch, False)

        # 1. Load & standardize to 16 kHz mono
        y, audio_meta = load_and_standardize_audio(audio_path)

        # 2. Extract Log-Mel Spectrogram + 10-D Acoustic Spoofing Vector
        log_mel_np, acoustic_vec, acoustic_metrics = extract_audio_features(y)

        # 3. PyTorch Forward Pass
        mel_tensor = torch.from_numpy(log_mel_np).unsqueeze(0).float().to(self.device)
        acoustic_tensor = torch.from_numpy(acoustic_vec).unsqueeze(0).float().to(self.device)

        with torch.no_grad():
            logit = model(mel_tensor, acoustic_tensor)
            nn_prob = float(torch.sigmoid(logit).item())

        heuristic_prob = self.compute_acoustic_heuristic_score(acoustic_metrics)

        if has_ckpt:
            raw_prob = 0.75 * nn_prob + 0.25 * heuristic_prob
            inference_mode = "trained_checkpoint"
        else:
            raw_prob = heuristic_prob
            inference_mode = "hybrid_forensic"

        suspicion_score = round(float(np.clip(raw_prob * 100.0, 0.0, 100.0)), 2)

        # 4. Decision logic with Uncertainty Threshold Band
        if suspicion_score >= high_threshold:
            prediction_label = "SYNTHETIC VOICE"
            margin = (suspicion_score - high_threshold) / max(1.0, 100.0 - high_threshold)
            confidence = round(float(np.clip(58.0 + margin * 41.0, 55.0, 99.5)), 2)
        elif suspicion_score <= low_threshold:
            prediction_label = "REAL VOICE"
            margin = (low_threshold - suspicion_score) / max(1.0, low_threshold)
            confidence = round(float(np.clip(58.0 + margin * 41.0, 55.0, 99.5)), 2)
        else:
            prediction_label = "UNCERTAIN"
            center = 0.5 * (low_threshold + high_threshold)
            half_band = max(1.0, 0.5 * (high_threshold - low_threshold))
            dist = abs(suspicion_score - center) / half_band
            confidence = round(float(np.clip(35.0 + dist * 20.0, 30.0, 55.0)), 2)

        # 5. Render Spectrogram Base64 + Band Energy Profile for UI Chart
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

        findings = self.build_acoustic_explanation(acoustic_metrics, suspicion_score)
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "prediction_label": prediction_label,
            "suspicion_score": suspicion_score,
            "confidence": confidence,
            "uncertainty_threshold_low": low_threshold,
            "uncertainty_threshold_high": high_threshold,
            "processing_duration_ms": duration_ms,
            "model_id": f"{arch}_v1",
            "inference_mode": inference_mode,
            "audio_metadata": audio_meta,
            "nn_raw_score": round(nn_prob * 100.0, 2),
            "acoustic_heuristic_score": round(heuristic_prob * 100.0, 2),
            "acoustic_metrics": acoustic_metrics,
            "findings": findings,
            "spectrogram_base64": spectrogram_b64,
            "spectral_profile": spectral_profile,
        }


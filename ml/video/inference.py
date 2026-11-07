"""
Video Deepfake Inference Engine for DeepGuard AI.
Checks `models/video/best_model.pth` (or `models/image/best_model.pth` frame classifier),
extracts frames with OpenCV, detects faces, and aggregates frame-level predictions.
Raises ModelNotTrainedError when weights are missing in Production Mode.
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
from PIL import Image
import torch

from ml.image.dataset import (
    detect_and_extract_face,
    encode_image_base64,
    extract_visual_forensic_features,
    get_image_transforms,
)
from ml.image.model import ModelNotTrainedError
from ml.video.model import validate_and_load_video_checkpoint
from ml.video.preprocessing import extract_video_frames


class VideoDeepfakeDetector:
    """
    Model loader and temporal frame aggregation engine for Video Deepfake Detection.
    """

    def __init__(
        self,
        checkpoint_path: Path = Path("models/video/best_model.pth"),
        fallback_image_checkpoint_path: Path = Path("models/image/best_model.pth"),
        architecture: str = "efficientnet_b0",
        device_str: str = "auto",
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.fallback_image_checkpoint_path = Path(fallback_image_checkpoint_path)
        self.architecture = architecture
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device_str == "auto"
            else torch.device(device_str)
        )
        self.transform = get_image_transforms(train=False)
        self.model: Optional[torch.nn.Module] = None
        self.checkpoint_meta: Dict[str, Any] = {}
        self.active_checkpoint_path: Optional[Path] = None
        self.is_trained: bool = False
        self.load_error: Optional[str] = None
        self.reload_checkpoint()

    def reload_checkpoint(self) -> bool:
        target_path = (
            self.checkpoint_path
            if self.checkpoint_path.exists()
            else (
                self.fallback_image_checkpoint_path
                if self.fallback_image_checkpoint_path.exists()
                else None
            )
        )
        if target_path is None:
            self.model = None
            self.is_trained = False
            self.active_checkpoint_path = None
            self.load_error = (
                f"Checkpoint not found at {self.checkpoint_path.as_posix()} (awaiting training by Aymane)."
            )
            return False

        try:
            model, ckpt = validate_and_load_video_checkpoint(
                target_path, default_arch=self.architecture, device=self.device
            )
            self.model = model
            self.architecture = str(ckpt.get("architecture", self.architecture))
            self.checkpoint_meta = {
                "version": ckpt.get("version", "1.0.0"),
                "epoch": ckpt.get("epoch"),
                "val_acc": ckpt.get("val_acc"),
            }
            self.active_checkpoint_path = target_path
            self.is_trained = True
            self.load_error = None
            return True
        except Exception as exc:
            self.model = None
            self.is_trained = False
            self.active_checkpoint_path = None
            self.load_error = f"Video checkpoint validation failed: {str(exc)}"
            return False

    def get_status(self) -> Dict[str, Any]:
        self.reload_checkpoint()
        return {
            "modality": "video",
            "model_name": "DeepGuard-Video-Temporal-Classifier",
            "architecture": self.architecture,
            "trained": self.is_trained,
            "status_label": "Trained" if self.is_trained else "Not trained",
            "checkpoint_available": self.checkpoint_path.exists(),
            "checkpoint_path": (
                self.active_checkpoint_path.as_posix()
                if self.active_checkpoint_path
                else self.checkpoint_path.as_posix()
            ),
            "version": self.checkpoint_meta.get("version", "1.0.0-untrained"),
            "device": str(self.device),
            "inference_ready": self.is_trained,
            "message": (
                f"Trained weights loaded from {self.active_checkpoint_path.as_posix()}."
                if self.is_trained and self.active_checkpoint_path
                else self.load_error
            ),
        }

    def predict_video(
        self,
        video_path: Path,
        max_frames: int = 16,
        low_threshold: float = 38.0,
        high_threshold: float = 62.0,
        allow_dev_mock: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.reload_checkpoint()

        if not self.is_trained and not allow_dev_mock:
            raise ModelNotTrainedError(
                f"Video deepfake detection model is not trained yet (missing '{self.checkpoint_path.as_posix()}'). "
                "Train the model using docs/TRAINING_HANDOVER.md or enable Development Mode (Mock Inference) in Settings."
            )

        # Always execute real OpenCV frame extraction and face localization
        frames_data, video_meta = extract_video_frames(video_path, max_frames=max_frames)

        frame_predictions: List[Dict[str, Any]] = []
        suspicious_timestamps: List[Dict[str, Any]] = []
        frame_scores: List[float] = []
        face_detected_count = 0
        keyframe_preview_b64: Optional[str] = None

        for idx, item in enumerate(frames_data):
            rgb = item["rgb"]
            face_crop, face_meta = detect_and_extract_face(rgb)
            forensic_vec, forensic_metrics = extract_visual_forensic_features(face_crop)

            if face_meta["face_detected"]:
                face_detected_count += 1

            if self.is_trained and self.model is not None:
                face_pil = Image.fromarray(face_crop)
                img_t = self.transform(face_pil).unsqueeze(0).to(self.device)
                forensic_t = torch.from_numpy(forensic_vec).float().unsqueeze(0).to(self.device)
                with torch.no_grad():
                    logit = self.model(img_t, forensic_t)
                    prob = float(torch.sigmoid(logit).item())
                score = round(float(np.clip(prob * 100.0, 0.0, 100.0)), 2)
            else:
                score = 50.0

            frame_scores.append(score)
            if idx == 0:
                keyframe_preview_b64 = encode_image_base64(rgb, max_dim=320)

            is_suspicious = score >= high_threshold
            frame_label = (
                "FAKE"
                if score >= high_threshold
                else ("REAL" if score <= low_threshold else "UNCERTAIN")
            )
            frame_predictions.append({
                "sequence_id": idx + 1,
                "frame_index": item["frame_index"],
                "timestamp_sec": item["timestamp_sec"],
                "timestamp_formatted": item["timestamp_formatted"],
                "suspicion_score": score,
                "prediction_label": frame_label,
                "confidence": 80.0 if self.is_trained else 50.0,
                "face_detected": bool(face_meta["face_detected"]),
                "boundary_seam_anomaly": forensic_metrics["boundary_seam_anomaly"],
                "ela_p95": forensic_metrics["ela_p95"],
                "is_suspicious": is_suspicious,
                "thumbnail_base64": encode_image_base64(rgb, max_dim=160) if idx < 6 else None,
            })

            if is_suspicious:
                suspicious_timestamps.append({
                    "frame_index": item["frame_index"],
                    "timestamp_sec": item["timestamp_sec"],
                    "timestamp_formatted": item["timestamp_formatted"],
                    "suspicion_score": score,
                    "reason": "Frame exceeded suspicion threshold",
                })

        scores_np = np.array(frame_scores, dtype=np.float32)
        mean_score = float(np.mean(scores_np))
        max_score = float(np.max(scores_np))
        std_score = float(np.std(scores_np))
        overall_score = round(mean_score, 2)

        if overall_score >= high_threshold:
            prediction_label = "FAKE"
            confidence = 82.0
        elif overall_score <= low_threshold:
            prediction_label = "REAL"
            confidence = 82.0
        else:
            prediction_label = "UNCERTAIN"
            confidence = 50.0

        findings: List[str] = []
        if not self.is_trained:
            findings.append(
                "[DEVELOPMENT MODE — SIMULATED INFERENCE] Video model weights (models/video/best_model.pth) are not loaded yet. OpenCV frame extraction and face localization ran normally; scores are simulated."
            )
        findings.append(
            f"Extracted {len(frames_data)} frames via OpenCV across {video_meta['duration_sec']}s ({video_meta['fps']} FPS); localized faces in {face_detected_count}/{len(frames_data)} frames."
        )

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "prediction_label": prediction_label,
            "suspicion_score": overall_score,
            "confidence": confidence,
            "uncertainty_threshold_low": low_threshold,
            "uncertainty_threshold_high": high_threshold,
            "processing_duration_ms": duration_ms,
            "model_id": (
                f"{self.architecture}_video_v1"
                if self.is_trained
                else f"{self.architecture}_video_dev_simulated"
            ),
            "inference_mode": "production_trained_model" if self.is_trained else "development_simulated",
            "is_simulated": not self.is_trained,
            "video_metadata": video_meta,
            "analyzed_frames_count": len(frames_data),
            "faces_detected_count": face_detected_count,
            "suspicious_frames_count": len(suspicious_timestamps),
            "temporal_metrics": {
                "mean_frame_score": round(mean_score, 2),
                "max_frame_score": round(max_score, 2),
                "score_std_dev": round(std_score, 2),
            },
            "frame_predictions": frame_predictions,
            "suspicious_timestamps": suspicious_timestamps,
            "findings": findings,
            "keyframe_preview_base64": keyframe_preview_b64,
        }

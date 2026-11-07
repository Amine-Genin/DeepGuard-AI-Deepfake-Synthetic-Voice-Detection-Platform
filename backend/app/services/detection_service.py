"""
Unified ML Detection & Model Registry Service for DeepGuard AI.
Integrates ImageDeepfakeDetector, VideoDeepfakeDetector, and AudioDeepfakeDetector.
Strictly distinguishes real PyTorch model inference from optional UI mock testing.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from sqlalchemy.orm import Session

from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.models.entities import SystemSettingRecord
from ml.audio.inference import AudioDeepfakeDetector
from ml.image.inference import ImageDeepfakeDetector
from ml.video.inference import VideoDeepfakeDetector


CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"
EVAL_METRICS_PATH = PROJECT_ROOT / "models" / "evaluation_metrics.json"


class DetectionService:
    """Singleton service holding initialized PyTorch visual, video, and audio detectors."""

    def __init__(self) -> None:
        self.image_detector = ImageDeepfakeDetector(
            checkpoint_dir=CHECKPOINT_DIR,
            architecture=settings.DEFAULT_VISUAL_MODEL,  # type: ignore[arg-type]
            device_str=settings.DEVICE,
        )
        self.video_detector = VideoDeepfakeDetector(self.image_detector)
        self.audio_detector = AudioDeepfakeDetector(
            checkpoint_dir=CHECKPOINT_DIR,
            architecture=settings.DEFAULT_AUDIO_MODEL,  # type: ignore[arg-type]
            device_str=settings.DEVICE,
        )

    def reload_models(self) -> None:
        self.image_detector.reload_checkpoints()
        self.audio_detector.reload_checkpoints()

    def get_runtime_settings(self, db: Session) -> Dict[str, Any]:
        record = db.query(SystemSettingRecord).filter(SystemSettingRecord.key == "runtime_config").first()
        default_cfg = {
            "visual_model": settings.DEFAULT_VISUAL_MODEL,
            "audio_model": settings.DEFAULT_AUDIO_MODEL,
            "uncertainty_threshold_low": settings.UNCERTAINTY_THRESHOLD_LOW,
            "uncertainty_threshold_high": settings.UNCERTAINTY_THRESHOLD_HIGH,
            "max_video_frames": settings.MAX_VIDEO_FRAMES,
            "allow_mock_inference": settings.ALLOW_MOCK_INFERENCE,
        }
        if record and isinstance(record.value_json, dict):
            default_cfg.update(record.value_json)
        return default_cfg

    def update_runtime_settings(self, db: Session, new_cfg: Dict[str, Any]) -> Dict[str, Any]:
        record = db.query(SystemSettingRecord).filter(SystemSettingRecord.key == "runtime_config").first()
        if not record:
            record = SystemSettingRecord(key="runtime_config", value_json=new_cfg)
            db.add(record)
        else:
            merged = dict(record.value_json)
            merged.update(new_cfg)
            record.value_json = merged
        db.commit()
        db.refresh(record)
        return record.value_json

    def analyze_image(
        self,
        image_path: Path,
        db: Session,
        model_override: Optional[Literal["efficientnet_b0", "resnet50"]] = None,
        use_mock: bool = False,
    ) -> Dict[str, Any]:
        cfg = self.get_runtime_settings(db)
        arch = model_override or cfg["visual_model"]
        low_th = float(cfg["uncertainty_threshold_low"])
        high_th = float(cfg["uncertainty_threshold_high"])

        if use_mock or bool(cfg.get("allow_mock_inference", False)):
            return {
                "prediction_label": "FAKE",
                "suspicion_score": 78.5,
                "confidence": 82.0,
                "uncertainty_threshold_low": low_th,
                "uncertainty_threshold_high": high_th,
                "processing_duration_ms": 12.4,
                "model_id": f"{arch}_mock",
                "inference_mode": "mock_ui_test",
                "face_detected": True,
                "num_faces": 1,
                "bbox": {"x": 32, "y": 32, "width": 160, "height": 160},
                "forensic_metrics": {"ela_mean": 0.45, "boundary_seam_anomaly": 0.72},
                "findings": ["[MOCK MODE] Simulated visual deepfake detection result for UI testing."],
            }

        self.image_detector.reload_checkpoints()
        return self.image_detector.predict_file(
            image_path=image_path,
            architecture=arch,
            low_threshold=low_th,
            high_threshold=high_th,
        )

    def analyze_video(
        self,
        video_path: Path,
        db: Session,
        model_override: Optional[Literal["efficientnet_b0", "resnet50"]] = None,
        use_mock: bool = False,
    ) -> Dict[str, Any]:
        cfg = self.get_runtime_settings(db)
        arch = model_override or cfg["visual_model"]
        low_th = float(cfg["uncertainty_threshold_low"])
        high_th = float(cfg["uncertainty_threshold_high"])
        max_frames = int(cfg["max_video_frames"])

        if use_mock or bool(cfg.get("allow_mock_inference", False)):
            return {
                "prediction_label": "FAKE",
                "suspicion_score": 74.2,
                "confidence": 79.5,
                "uncertainty_threshold_low": low_th,
                "uncertainty_threshold_high": high_th,
                "processing_duration_ms": 45.0,
                "model_id": f"{arch}_video_mock",
                "inference_mode": "mock_ui_test",
                "analyzed_frames_count": 8,
                "faces_detected_count": 8,
                "suspicious_frames_count": 5,
                "frame_predictions": [],
                "suspicious_timestamps": [],
                "findings": ["[MOCK MODE] Simulated video deepfake detection result for UI testing."],
            }

        self.image_detector.reload_checkpoints()
        return self.video_detector.predict_video(
            video_path=video_path,
            architecture=arch,
            max_frames=max_frames,
            low_threshold=low_th,
            high_threshold=high_th,
        )

    def analyze_audio(
        self,
        audio_path: Path,
        db: Session,
        model_override: Optional[Literal["speccnn_2d", "audioresnet_1d"]] = None,
        use_mock: bool = False,
    ) -> Dict[str, Any]:
        cfg = self.get_runtime_settings(db)
        arch = model_override or cfg["audio_model"]
        low_th = float(cfg["uncertainty_threshold_low"])
        high_th = float(cfg["uncertainty_threshold_high"])

        if use_mock or bool(cfg.get("allow_mock_inference", False)):
            return {
                "prediction_label": "SYNTHETIC VOICE",
                "suspicion_score": 81.0,
                "confidence": 85.0,
                "uncertainty_threshold_low": low_th,
                "uncertainty_threshold_high": high_th,
                "processing_duration_ms": 18.2,
                "model_id": f"{arch}_mock",
                "inference_mode": "mock_ui_test",
                "acoustic_metrics": {"high_mfcc_temporal_std": 3.1, "syllabic_envelope_cv": 0.21},
                "findings": ["[MOCK MODE] Simulated synthetic voice detection result for UI testing."],
            }

        self.audio_detector.reload_checkpoints()
        return self.audio_detector.predict_file(
            audio_path=audio_path,
            architecture=arch,
            low_threshold=low_th,
            high_threshold=high_th,
        )

    def get_registered_models(self, db: Session) -> List[Dict[str, Any]]:
        self.reload_models()
        cfg = self.get_runtime_settings(db)
        return [
            {
                "model_id": "efficientnet_b0_v1",
                "architecture": "efficientnet_b0",
                "name": "EfficientNet-B0 + Forensic Artifact Fusion",
                "modality": "image / video",
                "framework": "PyTorch",
                "checkpoint_available": self.image_detector.checkpoint_loaded.get("efficientnet_b0", False),
                "checkpoint_file": "models/checkpoints/efficientnet_b0_best.pt",
                "is_active": cfg["visual_model"] == "efficientnet_b0",
                "description": "Transfer-learning CNN backbone fused with 8-D ELA, DCT, and facial boundary seam features.",
            },
            {
                "model_id": "resnet50_v1",
                "architecture": "resnet50",
                "name": "ResNet50 + Forensic Artifact Fusion",
                "modality": "image / video",
                "framework": "PyTorch",
                "checkpoint_available": self.image_detector.checkpoint_loaded.get("resnet50", False),
                "checkpoint_file": "models/checkpoints/resnet50_best.pt",
                "is_active": cfg["visual_model"] == "resnet50",
                "description": "Deep residual network fused with 8-D physical image forensics branch for comparative evaluation.",
            },
            {
                "model_id": "speccnn_2d_v1",
                "architecture": "speccnn_2d",
                "name": "SpecCNN-2D (Log-Mel Spectrogram + Acoustic Fusion)",
                "modality": "audio",
                "framework": "PyTorch + Librosa",
                "checkpoint_available": self.audio_detector.checkpoint_loaded.get("speccnn_2d", False),
                "checkpoint_file": "models/checkpoints/speccnn_2d_best.pt",
                "is_active": cfg["audio_model"] == "speccnn_2d",
                "description": "2D CNN over 64-band Log-Mel spectrograms fused with 10-D ASVspoof vocoder & prosody features.",
            },
            {
                "model_id": "audioresnet_1d_v1",
                "architecture": "audioresnet_1d",
                "name": "AudioResNet-1D (Temporal Spectral ResNet)",
                "modality": "audio",
                "framework": "PyTorch + Librosa",
                "checkpoint_available": self.audio_detector.checkpoint_loaded.get("audioresnet_1d", False),
                "checkpoint_file": "models/checkpoints/audioresnet_1d_best.pt",
                "is_active": cfg["audio_model"] == "audioresnet_1d",
                "description": "1D Residual temporal convolution network over spectral trajectories fused with acoustic features.",
            },
        ]

    def get_evaluation_metrics(self) -> Dict[str, Any]:
        if EVAL_METRICS_PATH.exists():
            return json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8"))
        return {
            "generated_at": None,
            "models": [],
            "note": "No evaluation metrics generated yet. Run python -m ml.evaluation.run_full_benchmark.",
        }


detection_service = DetectionService()


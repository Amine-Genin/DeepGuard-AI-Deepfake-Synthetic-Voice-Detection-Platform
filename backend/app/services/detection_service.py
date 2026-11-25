"""
Unified ML Detection & Model Loading Service for DeepGuard AI.
Manages Image, Video, and Audio detectors, checks whether trained weights
(`models/{image,video,audio}/best_model.pth`) exist, and enforces strict separation
between Production Mode (real inference only) and Development Mode (simulated UI testing).
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session
import torch

from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.models.entities import SystemSettingRecord
from ml.audio.inference import AudioDeepfakeDetector
from ml.image.inference import ImageDeepfakeDetector
from ml.image.model import ModelNotTrainedError
from ml.video.inference import VideoDeepfakeDetector


class DetectionService:
    """Service coordinating model status checks, checkpoint loading, and modality inference."""

    def __init__(self) -> None:
        self.image_detector = ImageDeepfakeDetector(
            checkpoint_path=Path(settings.IMAGE_CHECKPOINT_PATH),
            architecture=settings.DEFAULT_VISUAL_MODEL,
            device_str=settings.DEVICE,
        )
        self.video_detector = VideoDeepfakeDetector(
            checkpoint_path=Path(settings.VIDEO_CHECKPOINT_PATH),
            fallback_image_checkpoint_path=Path(settings.IMAGE_CHECKPOINT_PATH),
            architecture=settings.DEFAULT_VISUAL_MODEL,
            device_str=settings.DEVICE,
        )
        self.audio_detector = AudioDeepfakeDetector(
            checkpoint_path=Path(settings.AUDIO_CHECKPOINT_PATH),
            architecture=settings.DEFAULT_AUDIO_MODEL,
            device_str=settings.DEVICE,
        )

    def reload_models(self) -> None:
        self.image_detector.reload_checkpoint()
        self.video_detector.reload_checkpoint()
        self.audio_detector.reload_checkpoint()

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
        model_override: Optional[str] = None,
        use_mock: bool = False,
    ) -> Dict[str, Any]:
        cfg = self.get_runtime_settings(db)
        if model_override:
            self.image_detector.architecture = model_override
            if model_override == "resnet50":
                resnet_ckpt = PROJECT_ROOT / "models" / "image_resnet50" / "best_model.pth"
                if resnet_ckpt.exists():
                    self.image_detector.checkpoint_path = resnet_ckpt
            elif model_override == "efficientnet_b0":
                self.image_detector.checkpoint_path = Path(settings.IMAGE_CHECKPOINT_PATH)
        allow_dev = use_mock or bool(cfg.get("allow_mock_inference", False))
        return self.image_detector.predict_file(
            image_path=image_path,
            low_threshold=float(cfg["uncertainty_threshold_low"]),
            high_threshold=float(cfg["uncertainty_threshold_high"]),
            allow_dev_mock=allow_dev,
        )

    def analyze_video(
        self,
        video_path: Path,
        db: Session,
        model_override: Optional[str] = None,
        use_mock: bool = False,
    ) -> Dict[str, Any]:
        cfg = self.get_runtime_settings(db)
        if model_override:
            self.video_detector.architecture = model_override
        allow_dev = use_mock or bool(cfg.get("allow_mock_inference", False))
        return self.video_detector.predict_video(
            video_path=video_path,
            max_frames=int(cfg["max_video_frames"]),
            low_threshold=float(cfg["uncertainty_threshold_low"]),
            high_threshold=float(cfg["uncertainty_threshold_high"]),
            allow_dev_mock=allow_dev,
        )

    def analyze_audio(
        self,
        audio_path: Path,
        db: Session,
        model_override: Optional[str] = None,
        use_mock: bool = False,
    ) -> Dict[str, Any]:
        cfg = self.get_runtime_settings(db)
        if model_override:
            self.audio_detector.architecture = model_override
        allow_dev = use_mock or bool(cfg.get("allow_mock_inference", False))
        return self.audio_detector.predict_file(
            audio_path=audio_path,
            low_threshold=float(cfg["uncertainty_threshold_low"]),
            high_threshold=float(cfg["uncertainty_threshold_high"]),
            allow_dev_mock=allow_dev,
        )

    def get_models_status(self, db: Session) -> Dict[str, Any]:
        """Return detailed training, checkpoint, device, and readiness status for Image, Video, and Audio models."""
        cfg = self.get_runtime_settings(db)
        img_status = self.image_detector.get_status()
        vid_status = self.video_detector.get_status()
        aud_status = self.audio_detector.get_status()

        models_list = [img_status, vid_status, aud_status]
        all_trained = all(m["trained"] for m in models_list)
        dev_mode_enabled = bool(cfg.get("allow_mock_inference", False))

        return {
            "operating_mode": "development_simulated" if dev_mode_enabled else "production_real_inference",
            "development_mode_enabled": dev_mode_enabled,
            "all_checkpoints_ready": all_trained,
            "device_available": "cuda" if torch.cuda.is_available() else "cpu",
            "cuda_available": torch.cuda.is_available(),
            "models": models_list,
            "active_settings": cfg,
        }

    def get_evaluation_metrics(self) -> Dict[str, Any]:
        """
        Load evaluation metrics strictly from actual evaluation output files produced by
        `ml/{image,video,audio}/evaluate.py`. Never fabricates or shows fake metrics.
        """
        # Primary model directories in logical order
        eval_dirs = [
            PROJECT_ROOT / "models" / "image",
            PROJECT_ROOT / "models" / "image_resnet50",
            PROJECT_ROOT / "models" / "video",
            PROJECT_ROOT / "models" / "audio",
        ]

        # Dynamically discover any other evaluated model subdirectories inside models/
        models_root = PROJECT_ROOT / "models"
        if models_root.exists():
            for child in sorted(models_root.iterdir()):
                if (
                    child.is_dir()
                    and child not in eval_dirs
                    and not child.name.endswith("_run1")
                    and not child.name.startswith(".")
                    and not child.name.startswith("audio_")
                ):
                    eval_dirs.append(child)

        eval_files = [d / "evaluation_metrics.json" for d in eval_dirs]
        loaded_models: List[Dict[str, Any]] = []
        latest_ts: Optional[str] = None

        for path in eval_files:
            if path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    loaded_models.append(data)
                    if data.get("evaluated_at"):
                        ts = str(data["evaluated_at"])
                        if latest_ts is None or ts > latest_ts:
                            latest_ts = ts
                except Exception:
                    pass

        return {
            "evaluation_ready": len(loaded_models) > 0,
            "generated_at": latest_ts,
            "models": loaded_models,
            "message": (
                f"Loaded real evaluation metrics for {len(loaded_models)} trained model(s)."
                if loaded_models
                else "No trained model evaluation reports found yet. Once Aymane trains the models and runs evaluate.py, real test-set metrics will appear here automatically."
            ),
        }


detection_service = DetectionService()

__all__ = ["DetectionService", "ModelNotTrainedError", "detection_service"]

"""
Image Deepfake Inference Engine for DeepGuard AI.
Enforces strict separation between:
  1. Production / Real Inference Mode (requires trained checkpoint `models/image/best_model.pth`;
     raises ModelNotTrainedError if weights are missing—never fabricates scores).
  2. Development Mode (runs real face detection, preprocessing, and ELA heatmap generation,
     and returns a clearly labeled `SIMULATED (DEV MODE)` prediction for UI/integration testing).
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
from PIL import Image
import torch

from ml.image.dataset import (
    detect_and_extract_face,
    encode_image_base64,
    extract_visual_forensic_features,
    generate_ela_heatmap_base64,
    get_image_transforms,
)
from ml.image.model import ModelNotTrainedError, validate_and_load_visual_checkpoint


class ImageDeepfakeDetector:
    """
    Model loader and inference engine for Image Deepfake Detection.
    """

    def __init__(
        self,
        checkpoint_path: Path = Path("models/image/best_model.pth"),
        architecture: str = "efficientnet_b0",
        device_str: str = "auto",
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.architecture = architecture
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device_str == "auto"
            else torch.device(device_str)
        )
        self.transform = get_image_transforms(train=False)
        self.model: Optional[torch.nn.Module] = None
        self.checkpoint_meta: Dict[str, Any] = {}
        self.is_trained: bool = False
        self.load_error: Optional[str] = None
        self.reload_checkpoint()

    def reload_checkpoint(self) -> bool:
        """Check whether trained weights exist at `self.checkpoint_path` and load them if present."""
        if not self.checkpoint_path.exists():
            self.model = None
            self.is_trained = False
            self.load_error = f"Checkpoint not found at {self.checkpoint_path.as_posix()} (awaiting training by Aymane)."
            return False

        try:
            model, ckpt = validate_and_load_visual_checkpoint(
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
            self.load_error = f"Checkpoint validation failed: {str(exc)}"
            return False

    def get_status(self) -> Dict[str, Any]:
        self.reload_checkpoint()
        return {
            "modality": "image",
            "model_name": "DeepGuard-Image-Classifier",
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

    @staticmethod
    def build_forensic_findings(
        face_meta: Dict[str, Any],
        metrics: Dict[str, float],
        is_dev_mode: bool,
    ) -> List[str]:
        findings: List[str] = []
        if is_dev_mode:
            findings.append(
                "[DEVELOPMENT MODE — SIMULATED INFERENCE] Trained weights (models/image/best_model.pth) are not loaded yet. Preprocessing and ELA extraction were executed normally, and classification is simulated for UI testing."
            )
        if face_meta.get("face_detected"):
            findings.append(
                f"Localized primary facial region ({face_meta['bbox']['width']}x{face_meta['bbox']['height']} px) via OpenCV Haar cascade."
            )
        else:
            findings.append("No frontal cascade match detected; extracted central portrait region.")

        findings.append(
            f"Preprocessed 8-D forensic vector: ELA mean={metrics['ela_mean']:.3f}, boundary seam ratio={metrics['boundary_seam_anomaly']:.3f}, 2D DCT HF ratio={metrics['hf_dct_ratio']:.3f}."
        )
        return findings

    def predict_rgb_array(
        self,
        rgb_image: np.ndarray,
        low_threshold: float = 38.0,
        high_threshold: float = 62.0,
        allow_dev_mock: bool = False,
        include_visualizations: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.reload_checkpoint()

        if not self.is_trained and not allow_dev_mock:
            raise ModelNotTrainedError(
                f"Image deepfake detection model is not trained yet (missing '{self.checkpoint_path.as_posix()}'). "
                "Train the model using docs/TRAINING_HANDOVER.md or enable Development Mode (Mock Inference) in Settings."
            )

        # Always execute real image preprocessing, face extraction, and ELA analysis
        face_crop, face_meta = detect_and_extract_face(rgb_image)
        forensic_vec, forensic_metrics = extract_visual_forensic_features(face_crop)

        if self.is_trained and self.model is not None:
            face_pil = Image.fromarray(face_crop)
            img_tensor = self.transform(face_pil).unsqueeze(0).to(self.device)
            forensic_tensor = torch.from_numpy(forensic_vec).float().unsqueeze(0).to(self.device)

            with torch.no_grad():
                logit = self.model(img_tensor, forensic_tensor)
                prob = float(torch.sigmoid(logit).item())

            suspicion_score = round(float(np.clip(prob * 100.0, 0.0, 100.0)), 2)
            inference_mode = "production_trained_model"
            model_id = f"{self.architecture}_v1"
        else:
            # Development Mode: clearly labeled simulated output
            suspicion_score = 50.0
            inference_mode = "development_simulated"
            model_id = f"{self.architecture}_dev_simulated"

        if suspicion_score >= high_threshold:
            prediction_label = "FAKE"
            margin = (suspicion_score - high_threshold) / max(1.0, 100.0 - high_threshold)
            confidence = round(float(np.clip(60.0 + margin * 39.0, 55.0, 99.5)), 2)
        elif suspicion_score <= low_threshold:
            prediction_label = "REAL"
            margin = (low_threshold - suspicion_score) / max(1.0, low_threshold)
            confidence = round(float(np.clip(60.0 + margin * 39.0, 55.0, 99.5)), 2)
        else:
            prediction_label = "UNCERTAIN"
            confidence = 50.0

        annotated_b64, face_crop_b64, ela_heatmap_b64 = None, None, None
        if include_visualizations:
            annotated = rgb_image.copy()
            bbox = face_meta["bbox"]
            color = (245, 158, 11) if prediction_label == "UNCERTAIN" else (
                (239, 68, 68) if prediction_label == "FAKE" else (16, 185, 129)
            )
            cv2.rectangle(
                annotated,
                (int(bbox["x"]), int(bbox["y"])),
                (int(bbox["x"] + bbox["width"]), int(bbox["y"] + bbox["height"])),
                color,
                max(2, int(min(annotated.shape[:2]) * 0.008)),
            )
            annotated_b64 = encode_image_base64(annotated, max_dim=360)
            face_crop_b64 = encode_image_base64(face_crop, max_dim=224)
            ela_heatmap_b64 = generate_ela_heatmap_base64(face_crop)

        findings = self.build_forensic_findings(
            face_meta, forensic_metrics, is_dev_mode=(not self.is_trained)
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
            "face_detected": bool(face_meta["face_detected"]),
            "num_faces": int(face_meta["num_faces"]),
            "bbox": face_meta["bbox"],
            "forensic_metrics": forensic_metrics,
            "findings": findings,
            "analyzed_image_base64": annotated_b64,
            "detected_face_base64": face_crop_b64,
            "ela_heatmap_base64": ela_heatmap_b64,
        }

    def predict_file(
        self,
        image_path: Path,
        low_threshold: float = 38.0,
        high_threshold: float = 62.0,
        allow_dev_mock: bool = False,
    ) -> Dict[str, Any]:
        pil_img = Image.open(image_path).convert("RGB")
        rgb_np = np.array(pil_img)
        h, w, _ = rgb_np.shape
        res = self.predict_rgb_array(
            rgb_np,
            low_threshold=low_threshold,
            high_threshold=high_threshold,
            allow_dev_mock=allow_dev_mock,
            include_visualizations=True,
        )
        res["resolution"] = f"{w}x{h}"
        return res

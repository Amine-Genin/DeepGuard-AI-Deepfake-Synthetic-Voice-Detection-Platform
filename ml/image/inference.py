"""
Real-time PyTorch Inference Engine for Deepfake Image Detection.
Combines trained CNN + Forensic Fusion checkpoint inference with detailed visual artifact reporting.
"""

import time
from pathlib import Path
from typing import Dict, List, Literal, Optional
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
from ml.image.models import build_visual_model


class ImageDeepfakeDetector:
    """
    Production inference engine for image deepfake detection.
    Loads trained PyTorch checkpoints (EfficientNet-B0 / ResNet50) when present,
    runs face extraction, ELA/DCT forensic analysis, and neural forward pass.
    """

    def __init__(
        self,
        checkpoint_dir: Path = Path("models/checkpoints"),
        architecture: Literal["efficientnet_b0", "resnet50"] = "efficientnet_b0",
        device_str: str = "auto",
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.architecture: Literal["efficientnet_b0", "resnet50"] = architecture
        if device_str == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_str)

        self.transform = get_image_transforms(train=False)
        self.models: Dict[str, torch.nn.Module] = {}
        self.checkpoint_loaded: Dict[str, bool] = {}
        self._load_models()

    def _load_models(self) -> None:
        for arch in ("efficientnet_b0", "resnet50"):
            model = build_visual_model(architecture=arch, pretrained=False).to(self.device)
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
        """Reload checkpoints after model training completes."""
        self._load_models()

    @staticmethod
    def compute_forensic_heuristic_score(metrics: Dict[str, float]) -> float:
        """
        Compute an interpretable forensic anomaly score in [0, 1] from physical
        image tampering cues (ELA spikes, boundary seam ratio, DCT roll-off, noise discrepancy).
        """
        score = 0.15
        # Boundary seam anomaly > 0.62 indicates strong mask edge discontinuity
        if metrics["boundary_seam_anomaly"] > 0.62:
            score += min(0.32, (metrics["boundary_seam_anomaly"] - 0.52) * 0.75)
        # Elevated ELA p95 or ELA std indicates localized recompression / splicing
        if metrics["ela_p95"] > 0.65:
            score += min(0.25, (metrics["ela_p95"] - 0.50) * 0.35)
        # Noise discrepancy between inner face and surroundings
        if metrics["noise_residual_discrepancy"] > 0.22:
            score += min(0.22, (metrics["noise_residual_discrepancy"] - 0.15) * 0.45)
        # Chromatic gradient decorrelation
        if metrics["chroma_gradient_mismatch"] > 0.12:
            score += min(0.15, metrics["chroma_gradient_mismatch"] * 0.6)
        return float(np.clip(score, 0.02, 0.98))

    @staticmethod
    def build_forensic_findings(
        face_meta: Dict[str, object],
        metrics: Dict[str, float],
        suspicion_score: float,
    ) -> List[str]:
        """Generate human-readable forensic explanations for the analysis report."""
        findings: List[str] = []
        if face_meta.get("face_detected"):
            findings.append(
                f"Detected primary facial region ({face_meta['bbox']['width']}x{face_meta['bbox']['height']} px) via cascade localization."
            )
        else:
            findings.append(
                "No frontal cascade match found; analyzed central portrait region (reduced spatial certainty)."
            )

        if metrics["boundary_seam_anomaly"] > 0.62:
            findings.append(
                f"Elevated facial perimeter gradient anomaly ({metrics['boundary_seam_anomaly']:.2f}) consistent with face-swap mask blending."
            )
        else:
            findings.append(
                f"Facial boundary transition is smooth ({metrics['boundary_seam_anomaly']:.2f}), showing no abrupt mask seam."
            )

        if metrics["ela_p95"] > 0.68:
            findings.append(
                f"Error Level Analysis (ELA) 95th percentile residual ({metrics['ela_p95']:.2f}) indicates localized compression inconsistency."
            )
        else:
            findings.append(
                f"Uniform JPEG Error Level Analysis profile (95th percentile: {metrics['ela_p95']:.2f})."
            )

        if metrics["noise_residual_discrepancy"] > 0.25:
            findings.append(
                f"High-frequency sensor noise mismatch ({metrics['noise_residual_discrepancy']:.2f}) between inner face and background."
            )

        if suspicion_score >= 62.0:
            findings.append("Overall assessment: High likelihood of AI manipulation or synthetic generation.")
        elif suspicion_score <= 38.0:
            findings.append("Overall assessment: Visual and frequency characteristics align with authentic media.")
        else:
            findings.append("Overall assessment: Borderline forensic cues; human expert verification recommended.")

        return findings

    def predict_rgb_array(
        self,
        rgb_image: np.ndarray,
        architecture: Optional[Literal["efficientnet_b0", "resnet50"]] = None,
        low_threshold: float = 38.0,
        high_threshold: float = 62.0,
        include_visualizations: bool = True,
    ) -> Dict[str, object]:
        """
        Run full deepfake detection on an RGB numpy array.
        """
        t0 = time.perf_counter()
        arch = architecture or self.architecture
        if arch not in self.models:
            arch = "efficientnet_b0"

        model = self.models[arch]
        has_ckpt = self.checkpoint_loaded.get(arch, False)

        # 1. Detect and extract face
        face_crop, face_meta = detect_and_extract_face(rgb_image)

        # 2. Extract 8-D forensic feature vector
        forensic_vec, forensic_metrics = extract_visual_forensic_features(face_crop)

        # 3. Run PyTorch Neural Forward Pass
        face_pil = Image.fromarray(face_crop)
        img_tensor = self.transform(face_pil).unsqueeze(0).to(self.device)
        forensic_tensor = torch.from_numpy(forensic_vec).float().unsqueeze(0).to(self.device)

        with torch.no_grad():
            logit = model(img_tensor, forensic_tensor)
            nn_prob = float(torch.sigmoid(logit).item())

        heuristic_prob = self.compute_forensic_heuristic_score(forensic_metrics)

        if has_ckpt:
            # Blend trained neural network prediction (75%) with physical forensic consistency (25%)
            raw_prob = 0.75 * nn_prob + 0.25 * heuristic_prob
            inference_mode = "trained_checkpoint"
        else:
            raw_prob = heuristic_prob
            inference_mode = "hybrid_forensic"

        suspicion_score = round(float(np.clip(raw_prob * 100.0, 0.0, 100.0)), 2)

        # 4. Decision logic with Uncertainty Threshold Band
        if suspicion_score >= high_threshold:
            prediction_label = "FAKE"
            # Distance above high_threshold scaled to [55%, 99%]
            margin = (suspicion_score - high_threshold) / max(1.0, (100.0 - high_threshold))
            confidence = round(float(np.clip(58.0 + margin * 41.0, 55.0, 99.5)), 2)
        elif suspicion_score <= low_threshold:
            prediction_label = "REAL"
            margin = (low_threshold - suspicion_score) / max(1.0, low_threshold)
            confidence = round(float(np.clip(58.0 + margin * 41.0, 55.0, 99.5)), 2)
        else:
            prediction_label = "UNCERTAIN"
            center = 0.5 * (low_threshold + high_threshold)
            half_band = max(1.0, 0.5 * (high_threshold - low_threshold))
            dist_from_center = abs(suspicion_score - center) / half_band
            confidence = round(float(np.clip(35.0 + dist_from_center * 20.0, 30.0, 55.0)), 2)

        # 5. Annotate analyzed image with bounding box for visual inspection
        annotated_b64 = None
        face_crop_b64 = None
        ela_heatmap_b64 = None

        if include_visualizations:
            annotated = rgb_image.copy()
            bbox = face_meta["bbox"]
            color = (239, 68, 68) if prediction_label == "FAKE" else (
                (16, 185, 129) if prediction_label == "REAL" else (245, 158, 11)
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

        findings = self.build_forensic_findings(face_meta, forensic_metrics, suspicion_score)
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
            "face_detected": bool(face_meta["face_detected"]),
            "num_faces": int(face_meta["num_faces"]),
            "bbox": face_meta["bbox"],
            "nn_raw_score": round(nn_prob * 100.0, 2),
            "forensic_heuristic_score": round(heuristic_prob * 100.0, 2),
            "forensic_metrics": forensic_metrics,
            "findings": findings,
            "analyzed_image_base64": annotated_b64,
            "detected_face_base64": face_crop_b64,
            "ela_heatmap_base64": ela_heatmap_b64,
        }

    def predict_file(
        self,
        image_path: Path,
        architecture: Optional[Literal["efficientnet_b0", "resnet50"]] = None,
        low_threshold: float = 38.0,
        high_threshold: float = 62.0,
    ) -> Dict[str, object]:
        """Run deepfake detection on an image file path."""
        pil_img = Image.open(image_path).convert("RGB")
        rgb_np = np.array(pil_img)
        h, w, _ = rgb_np.shape
        result = self.predict_rgb_array(
            rgb_np,
            architecture=architecture,
            low_threshold=low_threshold,
            high_threshold=high_threshold,
            include_visualizations=True,
        )
        result["resolution"] = f"{w}x{h}"
        return result


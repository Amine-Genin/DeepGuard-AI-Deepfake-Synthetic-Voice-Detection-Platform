"""
Video Deepfake Inference Engine.
Runs frame-by-frame facial extraction and PyTorch model inference, evaluates
temporal flicker anomalies across consecutive frames, and aggregates frame
predictions into a video-level decision with suspicious timestamps and timeline.
"""

import time
from pathlib import Path
from typing import Dict, List, Literal, Optional
import numpy as np

from ml.image.dataset import encode_image_base64
from ml.image.inference import ImageDeepfakeDetector
from ml.video.preprocessing import extract_video_frames


class VideoDeepfakeDetector:
    """
    Analyzes videos for deepfake manipulation by combining per-frame visual CNN + forensic
    inference with temporal consistency analysis.
    """

    def __init__(self, image_detector: ImageDeepfakeDetector):
        self.image_detector = image_detector

    def predict_video(
        self,
        video_path: Path,
        architecture: Optional[Literal["efficientnet_b0", "resnet50"]] = None,
        max_frames: int = 16,
        low_threshold: float = 38.0,
        high_threshold: float = 62.0,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        arch = architecture or self.image_detector.architecture

        frames_data, video_meta = extract_video_frames(video_path, max_frames=max_frames)

        frame_predictions: List[Dict[str, object]] = []
        suspicious_timestamps: List[Dict[str, object]] = []
        frame_scores: List[float] = []
        face_detected_count = 0
        keyframe_preview_b64: Optional[str] = None
        highest_suspicion_frame_b64: Optional[str] = None
        highest_score_seen = -1.0

        for idx, item in enumerate(frames_data):
            rgb = item["rgb"]
            # Include visualization for first frame and highest-scoring frame
            frame_res = self.image_detector.predict_rgb_array(
                rgb,
                architecture=arch,
                low_threshold=low_threshold,
                high_threshold=high_threshold,
                include_visualizations=(idx == 0),
            )
            score = float(frame_res["suspicion_score"])
            frame_scores.append(score)

            if frame_res["face_detected"]:
                face_detected_count += 1

            if idx == 0 and frame_res.get("analyzed_image_base64"):
                keyframe_preview_b64 = str(frame_res["analyzed_image_base64"])

            thumb_b64 = encode_image_base64(rgb, max_dim=160)
            if score > highest_score_seen:
                highest_score_seen = score
                highest_suspicion_frame_b64 = encode_image_base64(rgb, max_dim=320)

            is_suspicious = score >= high_threshold
            frame_record = {
                "sequence_id": idx + 1,
                "frame_index": item["frame_index"],
                "timestamp_sec": item["timestamp_sec"],
                "timestamp_formatted": item["timestamp_formatted"],
                "suspicion_score": score,
                "prediction_label": frame_res["prediction_label"],
                "confidence": frame_res["confidence"],
                "face_detected": frame_res["face_detected"],
                "boundary_seam_anomaly": frame_res["forensic_metrics"]["boundary_seam_anomaly"],
                "ela_p95": frame_res["forensic_metrics"]["ela_p95"],
                "is_suspicious": is_suspicious,
                "thumbnail_base64": thumb_b64 if (idx < 8 or is_suspicious) else None,
            }
            frame_predictions.append(frame_record)

            if is_suspicious:
                suspicious_timestamps.append({
                    "frame_index": item["frame_index"],
                    "timestamp_sec": item["timestamp_sec"],
                    "timestamp_formatted": item["timestamp_formatted"],
                    "suspicion_score": score,
                    "reason": (
                        "Elevated boundary blending seam & CNN activation"
                        if frame_res["forensic_metrics"]["boundary_seam_anomaly"] > 0.60
                        else "High neural deepfake activation"
                    ),
                })

        scores_np = np.array(frame_scores, dtype=np.float32)
        mean_score = float(np.mean(scores_np))
        max_score = float(np.max(scores_np))
        std_score = float(np.std(scores_np))
        # Top-quartile average captures localized manipulation bursts in videos
        top_k = max(1, int(np.ceil(len(scores_np) * 0.35)))
        top_k_mean = float(np.mean(np.sort(scores_np)[-top_k:]))

        # Temporal jitter penalty when frame-to-frame scores oscillate sharply
        diffs = np.abs(np.diff(scores_np)) if len(scores_np) > 1 else np.array([0.0])
        temporal_flicker = float(np.mean(diffs))
        flicker_boost = min(6.0, temporal_flicker * 0.25) if temporal_flicker > 8.0 else 0.0

        overall_score = round(
            float(np.clip(0.55 * mean_score + 0.45 * top_k_mean + flicker_boost, 0.0, 100.0)),
            2,
        )

        if overall_score >= high_threshold:
            prediction_label = "FAKE"
            margin = (overall_score - high_threshold) / max(1.0, 100.0 - high_threshold)
            confidence = round(float(np.clip(60.0 + margin * 39.0, 56.0, 99.5)), 2)
        elif overall_score <= low_threshold:
            prediction_label = "REAL"
            margin = (low_threshold - overall_score) / max(1.0, low_threshold)
            confidence = round(float(np.clip(60.0 + margin * 39.0, 56.0, 99.5)), 2)
        else:
            prediction_label = "UNCERTAIN"
            confidence = round(float(np.clip(50.0 - abs(overall_score - 50.0) * 0.4, 35.0, 55.0)), 2)

        findings = [
            f"Extracted and analyzed {len(frames_data)} frames across {video_meta['duration_sec']}s ({video_meta['fps']} FPS).",
            f"Faces localized in {face_detected_count}/{len(frames_data)} sampled frames.",
            f"Frame-level suspicion ranged from {float(np.min(scores_np)):.1f}% to {max_score:.1f}% (temporal flicker index: {temporal_flicker:.2f}).",
        ]
        if suspicious_timestamps:
            ts_str = ", ".join(t["timestamp_formatted"] for t in suspicious_timestamps[:5])
            findings.append(
                f"Detected {len(suspicious_timestamps)} suspicious frames above threshold ({high_threshold}%), notably at: {ts_str}."
            )
        else:
            findings.append("No individual frames exceeded the high-suspicion threshold.")

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        inference_mode = (
            "trained_checkpoint"
            if self.image_detector.checkpoint_loaded.get(arch, False)
            else "hybrid_forensic"
        )

        return {
            "prediction_label": prediction_label,
            "suspicion_score": overall_score,
            "confidence": confidence,
            "uncertainty_threshold_low": low_threshold,
            "uncertainty_threshold_high": high_threshold,
            "processing_duration_ms": duration_ms,
            "model_id": f"{arch}_video_v1",
            "inference_mode": inference_mode,
            "video_metadata": video_meta,
            "analyzed_frames_count": len(frames_data),
            "faces_detected_count": face_detected_count,
            "suspicious_frames_count": len(suspicious_timestamps),
            "temporal_metrics": {
                "mean_frame_score": round(mean_score, 2),
                "top_quartile_score": round(top_k_mean, 2),
                "max_frame_score": round(max_score, 2),
                "score_std_dev": round(std_score, 2),
                "temporal_flicker_index": round(temporal_flicker, 2),
            },
            "frame_predictions": frame_predictions,
            "suspicious_timestamps": suspicious_timestamps,
            "findings": findings,
            "keyframe_preview_base64": highest_suspicion_frame_b64 or keyframe_preview_b64,
        }


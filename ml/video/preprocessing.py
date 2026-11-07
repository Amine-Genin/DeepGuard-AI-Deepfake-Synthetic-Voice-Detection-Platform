"""
OpenCV Video Frame Extraction & Temporal Preprocessing for DeepGuard AI.
Extracts uniformly spaced frames, validates video properties, and computes
inter-frame facial luminance/color jitter (temporal flicker indicator).
"""

from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np


def extract_video_frames(
    video_path: Path,
    max_frames: int = 16,
    max_duration_sec: float = 180.0,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """
    Open a video file with OpenCV, validate readability and duration, and
    uniformly sample up to `max_frames` across the timeline.
    Returns (extracted_frames_list, video_metadata).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video stream from file: {video_path.name}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0 or fps > 240:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        duration_sec = total_frames / fps if total_frames > 0 else 0.0
        if duration_sec > max_duration_sec:
            raise ValueError(
                f"Video duration ({duration_sec:.1f}s) exceeds maximum allowed limit ({max_duration_sec:.1f}s)."
            )

        if total_frames > 0:
            num_to_sample = min(max_frames, total_frames)
            target_indices = np.linspace(0, total_frames - 1, num=num_to_sample, dtype=int).tolist()
        else:
            target_indices = list(range(max_frames))

        frames_data: List[Dict[str, object]] = []
        target_set = set(target_indices)
        max_target = max(target_indices) if target_indices else 0

        current_idx = 0
        while cap.isOpened() and current_idx <= max_target:
            ret, bgr_frame = cap.read()
            if not ret or bgr_frame is None:
                break
            if current_idx in target_set:
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                timestamp_sec = round(current_idx / fps, 2)
                frames_data.append({
                    "frame_index": int(current_idx),
                    "timestamp_sec": timestamp_sec,
                    "timestamp_formatted": f"{int(timestamp_sec // 60):02d}:{timestamp_sec % 60:05.2f}",
                    "rgb": rgb_frame,
                })
            current_idx += 1

        if len(frames_data) == 0:
            raise ValueError("No valid decodable video frames found in the uploaded file.")

        metadata = {
            "fps": round(fps, 2),
            "total_frames": int(max(total_frames, len(frames_data))),
            "analyzed_frames": len(frames_data),
            "duration_sec": round(float(frames_data[-1]["timestamp_sec"]) if duration_sec <= 0 else duration_sec, 2),
            "resolution": f"{width}x{height}",
        }
        return frames_data, metadata
    finally:
        cap.release()


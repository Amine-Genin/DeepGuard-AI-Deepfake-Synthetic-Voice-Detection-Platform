"""
Video Deepfake Model Architecture & Checkpoint Validator.
"""

from pathlib import Path
from typing import Any, Dict, Tuple
import torch

from ml.image.model import (
    DeepfakeEfficientNetB0,
    DeepfakeResNet50,
    ModelNotTrainedError,
    build_visual_model,
    validate_and_load_visual_checkpoint,
)


def validate_and_load_video_checkpoint(
    checkpoint_path: Path,
    default_arch: str = "efficientnet_b0",
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    if not checkpoint_path.exists():
        raise ModelNotTrainedError(
            f"Video deepfake model is not trained yet. Expected checkpoint at '{checkpoint_path.as_posix()}'. "
            "Please ask Aymane to train the model using docs/TRAINING_HANDOVER.md or enable Development Mode."
        )
    return validate_and_load_visual_checkpoint(checkpoint_path, default_arch=default_arch, device=device)


__all__ = [
    "DeepfakeEfficientNetB0",
    "DeepfakeResNet50",
    "ModelNotTrainedError",
    "build_visual_model",
    "validate_and_load_video_checkpoint",
]


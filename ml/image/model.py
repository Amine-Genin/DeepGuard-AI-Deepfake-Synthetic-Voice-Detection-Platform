"""
PyTorch Visual Deepfake Detection Model Definitions & Checkpoint Loader.
Supports EfficientNet-B0 and ResNet50 architectures.
"""

from pathlib import Path
from typing import Any, Dict, Tuple
import torch

from ml.image.models import (
    FORENSIC_FEATURE_DIM,
    DeepfakeEfficientNetB0,
    DeepfakeResNet50,
    build_visual_model,
)


class ModelNotTrainedError(RuntimeError):
    """Raised when real inference is requested but the trained model checkpoint is missing."""


def validate_and_load_visual_checkpoint(
    checkpoint_path: Path,
    default_arch: str = "efficientnet_b0",
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """
    Validate that `checkpoint_path` exists and contains valid state_dict weights,
    instantiate the corresponding visual architecture, and load the trained weights.
    """
    if not checkpoint_path.exists():
        raise ModelNotTrainedError(
            f"Image deepfake model is not trained yet. Expected checkpoint at '{checkpoint_path.as_posix()}'. "
            "Please ask Aymane to train the model using docs/TRAINING_HANDOVER.md or enable Development Mode."
        )

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(f"Invalid checkpoint structure in '{checkpoint_path.as_posix()}': missing 'model_state_dict'.")

    arch = str(ckpt.get("architecture", default_arch))
    model = build_visual_model(architecture=arch, pretrained=False).to(device)  # type: ignore[arg-type]
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


__all__ = [
    "FORENSIC_FEATURE_DIM",
    "DeepfakeEfficientNetB0",
    "DeepfakeResNet50",
    "ModelNotTrainedError",
    "build_visual_model",
    "validate_and_load_visual_checkpoint",
]


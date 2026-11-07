"""
Audio Spoofing Model Architectures & Checkpoint Validator.
"""

from pathlib import Path
from typing import Any, Dict, Tuple
import torch

from ml.audio.models import (
    ACOUSTIC_FEATURE_DIM,
    AudioResNet1D,
    SpecCNN2D,
    build_audio_model,
)
from ml.image.model import ModelNotTrainedError


def validate_and_load_audio_checkpoint(
    checkpoint_path: Path,
    default_arch: str = "speccnn_2d",
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    if not checkpoint_path.exists():
        raise ModelNotTrainedError(
            f"Audio synthetic voice model is not trained yet. Expected checkpoint at '{checkpoint_path.as_posix()}'. "
            "Please ask Aymane to train the model using docs/TRAINING_HANDOVER.md or enable Development Mode."
        )

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(f"Invalid checkpoint structure in '{checkpoint_path.as_posix()}': missing 'model_state_dict'.")

    arch = str(ckpt.get("architecture", default_arch))
    model = build_audio_model(architecture=arch).to(device)  # type: ignore[arg-type]
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


__all__ = [
    "ACOUSTIC_FEATURE_DIM",
    "AudioResNet1D",
    "ModelNotTrainedError",
    "SpecCNN2D",
    "build_audio_model",
    "validate_and_load_audio_checkpoint",
]


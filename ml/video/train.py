"""
Configurable Training Script for Video Deepfake Detection.
Prepared for execution by Aymane Bensaadoun (see docs/TRAINING_HANDOVER.md).

Usage:
  python ml/video/train.py --config ml/configs/video.yaml
"""

import argparse
import json
from pathlib import Path

from ml.image.train import train_visual_model_from_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DeepGuard AI Video Deepfake Model")
    parser.add_argument("--config", type=Path, default=Path("ml/configs/video.yaml"))
    args = parser.parse_args()
    summary = train_visual_model_from_config(args.config)
    summary["modality"] = "video"
    print(json.dumps(summary, indent=2))


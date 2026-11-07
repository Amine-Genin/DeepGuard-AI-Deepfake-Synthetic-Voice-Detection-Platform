"""
Evaluation Script for Video Deepfake Detection Checkpoint.
Prepared for execution by Aymane Bensaadoun after training.

Usage:
  python ml/video/evaluate.py --checkpoint models/video/best_model.pth
"""

import argparse
import json
from pathlib import Path

from ml.image.evaluate import evaluate_visual_checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DeepGuard AI Video Deepfake Checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/video/best_model.pth"))
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/processed/video"))
    parser.add_argument("--output", type=Path, default=Path("models/video/evaluation_metrics.json"))
    args = parser.parse_args()

    report = evaluate_visual_checkpoint(args.checkpoint, args.data_dir, args.output)
    report["modality"] = "video"
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


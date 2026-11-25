"""
Evaluation Script for Video Deepfake Detection Checkpoint.
Prepared for execution by Aymane Bensaadoun after training.

Usage:
  python ml/video/evaluate.py --checkpoint models/video/best_model.pth
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.image.evaluate import evaluate_visual_checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DeepGuard AI Video Deepfake Checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/video/best_model.pth"))
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/processed/video"))
    parser.add_argument("--output", type=Path, default=Path("models/video/evaluation_metrics.json"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    checkpoint = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
    data_dir = args.data_dir if args.data_dir.is_absolute() else ROOT / args.data_dir
    output = args.output if args.output.is_absolute() else ROOT / args.output

    report = evaluate_visual_checkpoint(
        checkpoint,
        data_dir,
        output,
        batch_size=args.batch_size,
        workers=args.workers,
        max_samples=args.max_samples,
    )
    report["modality"] = "video"
    report["model_id"] = f"{report.get('architecture', 'efficientnet_b0')}_video_v1"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "roc_curve"}, indent=2))
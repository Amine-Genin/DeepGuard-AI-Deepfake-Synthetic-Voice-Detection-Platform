"""
Evaluation Script for Synthetic Voice Detection Checkpoint on Held-Out Test Set.
Prepared for execution by Aymane Bensaadoun after training.

Usage:
  python ml/audio/evaluate.py --checkpoint models/audio/best_model.pth
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch
from torch.utils.data import DataLoader

from ml.audio.dataset import ASVspoofAudioDataset
from ml.audio.model import validate_and_load_audio_checkpoint


def evaluate_audio_checkpoint(
    checkpoint_path: Path,
    data_dir: Path = Path("datasets/processed/audio"),
    output_path: Path = Path("models/audio/evaluation_metrics.json"),
    batch_size: int = 16,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = validate_and_load_audio_checkpoint(checkpoint_path, device=device)
    arch = str(ckpt.get("architecture", "speccnn_2d"))

    test_dataset = ASVspoofAudioDataset(data_dir / "test")
    if len(test_dataset) == 0:
        raise RuntimeError(f"Audio test split at '{data_dir / 'test'}' is empty.")

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    all_probs, all_labels = [], []

    with torch.no_grad():
        for mel_t, acoustic_t, label_t in test_loader:
            mel_t, acoustic_t = mel_t.to(device), acoustic_t.to(device)
            logits = model(mel_t, acoustic_t)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(label_t.numpy().tolist())

    y_true = np.array(all_labels, dtype=np.int32)
    y_prob = np.array(all_probs, dtype=np.float32)
    y_pred = (y_prob >= 0.5).astype(np.int32)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    try:
        auc = float(roc_auc_score(y_true, y_prob))
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_points = [{"fpr": round(float(f), 4), "tpr": round(float(t), 4)} for f, t in zip(fpr, tpr)]
    except ValueError:
        auc = 0.5
        roc_points = [{"fpr": 0.0, "tpr": 0.0}, {"fpr": 1.0, "tpr": 1.0}]

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    metrics = {
        "model_id": f"{arch}_audio_v1",
        "architecture": arch,
        "modality": "audio",
        "checkpoint_path": str(checkpoint_path),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "test_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "roc_curve": roc_points,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DeepGuard AI Audio Spoofing Checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/audio/best_model.pth"))
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/processed/audio"))
    parser.add_argument("--output", type=Path, default=Path("models/audio/evaluation_metrics.json"))
    args = parser.parse_args()
    report = evaluate_audio_checkpoint(args.checkpoint, args.data_dir, args.output)
    print(json.dumps(report, indent=2))

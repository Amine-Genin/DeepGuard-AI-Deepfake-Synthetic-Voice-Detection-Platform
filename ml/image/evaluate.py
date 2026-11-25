"""
Évaluation rapide du modèle image sur le jeu de test.

Usage :
  python ml/image/evaluate.py --checkpoint models/image/best_model.pth
Test rapide (sous-ensemble) :
  python ml/image/evaluate.py --checkpoint models/image/best_model.pth --max-samples 2000 --output models/image/eval_quick.json
"""
import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2

cv2.setNumThreads(0)

# Charge chaque détecteur de visages une seule fois par processus
_ORIG_CASCADE = cv2.CascadeClassifier
_CASCADE_CACHE: Dict[str, Any] = {}


def _cached_cascade(*args, **kwargs):
    if len(args) == 1 and not kwargs and isinstance(args[0], str):
        if args[0] not in _CASCADE_CACHE:
            _CASCADE_CACHE[args[0]] = _ORIG_CASCADE(args[0])
        return _CASCADE_CACHE[args[0]]
    return _ORIG_CASCADE(*args, **kwargs)


cv2.CascadeClassifier = _cached_cascade

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from ml.image.dataset import DeepfakeImageDataset
from ml.image.model import validate_and_load_visual_checkpoint


def evaluate_visual_checkpoint(
    checkpoint_path: Path,
    data_dir: Path = Path("datasets/processed/image"),
    output_path: Path = Path("models/image/evaluation_metrics.json"),
    batch_size: int = 32,
    workers: int = 6,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model, ckpt = validate_and_load_visual_checkpoint(checkpoint_path, device=device)
    model.eval()
    arch = str(ckpt.get("architecture", "efficientnet_b0"))

    test_dataset = DeepfakeImageDataset(Path(data_dir) / "test", train=False)
    if len(test_dataset) == 0:
        raise RuntimeError(f"Test dataset split at '{Path(data_dir) / 'test'}' is empty.")

    if max_samples and max_samples < len(test_dataset):
        rng = random.Random(42)
        test_dataset = Subset(test_dataset, rng.sample(range(len(test_dataset)), max_samples))

    print(f"Appareil : {device} | images de test : {len(test_dataset)} | workers={workers}")

    loader_kw: Dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=False,
        persistent_workers=workers > 0,
    )
    if workers > 0:
        loader_kw["prefetch_factor"] = 4
    test_loader = DataLoader(test_dataset, **loader_kw)

    all_probs, all_labels = [], []
    with torch.no_grad():
        for img_t, forensic_t, label_t in tqdm(test_loader, desc="Évaluation", dynamic_ncols=True):
            img_t = img_t.to(device, non_blocking=True)
            forensic_t = forensic_t.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(img_t, forensic_t)
            probs = torch.sigmoid(logits.float()).cpu().numpy()
            all_probs.extend(np.atleast_1d(probs).tolist())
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
        "model_id": f"{arch}_image_v1",
        "architecture": arch,
        "modality": "image",
        "checkpoint_path": str(checkpoint_path),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "test_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "roc_curve": roc_points,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DeepGuard AI Image Deepfake Checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/image/best_model.pth"))
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/processed/image"))
    parser.add_argument("--output", type=Path, default=Path("models/image/evaluation_metrics.json"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()
    report = evaluate_visual_checkpoint(
        args.checkpoint, args.data_dir, args.output,
        batch_size=args.batch_size, workers=args.workers, max_samples=args.max_samples,
    )
    print(json.dumps(report, indent=2))
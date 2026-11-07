"""
Evaluation script for Visual Deepfake Detection models on held-out test set.
Computes Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix.
"""

from pathlib import Path
from typing import Dict, Literal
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

from ml.image.dataset import DeepfakeImageDataset
from ml.image.models import build_visual_model


def evaluate_visual_model(
    data_dir: Path,
    checkpoint_path: Path,
    architecture: Literal["efficientnet_b0", "resnet50"] = "efficientnet_b0",
    batch_size: int = 16,
    device_str: str = "auto",
) -> Dict[str, object]:
    """Evaluate a trained visual deepfake detection checkpoint on the test split."""
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    test_dataset = DeepfakeImageDataset(data_dir / "test", train=False)
    if len(test_dataset) == 0:
        raise RuntimeError(f"Test split at {data_dir / 'test'} is empty.")

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    model = build_visual_model(architecture=architecture, pretrained=False).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for img_t, forensic_t, label_t in test_loader:
            img_t = img_t.to(device)
            forensic_t = forensic_t.to(device)
            logits = model(img_t, forensic_t)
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
        roc_points = [
            {"fpr": round(float(f), 4), "tpr": round(float(t), 4)}
            for f, t in zip(fpr, tpr)
        ]
    except ValueError:
        auc = 0.5
        roc_points = [{"fpr": 0.0, "tpr": 0.0}, {"fpr": 1.0, "tpr": 1.0}]

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    return {
        "model_id": f"{architecture}_v1",
        "architecture": architecture,
        "modality": "image",
        "test_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "roc_curve": roc_points,
    }


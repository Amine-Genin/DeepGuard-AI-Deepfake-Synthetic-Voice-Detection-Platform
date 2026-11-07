"""
Training pipeline for Visual Deepfake Detection models (EfficientNet-B0 & ResNet50).
Supports FaceForensics++, DFDC, and local calibration datasets.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Literal
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.image.dataset import DeepfakeImageDataset
from ml.image.models import build_visual_model


def train_visual_model(
    data_dir: Path,
    checkpoint_dir: Path,
    architecture: Literal["efficientnet_b0", "resnet50"] = "efficientnet_b0",
    epochs: int = 10,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    pretrained: bool = False,
    device_str: str = "auto",
) -> Dict[str, object]:
    """Train a visual deepfake detection model and save the best checkpoint."""
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    train_dataset = DeepfakeImageDataset(data_dir / "train", train=True)
    val_dataset = DeepfakeImageDataset(data_dir / "val", train=False)

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise RuntimeError(
            f"Dataset splits at {data_dir} are empty. Run scripts/prepare_datasets.py first."
        )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = build_visual_model(architecture=architecture, pretrained=pretrained).to(device)
    # On CPU, freeze early convolutional stages to accelerate transfer/head training while training top layers + forensic fusion head
    if device.type == "cpu":
        for name, param in model.backbone.named_parameters():
            if not any(k in name for k in ("features.7", "features.8", "layer4")):
                param.requires_grad = False

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate * 2.5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / f"{architecture}_best.pt"

    best_val_loss = float("inf")
    best_val_acc = 0.0
    history = []
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for img_t, forensic_t, label_t in train_loader:
            img_t = img_t.to(device)
            forensic_t = forensic_t.to(device)
            label_t = label_t.to(device)

            optimizer.zero_grad()
            logits = model(img_t, forensic_t)
            loss = criterion(logits, label_t)
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.item()) * img_t.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            train_correct += int((preds == label_t).sum().item())
            train_total += img_t.size(0)

        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for img_t, forensic_t, label_t in val_loader:
                img_t = img_t.to(device)
                forensic_t = forensic_t.to(device)
                label_t = label_t.to(device)

                logits = model(img_t, forensic_t)
                loss = criterion(logits, label_t)
                val_loss_sum += float(loss.item()) * img_t.size(0)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                val_correct += int((preds == label_t).sum().item())
                val_total += img_t.size(0)

        train_loss = train_loss_sum / max(1, train_total)
        train_acc = train_correct / max(1, train_total)
        val_loss = val_loss_sum / max(1, val_total)
        val_acc = val_correct / max(1, val_total)

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
        })

        if val_loss <= best_val_loss or val_acc >= best_val_acc:
            best_val_loss = min(best_val_loss, val_loss)
            best_val_acc = max(best_val_acc, val_acc)
            torch.save(
                {
                    "architecture": architecture,
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": round(val_loss, 4),
                    "val_acc": round(val_acc, 4),
                    "train_samples": len(train_dataset),
                    "val_samples": len(val_dataset),
                },
                ckpt_path,
            )

    duration_sec = round(time.perf_counter() - start_time, 2)
    return {
        "architecture": architecture,
        "checkpoint_path": str(ckpt_path),
        "best_val_loss": round(best_val_loss, 4),
        "best_val_acc": round(best_val_acc, 4),
        "training_duration_sec": duration_sec,
        "history": history,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DeepGuard AI Visual Deepfake Classifier")
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/processed/image"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("models/checkpoints"))
    parser.add_argument("--arch", type=str, default="efficientnet_b0", choices=["efficientnet_b0", "resnet50"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    summary = train_visual_model(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        architecture=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )
    print(json.dumps(summary, indent=2))

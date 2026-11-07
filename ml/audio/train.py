"""
Configurable Training Script for Synthetic Voice Detection (SpecCNN-2D / AudioResNet-1D).
Prepared for execution by Aymane Bensaadoun (see docs/TRAINING_HANDOVER.md).

Usage:
  python ml/audio/train.py --config ml/configs/audio.yaml
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from ml.audio.dataset import ASVspoofAudioDataset
from ml.audio.model import build_audio_model
from ml.image.train import load_yaml_config, set_reproducible_seed


def train_audio_model_from_config(config_path: Path) -> Dict[str, Any]:
    cfg = load_yaml_config(config_path)
    train_cfg = cfg.get("training", {})

    seed = int(train_cfg.get("seed", 42))
    set_reproducible_seed(seed)

    architecture = str(cfg.get("architecture", "speccnn_2d"))
    data_dir = Path(cfg.get("dataset_dir", "datasets/processed/audio"))
    output_dir = Path(cfg.get("output_dir", "models/audio"))
    ckpt_path = Path(cfg.get("checkpoint_path", output_dir / "best_model.pth"))

    epochs = int(train_cfg.get("epochs", 15))
    batch_size = int(train_cfg.get("batch_size", 16))
    learning_rate = float(train_cfg.get("learning_rate", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    device_str = str(train_cfg.get("device", "auto"))

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_str == "auto"
        else torch.device(device_str)
    )

    train_dataset = ASVspoofAudioDataset(data_dir / "train")
    val_dataset = ASVspoofAudioDataset(data_dir / "val")

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise RuntimeError(
            f"Audio dataset splits at '{data_dir}' are empty. Run 'python scripts/prepare_datasets.py --modality audio' first."
        )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = build_audio_model(architecture=architecture).to(device)  # type: ignore[arg-type]
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    history = []
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum, train_correct, train_total = 0.0, 0, 0

        for mel_t, acoustic_t, label_t in train_loader:
            mel_t, acoustic_t, label_t = mel_t.to(device), acoustic_t.to(device), label_t.to(device)
            optimizer.zero_grad()
            logits = model(mel_t, acoustic_t)
            loss = criterion(logits, label_t)
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.item()) * mel_t.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            train_correct += int((preds == label_t).sum().item())
            train_total += mel_t.size(0)

        scheduler.step()

        model.eval()
        val_loss_sum, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for mel_t, acoustic_t, label_t in val_loader:
                mel_t, acoustic_t, label_t = mel_t.to(device), acoustic_t.to(device), label_t.to(device)
                logits = model(mel_t, acoustic_t)
                loss = criterion(logits, label_t)
                val_loss_sum += float(loss.item()) * mel_t.size(0)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                val_correct += int((preds == label_t).sum().item())
                val_total += mel_t.size(0)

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
                    "modality": "audio",
                    "architecture": architecture,
                    "version": str(cfg.get("version", "1.0.0")),
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": round(val_loss, 4),
                    "val_acc": round(val_acc, 4),
                    "config": cfg,
                },
                ckpt_path,
            )

    summary = {
        "modality": "audio",
        "architecture": architecture,
        "checkpoint_path": str(ckpt_path),
        "best_val_loss": round(best_val_loss, 4),
        "best_val_acc": round(best_val_acc, 4),
        "training_duration_sec": round(time.perf_counter() - start_time, 2),
        "device": str(device),
        "history": history,
    }

    (output_dir / "training_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DeepGuard AI Audio Spoofing Model")
    parser.add_argument("--config", type=Path, default=Path("ml/configs/audio.yaml"))
    args = parser.parse_args()
    result = train_audio_model_from_config(args.config)
    print(json.dumps(result, indent=2))

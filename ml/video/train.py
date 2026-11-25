"""
Entraînement image/vidéo (EfficientNet-B0 / ResNet50) - version rapide avec affichage.

Usage :
  python ml/image/train.py --config ml/configs/image.yaml
  python ml/image/train.py --config ml/configs/video.yaml
Test rapide :
  python ml/image/train.py --config ml/configs/image.yaml --epochs 1 --max-train 2000 --max-val 500
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2

cv2.setNumThreads(0)

# Charge chaque détecteur de visages une seule fois par processus
# (au lieu de le recharger pour chaque image).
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
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from ml.image.dataset import DeepfakeImageDataset
from ml.image.model import build_visual_model


def set_reproducible_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml_config(config_path: Path) -> Dict[str, Any]:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def make_subset(dataset, max_items: Optional[int], seed: int):
    if max_items and max_items < len(dataset):
        rng = random.Random(seed)
        return Subset(dataset, rng.sample(range(len(dataset)), max_items))
    return dataset


def run_epoch(model, loader, criterion, device, desc, optimizer=None, scaler=None, use_amp=False):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, total = 0.0, 0, 0
    bar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    with torch.set_grad_enabled(training):
        for img, forensic, label in bar:
            img = img.to(device, non_blocking=True)
            forensic = forensic.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(img, forensic)
                loss = criterion(logits.float(), label)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            n = img.size(0)
            loss_sum += float(loss.item()) * n
            preds = (torch.sigmoid(logits.float()) >= 0.5).float()
            correct += int((preds == label).sum().item())
            total += n
            bar.set_postfix(loss=f"{loss_sum / total:.4f}", acc=f"{correct / total:.4f}")
    return loss_sum / max(1, total), correct / max(1, total)


def train_visual_model_from_config(
    config_path: Path,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    workers: int = 6,
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    patience: int = 3,
) -> Dict[str, Any]:
    cfg = load_yaml_config(config_path)
    tcfg = cfg.get("training", {})

    seed = int(tcfg.get("seed", 42))
    set_reproducible_seed(seed)

    modality = str(cfg.get("modality", "image"))
    architecture = str(cfg.get("architecture", "efficientnet_b0"))
    data_dir = Path(cfg.get("dataset_dir", "datasets/processed/image"))
    output_dir = Path(cfg.get("output_dir", "models/image"))
    ckpt_path = Path(cfg.get("checkpoint_path", output_dir / "best_model.pth"))

    epochs = epochs or int(tcfg.get("epochs", 15))
    batch_size = batch_size or int(tcfg.get("batch_size", 16))
    lr = float(tcfg.get("learning_rate", 5e-4))
    wd = float(tcfg.get("weight_decay", 1e-4))
    pretrained = bool(tcfg.get("pretrained_backbone", True))
    device_str = str(tcfg.get("device", "auto"))

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_str == "auto"
        else torch.device(device_str)
    )
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True

    print(f"Modalité : {modality} | appareil : {device}" + (f" ({torch.cuda.get_device_name(0)})" if use_amp else ""))
    print(f"Architecture : {architecture} | epochs={epochs} | batch={batch_size} | workers={workers}")

    train_ds = make_subset(DeepfakeImageDataset(data_dir / "train", train=True), max_train, seed)
    val_ds = make_subset(DeepfakeImageDataset(data_dir / "val", train=False), max_val, seed)

    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"Les dossiers train/val de '{data_dir}' sont vides.")
    print(f"Images : train={len(train_ds)} | val={len(val_ds)}")

    loader_kw: Dict[str, Any] = dict(
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=False,
        persistent_workers=workers > 0,
    )
    if workers > 0:
        loader_kw["prefetch_factor"] = 4
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    model = build_visual_model(architecture=architecture, pretrained=pretrained).to(device)  # type: ignore[arg-type]
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss, best_val_acc, bad_epochs = float("inf"), 0.0, 0
    history = []
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        tr_loss, tr_acc = run_epoch(
            model, train_loader, criterion, device,
            f"Epoch {epoch}/{epochs} [train]", optimizer, scaler, use_amp,
        )
        va_loss, va_acc = run_epoch(
            model, val_loader, criterion, device,
            f"Epoch {epoch}/{epochs} [val]  ", use_amp=use_amp,
        )
        scheduler.step()

        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc, 4),
            "val_loss": round(va_loss, 4),
            "val_acc": round(va_acc, 4),
        })

        saved = ""
        if va_loss < best_val_loss:
            best_val_loss, best_val_acc, bad_epochs = va_loss, va_acc, 0
            torch.save(
                {
                    "modality": modality,
                    "architecture": architecture,
                    "version": str(cfg.get("version", "1.0.0")),
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": round(va_loss, 4),
                    "val_acc": round(va_acc, 4),
                    "config": cfg,
                },
                ckpt_path,
            )
            saved = " -> modèle sauvegardé"
        else:
            bad_epochs += 1

        dt = time.perf_counter() - t0
        eta = dt * (epochs - epoch)
        print(
            f"Epoch {epoch}/{epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.4f} | {dt / 60:.1f} min | "
            f"reste ~{eta / 60:.1f} min{saved}"
        )

        if bad_epochs >= patience:
            print(f"Arrêt anticipé : pas d'amélioration depuis {patience} epochs.")
            break

    summary = {
        "modality": modality,
        "architecture": architecture,
        "checkpoint_path": str(ckpt_path),
        "best_val_loss": round(best_val_loss, 4),
        "best_val_acc": round(best_val_acc, 4),
        "training_duration_sec": round(time.perf_counter() - start, 2),
        "device": str(device),
        "history": history,
    }
    (output_dir / "training_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(
        f"\nTerminé en {summary['training_duration_sec'] / 60:.1f} min | "
        f"meilleure val_acc = {best_val_acc:.4f} | modèle : {ckpt_path}"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement du modèle image/vidéo DeepGuard AI")
    parser.add_argument("--config", type=Path, default=Path("ml/configs/image.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args()
    train_visual_model_from_config(
        args.config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        workers=args.workers,
        max_train=args.max_train,
        max_val=args.max_val,
        patience=args.patience,
    )
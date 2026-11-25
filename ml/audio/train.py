"""
Entraînement audio (SpecCNN-2D / AudioResNet-1D) - version rapide avec affichage.

Usage :
  python ml/audio/train.py --config ml/configs/audio.yaml
Test rapide :
  python ml/audio/train.py --config ml/configs/audio.yaml --epochs 1 --max-train 1000 --max-val 300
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

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from ml.audio.dataset import ASVspoofAudioDataset
from ml.audio.model import build_audio_model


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


def apply_audio_augment(mel: torch.Tensor, acoustic: torch.Tensor) -> torch.Tensor:
    """SpecAugment, variation de gain, bruit léger (entraînement uniquement)."""
    B, C, F, T = mel.shape
    gain = 1.0 + (torch.rand(B, 1, 1, 1, device=mel.device) - 0.5) * 0.2
    mel = mel * gain + torch.randn_like(mel) * 0.01
    for b in range(B):
        f_len = torch.randint(0, 9, (1,)).item()
        if f_len > 0 and F > f_len:
            f0 = torch.randint(0, F - f_len, (1,)).item()
            mel[b, :, f0 : f0 + f_len, :] = 0.0
        t_len = torch.randint(0, 25, (1,)).item()
        if t_len > 0 and T > t_len:
            t0 = torch.randint(0, T - t_len, (1,)).item()
            mel[b, :, :, t0 : t0 + t_len] = 0.0
    return mel


def run_epoch(
    model,
    loader,
    criterion,
    device,
    desc,
    optimizer=None,
    scaler=None,
    use_amp=False,
    augment=False,
    smooth=0.0,
):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, total = 0.0, 0, 0
    bar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    with torch.set_grad_enabled(training):
        for mel, acoustic, label in bar:
            mel = mel.to(device, non_blocking=True)
            acoustic = acoustic.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            if training and augment:
                mel = apply_audio_augment(mel, acoustic)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(mel, acoustic)
            target = label * (1.0 - smooth) + 0.5 * smooth if (training and smooth > 0.0) else label
            loss = criterion(logits.float(), target)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            n = mel.size(0)
            loss_sum += float(loss.item()) * n
            preds = (torch.sigmoid(logits.float()) >= 0.5).float()
            correct += int((preds == label).sum().item())
            total += n
            bar.set_postfix(loss=f"{loss_sum / total:.4f}", acc=f"{correct / total:.4f}")
    return loss_sum / max(1, total), correct / max(1, total)


def train_audio_model_from_config(
    config_path: Path,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    wd: Optional[float] = None,
    augment: bool = False,
    smooth: float = 0.0,
    out_dir: Optional[Path] = None,
    arch: Optional[str] = None,
    workers: int = 6,
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    patience: int = 10,
) -> Dict[str, Any]:
    cfg = load_yaml_config(config_path)
    tcfg = cfg.get("training", {})

    seed = int(tcfg.get("seed", 42))
    set_reproducible_seed(seed)

    architecture = arch or str(cfg.get("architecture", "speccnn_2d"))
    data_dir = Path(cfg.get("dataset_dir", "datasets/processed/audio"))
    output_dir = Path(out_dir) if out_dir else Path(cfg.get("output_dir", "models/audio"))
    ckpt_path = output_dir / "best_model.pth" if out_dir else Path(cfg.get("checkpoint_path", output_dir / "best_model.pth"))

    epochs = epochs or int(tcfg.get("epochs", 15))
    batch_size = batch_size or int(tcfg.get("batch_size", 16))
    lr = lr or float(tcfg.get("learning_rate", 1e-3))
    wd = wd or float(tcfg.get("weight_decay", 1e-4))
    device_str = str(tcfg.get("device", "auto"))

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_str == "auto"
        else torch.device(device_str)
    )
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True

    print(f"Appareil : {device}" + (f" ({torch.cuda.get_device_name(0)})" if use_amp else ""))
    print(f"Architecture : {architecture} | epochs={epochs} | batch={batch_size} | lr={lr} | wd={wd} | augment={augment} | smooth={smooth}")

    train_ds = make_subset(ASVspoofAudioDataset(data_dir / "train"), max_train, seed)
    val_ds = make_subset(ASVspoofAudioDataset(data_dir / "val"), max_val, seed)

    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"Les dossiers train/val de '{data_dir}' sont vides.")
    print(f"Clips audio : train={len(train_ds)} | val={len(val_ds)}")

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

    model = build_audio_model(architecture=architecture).to(device)  # type: ignore[arg-type]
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
            augment=augment, smooth=smooth,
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
                    "modality": "audio",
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
        "modality": "audio",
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
    parser = argparse.ArgumentParser(description="Entraînement du modèle audio DeepGuard AI")
    parser.add_argument("--config", type=Path, default=Path("ml/configs/audio.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--wd", type=float, default=None)
    parser.add_argument("--augment", action="store_true", help="Activer SpecAugment, variation de gain et bruit léger")
    parser.add_argument("--smooth", type=float, default=0.0, help="Label smoothing (ex: 0.1)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Dossier de sortie des checkpoints")
    parser.add_argument("--arch", type=str, default=None, help="Architecture (speccnn_2d ou audioresnet_1d)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()
    train_audio_model_from_config(
        args.config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        wd=args.wd,
        augment=args.augment,
        smooth=args.smooth,
        out_dir=args.out_dir,
        arch=args.arch,
        workers=args.workers,
        max_train=args.max_train,
        max_val=args.max_val,
        patience=args.patience,
    )
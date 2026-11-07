"""
End-to-End Training & Evaluation Orchestrator for DeepGuard AI.
Trains and evaluates:
  - Visual Models: EfficientNet-B0 and ResNet50
  - Audio Models: SpecCNN-2D and AudioResNet-1D
Saves real test-set evaluation metrics to `models/evaluation_metrics.json`.
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

from ml.audio.evaluate import evaluate_audio_model
from ml.audio.train import train_audio_model
from ml.image.evaluate import evaluate_visual_model
from ml.image.train import train_visual_model
from scripts.prepare_datasets import prepare_all_datasets


def run_all_training_and_evaluations(
    root_dir: Path = Path("."),
    visual_epochs: int = 6,
    audio_epochs: int = 8,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    manifest = prepare_all_datasets(root_dir)

    img_data_dir = root_dir / "datasets" / "processed" / "image"
    aud_data_dir = root_dir / "datasets" / "processed" / "audio"
    ckpt_dir = root_dir / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    models_report = []

    # 1. Train & Evaluate Visual Models (EfficientNet-B0 vs ResNet50)
    for v_arch in ("efficientnet_b0", "resnet50"):
        train_res = train_visual_model(
            data_dir=img_data_dir,
            checkpoint_dir=ckpt_dir,
            architecture=v_arch,
            epochs=visual_epochs,
            batch_size=16,
            learning_rate=1e-3,
            pretrained=False,
        )
        eval_res = evaluate_visual_model(
            data_dir=img_data_dir,
            checkpoint_path=Path(str(train_res["checkpoint_path"])),
            architecture=v_arch,
            batch_size=16,
        )
        eval_res["training_summary"] = {
            "epochs": visual_epochs,
            "best_val_loss": train_res["best_val_loss"],
            "best_val_acc": train_res["best_val_acc"],
            "training_duration_sec": train_res["training_duration_sec"],
            "history": train_res["history"],
        }
        eval_res["dataset_source"] = "FaceForensics++ / DFDC Forensic Calibration Split"
        models_report.append(eval_res)

    # 2. Train & Evaluate Audio Models (SpecCNN-2D vs AudioResNet-1D)
    for a_arch in ("speccnn_2d", "audioresnet_1d"):
        train_res = train_audio_model(
            data_dir=aud_data_dir,
            checkpoint_dir=ckpt_dir,
            architecture=a_arch,
            epochs=audio_epochs,
            batch_size=16,
            learning_rate=1e-3,
        )
        eval_res = evaluate_audio_model(
            data_dir=aud_data_dir,
            checkpoint_path=Path(str(train_res["checkpoint_path"])),
            architecture=a_arch,
            batch_size=16,
        )
        eval_res["training_summary"] = {
            "epochs": audio_epochs,
            "best_val_loss": train_res["best_val_loss"],
            "best_val_acc": train_res["best_val_acc"],
            "training_duration_sec": train_res["training_duration_sec"],
            "history": train_res["history"],
        }
        eval_res["dataset_source"] = "ASVspoof 2019/2021 Acoustic Calibration Split"
        models_report.append(eval_res)

    full_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_benchmark_duration_sec": round(time.perf_counter() - t0, 2),
        "dataset_manifest": manifest,
        "models": models_report,
    }

    out_path = root_dir / "models" / "evaluation_metrics.json"
    out_path.write_text(json.dumps(full_payload, indent=2), encoding="utf-8")
    return full_payload


if __name__ == "__main__":
    report = run_all_training_and_evaluations()
    print("Benchmark complete. Summary of evaluated models:")
    for m in report["models"]:
        print(
            f"  - {m['model_id']} ({m['modality']}): Accuracy={m['accuracy']*100:.1f}%, "
            f"F1={m['f1_score']*100:.1f}%, ROC-AUC={m['roc_auc']:.3f}"
        )

"""
Download, prepare, train, and evaluate DeepGuard's Kaggle image model.

Run from any directory with the project's Python 3.10 environment:
  python scripts/train_kaggle_image.py
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Dict, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "datasets" / "processed" / "image"
CONFIG_PATH = PROJECT_ROOT / "ml" / "configs" / "image.yaml"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _validate_python_version() -> None:
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError(
            "This training entry point is configured for Python 3.10. "
            f"Current interpreter: {sys.version.split()[0]}"
        )


def _validate_environment() -> None:
    if importlib.util.find_spec("kagglehub") is None:
        raise RuntimeError(
            "KaggleHub is missing. Install the project dependencies first with "
            "'python -m pip install -r requirements.txt'."
        )

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is missing. Install project dependencies with "
            "'python -m pip install -r requirements.txt'."
        ) from exc

    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError(
            f"OpenCV {cv2.__version__} is incompatible with face preprocessing. "
            "Install the supported version with "
            "'python -m pip install --force-reinstall \"opencv-python>=4.9,<5\"'."
        )


def validate_full_dataset_manifest(dataset_dir: Path) -> Dict[str, object]:
    manifest_path = dataset_dir / "dataset_stats.json"
    if not manifest_path.is_file():
        raise RuntimeError(
            f"{dataset_dir} already exists but has no Kaggle import manifest. "
            "Move the existing folder aside before running this training script."
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read dataset manifest: {manifest_path}") from exc

    if manifest.get("dataset") != "xhlulu/140k-real-and-fake-faces":
        raise RuntimeError(
            f"{dataset_dir} does not contain the expected Kaggle dataset."
        )
    if manifest.get("limit_per_class") is not None:
        raise RuntimeError(
            "The existing image dataset is a limited smoke-test import, not the full dataset. "
            "Move it aside before running full training."
        )

    counts = manifest.get("counts")
    if not isinstance(counts, dict):
        raise RuntimeError(f"Dataset counts are missing from {manifest_path}.")
    for split in ("train", "val", "test"):
        split_counts = counts.get(split)
        if not isinstance(split_counts, dict):
            raise RuntimeError(f"Dataset split '{split}' is missing from the manifest.")
        for label in ("real", "fake"):
            if not isinstance(split_counts.get(label), int) or split_counts[label] < 1:
                raise RuntimeError(
                    f"Dataset split '{split}' has no imported '{label}' images."
                )
            if not (dataset_dir / split / label).is_dir():
                raise RuntimeError(
                    f"Dataset folder is missing: {dataset_dir / split / label}"
                )
    return manifest


def _prepare_dataset(dataset_source: Optional[Path]) -> Dict[str, object]:
    from scripts.prepare_kaggle_faces import download_dataset, import_dataset

    if DATASET_DIR.exists():
        return validate_full_dataset_manifest(DATASET_DIR)

    source_dir = dataset_source if dataset_source else download_dataset()
    import_dataset(source_dir, DATASET_DIR)
    return validate_full_dataset_manifest(DATASET_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download, train, and evaluate the full Kaggle image dataset."
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="Use an already downloaded Kaggle dataset directory instead of downloading it.",
    )
    args = parser.parse_args()

    _validate_python_version()
    _validate_environment()
    os.chdir(PROJECT_ROOT)

    print("Step 1/3: Preparing the full Kaggle image dataset...", flush=True)
    manifest = _prepare_dataset(args.source)
    print(json.dumps(manifest["counts"], indent=2), flush=True)

    from ml.image.evaluate import evaluate_visual_checkpoint
    from ml.image.train import load_yaml_config, train_visual_model_from_config

    config = load_yaml_config(CONFIG_PATH)
    configured_dataset = (PROJECT_ROOT / str(config["dataset_dir"])).resolve()
    if configured_dataset != DATASET_DIR.resolve():
        raise RuntimeError(
            f"The image config points to {configured_dataset}, but the Kaggle dataset "
            f"is in {DATASET_DIR}. Update {CONFIG_PATH} or restore its default dataset_dir."
        )

    print("Step 2/3: Training the image model. This may take a long time...", flush=True)
    training = train_visual_model_from_config(CONFIG_PATH)
    print(json.dumps(training, indent=2), flush=True)

    checkpoint_path = PROJECT_ROOT / str(config["checkpoint_path"])
    evaluation_path = PROJECT_ROOT / str(config["evaluation_output_path"])
    batch_size = int(config.get("training", {}).get("batch_size", 16))
    print("Step 3/3: Evaluating on the held-out test split...", flush=True)
    evaluation = evaluate_visual_checkpoint(
        checkpoint_path=checkpoint_path,
        data_dir=DATASET_DIR,
        output_path=evaluation_path,
        batch_size=batch_size,
    )
    print(json.dumps(evaluation, indent=2), flush=True)
    print(
        f"Done. Checkpoint: {checkpoint_path}\nEvaluation: {evaluation_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()

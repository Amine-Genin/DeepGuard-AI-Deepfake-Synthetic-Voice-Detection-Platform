"""
Download and organize the Kaggle 140k Real and Fake Faces dataset for DeepGuard.

Usage:
  python scripts/prepare_kaggle_faces.py
  python scripts/prepare_kaggle_faces.py --source "C:\\path\\to\\downloaded\\dataset"
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image


DATASET_HANDLE = "xhlulu/140k-real-and-fake-faces"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SPLIT_ALIASES = {
    "train": ("train",),
    "val": ("val", "valid", "validation"),
    "test": ("test",),
}
LABELS = ("real", "fake")


def _matching_child_dirs(parent: Path, names: Tuple[str, ...]) -> List[Path]:
    if not parent.is_dir():
        return []
    accepted = {name.casefold() for name in names}
    return [
        child
        for child in parent.iterdir()
        if child.is_dir() and child.name.casefold() in accepted
    ]


def find_dataset_layout(source_root: Path) -> Tuple[Dict[str, Path], Dict[str, str]]:
    """Find the published train/validation/test directories with real/fake children."""
    source_root = source_root.expanduser().resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {source_root}")

    layouts: List[Tuple[Dict[str, Path], Dict[str, str]]] = []
    for train_dir in source_root.rglob("train"):
        if not train_dir.is_dir():
            continue

        dataset_root = train_dir.parent
        split_dirs: Dict[str, Path] = {}
        split_sources: Dict[str, str] = {}
        for split_name, aliases in SPLIT_ALIASES.items():
            matches = _matching_child_dirs(dataset_root, aliases)
            if len(matches) != 1:
                break

            split_dir = matches[0]
            if any(len(_matching_child_dirs(split_dir, (label,))) != 1 for label in LABELS):
                break

            split_dirs[split_name] = split_dir
            split_sources[split_name] = split_dir.name

        if len(split_dirs) == len(SPLIT_ALIASES):
            layouts.append((split_dirs, split_sources))

    if not layouts:
        raise ValueError(
            "Could not find train, validation (valid/val), and test folders, each "
            "containing real and fake subfolders."
        )
    if len(layouts) > 1:
        roots = sorted(str(split_dirs["train"].parent) for split_dirs, _ in layouts)
        raise ValueError(
            "More than one dataset layout was found. Pass --source with the exact "
            f"dataset root. Candidates: {roots}"
        )
    return layouts[0]


def _image_files(class_dir: Path) -> List[Path]:
    return sorted(
        path
        for path in class_dir.rglob("*")
        if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
    )


def import_dataset(
    source_root: Path,
    output_dir: Path,
    limit_per_class: Optional[int] = None,
) -> Dict[str, object]:
    """Copy the dataset into DeepGuard's split/class directory convention."""
    source_root = source_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if limit_per_class is not None and limit_per_class < 1:
        raise ValueError("limit_per_class must be greater than zero.")
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}. Move it or choose another --output."
        )

    split_dirs, split_sources = find_dataset_layout(source_root)
    files_by_split: Dict[str, Dict[str, List[Path]]] = {}
    for split_name, split_dir in split_dirs.items():
        files_by_split[split_name] = {}
        for label in LABELS:
            class_dir = _matching_child_dirs(split_dir, (label,))[0]
            files = _image_files(class_dir)
            if limit_per_class is not None:
                files = files[:limit_per_class]
            if not files:
                raise ValueError(f"No supported images found in {class_dir}")
            files_by_split[split_name][label] = files

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, Dict[str, int]] = {}
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}-import-", dir=output_dir.parent
    ) as temporary_dir:
        staging_dir = Path(temporary_dir)
        for split_name, split_files in files_by_split.items():
            counts[split_name] = {}
            for label, image_paths in split_files.items():
                destination_dir = staging_dir / split_name / label
                destination_dir.mkdir(parents=True, exist_ok=True)
                for index, image_path in enumerate(image_paths, start=1):
                    try:
                        with Image.open(image_path) as image:
                            image.verify()
                    except (OSError, ValueError) as exc:
                        raise ValueError(f"Invalid image file: {image_path}") from exc

                    destination = destination_dir / f"{index:06d}_{image_path.name}"
                    shutil.copy2(image_path, destination)
                counts[split_name][label] = len(image_paths)

        stats: Dict[str, object] = {
            "dataset": DATASET_HANDLE,
            "source": str(source_root),
            "split_sources": split_sources,
            "class_mapping": {"real": 0, "fake": 1},
            "limit_per_class": limit_per_class,
            "counts": counts,
            "identity_disjointness": "unknown; source dataset does not provide identity IDs",
        }
        (staging_dir / "dataset_stats.json").write_text(
            json.dumps(stats, indent=2), encoding="utf-8"
        )
        staging_dir.replace(output_dir)

    return stats


def download_dataset() -> Path:
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub is required for downloading. Install it with "
            "'python -m pip install kagglehub' or pass --source with an existing download."
        ) from exc

    return Path(kagglehub.dataset_download(DATASET_HANDLE))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and prepare Kaggle's 140k Real and Fake Faces dataset."
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="Use an already downloaded dataset directory instead of downloading it.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/processed/image"),
        help="Destination expected by the image training pipeline.",
    )
    parser.add_argument(
        "--limit-per-class",
        type=int,
        help="Import only the first N sorted images for each split/class (for smoke tests only).",
    )
    args = parser.parse_args()

    source_root = args.source if args.source else download_dataset()
    stats = import_dataset(source_root, args.output, args.limit_per_class)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

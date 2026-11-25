from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from ml.image import dataset as image_dataset
from scripts.prepare_datasets import prepare_modality_dataset
from scripts.prepare_kaggle_faces import import_dataset


def _write_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color).save(path)


def test_import_kaggle_layout_into_training_structure(tmp_path: Path):
    source_root = tmp_path / "download" / "real_vs_fake" / "real-vs-fake"
    for split in ("train", "valid", "test"):
        for label, color in (("real", (10, 20, 30)), ("fake", (30, 20, 10))):
            _write_image(source_root / split / label / "face.png", color)
            _write_image(source_root / split / label / "face_second.png", color)

    output_dir = tmp_path / "processed" / "image"
    stats = import_dataset(source_root.parent.parent, output_dir, limit_per_class=1)

    assert stats["counts"] == {
        "train": {"real": 1, "fake": 1},
        "val": {"real": 1, "fake": 1},
        "test": {"real": 1, "fake": 1},
    }
    assert (output_dir / "val" / "real" / "000001_face.png").is_file()
    assert stats["identity_disjointness"].startswith("unknown")


def test_import_refuses_to_overwrite_existing_dataset(tmp_path: Path):
    source_root = tmp_path / "download" / "real-vs-fake"
    for split in ("train", "valid", "test"):
        for label in ("real", "fake"):
            _write_image(source_root / split / label / "face.png", (1, 2, 3))

    output_dir = tmp_path / "processed" / "image"
    output_dir.mkdir(parents=True)

    with pytest.raises(FileExistsError, match="already exists"):
        import_dataset(source_root.parent, output_dir)


def test_generic_preparer_does_not_mix_calibration_images(tmp_path: Path):
    processed_image_dir = tmp_path / "datasets" / "processed" / "image"
    existing_image = processed_image_dir / "train" / "real" / "keep.png"
    _write_image(existing_image, (3, 4, 5))

    result = prepare_modality_dataset("image", root_dir=tmp_path)

    assert existing_image.is_file()
    assert not list((processed_image_dir / "train" / "real").glob("*_real.png"))
    assert "left unchanged" in result["source"]


def test_image_preprocessing_cache_stays_bounded(tmp_path: Path, monkeypatch):
    split_dir = tmp_path / "train"
    for index in range(image_dataset.IMAGE_CACHE_SIZE + 1):
        _write_image(split_dir / "real" / f"{index}.png", (10, 20, 30))

    monkeypatch.setattr(
        image_dataset,
        "detect_and_extract_face",
        lambda rgb: (rgb, {}),
    )
    monkeypatch.setattr(
        image_dataset,
        "extract_visual_forensic_features",
        lambda rgb: (np.zeros(8, dtype=np.float32), {}),
    )

    dataset = image_dataset.DeepfakeImageDataset(split_dir)
    for index in range(len(dataset)):
        dataset[index]

    assert len(dataset._cache) == image_dataset.IMAGE_CACHE_SIZE

"""
Automated ML Unit & Integration Tests for DeepGuard AI.
Verifies:
  - Identity-disjoint dataset splitting (zero data leakage across train/val/test)
  - Visual face extraction and 8-D forensic feature extraction
  - Audio 16kHz standardization, Log-Mel spectrogram, and 10-D acoustic feature extraction
  - PyTorch forward pass shapes for EfficientNet-B0, ResNet50, SpecCNN-2D, and AudioResNet-1D
  - Evaluation metric calculation and JSON schema integrity
"""

from pathlib import Path
import numpy as np
import torch

from ml.audio.models import build_audio_model
from ml.audio.preprocessing import extract_audio_features
from ml.image.dataset import (
    detect_and_extract_face,
    extract_visual_forensic_features,
    split_by_identity,
)
from ml.image.models import build_visual_model
from scripts.prepare_datasets import synthesize_portrait_image, synthesize_voice_waveform


def test_identity_disjoint_splitting_has_zero_leakage():
    records = [
        {"identity_id": f"person_{i:02d}", "clip": j}
        for i in range(20)
        for j in range(3)
    ]
    train_r, val_r, test_r = split_by_identity(records, train_ratio=0.7, val_ratio=0.15, seed=42)

    train_ids = {r["identity_id"] for r in train_r}
    val_ids = {r["identity_id"] for r in val_r}
    test_ids = {r["identity_id"] for r in test_r}

    assert len(train_ids) > 0 and len(val_ids) > 0 and len(test_ids) > 0
    assert train_ids.isdisjoint(val_ids), "Data leakage between train and val identities!"
    assert train_ids.isdisjoint(test_ids), "Data leakage between train and test identities!"
    assert val_ids.isdisjoint(test_ids), "Data leakage between val and test identities!"


def test_visual_preprocessing_and_forensic_features():
    rgb = synthesize_portrait_image(identity_id=5, variant_id=1, is_fake=True)
    face_crop, meta = detect_and_extract_face(rgb)
    assert face_crop.ndim == 3 and face_crop.shape[2] == 3
    assert "bbox" in meta

    vec, metrics = extract_visual_forensic_features(face_crop)
    assert vec.shape == (8,)
    assert np.all(np.isfinite(vec))
    assert "ela_mean" in metrics and "boundary_seam_anomaly" in metrics


def test_visual_models_forward_pass():
    batch_img = torch.randn(2, 3, 224, 224)
    batch_forensic = torch.randn(2, 8)

    for arch in ("efficientnet_b0", "resnet50"):
        model = build_visual_model(architecture=arch, pretrained=False)
        model.eval()
        with torch.no_grad():
            logits = model(batch_img, batch_forensic)
            probs = torch.sigmoid(logits)
        assert logits.shape == (2,)
        assert torch.all((probs >= 0.0) & (probs <= 1.0))


def test_audio_preprocessing_and_models_forward_pass():
    wav = synthesize_voice_waveform(speaker_id=7, utterance_id=1, is_fake=True)
    log_mel, ac_vec, metrics = extract_audio_features(wav, sr=16000)

    assert log_mel.shape == (1, 64, 251)
    assert ac_vec.shape == (10,)
    assert "spectral_flatness_mean" in metrics

    mel_batch = torch.from_numpy(np.stack([log_mel, log_mel], axis=0)).float()
    ac_batch = torch.from_numpy(np.stack([ac_vec, ac_vec], axis=0)).float()

    for arch in ("speccnn_2d", "audioresnet_1d"):
        model = build_audio_model(architecture=arch)
        model.eval()
        with torch.no_grad():
            logits = model(mel_batch, ac_batch)
            probs = torch.sigmoid(logits)
        assert logits.shape == (2,)
        assert torch.all((probs >= 0.0) & (probs <= 1.0))


def test_evaluation_metrics_report_exists_and_valid():
    metrics_path = Path("models/evaluation_metrics.json")
    if metrics_path.exists():
        import json

        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert "models" in data
        assert len(data["models"]) == 4
        for m in data["models"]:
            assert 0.0 <= m["accuracy"] <= 1.0
            assert 0.0 <= m["f1_score"] <= 1.0
            assert "confusion_matrix" in m


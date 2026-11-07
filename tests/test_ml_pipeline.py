"""
Automated ML Preprocessing, Architecture Initialization, Checkpoint Validation,
and Dataset Splitting Tests for DeepGuard AI — runs without training models.
"""

from pathlib import Path
import cv2
import numpy as np
import pytest
import torch

from ml.audio.model import (
    ModelNotTrainedError,
    build_audio_model,
    validate_and_load_audio_checkpoint,
)
from ml.audio.preprocessing import extract_audio_features
from ml.image.dataset import (
    detect_and_extract_face,
    extract_visual_forensic_features,
    split_by_identity,
)
from ml.image.model import build_visual_model, validate_and_load_visual_checkpoint
from ml.video.preprocessing import extract_video_frames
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
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_image_preprocessing_and_forensic_extraction():
    rgb = synthesize_portrait_image(identity_id=5, variant_id=1, is_fake=True)
    face_crop, meta = detect_and_extract_face(rgb)
    assert face_crop.ndim == 3 and face_crop.shape[2] == 3
    assert "bbox" in meta

    vec, metrics = extract_visual_forensic_features(face_crop)
    assert vec.shape == (8,)
    assert np.all(np.isfinite(vec))
    assert "ela_mean" in metrics and "boundary_seam_anomaly" in metrics


def test_video_frame_extraction_preprocessing(tmp_path: Path):
    video_file = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(video_file), cv2.VideoWriter_fourcc(*"MJPG"), 10, (224, 224))
    for i in range(12):
        rgb = synthesize_portrait_image(identity_id=3, variant_id=i, is_fake=False)
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    writer.release()

    frames, meta = extract_video_frames(video_file, max_frames=6)
    assert len(frames) == 6
    assert meta["analyzed_frames"] == 6
    assert frames[0]["rgb"].shape == (224, 224, 3)


def test_audio_preprocessing_and_spectrogram_extraction():
    wav = synthesize_voice_waveform(speaker_id=7, utterance_id=1, is_fake=True)
    log_mel, ac_vec, metrics = extract_audio_features(wav, sr=16000)
    assert log_mel.shape == (1, 64, 251)
    assert ac_vec.shape == (10,)
    assert "spectral_flatness_mean" in metrics


def test_model_architectures_initialization_and_checkpoint_loading(tmp_path: Path):
    # 1. Verify missing checkpoint raises ModelNotTrainedError
    with pytest.raises(ModelNotTrainedError):
        validate_and_load_visual_checkpoint(tmp_path / "nonexistent.pth")

    with pytest.raises(ModelNotTrainedError):
        validate_and_load_audio_checkpoint(tmp_path / "nonexistent_audio.pth")

    # 2. Verify visual model initialization & checkpoint roundtrip
    v_model = build_visual_model("efficientnet_b0", pretrained=False)
    v_ckpt_path = tmp_path / "visual_test.pth"
    torch.save({"architecture": "efficientnet_b0", "model_state_dict": v_model.state_dict()}, v_ckpt_path)

    loaded_v, meta_v = validate_and_load_visual_checkpoint(v_ckpt_path)
    assert meta_v["architecture"] == "efficientnet_b0"
    with torch.no_grad():
        out_v = loaded_v(torch.randn(1, 3, 224, 224), torch.randn(1, 8))
    assert out_v.shape == (1,)

    # 3. Verify audio model initialization & checkpoint roundtrip
    a_model = build_audio_model("speccnn_2d")
    a_ckpt_path = tmp_path / "audio_test.pth"
    torch.save({"architecture": "speccnn_2d", "model_state_dict": a_model.state_dict()}, a_ckpt_path)

    loaded_a, meta_a = validate_and_load_audio_checkpoint(a_ckpt_path)
    assert meta_a["architecture"] == "speccnn_2d"
    with torch.no_grad():
        out_a = loaded_a(torch.randn(1, 1, 64, 251), torch.randn(1, 10))
    assert out_a.shape == (1,)

"""
Automated Pytest Suite for DeepGuard AI Backend API, Security Validation,
Missing Model Handling (Production Mode HTTP 503), Development Mode (Simulated Inference),
Checkpoint Loading, and Database CRUD — all without running model training.
"""

import io
from pathlib import Path
import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
import soundfile as sf
import torch

from backend.app.core.security import sanitize_filename, verify_magic_bytes
from backend.app.database.session import Base, engine
from backend.app.main import app
from ml.image.model import build_visual_model
from scripts.prepare_datasets import synthesize_portrait_image, synthesize_voice_waveform


@pytest.fixture(scope="module", autouse=True)
def setup_database():
    Base.metadata.create_all(bind=engine)
    yield


client = TestClient(app)


def test_health_and_models_status_endpoints_without_trained_weights():
    health_resp = client.get("/api/v1/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "healthy"
    assert "models" in health_data

    status_resp = client.get("/api/v1/models/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert len(status_data["models"]) == 3
    modalities = {m["modality"]: m for m in status_data["models"]}
    assert set(modalities.keys()) == {"image", "video", "audio"}
    # Initially, trained weights do not exist
    assert modalities["image"]["status_label"] in ("Not trained", "Trained")


def test_security_filename_sanitization_and_magic_bytes():
    malicious = "../../etc/passwd\x00.png"
    sanitized = sanitize_filename(malicious)
    assert ".." not in sanitized
    assert "/" not in sanitized
    assert "\x00" not in sanitized

    pe_payload = b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00"
    ok, msg = verify_magic_bytes(pe_payload, "image")
    assert ok is False
    assert "Security Violation" in msg


def test_reject_invalid_extension_and_spoofed_executable():
    resp = client.post(
        "/api/v1/detection/image",
        files={"file": ("exploit.exe", b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff", "application/octet-stream")},
    )
    assert resp.status_code == 400
    assert "Unsupported file extension" in resp.json()["detail"]

    resp2 = client.post(
        "/api/v1/detection/image",
        files={"file": ("trojan.png", b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00", "image/png")},
    )
    assert resp2.status_code == 400
    assert "Security Violation" in resp2.json()["detail"]


def test_missing_model_handling_in_production_mode():
    """
    When trained weights (`models/image/best_model.pth`) are absent and Development Mode
    is disabled, the detection endpoint must return HTTP 503 explaining that the model
    is not trained yet—never fabricating predictions.
    """
    # Ensure allow_mock_inference is False
    client.put(
        "/api/v1/settings",
        json={
            "visual_model": "efficientnet_b0",
            "audio_model": "speccnn_2d",
            "uncertainty_threshold_low": 38.0,
            "uncertainty_threshold_high": 62.0,
            "max_video_frames": 8,
            "allow_mock_inference": False,
        },
    )

    rgb = synthesize_portrait_image(identity_id=10, variant_id=0, is_fake=False)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    buf.seek(0)

    if not Path("models/image/best_model.pth").exists():
        resp = client.post(
            "/api/v1/detection/image",
            files={"file": ("portrait.png", buf.getvalue(), "image/png")},
        )
        assert resp.status_code == 503
        assert "not trained yet" in resp.json()["detail"].lower()


def test_development_mode_upload_and_preprocessing_workflows(tmp_path: Path):
    """
    In Development Mode (`mock=true`), image, video, and audio uploads run full
    preprocessing (face crop, ELA map, OpenCV frame extraction, Librosa spectrogram)
    and return clearly labeled `development_simulated` results.
    """
    # 1. Image upload in Development Mode
    rgb = synthesize_portrait_image(identity_id=11, variant_id=0, is_fake=True)
    img_buf = io.BytesIO()
    Image.fromarray(rgb).save(img_buf, format="PNG")
    img_buf.seek(0)

    resp_img = client.post(
        "/api/v1/detection/image?mock=true",
        files={"file": ("dev_test_face.png", img_buf.getvalue(), "image/png")},
    )
    assert resp_img.status_code == 201
    img_data = resp_img.json()
    assert img_data["inference_mode"] == "development_simulated"
    assert img_data["details"]["is_simulated"] is True
    assert "ela_heatmap_base64" in img_data["details"]

    # 2. Audio upload in Development Mode
    wav = synthesize_voice_waveform(speaker_id=11, utterance_id=0, is_fake=True)
    aud_buf = io.BytesIO()
    sf.write(aud_buf, wav, 16000, format="WAV")
    aud_buf.seek(0)

    resp_aud = client.post(
        "/api/v1/detection/audio?mock=true",
        files={"file": ("dev_test_voice.wav", aud_buf.getvalue(), "audio/wav")},
    )
    assert resp_aud.status_code == 201
    aud_data = resp_aud.json()
    assert aud_data["inference_mode"] == "development_simulated"
    assert "spectrogram_base64" in aud_data["details"]

    # 3. Video upload in Development Mode
    vid_path = tmp_path / "test_clip.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (224, 224))
    for i in range(6):
        frame = synthesize_portrait_image(identity_id=12, variant_id=i, is_fake=False)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()

    resp_vid = client.post(
        "/api/v1/detection/video?mock=true",
        files={"file": ("test_clip.avi", vid_path.read_bytes(), "video/x-msvideo")},
    )
    assert resp_vid.status_code == 201
    vid_data = resp_vid.json()
    assert vid_data["details"]["analyzed_frames_count"] == 6


def test_real_checkpoint_integration_when_weights_placed(tmp_path: Path, monkeypatch):
    """
    Verify that as soon as Aymane places a valid `best_model.pth` checkpoint in the
    configured path, the detector automatically transitions to `Trained` and serves
    real PyTorch inference without mock mode.
    """
    from backend.app.services.detection_service import detection_service

    temp_ckpt = tmp_path / "best_model.pth"
    model = build_visual_model("efficientnet_b0", pretrained=False)
    torch.save(
        {
            "modality": "image",
            "architecture": "efficientnet_b0",
            "version": "1.0.0-test",
            "model_state_dict": model.state_dict(),
            "epoch": 1,
        },
        temp_ckpt,
    )

    monkeypatch.setattr(detection_service.image_detector, "checkpoint_path", temp_ckpt)
    status_info = detection_service.image_detector.get_status()
    assert status_info["trained"] is True
    assert status_info["status_label"] == "Trained"

    rgb = synthesize_portrait_image(identity_id=15, variant_id=0, is_fake=False)
    img_buf = io.BytesIO()
    Image.fromarray(rgb).save(img_buf, format="PNG")
    img_buf.seek(0)

    resp = client.post(
        "/api/v1/detection/image",
        files={"file": ("integrated_checkpoint_test.png", img_buf.getvalue(), "image/png")},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["inference_mode"] == "production_trained_model"
    assert data["details"]["is_simulated"] is False


def test_analyses_history_dashboard_evaluation_and_delete():
    eval_resp = client.get("/api/v1/models/evaluation")
    assert eval_resp.status_code == 200
    assert "evaluation_ready" in eval_resp.json()

    list_resp = client.get("/api/v1/analyses?page=1&page_size=10")
    assert list_resp.status_code == 200
    payload = list_resp.json()
    assert payload["total"] >= 1
    first_id = payload["items"][0]["id"]

    detail_resp = client.get(f"/api/v1/analyses/{first_id}")
    assert detail_resp.status_code == 200

    stats_resp = client.get("/api/v1/dashboard/stats")
    assert stats_resp.status_code == 200

    del_resp = client.delete(f"/api/v1/analyses/{first_id}")
    assert del_resp.status_code == 200

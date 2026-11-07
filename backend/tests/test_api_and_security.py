"""
Automated Pytest Suite for DeepGuard AI Backend API, Security Validation,
Database CRUD, and Real vs. Mock Inference.
"""

import io
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
import soundfile as sf

from backend.app.core.security import sanitize_filename, verify_magic_bytes
from backend.app.database.session import Base, engine
from backend.app.main import app
from scripts.prepare_datasets import synthesize_portrait_image, synthesize_voice_waveform


@pytest.fixture(scope="module", autouse=True)
def setup_database():
    Base.metadata.create_all(bind=engine)
    yield


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "models" in data
    assert len(data["models"]) == 4


def test_security_filename_sanitization():
    malicious = "../../etc/passwd\x00.png"
    sanitized = sanitize_filename(malicious)
    assert ".." not in sanitized
    assert "/" not in sanitized
    assert "\x00" not in sanitized
    assert sanitized.endswith(".png")


def test_security_magic_bytes_rejection():
    # Windows PE executable header disguised as PNG
    pe_payload = b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00"
    ok, msg = verify_magic_bytes(pe_payload, "image")
    assert ok is False
    assert "Security Violation" in msg

    # Valid PNG signature
    valid_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    ok2, mime = verify_magic_bytes(valid_png, "image")
    assert ok2 is True
    assert mime == "image/png"


def test_reject_invalid_extension_and_spoofed_executable():
    # 1. Disallowed extension
    resp = client.post(
        "/api/v1/detection/image",
        files={"file": ("malware.exe", b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff", "application/octet-stream")},
    )
    assert resp.status_code == 400
    assert "Unsupported file extension" in resp.json()["detail"]

    # 2. Allowed .png extension but contains PE executable magic bytes
    resp2 = client.post(
        "/api/v1/detection/image",
        files={"file": ("trojan.png", b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00", "image/png")},
    )
    assert resp2.status_code == 400
    assert "Security Violation" in resp2.json()["detail"]


def test_real_and_fake_image_detection_end_to_end():
    # Test authentic portrait image
    real_rgb = synthesize_portrait_image(identity_id=201, variant_id=0, is_fake=False)
    buf_real = io.BytesIO()
    Image.fromarray(real_rgb).save(buf_real, format="PNG")
    buf_real.seek(0)

    resp_real = client.post(
        "/api/v1/detection/image",
        files={"file": ("authentic_portrait.png", buf_real.getvalue(), "image/png")},
    )
    assert resp_real.status_code == 201
    data_real = resp_real.json()
    assert data_real["media_type"] == "image"
    assert 0.0 <= data_real["suspicion_score"] <= 100.0
    assert data_real["inference_mode"] in ("trained_checkpoint", "hybrid_forensic")
    assert "ela_heatmap_base64" in data_real["details"]

    # Test manipulated portrait image
    fake_rgb = synthesize_portrait_image(identity_id=202, variant_id=0, is_fake=True)
    buf_fake = io.BytesIO()
    Image.fromarray(fake_rgb).save(buf_fake, format="PNG")
    buf_fake.seek(0)

    resp_fake = client.post(
        "/api/v1/detection/image",
        files={"file": ("manipulated_face.png", buf_fake.getvalue(), "image/png")},
    )
    assert resp_fake.status_code == 201
    data_fake = resp_fake.json()
    assert data_fake["suspicion_score"] > data_real["suspicion_score"]
    assert data_fake["prediction_label"] == "FAKE"


def test_audio_detection_end_to_end():
    real_wav = synthesize_voice_waveform(speaker_id=201, utterance_id=0, is_fake=False)
    buf_real = io.BytesIO()
    sf.write(buf_real, real_wav, 16000, format="WAV")
    buf_real.seek(0)

    resp_real = client.post(
        "/api/v1/detection/audio",
        files={"file": ("bonafide_speech.wav", buf_real.getvalue(), "audio/wav")},
    )
    assert resp_real.status_code == 201
    res_real = resp_real.json()
    assert res_real["media_type"] == "audio"
    assert "spectrogram_base64" in res_real["details"]

    fake_wav = synthesize_voice_waveform(speaker_id=202, utterance_id=0, is_fake=True)
    buf_fake = io.BytesIO()
    sf.write(buf_fake, fake_wav, 16000, format="WAV")
    buf_fake.seek(0)

    resp_fake = client.post(
        "/api/v1/detection/audio",
        files={"file": ("vocoder_spoof.wav", buf_fake.getvalue(), "audio/wav")},
    )
    assert resp_fake.status_code == 201
    res_fake = resp_fake.json()
    assert res_fake["suspicion_score"] > res_real["suspicion_score"]
    assert res_fake["prediction_label"] == "SYNTHETIC VOICE"


def test_video_detection_end_to_end():
    sample_video = Path("datasets/samples/sample_fake_video.avi")
    if sample_video.exists():
        content = sample_video.read_bytes()
        resp = client.post(
            "/api/v1/detection/video",
            files={"file": ("sample_fake_video.avi", content, "video/x-msvideo")},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["media_type"] == "video"
        assert data["details"]["analyzed_frames_count"] > 0
        assert len(data["details"]["frame_predictions"]) > 0


def test_explicit_mock_mode_distinction():
    real_rgb = synthesize_portrait_image(identity_id=205, variant_id=0, is_fake=False)
    buf = io.BytesIO()
    Image.fromarray(real_rgb).save(buf, format="PNG")
    buf.seek(0)

    resp = client.post(
        "/api/v1/detection/image?mock=true",
        files={"file": ("ui_mock_test.png", buf.getvalue(), "image/png")},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["inference_mode"] == "mock_ui_test"
    assert data["model_id"].endswith("_mock")


def test_analyses_history_dashboard_and_delete():
    list_resp = client.get("/api/v1/analyses?page=1&page_size=10")
    assert list_resp.status_code == 200
    payload = list_resp.json()
    assert payload["total"] >= 1
    first_id = payload["items"][0]["id"]

    # Detail fetch
    detail_resp = client.get(f"/api/v1/analyses/{first_id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["id"] == first_id

    # Dashboard stats
    stats_resp = client.get("/api/v1/dashboard/stats")
    assert stats_resp.status_code == 200
    stats_data = stats_resp.json()
    assert stats_data["total_analyses"] == payload["total"]

    # Settings get & update
    set_resp = client.get("/api/v1/settings")
    assert set_resp.status_code == 200
    upd_resp = client.put(
        "/api/v1/settings",
        json={
            "visual_model": "efficientnet_b0",
            "audio_model": "speccnn_2d",
            "uncertainty_threshold_low": 38.0,
            "uncertainty_threshold_high": 62.0,
            "max_video_frames": 16,
            "allow_mock_inference": False,
        },
    )
    assert upd_resp.status_code == 200

    # Delete mock analysis record
    del_resp = client.delete(f"/api/v1/analyses/{first_id}")
    assert del_resp.status_code == 200


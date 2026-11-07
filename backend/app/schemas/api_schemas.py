"""
Pydantic API Schemas for DeepGuard AI.
"""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class AnalysisResponse(BaseModel):
    id: str
    filename: str
    media_type: Literal["image", "video", "audio"]
    mime_type: str
    file_size_bytes: int
    file_sha256: str
    prediction_label: str
    suspicion_score: float = Field(..., ge=0.0, le=100.0)
    confidence: float = Field(..., ge=0.0, le=100.0)
    uncertainty_threshold_low: float
    uncertainty_threshold_high: float
    model_id: str
    inference_mode: str
    processing_duration_ms: float
    details: Dict[str, Any]
    created_at: datetime
    probabilistic_disclaimer: str = (
        "AI deepfake and voice spoofing detection is probabilistic and cannot guarantee absolute authenticity."
    )


class AnalysisListItem(BaseModel):
    id: str
    filename: str
    media_type: str
    file_size_bytes: int
    file_sha256: str
    prediction_label: str
    suspicion_score: float
    confidence: float
    model_id: str
    inference_mode: str
    processing_duration_ms: float
    created_at: datetime


class PaginatedAnalysesResponse(BaseModel):
    items: List[AnalysisListItem]
    total: int
    page: int
    page_size: int
    total_pages: int


class DashboardStatsResponse(BaseModel):
    total_analyses: int
    real_media_detected: int
    fake_media_detected: int
    uncertain_predictions: int
    average_suspicion_score: float
    average_processing_ms: float
    modality_distribution: List[Dict[str, Any]]
    verdict_distribution: List[Dict[str, Any]]
    recent_analyses: List[AnalysisListItem]
    model_performance_overview: List[Dict[str, Any]]


class SettingsConfigPayload(BaseModel):
    visual_model: Literal["efficientnet_b0", "resnet50"] = "efficientnet_b0"
    audio_model: Literal["speccnn_2d", "audioresnet_1d"] = "speccnn_2d"
    uncertainty_threshold_low: float = Field(default=38.0, ge=10.0, le=49.0)
    uncertainty_threshold_high: float = Field(default=62.0, ge=51.0, le=90.0)
    max_video_frames: int = Field(default=16, ge=4, le=48)
    allow_mock_inference: bool = False


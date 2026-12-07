"""
REST API v1 Endpoints for DeepGuard AI.
"""

import math
from pathlib import Path
import platform
from typing import Any, Dict, Literal, Optional
from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile, status
from sqlalchemy import asc, desc, func
from sqlalchemy.orm import Session
import torch

from backend.app.core.config import settings
from backend.app.core.security import ephemeral_media_file, validate_and_read_upload
from backend.app.database.session import get_db
from backend.app.models.entities import AnalysisRecord
from backend.app.schemas.api_schemas import (
    AnalysisListItem,
    AnalysisResponse,
    DashboardStatsResponse,
    PaginatedAnalysesResponse,
    SettingsConfigPayload,
)
from backend.app.services.detection_service import ModelNotTrainedError, detection_service


router = APIRouter(prefix="/api/v1")


def _record_to_response(record: AnalysisRecord) -> AnalysisResponse:
    return AnalysisResponse(
        id=record.id,
        filename=record.filename,
        media_type=record.media_type,  # type: ignore[arg-type]
        mime_type=record.mime_type,
        file_size_bytes=record.file_size_bytes,
        file_sha256=record.file_sha256,
        prediction_label=record.prediction_label,
        suspicion_score=record.suspicion_score,
        confidence=record.confidence,
        uncertainty_threshold_low=record.uncertainty_threshold_low,
        uncertainty_threshold_high=record.uncertainty_threshold_high,
        model_id=record.model_id,
        inference_mode=record.inference_mode,
        processing_duration_ms=record.processing_duration_ms,
        details=record.details_json or {},
        created_at=record.created_at,
    )


@router.post("/detection/image", response_model=AnalysisResponse, status_code=status.HTTP_201_CREATED)
async def detect_deepfake_image(
    file: UploadFile = File(...),
    model: Optional[Literal["efficientnet_b0", "resnet50"]] = Query(default=None),
    mock: bool = Query(default=False, description="Run in Development Mode (simulated inference for UI testing)"),
    db: Session = Depends(get_db),
) -> AnalysisResponse:
    """Validate and analyze an uploaded image for deepfake facial manipulation."""
    content, safe_name, mime_type, sha256_hex = await validate_and_read_upload(
        file, modality="image", max_size_mb=settings.MAX_IMAGE_SIZE_MB
    )
    suffix = Path(safe_name).suffix or ".png"

    try:
        with ephemeral_media_file(content, suffix=suffix) as temp_path:
            result = detection_service.analyze_image(
                image_path=temp_path,
                db=db,
                model_override=model,
                use_mock=mock,
            )
    except ModelNotTrainedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Failed to process uploaded image: {str(exc)}",
        ) from exc

    details = {
        k: v
        for k, v in result.items()
        if k
        not in {
            "prediction_label",
            "suspicion_score",
            "confidence",
            "uncertainty_threshold_low",
            "uncertainty_threshold_high",
            "processing_duration_ms",
            "model_id",
            "inference_mode",
        }
    }

    record = AnalysisRecord(
        filename=safe_name,
        media_type="image",
        mime_type=mime_type,
        file_size_bytes=len(content),
        file_sha256=sha256_hex,
        prediction_label=str(result["prediction_label"]),
        suspicion_score=float(result["suspicion_score"]),
        confidence=float(result["confidence"]),
        uncertainty_threshold_low=float(result["uncertainty_threshold_low"]),
        uncertainty_threshold_high=float(result["uncertainty_threshold_high"]),
        model_id=str(result["model_id"]),
        inference_mode=str(result["inference_mode"]),
        processing_duration_ms=float(result["processing_duration_ms"]),
        details_json=details,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return _record_to_response(record)


@router.post("/detection/video", response_model=AnalysisResponse, status_code=status.HTTP_201_CREATED)
async def detect_deepfake_video(
    file: UploadFile = File(...),
    model: Optional[Literal["efficientnet_b0", "resnet50"]] = Query(default=None),
    mock: bool = Query(default=False, description="Run in Development Mode (simulated inference for UI testing)"),
    db: Session = Depends(get_db),
) -> AnalysisResponse:
    """Validate and analyze an uploaded video (MP4, AVI, MOV) across sampled frames."""
    content, safe_name, mime_type, sha256_hex = await validate_and_read_upload(
        file, modality="video", max_size_mb=settings.MAX_VIDEO_SIZE_MB
    )
    suffix = Path(safe_name).suffix or ".mp4"

    try:
        with ephemeral_media_file(content, suffix=suffix) as temp_path:
            result = detection_service.analyze_video(
                video_path=temp_path,
                db=db,
                model_override=model,
                use_mock=mock,
            )
    except ModelNotTrainedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Failed to process uploaded video: {str(exc)}",
        ) from exc

    details = {
        k: v
        for k, v in result.items()
        if k
        not in {
            "prediction_label",
            "suspicion_score",
            "confidence",
            "uncertainty_threshold_low",
            "uncertainty_threshold_high",
            "processing_duration_ms",
            "model_id",
            "inference_mode",
        }
    }

    record = AnalysisRecord(
        filename=safe_name,
        media_type="video",
        mime_type=mime_type,
        file_size_bytes=len(content),
        file_sha256=sha256_hex,
        prediction_label=str(result["prediction_label"]),
        suspicion_score=float(result["suspicion_score"]),
        confidence=float(result["confidence"]),
        uncertainty_threshold_low=float(result["uncertainty_threshold_low"]),
        uncertainty_threshold_high=float(result["uncertainty_threshold_high"]),
        model_id=str(result["model_id"]),
        inference_mode=str(result["inference_mode"]),
        processing_duration_ms=float(result["processing_duration_ms"]),
        details_json=details,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return _record_to_response(record)


@router.post("/detection/audio", response_model=AnalysisResponse, status_code=status.HTTP_201_CREATED)
async def detect_synthetic_audio(
    file: UploadFile = File(...),
    model: Optional[Literal["speccnn_2d", "audioresnet_1d"]] = Query(default=None),
    mock: bool = Query(default=False, description="Run in Development Mode (simulated inference for UI testing)"),
    db: Session = Depends(get_db),
) -> AnalysisResponse:
    """Validate and analyze an uploaded audio recording (WAV, MP3, FLAC, OGG) for synthetic voice spoofing."""
    content, safe_name, mime_type, sha256_hex = await validate_and_read_upload(
        file, modality="audio", max_size_mb=settings.MAX_AUDIO_SIZE_MB
    )
    suffix = Path(safe_name).suffix or ".wav"

    try:
        with ephemeral_media_file(content, suffix=suffix) as temp_path:
            result = detection_service.analyze_audio(
                audio_path=temp_path,
                db=db,
                model_override=model,
                use_mock=mock,
            )
    except ModelNotTrainedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Failed to process uploaded audio: {str(exc)}",
        ) from exc

    details = {
        k: v
        for k, v in result.items()
        if k
        not in {
            "prediction_label",
            "suspicion_score",
            "confidence",
            "uncertainty_threshold_low",
            "uncertainty_threshold_high",
            "processing_duration_ms",
            "model_id",
            "inference_mode",
        }
    }

    record = AnalysisRecord(
        filename=safe_name,
        media_type="audio",
        mime_type=mime_type,
        file_size_bytes=len(content),
        file_sha256=sha256_hex,
        prediction_label=str(result["prediction_label"]),
        suspicion_score=float(result["suspicion_score"]),
        confidence=float(result["confidence"]),
        uncertainty_threshold_low=float(result["uncertainty_threshold_low"]),
        uncertainty_threshold_high=float(result["uncertainty_threshold_high"]),
        model_id=str(result["model_id"]),
        inference_mode=str(result["inference_mode"]),
        processing_duration_ms=float(result["processing_duration_ms"]),
        details_json=details,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return _record_to_response(record)


@router.get("/models/status")
@router.get("/models")
def get_models_status(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Return training status, checkpoint availability, model versions, and inference readiness."""
    return detection_service.get_models_status(db)


@router.get("/models/evaluation")
def get_models_evaluation(response: Response) -> Dict[str, Any]:
    """Return real test-set evaluation metrics when evaluated checkpoints exist."""
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return detection_service.get_evaluation_metrics()


@router.get("/analyses", response_model=PaginatedAnalysesResponse)
def list_analyses(
    search: Optional[str] = Query(default=None),
    media_type: Optional[str] = Query(default=None),
    prediction_label: Optional[str] = Query(default=None),
    sort_by: Literal["created_at", "suspicion_score", "processing_duration_ms", "filename"] = Query(
        default="created_at"
    ),
    sort_order: Literal["asc", "desc"] = Query(default="desc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db),
) -> PaginatedAnalysesResponse:
    """List analysis history with search, filtering, sorting, and pagination."""
    query = db.query(AnalysisRecord)

    if search:
        term = f"%{search.strip()}%"
        query = query.filter(
            (AnalysisRecord.filename.ilike(term))
            | (AnalysisRecord.file_sha256.ilike(term))
            | (AnalysisRecord.model_id.ilike(term))
        )
    if media_type and media_type != "all":
        query = query.filter(AnalysisRecord.media_type == media_type)
    if prediction_label and prediction_label != "all":
        if prediction_label == "REAL_ANY":
            query = query.filter(AnalysisRecord.prediction_label.in_(["REAL", "REAL VOICE"]))
        elif prediction_label == "FAKE_ANY":
            query = query.filter(AnalysisRecord.prediction_label.in_(["FAKE", "SYNTHETIC VOICE"]))
        else:
            query = query.filter(AnalysisRecord.prediction_label == prediction_label)

    total = query.count()
    sort_col = getattr(AnalysisRecord, sort_by, AnalysisRecord.created_at)
    order_fn = desc if sort_order == "desc" else asc
    records = (
        query.order_by(order_fn(sort_col))
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    items = [
        AnalysisListItem(
            id=r.id,
            filename=r.filename,
            media_type=r.media_type,
            file_size_bytes=r.file_size_bytes,
            file_sha256=r.file_sha256,
            prediction_label=r.prediction_label,
            suspicion_score=r.suspicion_score,
            confidence=r.confidence,
            model_id=r.model_id,
            inference_mode=r.inference_mode,
            processing_duration_ms=r.processing_duration_ms,
            created_at=r.created_at,
        )
        for r in records
    ]
    total_pages = max(1, math.ceil(total / page_size))
    return PaginatedAnalysesResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get("/analyses/{analysis_id}", response_model=AnalysisResponse)
def get_analysis_detail(analysis_id: str, db: Session = Depends(get_db)) -> AnalysisResponse:
    """Retrieve complete analysis details and visualizations by ID."""
    record = db.query(AnalysisRecord).filter(AnalysisRecord.id == analysis_id).first()
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis record not found.")
    return _record_to_response(record)


@router.delete("/analyses/{analysis_id}", status_code=status.HTTP_200_OK)
def delete_analysis_record(analysis_id: str, db: Session = Depends(get_db)) -> Dict[str, str]:
    """Delete an analysis entry from history."""
    record = db.query(AnalysisRecord).filter(AnalysisRecord.id == analysis_id).first()
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis record not found.")
    db.delete(record)
    db.commit()
    return {"status": "deleted", "id": analysis_id}


@router.get("/dashboard/stats", response_model=DashboardStatsResponse)
def get_dashboard_stats(response: Response, db: Session = Depends(get_db)) -> DashboardStatsResponse:
    """Calculate real-time dashboard statistics from actual database records."""
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    total = db.query(func.count(AnalysisRecord.id)).scalar() or 0
    real_count = (
        db.query(func.count(AnalysisRecord.id))
        .filter(AnalysisRecord.prediction_label.in_(["REAL", "REAL VOICE"]))
        .scalar()
        or 0
    )
    fake_count = (
        db.query(func.count(AnalysisRecord.id))
        .filter(AnalysisRecord.prediction_label.in_(["FAKE", "SYNTHETIC VOICE"]))
        .scalar()
        or 0
    )
    uncertain_count = (
        db.query(func.count(AnalysisRecord.id))
        .filter(AnalysisRecord.prediction_label == "UNCERTAIN")
        .scalar()
        or 0
    )

    avg_score = db.query(func.avg(AnalysisRecord.suspicion_score)).scalar()
    avg_ms = db.query(func.avg(AnalysisRecord.processing_duration_ms)).scalar()

    modality_rows = (
        db.query(AnalysisRecord.media_type, func.count(AnalysisRecord.id))
        .group_by(AnalysisRecord.media_type)
        .all()
    )
    mod_map = {m: int(c) for m, c in modality_rows}
    modality_distribution = [
        {"name": "Image", "modality": "image", "count": mod_map.get("image", 0)},
        {"name": "Video", "modality": "video", "count": mod_map.get("video", 0)},
        {"name": "Audio", "modality": "audio", "count": mod_map.get("audio", 0)},
    ]

    verdict_distribution = [
        {"name": "Authentic (Real)", "count": int(real_count), "color": "#10B981"},
        {"name": "Manipulated / Synthetic", "count": int(fake_count), "color": "#EF4444"},
        {"name": "Uncertain", "count": int(uncertain_count), "color": "#F59E0B"},
    ]

    recent_rows = (
        db.query(AnalysisRecord)
        .order_by(desc(AnalysisRecord.created_at))
        .limit(8)
        .all()
    )
    recent_items = [
        AnalysisListItem(
            id=r.id,
            filename=r.filename,
            media_type=r.media_type,
            file_size_bytes=r.file_size_bytes,
            file_sha256=r.file_sha256,
            prediction_label=r.prediction_label,
            suspicion_score=r.suspicion_score,
            confidence=r.confidence,
            model_id=r.model_id,
            inference_mode=r.inference_mode,
            processing_duration_ms=r.processing_duration_ms,
            created_at=r.created_at,
        )
        for r in recent_rows
    ]

    eval_data = detection_service.get_evaluation_metrics()
    perf_overview = [
        {
            "model_id": m["model_id"],
            "architecture": m["architecture"],
            "modality": m["modality"],
            "accuracy": m["accuracy"],
            "f1_score": m["f1_score"],
            "roc_auc": m["roc_auc"],
            "test_samples": m["test_samples"],
        }
        for m in eval_data.get("models", [])
    ]

    return DashboardStatsResponse(
        total_analyses=int(total),
        real_media_detected=int(real_count),
        fake_media_detected=int(fake_count),
        uncertain_predictions=int(uncertain_count),
        average_suspicion_score=round(float(avg_score or 0.0), 2),
        average_processing_ms=round(float(avg_ms or 0.0), 2),
        modality_distribution=modality_distribution,
        verdict_distribution=verdict_distribution,
        recent_analyses=recent_items,
        model_performance_overview=perf_overview,
    )


@router.get("/settings")
def get_settings(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Retrieve current model and threshold settings plus system hardware telemetry."""
    cfg = detection_service.get_runtime_settings(db)
    return {
        "config": cfg,
        "system_info": {
            "app_name": settings.APP_NAME,
            "app_version": settings.APP_VERSION,
            "python_version": platform.python_version(),
            "platform": f"{platform.system()} {platform.release()}",
            "pytorch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "compute_device": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (x86_64 Optimized)"
            ),
            "image_checkpoint": settings.IMAGE_CHECKPOINT_PATH,
            "video_checkpoint": settings.VIDEO_CHECKPOINT_PATH,
            "audio_checkpoint": settings.AUDIO_CHECKPOINT_PATH,
        },
    }


@router.put("/settings")
def update_settings(payload: SettingsConfigPayload, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Update active model architectures, uncertainty thresholds, and Development Mode toggle."""
    if payload.uncertainty_threshold_low >= payload.uncertainty_threshold_high:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Lower uncertainty threshold must be strictly less than upper uncertainty threshold.",
        )
    updated = detection_service.update_runtime_settings(db, payload.model_dump())
    return {"status": "updated", "config": updated}


@router.get("/health")
def health_check(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """System health check endpoint."""
    status_info = detection_service.get_models_status(db)
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "operating_mode": status_info["operating_mode"],
        "device": status_info["device_available"],
        "all_checkpoints_ready": status_info["all_checkpoints_ready"],
        "models": status_info["models"],
    }

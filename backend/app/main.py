"""
FastAPI Entrypoint for DeepGuard AI — Deepfake & Synthetic Voice Detection Platform.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import router as api_v1_router
from backend.app.core.config import settings
from backend.app.core.security import RateLimitMiddleware
from backend.app.database.session import Base, engine
import backend.app.models.entities  # noqa: F401
from backend.app.services.detection_service import detection_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    detection_service.reload_models()
    yield


app = FastAPI(
    title="DeepGuard AI — Deepfake & Synthetic Voice Detection API",
    description=(
        "Academic-grade AI anti-fraud platform for detecting manipulated facial images, "
        "deepfake videos, and synthetic/cloned voices. Master M2I Cybersecurity & CEH — Group 9 "
        "(Amine Genin & Aymane Bensaadoun)."
    ),
    version=settings.APP_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(RateLimitMiddleware, max_requests_per_minute=settings.RATE_LIMIT_PER_MINUTE)

app.include_router(api_v1_router)


@app.get("/")
def root():
    return {
        "Application": settings.APP_NAME,
        "Version": settings.APP_VERSION,
        "Documentation": "/docs",
        "Health": "/api/v1/health",
        "Authors": ["Amine Genin", "Aymane Bensaadoun"],
        "Group": "Master M2I — Cybersecurity & CEH — Group 9",
    }


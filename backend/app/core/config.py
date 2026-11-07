"""
Application Configuration for DeepGuard AI using Pydantic Settings.
"""

from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    APP_NAME: str = "DeepGuard AI"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"

    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = 8000
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"

    DATABASE_URL: str = f"sqlite:///{(PROJECT_ROOT / 'backend' / 'deepguard.db').as_posix()}"

    MAX_IMAGE_SIZE_MB: int = 15
    MAX_VIDEO_SIZE_MB: int = 100
    MAX_AUDIO_SIZE_MB: int = 30
    MAX_VIDEO_FRAMES: int = 16
    RATE_LIMIT_PER_MINUTE: int = 120

    DEFAULT_VISUAL_MODEL: str = "efficientnet_b0"
    DEFAULT_AUDIO_MODEL: str = "speccnn_2d"
    UNCERTAINTY_THRESHOLD_LOW: float = 38.0
    UNCERTAINTY_THRESHOLD_HIGH: float = 62.0
    DEVICE: str = "auto"
    ALLOW_MOCK_INFERENCE: bool = False

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]


settings = Settings()


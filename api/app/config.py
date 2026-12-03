"""Configuration: .env first, sane defaults as fallback."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_API_KEY = "changeme-fraud-api-key"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    API_KEY: str = DEFAULT_API_KEY
    MODEL_PATH: str = "api/models/model.joblib"
    MODEL_NAME: str = "fraud-hgb"

    @property
    def model_abs_path(self) -> Path:
        p = Path(self.MODEL_PATH)
        return p if p.is_absolute() else ROOT / p

    @property
    def using_default_key(self) -> bool:
        return self.API_KEY == DEFAULT_API_KEY


settings = Settings()

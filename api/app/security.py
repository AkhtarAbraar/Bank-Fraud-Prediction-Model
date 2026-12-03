"""Static API-key auth via x-api-key header (constant-time compare)."""
import secrets

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

from api.app.config import settings

api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)


def require_api_key(x_api_key: str | None = Security(api_key_header)) -> None:
    if not x_api_key or not secrets.compare_digest(x_api_key, settings.API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

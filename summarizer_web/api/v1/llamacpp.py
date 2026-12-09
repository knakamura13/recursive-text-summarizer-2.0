from fastapi import APIRouter, Query

from summarizer_web.models.api import LlamaCppHealthResponse
from summarizer_web.services.llamacpp_service import check_health
from summarizer_web.services.settings_service import normalize_llamacpp_host

router = APIRouter(prefix="/llamacpp", tags=["llamacpp"])


@router.get("/health", response_model=LlamaCppHealthResponse)
def llamacpp_health(host: str | None = Query(default=None)) -> LlamaCppHealthResponse:
    """Check the saved llama-server, or a typed `host` without saving it."""
    return check_health(None if host is None else normalize_llamacpp_host(host))

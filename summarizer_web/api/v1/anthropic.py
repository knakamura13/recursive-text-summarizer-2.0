from fastapi import APIRouter

from summarizer_web.models.api import AnthropicStatusResponse
from summarizer_web.services.anthropic_service import key_status

router = APIRouter(prefix="/anthropic", tags=["anthropic"])


@router.get("/health", response_model=AnthropicStatusResponse)
def anthropic_health() -> AnthropicStatusResponse:
    return key_status()

"""Whether the server can send readings to Claude. The key never leaves the environment."""

from __future__ import annotations

from summarizer.providers.anthropic import API_KEY_ENV, anthropic_api_key_is_set
from summarizer_web.models.api import AnthropicStatusResponse

KEY_MISSING_MESSAGE = (
    f"Study summaries need a Claude API key. Set {API_KEY_ENV} in the environment the server "
    "runs in, then restart the server."
)


def key_is_set() -> bool:
    return anthropic_api_key_is_set()


def key_status() -> AnthropicStatusResponse:
    if key_is_set():
        return AnthropicStatusResponse(key_set=True, message="A Claude API key is set.")
    return AnthropicStatusResponse(key_set=False, message=KEY_MISSING_MESSAGE)

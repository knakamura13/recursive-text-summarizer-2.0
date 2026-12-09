"""llama-server (llama.cpp) for the web app: health, served models and a provider factory.

A llama-server serves one model under its ``--alias`` and has a fixed per-slot
context set by ``-c``. Health reports both, so Settings and the Run form can
offer the served name and show the window. `create_provider` is the one place
the web app builds a llama.cpp provider for health and preflight, so tests
replace it rather than the network.
"""

from __future__ import annotations

from summarizer.config import is_model_identity
from summarizer.providers.base import ProviderConnectionError, ProviderError, ProviderTimeoutError
from summarizer.providers.llamacpp import LlamaCppProvider
from summarizer_web.models.api import LlamaCppHealthResponse
from summarizer_web.services.settings_service import get_settings

LLAMACPP_TIMEOUT_SECONDS = 5.0
# Read on Settings, beside the address field, and in the Run form, whose
# Provider hint links to Settings, so it names the field and not the page.
START_HINT = "Start llama-server, or check the llama-server address."


def create_provider(host: str) -> LlamaCppProvider:
    return LlamaCppProvider(host=host)


def check_health(host: str | None = None) -> LlamaCppHealthResponse:
    host = get_settings().llamacpp_host if host is None else host
    provider = create_provider(host)
    try:
        served = provider.served_models(LLAMACPP_TIMEOUT_SECONDS)
        context = provider.slot_context(LLAMACPP_TIMEOUT_SECONDS)
    except (ProviderConnectionError, ProviderTimeoutError):
        return LlamaCppHealthResponse(
            connected=False, message=f"llama-server is not reachable at {host}. {START_HINT}", host=host
        )
    except ProviderError as error:
        reason = str(error).rstrip(".")
        return LlamaCppHealthResponse(
            connected=False,
            message=f"llama-server at {host} gave an unexpected answer: {reason}. {START_HINT}",
            host=host,
        )
    # A name the audit and the cache would refuse cannot be run, so it is not offered.
    models = sorted((name for name in served if is_model_identity(name)), key=str.casefold)
    serving = f" It serves {', '.join(models)}" if models else " It lists no usable model name"
    return LlamaCppHealthResponse(
        connected=True,
        message=f"Connected to llama-server at {host}.{serving} with a context of "
        f"{context:,} tokens per request.",
        host=host,
        models=models,
        context_length=context,
    )

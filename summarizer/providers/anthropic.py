"""Claude through the Anthropic SDK, for study summaries.

The key is read from `ANTHROPIC_API_KEY` alone. The SDK would also accept other
sign-ins found on the machine, and a Run must never bill one of those by
surprise. `ANTHROPIC_BASE_URL` is honored by the SDK, which tests use.

Answers are streamed because a summary of a long reading takes minutes. The
SDK repeats a request that can succeed on a second try, so no retry layer is
needed around this adapter.
"""

from __future__ import annotations

import base64
import os
from typing import Any

import anthropic

from summarizer.providers.base import (
    GenerationRequest,
    GenerationResult,
    OutputLimitError,
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderResponseError,
    ProviderServerError,
    ProviderTimeoutError,
)

API_KEY_ENV = "ANTHROPIC_API_KEY"
# When a safety filter declines a request, the API answers it with another
# model in the same call. Texts on mental health or crime can trip the filter.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class SpendLimitError(ProviderError):
    """The key's account or workspace has no money left for this request."""


class RefusedError(ProviderResponseError):
    """The model declined the reading for safety reasons."""


def anthropic_api_key_is_set() -> bool:
    return bool(os.environ.get(API_KEY_ENV, "").strip())


class AnthropicProvider:
    def __init__(self, *, effort: str = "medium", max_retries: int = 4) -> None:
        self._effort = effort
        self._max_retries = max_retries
        self._client: anthropic.Anthropic | None = None

    def _get_client(self) -> anthropic.Anthropic:
        if self._client is None:
            key = os.environ.get(API_KEY_ENV, "").strip()
            if not key:
                raise ProviderAuthenticationError(f"{API_KEY_ENV} is not set")
            self._client = anthropic.Anthropic(api_key=key, max_retries=self._max_retries)
        return self._client

    @staticmethod
    def _content(request: GenerationRequest) -> str | list[dict[str, Any]]:
        """The message: each picture after its name, then the text."""
        if not request.images:
            return request.input_text
        blocks: list[dict[str, Any]] = []
        for image in request.images:
            data = base64.standard_b64encode(image.data).decode("ascii")
            source = {"type": "base64", "media_type": image.media_type, "data": data}
            blocks += [{"type": "text", "text": f"{image.name}:"}, {"type": "image", "source": source}]
        return [*blocks, {"type": "text", "text": request.input_text}]

    def generate(self, request: GenerationRequest) -> GenerationResult:
        options: dict[str, Any] = {}
        if not request.model.startswith("claude-haiku"):
            options = {"betas": [_FALLBACK_BETA], "fallbacks": "default"}
        try:
            with self._get_client().beta.messages.stream(
                model=request.model,
                max_tokens=request.max_output_tokens or 64_000,
                system=request.instructions,
                messages=[{"role": "user", "content": self._content(request)}],
                output_config={"effort": self._effort},
                timeout=request.timeout_seconds,
                **options,
            ) as stream:
                message = stream.get_final_message()
        except anthropic.APITimeoutError as error:
            raise ProviderTimeoutError("Claude did not answer in time") from error
        except anthropic.APIConnectionError as error:
            raise ProviderConnectionError("the Claude API is not reachable") from error
        except anthropic.APIStatusError as error:
            raise _status_error(error) from error
        except anthropic.AnthropicError as error:
            raise ProviderError(f"the Claude API request failed: {type(error).__name__}") from error
        if message.stop_reason == "refusal":
            raise RefusedError("Claude declined to work on this reading")
        if message.stop_reason == "max_tokens":
            raise OutputLimitError("the answer was cut at the output limit")
        text = "".join(block.text for block in message.content if block.type == "text").strip()
        if not text:
            raise ProviderResponseError("Claude returned no text")
        usage = message.usage
        return GenerationResult(
            text=text,
            provider="anthropic",
            model=message.model,
            input_tokens=usage.input_tokens
            + (usage.cache_creation_input_tokens or 0)
            + (usage.cache_read_input_tokens or 0),
            output_tokens=usage.output_tokens,
            finish_status=message.stop_reason,
            request_id=getattr(message, "_request_id", None),
        )


def _status_error(error: anthropic.APIStatusError) -> ProviderError:
    status = error.status_code
    message = str(error.message)[:300]
    lowered = message.lower()
    if status == 402 or any(
        words in lowered for words in ("credit balance", "spend limit", "usage limit")
    ):
        return SpendLimitError(message)
    if status == 401:
        return ProviderAuthenticationError("Anthropic did not accept the API key")
    if status == 403:
        return ProviderAuthenticationError(f"the API key may not do this: {message}")
    if status == 429:
        return ProviderRateLimitError(message)
    if status == 408 or status == 504:
        return ProviderTimeoutError(message)
    if status >= 500:
        return ProviderServerError(message)
    return ProviderRequestError(message)

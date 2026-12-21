"""llama.cpp adapter over llama-server's OpenAI-compatible chat endpoint.

llama-server serves one model under the name given by `--alias` (or the file
name), turns a `response_format` JSON schema into a grammar, and reports its
per-slot context in `/props`. Behavior this module relies on was checked live
on llama-server build b12977 on 2026-12-06: `POST /v1/chat/completions` with a
`json_schema` response format, `chat_template_kwargs.enable_thinking` false
dropping the reasoning text of a Qwen template, `usage.prompt_tokens` and
`usage.completion_tokens`, `GET /v1/models` listing the alias as `data[].id`,
and `GET /props` giving `default_generation_settings.n_ctx`. The server needs
no credential, so the client sends none.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from threading import Lock
from typing import Any

import httpx

from summarizer.config import is_model_identity
from summarizer.providers.base import (
    GenerationRequest,
    GenerationResult,
    OutputLimitError,
    ProviderConnectionError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderResponseError,
    ProviderServerError,
    ProviderTimeoutError,
    normalize_output_text,
)
from summarizer.providers.local_schema import local_response_schema
from summarizer.safety import redact_text

DEFAULT_LLAMACPP_HOST = "http://127.0.0.1:8080"

_LABEL = "llama.cpp"
_ERROR_TYPE = re.compile(r"^[a-z_]{1,48}$")
_FINISH_REASON = re.compile(r"^[a-z_]{1,32}$")
_COMPLETION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _create_client(**kwargs: object) -> httpx.Client:
    return httpx.Client(**kwargs)  # type: ignore[arg-type]


def _json_or_none(response: httpx.Response) -> object:
    try:
        return response.json()
    except (ValueError, RecursionError):
        return None


def _count(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _error_type(payload: object) -> str | None:
    """The server's error type, a fixed identifier; its message is never copied."""
    error = payload.get("error") if isinstance(payload, Mapping) else None
    kind = error.get("type") if isinstance(error, Mapping) else None
    return kind if isinstance(kind, str) and _ERROR_TYPE.fullmatch(kind) else None


def _translate_error(status: int, payload: object) -> Exception:
    kind = _error_type(payload)
    if status == 429:
        return ProviderRateLimitError("llama-server request was rate limited")
    if status >= 500:
        # 503 is also the answer while the model is still loading, so it is
        # transient like any other server failure.
        return ProviderServerError(f"llama-server request failed (status {status})")
    if kind == "exceed_context_size_error":
        return ProviderRequestError(
            "llama-server rejected the request: the prompt exceeds its context "
            "window; lower the segment size or restart it with a larger -c"
        )
    detail = f" ({kind})" if kind else ""
    return ProviderRequestError(f"llama-server rejected the request (status {status}){detail}")


class ModelNotServedError(ProviderRequestError):
    """The server does not serve the model a run names."""

    def __init__(self, model: str, served: set[str]) -> None:
        self.model = model
        self.served = tuple(sorted(name for name in served if is_model_identity(name)))
        listed = f" it serves {', '.join(self.served)};" if self.served else ""
        super().__init__(
            f"llama-server does not serve {model!r}:{listed} start it with "
            f"--alias {model} or pass the served name to --model"
        )


class SlotContextTooSmallError(ProviderRequestError):
    """A requested context window exceeds the server's per-slot context."""

    def __init__(self, requested: int, maximum: int) -> None:
        self.requested = requested
        self.maximum = maximum
        super().__init__(
            f"requested context window {requested} exceeds llama-server's per-slot "
            f"context of {maximum} tokens; restart it with a larger -c"
        )


class LlamaCppProvider:
    """Generate through one running llama-server."""

    def __init__(
        self,
        host: str = DEFAULT_LLAMACPP_HOST,
        client_factory: Callable[..., httpx.Client] = _create_client,
    ) -> None:
        self._host = host
        self._client_factory = client_factory
        self._client: httpx.Client | None = None
        self._lock = Lock()
        self._request_count = 0

    @property
    def request_count(self) -> int:
        """Chat requests sent so far, counting retries and failures."""
        with self._lock:
            return self._request_count

    def configure_context_window(
        self,
        model: str,
        requested: int | None,
        *,
        timeout_seconds: float,
    ) -> int:
        """Check the server serves `model` and bound the window by its slot context.

        llama-server ignores the model name in a request, so a run naming a
        model the server does not serve would record the wrong model in its
        audit and cache keys. The check here refuses that before any request.
        """
        served = self.served_models(timeout_seconds)
        if model not in served:
            raise ModelNotServedError(model, served)
        maximum = self.slot_context(timeout_seconds)
        selected = maximum if requested is None else requested
        if selected <= 0 or selected > maximum:
            raise SlotContextTooSmallError(selected, maximum)
        return selected

    def served_models(self, timeout_seconds: float) -> set[str]:
        """Every name the server answers to: each model's id and its aliases."""
        payload = self._get_json("/v1/models", timeout_seconds, "model listing")
        data = payload.get("data")
        if not isinstance(data, list):
            raise ProviderResponseError("llama-server model listing was malformed")
        names: set[str] = set()
        for entry in data:
            if not isinstance(entry, Mapping):
                continue
            for name in (entry.get("id"), *(entry.get("aliases") or ())):
                if isinstance(name, str) and name:
                    names.add(name)
        return names

    def slot_context(self, timeout_seconds: float) -> int:
        """The per-slot context in tokens, which bounds every request."""
        payload = self._get_json("/props", timeout_seconds, "properties")
        settings = payload.get("default_generation_settings")
        n_ctx = settings.get("n_ctx") if isinstance(settings, Mapping) else None
        if not isinstance(n_ctx, int) or isinstance(n_ctx, bool) or n_ctx <= 0:
            raise ProviderResponseError(
                "llama-server properties did not contain a valid context length"
            )
        return n_ctx

    def _get_json(self, path: str, timeout_seconds: float, what: str) -> Mapping[str, Any]:
        try:
            response = self._get_client().get(path, timeout=timeout_seconds)
        except httpx.TimeoutException as error:
            raise ProviderTimeoutError(f"llama-server {what} request timed out") from error
        except httpx.RequestError as error:
            raise ProviderConnectionError(
                "llama-server connection failed; confirm it is running at the configured host"
            ) from error
        if response.status_code != 200:
            raise _translate_error(response.status_code, _json_or_none(response))
        payload = _json_or_none(response)
        if not isinstance(payload, Mapping):
            raise ProviderResponseError(f"llama-server {what} was malformed")
        return payload

    def generate(self, request: GenerationRequest) -> GenerationResult:
        client = self._get_client()
        try:
            payload = json.dumps(
                self._request_body(request),
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError) as error:
            raise ProviderRequestError(
                "llama-server request could not be encoded as JSON"
            ) from error
        with self._lock:
            self._request_count += 1
        try:
            response = client.post(
                "/v1/chat/completions",
                content=payload,
                headers={"Content-Type": "application/json"},
                timeout=request.timeout_seconds,
            )
        except httpx.TimeoutException as error:
            raise ProviderTimeoutError("llama-server request timed out") from error
        except httpx.RequestError as error:
            raise ProviderConnectionError(
                "llama-server connection failed; confirm it is running at the configured host"
            ) from error
        return self._result(response, request)

    @staticmethod
    def _request_body(request: GenerationRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": request.model,
            "messages": [
                {"role": "system", "content": request.instructions},
                {"role": "user", "content": request.input_text},
            ],
            "stream": False,
            # Every request asks for a record or prose, never a reasoning
            # trace. Templates without the switch ignore it.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if request.max_output_tokens is not None:
            body["max_tokens"] = request.max_output_tokens
        if request.response_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.schema_name,
                    "schema": local_response_schema(request, provider_label=_LABEL),
                },
            }
        return body

    @staticmethod
    def _result(response: httpx.Response, request: GenerationRequest) -> GenerationResult:
        payload = _json_or_none(response)
        status = response.status_code
        if status >= 400:
            raise _translate_error(status, payload)
        if status != 200 or not isinstance(payload, Mapping):
            raise ProviderResponseError("llama-server returned a malformed response")
        choices = payload.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        if not isinstance(choice, Mapping):
            raise ProviderResponseError("llama-server response did not contain a choice")
        finish_reason = choice.get("finish_reason")
        if finish_reason == "length":
            # A record cut off part-way is unparseable JSON, and calling it
            # malformed output hides the one fact that explains it.
            limit = (
                f"the configured output token limit of {request.max_output_tokens}"
                if request.max_output_tokens is not None
                else "the server's output limit"
            )
            raise OutputLimitError(
                f"llama-server stopped at {limit}; the response is incomplete"
            )
        if finish_reason not in (None, "stop"):
            reason = (
                finish_reason
                if isinstance(finish_reason, str) and _FINISH_REASON.fullmatch(finish_reason)
                else "an unrecognized reason"
            )
            raise ProviderResponseError(f"llama-server response finished with {reason}")
        message = choice.get("message")
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, str) or not content.strip():
            raise ProviderResponseError("llama-server response did not contain valid text")
        usage = payload.get("usage")
        usage = usage if isinstance(usage, Mapping) else {}
        model = payload.get("model")
        completion_id = payload.get("id")
        return GenerationResult(
            text=normalize_output_text(content, request),
            provider="llamacpp",
            model=model if isinstance(model, str) and is_model_identity(model) else request.model,
            input_tokens=_count(usage.get("prompt_tokens")),
            output_tokens=_count(usage.get("completion_tokens")),
            finish_status=finish_reason if isinstance(finish_reason, str) else None,
            request_id=(
                completion_id
                if isinstance(completion_id, str)
                and _COMPLETION_ID.fullmatch(completion_id)
                and redact_text(completion_id) == completion_id
                else None
            ),
        )

    def _get_client(self) -> httpx.Client:
        client = self._client
        if client is not None:
            return client
        with self._lock:
            if self._client is None:
                try:
                    self._client = self._client_factory(
                        base_url=self._host,
                        headers={"Accept": "application/json"},
                        follow_redirects=False,
                    )
                except (ImportError, OSError, ValueError) as error:
                    raise ProviderRequestError(
                        "llama-server client could not be configured; check the host "
                        "and the proxy environment variables"
                    ) from error
            return self._client

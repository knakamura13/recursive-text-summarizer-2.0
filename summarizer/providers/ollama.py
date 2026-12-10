from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from threading import Lock
from typing import Any

import httpx
import ollama
from pydantic import ValidationError

from summarizer.providers.base import (
    GenerationRequest,
    GenerationResult,
    ProviderConnectionError,
    ProviderRateLimitError,
    ProviderRequestError,
    OutputLimitError,
    PromptBudgetExceededError,
    ProviderResponseError,
    ProviderServerError,
    ProviderTimeoutError,
    normalize_output_text,
)
from summarizer.providers.local_schema import local_response_schema


def _create_client(**kwargs: object) -> object:
    return ollama.Client(**kwargs)


DEFAULT_OLLAMA_CONTEXT_WINDOW = 32_768


class OllamaProvider:
    def __init__(
        self,
        host: str = "http://localhost:11434",
        client_factory: Callable[..., object] = _create_client,
    ) -> None:
        self._host = host
        self._client_factory = client_factory
        self._clients: dict[float, Any] = {}
        self._context_windows: dict[str, int] = {}
        self._clients_lock = Lock()

    def configure_context_window(
        self,
        model: str,
        requested: int | None,
        *,
        timeout_seconds: float,
    ) -> int:
        """Select and enforce a context no larger than the model architecture."""
        try:
            response = self._get_client(timeout_seconds).show(model)
        except httpx.TimeoutException as error:
            raise ProviderTimeoutError("Ollama model inspection timed out") from error
        except (ConnectionError, httpx.TransportError) as error:
            raise ProviderConnectionError(
                "Ollama connection failed; confirm the service is running"
            ) from error
        except ollama.ResponseError as error:
            if error.status_code == 404:
                raise ProviderRequestError(
                    "Ollama model was not found; pull it before retrying"
                ) from error
            raise ProviderRequestError("Ollama rejected model inspection") from error
        except ollama.RequestError as error:
            raise ProviderRequestError("Ollama model inspection was invalid") from error
        except (json.JSONDecodeError, ValidationError) as error:
            raise ProviderResponseError(
                "Ollama returned malformed model metadata"
            ) from error

        modelinfo = getattr(response, "modelinfo", None)
        architecture = (
            modelinfo.get("general.architecture")
            if isinstance(modelinfo, Mapping)
            else None
        )
        maximum = (
            modelinfo.get(f"{architecture}.context_length")
            if isinstance(architecture, str)
            else None
        )
        if not isinstance(maximum, int) or maximum <= 0:
            raise ProviderResponseError(
                "Ollama model metadata did not contain a valid context length"
            )
        selected = (
            min(maximum, DEFAULT_OLLAMA_CONTEXT_WINDOW)
            if requested is None
            else requested
        )
        if selected <= 0 or selected > maximum:
            raise ProviderRequestError(
                f"requested context window {selected} exceeds the model maximum {maximum}"
            )
        with self._clients_lock:
            self._context_windows[model] = selected
        return selected

    def generate(self, request: GenerationRequest) -> GenerationResult:
        arguments: dict[str, Any] = {
            "model": request.model,
            "messages": [
                {
                    "role": "system",
                    "content": request.instructions,
                },
                {"role": "user", "content": request.input_text},
            ],
            "stream": False,
            "think": False,
        }
        with self._clients_lock:
            context_window = self._context_windows.get(request.model)
        options: dict[str, int] = {}
        if context_window is not None:
            options["num_ctx"] = context_window
        if request.max_output_tokens is not None:
            options["num_predict"] = request.max_output_tokens
        if options:
            arguments["options"] = options
        if request.response_schema is not None:
            # Ollama supports constraints beyond the subset accepted by the
            # hosted adapter. Callers still parse and validate defensively.
            arguments["format"] = local_response_schema(request, provider_label="Ollama")

        try:
            response = self._get_client(request.timeout_seconds).chat(**arguments)
        except httpx.TimeoutException as error:
            raise ProviderTimeoutError("Ollama request timed out") from error
        except (ConnectionError, httpx.TransportError) as error:
            raise ProviderConnectionError(
                "Ollama connection failed; confirm the service is running"
            ) from error
        except ollama.ResponseError as error:
            status_code = error.status_code
            if status_code == 404:
                raise ProviderRequestError(
                    "Ollama model was not found; pull it before retrying"
                ) from error
            if status_code == 429:
                raise ProviderRateLimitError(
                    "Ollama request was rate limited"
                ) from error
            if status_code >= 500:
                raise ProviderServerError(
                    "Ollama server request failed"
                ) from error
            raise ProviderRequestError(
                "Ollama rejected the request"
            ) from error
        except ollama.RequestError as error:
            raise ProviderRequestError(
                "Ollama request was invalid"
            ) from error
        except (json.JSONDecodeError, ValidationError) as error:
            raise ProviderResponseError(
                "Ollama returned a malformed response"
            ) from error

        if getattr(response, "done", None) is not True:
            raise ProviderResponseError(
                "Ollama response did not complete"
            )
        if getattr(response, "done_reason", None) == "length":
            # A record cut off part-way is unparseable JSON, and calling it
            # malformed output hides the one fact that explains it.
            limit = (
                f"the configured output token limit of {request.max_output_tokens}"
                if request.max_output_tokens is not None
                else "the model's output limit"
            )
            raise OutputLimitError(
                f"Ollama stopped at {limit}; the response is incomplete"
            )
        message = getattr(response, "message", None)
        output_text = getattr(message, "content", None)
        if not isinstance(output_text, str) or not output_text.strip():
            raise ProviderResponseError(
                "Ollama response did not contain valid text"
            )

        self._check_prompt_budget(
            response, context_window=context_window, request=request
        )

        model = getattr(response, "model", None) or request.model
        if not isinstance(model, str) or not model.strip():
            raise ProviderResponseError(
                "Ollama response contained invalid metadata"
            )

        try:
            return GenerationResult(
                text=normalize_output_text(output_text, request),
                provider="ollama",
                model=model,
                input_tokens=getattr(response, "prompt_eval_count", None),
                output_tokens=getattr(response, "eval_count", None),
                finish_status=getattr(response, "done_reason", None),
                request_id=None,
            )
        except (TypeError, ValueError) as error:
            raise ProviderResponseError(
                "Ollama response contained invalid metadata"
            ) from error

    @staticmethod
    def _check_prompt_budget(
        response: object,
        *,
        context_window: int | None,
        request: GenerationRequest,
    ) -> None:
        """Fail when Ollama evaluated more prompt than the budget allows.

        Ollama truncates an over-long prompt instead of rejecting it, and logs
        that only at debug level. Every budgeted request reserves its output
        allowance plus a safety margin, so its prompt holds at most
        `num_ctx - num_predict` tokens. More than that means the token counter
        undercounted for this model or the input was truncated.

        Prompt caching reuses a KV prefix and can only lower
        `prompt_eval_count`, never raise it, so a cache hit cannot trip this.
        It may hide truncation on a cached request, which is acceptable here.
        """
        evaluated = getattr(response, "prompt_eval_count", None)
        if (
            context_window is None
            or isinstance(evaluated, bool)
            or not isinstance(evaluated, int)
        ):
            return
        output = request.max_output_tokens
        limit = context_window if output is None else context_window - output
        if limit <= 0:
            # An allowance that fills the window cannot have been budgeted,
            # so only a prompt that fills the whole window proves a problem.
            limit = context_window
            output = None
        if evaluated <= limit:
            return
        held = (
            f"num_ctx {context_window:,}"
            if output is None
            else f"num_ctx {context_window:,} and num_predict {output:,}"
        )
        raise PromptBudgetExceededError(
            f"Ollama evaluated {evaluated:,} prompt tokens, more than the "
            f"{limit:,} a request with {held} can hold; the token count is "
            "too low for this model or Ollama truncated the input. Check the "
            "model's token counter, or set --context-window."
        )

    def _get_client(self, timeout_seconds: float) -> Any:
        client = self._clients.get(timeout_seconds)
        if client is not None:
            return client
        with self._clients_lock:
            client = self._clients.get(timeout_seconds)
            if client is None:
                client = self._client_factory(
                    host=self._host,
                    timeout=timeout_seconds,
                )
                self._clients[timeout_seconds] = client
            return client

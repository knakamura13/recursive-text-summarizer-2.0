"""The Claude adapter against a scripted HTTP transport."""

from __future__ import annotations

import json
from dataclasses import replace

import anthropic
import httpx2
import pytest

from summarizer.providers import anthropic as adapter
from summarizer.providers.base import (
    GenerationRequest,
    OutputLimitError,
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderServerError,
    RequestImage,
)

KEY = "test-key-not-real"


def sse(stop_reason: str = "end_turn", text: str = "Line one.\n\n- Line two.") -> bytes:
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-6",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 100, "cache_read_input_tokens": 20, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 30},
        },
        {"type": "message_stop"},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def request(model: str = "claude-sonnet-5-6") -> GenerationRequest:
    return GenerationRequest(
        model=model,
        instructions="System.",
        input_text="Prompt.",
        timeout_seconds=30,
        max_output_tokens=5000,
    )


def provider(monkeypatch: pytest.MonkeyPatch, handler) -> adapter.AnthropicProvider:
    monkeypatch.setenv(adapter.API_KEY_ENV, KEY)
    made = adapter.AnthropicProvider(max_retries=0)
    made._client = anthropic.Anthropic(
        api_key=KEY,
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return made


def test_a_streamed_answer_keeps_its_line_breaks_and_counts_tokens(monkeypatch) -> None:
    sent = {}

    def handler(http_request):
        sent.update(json.loads(http_request.content))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=sse())

    result = provider(monkeypatch, handler).generate(request())

    assert result.text == "Line one.\n\n- Line two."
    assert (result.input_tokens, result.output_tokens) == (120, 30)
    assert result.model == "claude-sonnet-5-6"
    assert sent["max_tokens"] == 5000
    assert sent["system"] == "System."
    assert sent["output_config"] == {"effort": "medium"}
    assert sent["fallbacks"] == "default"


def test_pictures_come_before_the_text_each_after_its_name(monkeypatch) -> None:
    sent = {}

    def handler(http_request):
        sent.update(json.loads(http_request.content))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=sse())

    claude = provider(monkeypatch, handler)
    claude.generate(replace(request(), images=(RequestImage("Page 7", "image/png", b"\x89PNG"),)))

    source = {"type": "base64", "media_type": "image/png", "data": "iVBORw=="}
    assert sent["messages"][0]["content"] == [
        {"type": "text", "text": "Page 7:"},
        {"type": "image", "source": source},
        {"type": "text", "text": "Prompt."},
    ]

    claude.generate(request())
    assert sent["messages"][0]["content"] == "Prompt."


def test_haiku_is_asked_without_a_fallback(monkeypatch) -> None:
    sent = {}

    def handler(http_request):
        sent.update(json.loads(http_request.content))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=sse())

    provider(monkeypatch, handler).generate(request("claude-haiku-5-5"))

    assert "fallbacks" not in sent


@pytest.mark.parametrize(
    ("reason", "expected"),
    [("max_tokens", OutputLimitError), ("refusal", adapter.RefusedError)],
)
def test_an_incomplete_answer_is_an_error(monkeypatch, reason, expected) -> None:
    def handler(_):
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse(reason)
        )

    with pytest.raises(expected):
        provider(monkeypatch, handler).generate(request())


@pytest.mark.parametrize(
    ("status", "message", "expected"),
    [
        (401, "invalid x-api-key", ProviderAuthenticationError),
        (403, "not allowed", ProviderAuthenticationError),
        (400, "Your credit balance is too low", adapter.SpendLimitError),
        (400, "You have reached your specified API usage limits", adapter.SpendLimitError),
        (402, "pay", adapter.SpendLimitError),
        (429, "slow down", ProviderRateLimitError),
        (400, "bad field", ProviderRequestError),
        (529, "overloaded", ProviderServerError),
    ],
)
def test_http_errors_become_provider_errors(monkeypatch, status, message, expected) -> None:
    def handler(_):
        body = {"type": "error", "error": {"type": "some_error", "message": message}}
        return httpx2.Response(status, json=body)

    with pytest.raises(expected) as caught:
        provider(monkeypatch, handler).generate(request())
    assert KEY not in str(caught.value)


def test_a_lost_connection_is_a_connection_error(monkeypatch) -> None:
    def handler(_):
        raise httpx2.ConnectError("no route")

    with pytest.raises(ProviderConnectionError):
        provider(monkeypatch, handler).generate(request())


def test_no_key_means_no_request_even_with_another_sign_in(monkeypatch) -> None:
    monkeypatch.delenv(adapter.API_KEY_ENV, raising=False)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "another-sign-in")

    assert not adapter.anthropic_api_key_is_set()
    with pytest.raises(ProviderAuthenticationError):
        adapter.AnthropicProvider().generate(request())

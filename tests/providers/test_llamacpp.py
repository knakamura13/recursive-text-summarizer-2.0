"""llama.cpp adapter and llama-server token counter tests.

Requests go through a real `httpx.Client` with a mock transport, so the paths
and JSON bodies asserted here are the bytes that would be sent. The response
shapes were copied from llama-server build b12977 on 2026-12-06.
"""

import json

import httpx
import pytest

from summarizer.cli import build_counter, build_provider, parse_args
from summarizer.config import AppConfig
from summarizer.providers.base import (
    GenerationRequest,
    ProviderConnectionError,
    ProviderRequestError,
    OutputLimitError,
    ProviderResponseError,
    ProviderServerError,
    ProviderTimeoutError,
)
from summarizer.providers.llamacpp import LlamaCppProvider
from summarizer.summaries import leaf_summary_schema
from summarizer.tokenization import (
    ConservativeUtf8TokenCounter,
    LlamaServerTokenCounter,
    TokenAccountingError,
    resolve_token_counter,
)

HOST = "http://127.0.0.1:8090"
MODEL = "qwen4-35b-a3b-ud-iq2-m"
SOURCE_TEXT = "Distinctive source passage that must never appear in an error."
REQUEST = GenerationRequest(
    model=MODEL,
    instructions="Summarize accurately.",
    input_text=SOURCE_TEXT,
    timeout_seconds=30,
    max_output_tokens=512,
)


def completion(content: str = '{"summary": "ok"}', finish: str = "stop") -> dict[str, object]:
    return {
        "id": "chatcmpl-Xyz123",
        "model": MODEL,
        "choices": [
            {"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": content}}
        ],
        "usage": {"prompt_tokens": 48, "completion_tokens": 13, "total_tokens": 61},
    }


def provider_for(handler) -> tuple[LlamaCppProvider, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    def client_factory(**kwargs: object) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(respond), **kwargs)

    return LlamaCppProvider(HOST, client_factory=client_factory), requests


def test_sends_one_chat_request_without_thinking_and_records_usage() -> None:
    provider, requests = provider_for(lambda _: httpx.Response(200, json=completion()))

    result = provider.generate(REQUEST)

    [sent] = requests
    assert str(sent.url) == f"{HOST}/v1/chat/completions"
    body = json.loads(sent.content)
    assert body == {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "Summarize accurately."},
            {"role": "user", "content": SOURCE_TEXT},
        ],
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 512,
    }
    assert (result.provider, result.model, result.text) == ("llamacpp", MODEL, '{"summary": "ok"}')
    assert (result.input_tokens, result.output_tokens) == (48, 13)
    assert (result.finish_status, result.request_id) == ("stop", "chatcmpl-Xyz123")
    assert provider.request_count == 1


def test_a_summary_schema_is_sent_with_the_local_decoder_constraints() -> None:
    provider, requests = provider_for(lambda _: httpx.Response(200, json=completion()))
    request = GenerationRequest(
        model=MODEL,
        instructions="Summarize accurately.",
        input_text=SOURCE_TEXT,
        timeout_seconds=30,
        operation_id="S000001",
        response_schema=leaf_summary_schema(),
        schema_name="leaf_summary",
        expected_summary_level=0,
    )

    provider.generate(request)

    response_format = json.loads(requests[0].content)["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "leaf_summary"
    schema = response_format["json_schema"]["schema"]
    assert schema["properties"]["summary"]["minLength"] == 1
    assert schema["properties"]["level"]["enum"] == [0]


def test_a_response_cut_at_the_output_limit_names_the_limit() -> None:
    provider, _ = provider_for(lambda _: httpx.Response(200, json=completion('{"summ', "length")))

    with pytest.raises(OutputLimitError, match="output token limit of 512"):
        provider.generate(REQUEST)


def test_an_oversized_prompt_gets_a_hint_and_no_server_text() -> None:
    body = {
        "error": {
            "code": 400,
            "message": f"request ({SOURCE_TEXT}) exceeds the available context size",
            "type": "exceed_context_size_error",
        }
    }
    provider, _ = provider_for(lambda _: httpx.Response(400, json=body))

    with pytest.raises(ProviderRequestError, match="exceeds its context window") as error:
        provider.generate(REQUEST)

    assert SOURCE_TEXT not in str(error.value)


@pytest.mark.parametrize(
    ("respond", "expected"),
    [
        (lambda _: httpx.Response(503, json={"error": {"type": "unavailable_error"}}), ProviderServerError),
        (lambda _: httpx.Response(400, json={"error": {"type": "invalid_request_error"}}), ProviderRequestError),
        (lambda _: httpx.Response(200, json={"choices": []}), ProviderResponseError),
        (lambda _: httpx.Response(200, json=completion("  ")), ProviderResponseError),
    ],
)
def test_failures_map_to_provider_errors(respond, expected) -> None:
    provider, _ = provider_for(respond)

    with pytest.raises(expected):
        provider.generate(REQUEST)


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (httpx.ConnectError("refused"), ProviderConnectionError),
        (httpx.ReadTimeout("slow"), ProviderTimeoutError),
    ],
)
def test_transport_failures_are_transient(raised, expected) -> None:
    def respond(_: httpx.Request) -> httpx.Response:
        raise raised

    provider, _ = provider_for(respond)

    with pytest.raises(expected):
        provider.generate(REQUEST)


def server(n_ctx: int = 32768, served: str = MODEL):
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": served, "aliases": [served]}]})
        if request.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": n_ctx}})
        return httpx.Response(404)

    return respond


def test_the_window_defaults_to_the_slot_context_and_is_bounded_by_it() -> None:
    provider, _ = provider_for(server(n_ctx=32768))

    assert provider.configure_context_window(MODEL, None, timeout_seconds=5) == 32768
    assert provider.configure_context_window(MODEL, 16384, timeout_seconds=5) == 16384
    with pytest.raises(ProviderRequestError, match="per-slot context of 32768"):
        provider.configure_context_window(MODEL, 65536, timeout_seconds=5)


def test_a_model_the_server_does_not_serve_is_refused_before_any_request() -> None:
    provider, requests = provider_for(server(served="other-model"))

    with pytest.raises(ProviderRequestError, match="serves other-model"):
        provider.configure_context_window(MODEL, None, timeout_seconds=5)

    assert all(request.url.path != "/v1/chat/completions" for request in requests)


def tokenizer(tokens_for=lambda text: list(range(len(text.split())))):
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/tokenize"
        body = json.loads(request.content)
        assert body["add_special"] is False
        return httpx.Response(200, json={"tokens": tokens_for(body["content"])})

    return lambda **kwargs: httpx.Client(transport=httpx.MockTransport(respond), **kwargs)


def test_the_counter_counts_with_the_server_and_names_its_tokenizer() -> None:
    counter = LlamaServerTokenCounter.for_host(HOST, client_factory=tokenizer())
    same = LlamaServerTokenCounter.for_host(HOST, client_factory=tokenizer())
    other = LlamaServerTokenCounter.for_host(
        HOST, client_factory=tokenizer(lambda text: [7] * len(text))
    )

    assert counter.count("one two three") == 3
    assert counter.exact and not counter.monotonic
    assert counter.identity.startswith("llama-server:")
    assert counter.identity == same.identity != other.identity
    text = "one two three four five six"
    assert counter.fitting_prefix(text, 0, len(text), 3) == len("one two three ")


def test_a_malformed_tokenize_answer_is_a_counting_error() -> None:
    with pytest.raises(TokenAccountingError, match="malformed"):
        LlamaServerTokenCounter.for_host(HOST, client_factory=tokenizer(lambda _: ["a"]))


@pytest.fixture
def server_down(monkeypatch: pytest.MonkeyPatch) -> None:
    real_client = httpx.Client

    def refuse(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: real_client(transport=httpx.MockTransport(refuse), **kwargs)
    )


def test_an_unreachable_server_falls_back_to_the_byte_count_with_a_reason(server_down) -> None:
    counter = resolve_token_counter(provider="llamacpp", model=MODEL, llamacpp_host=HOST)

    assert isinstance(counter, ConservativeUtf8TokenCounter)
    assert "could not be reached" in counter.reason


def test_the_cli_requires_a_model_and_keeps_the_host_to_llamacpp_runs(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "in.txt"
    source.write_text("Text.", encoding="utf-8")
    common = ["--input", str(source), "--output", str(tmp_path / "out.txt")]

    with pytest.raises(SystemExit):
        parse_args([*common, "--provider", "llamacpp"])
    assert "--model is required with --provider llamacpp" in capsys.readouterr().err

    app = parse_args(
        [*common, "--provider", "llamacpp", "--model", MODEL, "--llamacpp-host", HOST]
    ).app
    assert (app.provider, app.llamacpp_host, app.ollama_host) == ("llamacpp", HOST, "")
    assert parse_args([*common, "--llamacpp-host", HOST]).app.llamacpp_host == ""

    built: list[str] = []
    build_provider(app, llamacpp_factory=lambda host: built.append(host) or object())
    assert built == [HOST]


def test_the_app_config_ties_the_host_to_the_llamacpp_provider(server_down) -> None:
    with pytest.raises(ValueError, match="llamacpp_host must not be empty"):
        AppConfig(provider="llamacpp", model=MODEL)
    with pytest.raises(ValueError, match="only valid for the llamacpp provider"):
        AppConfig(provider="openai", llamacpp_host=HOST)
    assert isinstance(
        build_counter(AppConfig(provider="llamacpp", model=MODEL, llamacpp_host=HOST)),
        ConservativeUtf8TokenCounter,
    )


def test_a_llamacpp_budget_reserves_room_for_the_local_schema_like_ollama() -> None:
    from summarizer.budget import select_strategy
    from summarizer.config import StrategyConfig
    from summarizer.ingestion import ingest_text

    document = ingest_text("Some source text.")
    config = StrategyConfig(context_window=32_768)

    def capacity(provider: str) -> int:
        report = select_strategy(
            document, ConservativeUtf8TokenCounter(), provider=provider, model=MODEL, config=config
        )
        return report.usable_input_capacity

    assert capacity("llamacpp") == capacity("ollama") < capacity("openai")

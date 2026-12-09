"""llama.cpp in the web app: settings, health, preflight, the worker and its failures.

A fake llama-server answers over httpx.MockTransport: `/v1/models` lists the
served alias, `/props` gives the per-slot context and `/tokenize` splits on
whitespace, so the provider and the exact token counter take their real paths.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import summarizer_web.worker.runner as runner
from summarizer.providers.base import ProviderConnectionError
from summarizer.providers.llamacpp import LlamaCppProvider, ModelNotServedError
from summarizer.tokenization import LlamaServerTokenCounter
from summarizer_web.models.api import RunConfig
from summarizer_web.services import llamacpp_service
from summarizer_web.services.events_service import start_attempt
from summarizer_web.worker.runner import classify_failure
from tests.support.web_runs import ScriptedProvider
from tests.support.web_runs import seed_document as seed_run_document
from tests.support.web_runs import seed_run
from tests.support.web_views import csrf_headers, seed_document, web_client

MODEL = "qwen4-35b-a3b-ud-q4-k-m"
HOST = "http://127.0.0.1:8080"
SHORT_TEXT = "The bridge deck spans 200 feet across the river. Engineers inspected it in 1998."


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    with web_client(tmp_path, monkeypatch) as test_client:
        yield test_client


def fake_server(
    monkeypatch: pytest.MonkeyPatch,
    *,
    served: tuple[str, ...] = (MODEL,),
    n_ctx: int = 32_768,
    down: bool = False,
) -> list[str]:
    """Answer the web app's llama-server provider and token counter; return the paths asked."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.url.host}:{request.url.port}{request.url.path}")
        if down:
            raise httpx.ConnectError("connection refused", request=request)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": name} for name in served]})
        if request.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": n_ctx}})
        if request.url.path == "/tokenize":
            content = __import__("json").loads(request.content)["content"]
            return httpx.Response(200, json={"tokens": list(range(len(content.split())))})
        return httpx.Response(404)

    def factory(**kwargs: object) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handler), **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        llamacpp_service,
        "create_provider",
        lambda host: LlamaCppProvider(host=host, client_factory=factory),
    )
    original = LlamaServerTokenCounter.for_host.__func__  # type: ignore[attr-defined]
    monkeypatch.setattr(
        LlamaServerTokenCounter,
        "for_host",
        classmethod(lambda cls, host, **_: original(cls, host, client_factory=factory)),
    )
    return seen


def preflight(client: TestClient, **config: object) -> dict:
    response = client.post(
        "/api/v1/preflight",
        json={"document_id": "doc-1", "config": {"provider": "llamacpp", "model": MODEL, **config}},
        headers=csrf_headers(client),
    )
    assert response.status_code == 200
    return response.json()


def codes(notices: list[dict]) -> list[str]:
    return [notice["code"] for notice in notices]


# --- configuration and settings --------------------------------------------------------


def test_run_config_accepts_llamacpp_and_trims_the_served_name() -> None:
    config = RunConfig.model_validate({"provider": "llamacpp", "model": f"  {MODEL} "})

    assert (config.provider, config.model) == ("llamacpp", MODEL)


@pytest.mark.parametrize(
    "values",
    [
        {"provider": "llamacpp", "model": "two words"},
        {"provider": "llamacpp", "openrouter_upstream": "deepinfra"},
    ],
)
def test_run_config_rejects_an_unrecordable_name_or_an_openrouter_pin(values: dict) -> None:
    with pytest.raises(ValidationError):
        RunConfig.model_validate(values)


def test_a_fresh_install_points_at_the_default_llama_server(client: TestClient) -> None:
    assert client.get("/api/v1/settings").json()["llamacpp_host"] == HOST


def test_the_llama_server_host_is_saved_without_a_trailing_slash(client: TestClient) -> None:
    response = client.patch(
        "/api/v1/settings",
        json={"llamacpp_host": "http://127.0.0.1:8090/"},
        headers=csrf_headers(client),
    )

    assert response.status_code == 200
    settings = client.get("/api/v1/settings").json()
    assert settings["llamacpp_host"] == "http://127.0.0.1:8090"
    assert settings["ollama_host"] == "http://localhost:11434"


def test_an_invalid_llama_server_host_is_a_422_naming_its_field(client: TestClient) -> None:
    response = client.patch(
        "/api/v1/settings", json={"llamacpp_host": "localhost:8080"}, headers=csrf_headers(client)
    )

    assert response.status_code == 422
    assert response.json()["details"] == {"field": "llamacpp_host"}
    assert "llama-server" in response.json()["message"]


def test_a_llamacpp_default_persists_through_settings(client: TestClient) -> None:
    client.patch(
        "/api/v1/settings",
        json={"defaults": {"provider": "llamacpp", "model": MODEL}},
        headers=csrf_headers(client),
    )

    defaults = client.get("/api/v1/settings").json()["defaults"]
    assert (defaults["provider"], defaults["model"]) == ("llamacpp", MODEL)


# --- health ------------------------------------------------------------------------------


def test_health_reports_the_served_names_and_the_slot_context(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_server(monkeypatch, served=(MODEL, "two words"), n_ctx=32_768)

    body = client.get("/api/v1/llamacpp/health").json()

    assert body["connected"] is True
    assert body["host"] == HOST
    # A name the audit could not record is not offered.
    assert body["models"] == [MODEL]
    assert body["context_length"] == 32_768
    assert MODEL in body["message"] and "32,768" in body["message"]


def test_health_checks_a_typed_host_without_saving_it(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = fake_server(monkeypatch)

    body = client.get("/api/v1/llamacpp/health", params={"host": "http://127.0.0.1:8090/"}).json()

    assert body["host"] == "http://127.0.0.1:8090"
    assert seen[0].startswith("127.0.0.1:8090/")
    assert client.get("/api/v1/settings").json()["llamacpp_host"] == HOST


def test_health_explains_an_unreachable_server(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_server(monkeypatch, down=True)

    body = client.get("/api/v1/llamacpp/health").json()

    assert body["connected"] is False
    assert body["models"] == [] and body["context_length"] is None
    assert body["message"].startswith(f"llama-server is not reachable at {body['host']}.")
    assert llamacpp_service.START_HINT in body["message"]
    # Settings shows this message beside the address field, so it must not send the user to Settings.
    assert "Settings" not in body["message"]
    assert "llama-server address" in body["message"]


# --- preflight -----------------------------------------------------------------------------


def test_preflight_uses_the_slot_context_and_exact_counts_without_asking_ollama(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_document(text=SHORT_TEXT)
    seen = fake_server(monkeypatch, n_ctx=32_768)

    result = preflight(client, verify=False)

    assert result["ok"] is True, result
    assert result["provider"] == "llamacpp"
    assert result["model_installed"] is True
    assert (result["context_window_tokens"], result["context_window_source"]) == (32_768, "model")
    assert result["token_counts_estimated"] is False
    assert result["selected_strategy"] == "direct"
    assert codes(result["warnings"]) == []
    assert all(path.startswith("127.0.0.1:8080/") for path in seen)
    assert any(path.endswith("/tokenize") for path in seen)


def test_a_model_the_server_does_not_serve_is_a_coded_error_naming_what_it_serves(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_document(text=SHORT_TEXT)
    fake_server(monkeypatch, served=("other-model",))

    result = preflight(client)

    assert result["ok"] is False
    assert result["model_installed"] is False
    [error] = result["errors"]
    assert error["code"] == "model_not_served"
    assert "other-model" in error["message"] and f"--alias {MODEL}" in error["message"]


def test_a_window_above_the_slot_context_is_invalid_config(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_document(text=SHORT_TEXT)
    fake_server(monkeypatch, n_ctx=16_384)

    result = preflight(client, context_window=32_768)

    assert result["ok"] is False
    assert codes(result["errors"]) == ["invalid_config"]
    [error] = result["errors"]
    # The Run form shows it at the Context window field, with the count as Settings writes it.
    assert error["field"] == "context_window"
    assert "16,384 tokens per request" in error["message"]


def test_a_smaller_configured_window_is_used_as_configured(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_document(text=SHORT_TEXT)
    fake_server(monkeypatch, n_ctx=32_768)

    result = preflight(client, context_window=16_384, verify=False)

    assert result["ok"] is True, result
    assert (result["context_window_tokens"], result["context_window_source"]) == (16_384, "configured")


def test_an_unreachable_server_is_a_warning_with_the_assumed_window_and_estimated_counts(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_document(text=SHORT_TEXT)
    fake_server(monkeypatch, down=True)

    result = preflight(client, verify=False)

    assert result["context_window_source"] == "assumed"
    assert result["model_installed"] is None
    assert result["token_counts_estimated"] is True
    assert {"llamacpp_unreachable", "token_counts_estimated"} <= set(codes(result["warnings"]))
    assert "ollama_unreachable" not in codes(result["warnings"])


def test_llamacpp_merges_keep_the_local_schema_reserve(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # llama-server builds its grammar from the whole schema, as Ollama does, so
    # merge sizing keeps the same reserve.
    from summarizer.summaries import MAX_PROVIDER_SUMMARY_SCHEMA_JSON_BYTES
    from summarizer_web.services import preflight_service

    seen: list[int] = []
    original = preflight_service.plan_merge_request

    def spy(limits, *, level, provider_schema_reserve):
        seen.append(provider_schema_reserve)
        return original(limits, level=level, provider_schema_reserve=provider_schema_reserve)

    monkeypatch.setattr(preflight_service, "plan_merge_request", spy)
    long_text = "\n\n".join(f"Paragraph {i}. " + "The pier was inspected carefully. " * 40 for i in range(120))
    seed_document(text=long_text)
    fake_server(monkeypatch, n_ctx=60_000)

    result = preflight(client, strategy="hierarchical", chunk_tokens=600)

    assert result["estimated_leaf_count"] > 1
    assert seen and set(seen) == {MAX_PROVIDER_SUMMARY_SCHEMA_JSON_BYTES}


# --- the worker ----------------------------------------------------------------------------


def _worker_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: dict[str, object]
) -> tuple[str, list]:
    from tests.support.web_runs import use_data_dir

    use_data_dir(tmp_path, monkeypatch)
    fake_server(monkeypatch)
    apps: list = []
    provider = ScriptedProvider(context_window=100_000)

    def build_provider(app):
        apps.append(app)
        return provider

    monkeypatch.setattr(runner, "build_provider", build_provider)
    document_id, revision_id = seed_run_document()
    run_id = seed_run(
        document_id,
        revision_id,
        {"model": MODEL, "verify": False, "citations": False, "target_words": 40, **config},
    )
    assert start_attempt(run_id) is not None
    assert runner.run_job(run_id) == "completed"
    return run_id, apps


def test_the_worker_builds_a_llamacpp_app_with_the_saved_host_and_no_ollama_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, apps = _worker_run(tmp_path, monkeypatch, {"provider": "llamacpp"})

    [app] = apps
    assert (app.provider, app.model, app.llamacpp_host) == ("llamacpp", MODEL, HOST)
    assert (app.ollama_host, app.openrouter_upstream) == ("", "")


def test_an_ollama_run_carries_no_llama_server_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, apps = _worker_run(tmp_path, monkeypatch, {"model": "llama3.2:3b"})

    [app] = apps
    assert app.provider == "ollama" and app.llamacpp_host == ""


def _classify(error: BaseException) -> Callable[..., object]:
    return classify_failure(
        error,
        host=HOST,
        model=MODEL,
        timeout_seconds=600,
        stage="preparing",
        item=None,
        provider="llamacpp",
    )


def test_a_connection_failure_names_llama_server_not_ollama() -> None:
    failure = _classify(ProviderConnectionError("refused"))

    assert failure.code == "llamacpp_unreachable"
    assert HOST in failure.message and "Ollama" not in failure.message + failure.hint


def test_a_model_the_server_does_not_serve_is_classified_with_the_served_names() -> None:
    failure = _classify(ModelNotServedError(MODEL, {"other-model"}))

    assert failure.code == "model_not_served"
    assert "other-model" in failure.message
    assert f"--alias {MODEL}" in failure.hint
    assert "ollama pull" not in failure.hint

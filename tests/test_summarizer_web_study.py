"""Study summary Runs through the web app: outline, preflight, worker, view, export."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import summarizer_web.worker.runner as runner
from summarizer.providers.anthropic import API_KEY_ENV, SpendLimitError
from summarizer.providers.base import (
    GenerationRequest,
    GenerationResult,
    ProviderAuthenticationError,
    ProviderConnectionError,
)
from summarizer.study import HAIKU, PICTURE_TOKENS, SONNET
from summarizer_web.db.connection import get_database
from summarizer_web.models.api import RunConfig
from summarizer_web.services import runs_service
from summarizer_web.services.events_service import start_attempt
from summarizer_web.worker import study as study_worker
from tests.support.page_pdf import LETTERS, page_pdf
from tests.support.web_runs import seed_document, seed_run
from tests.support.web_views import csrf_headers, web_client

ONE = "Chapter one\nThe harbor opened in 1901. Ships pay a toll of 40 crowns.\n"
TWO = "Chapter two\nThe lighthouse was painted red in 1950. Its lamp burns whale oil.\n"
PART = "Detail\nThe keeper sleeps by day.\n"
TEXT = ONE + TWO + PART
PAGES = [
    {"page": 1, "start": 0, "end": len(ONE)},
    {"page": 2, "start": len(ONE), "end": len(ONE + TWO)},
    {"page": 3, "start": len(ONE + TWO), "end": len(ONE + TWO), "blank": True},
    {"page": 4, "start": len(ONE + TWO), "end": len(TEXT)},
]
OUTLINE = [
    {"title": "Chapter one", "level": 1, "start": 0},
    {"title": "Chapter two", "level": 1, "start": len(ONE)},
    {"title": "Detail", "level": 2, "start": len(ONE + TWO)},
]
DRAFT = (
    "# Chapter two\n\nThe lighthouse was painted green in 1950. Its lamp burns whale oil.\n\n"
    "- The keeper always sleeps by day.\n"
)
CHAPTER_TWO = {
    "strategy": "study",
    "provider": "anthropic",
    "reading_start": len(ONE),
    "reading_end": len(TEXT),
    "reading_title": "Chapter two",
}


class Claude:
    """Writes DRAFT, then answers each check with the next list of marks."""

    def __init__(self, *checks: list[dict]) -> None:
        self.checks = list(checks)
        self.requests: list[GenerationRequest] = []
        self.error: Exception | None = None

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)
        if request.operation_id == "study_check" and self.error is not None:
            raise self.error
        text = DRAFT
        if request.operation_id == "study_check":
            text = json.dumps({"marks": self.checks.pop(0)})
        return GenerationResult(
            text=text,
            provider="anthropic",
            model=request.model,
            input_tokens=10_000,
            output_tokens=1_000,
        )


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv(API_KEY_ENV, "test-key-not-real")
    with web_client(tmp_path, monkeypatch) as test_client:
        yield test_client


@pytest.fixture
def document(client: TestClient) -> tuple[str, str]:
    return seed_document(TEXT, title="Harbor book", pages=PAGES, outline=OUTLINE)


def run(monkeypatch, document, claude: Claude, **config) -> tuple[str, str | None]:
    monkeypatch.setattr(runner, "AnthropicProvider", lambda: claude)
    values = RunConfig(**{**CHAPTER_TWO, **config}).model_dump()
    run_id = seed_run(*document, values)
    assert start_attempt(run_id) is not None
    return run_id, runner.run_job(run_id)


def study(client: TestClient, run_id: str) -> dict:
    return client.get(f"/api/v1/runs/{run_id}/study").json()


WRONG = {"n": 2, "label": "wrong", "reading_says": "painted red in 1950"}
WIDER = {"n": 4, "label": "lost_condition", "reading_says": "sleeps by day"}


def test_the_outline_lists_each_heading_with_the_text_below_it(client, document) -> None:
    sections = client.get(f"/api/v1/documents/{document[0]}/outline").json()["sections"]

    assert [(s["title"], s["start"], s["end"]) for s in sections] == [
        ("Chapter one", 0, len(ONE)),
        ("Chapter two", len(ONE), len(TEXT)),
        ("Detail", len(ONE + TWO), len(TEXT)),
    ]
    assert (sections[1]["page_start"], sections[1]["page_end"]) == (2, 4)
    assert sections[0]["word_count"] == len(ONE.split())


def test_a_document_without_an_outline_has_no_sections(client) -> None:
    document_id, _ = seed_document("Just text.")

    assert client.get(f"/api/v1/documents/{document_id}/outline").json() == {"sections": []}


def test_a_study_run_reads_the_chosen_part_only(client, document, monkeypatch) -> None:
    claude = Claude([WRONG, WIDER], [WRONG])
    run_id, state = run(monkeypatch, document, claude)

    assert state == "completed"
    assert [r.model for r in claude.requests] == [SONNET] * 3
    assert 'title="Harbor book, Chapter two"' in claude.requests[0].input_text
    assert "whale oil" in claude.requests[0].input_text
    assert "harbor opened" not in claude.requests[0].input_text


def test_unread_pages_at_the_edges_are_named(client, monkeypatch) -> None:
    text = "--- Page 1 ---\n\n\n--- Page 2 ---\nThe harbor opened.\n\n--- Page 3 ---\n"
    start = text.index("The harbor")
    middle = {"page": 2, "start": start, "end": text.index("\n\n--- Page 3")}
    pages = [
        {"page": 1, "start": 15, "end": 15, "blank": True},
        middle,
        {"page": 3, "start": len(text), "end": len(text), "blank": True},
    ]
    document = seed_document(text, title="Scan", pages=pages)
    whole = {"reading_start": None, "reading_end": None, "reading_title": ""}
    one_page = {"reading_start": middle["start"], "reading_end": middle["end"]}

    run_id, _ = run(monkeypatch, document, Claude([]), **whole)
    assert study(client, run_id)["unread_pages"] == [1, 3]
    run_id, _ = run(monkeypatch, document, Claude([]), **one_page)
    assert study(client, run_id)["unread_pages"] == []


def test_pages_with_formulas_are_sent_as_pictures(client, monkeypatch, tmp_path) -> None:
    original = page_pdf(tmp_path, LETTERS, LETTERS, LETTERS, "")
    document = seed_document(TEXT, pages=PAGES, outline=OUTLINE, original=original)
    claude = Claude([WRONG], [WRONG])
    run_id, _ = run(monkeypatch, document, claude)

    writer, check, second = claude.requests
    assert [image.name for image in writer.images] == ["Page 2", "Page 3"]
    assert writer.images == check.images == second.images
    assert "pictures of some of its pages (Page 2, Page 3)" in writer.input_text
    assert "(Page 2, Page 3)" in check.input_text
    summary = study(client, run_id)
    assert (summary["pictured_pages"], summary["unread_pages"]) == ([2, 3], [])


def test_the_pages_of_a_summary_include_a_scan_without_text(client, monkeypatch, tmp_path) -> None:
    pages = [{"page": 1, "start": 0, "end": 5}, {"page": 2, "start": 5, "end": 5, "blank": True}]
    original = page_pdf(tmp_path, LETTERS, LETTERS)
    document = seed_document("Ships", pages=pages, original=original)
    whole = {"reading_start": None, "reading_end": None, "reading_title": ""}
    run_id, _ = run(monkeypatch, document, Claude([]), **whole)

    summary = study(client, run_id)
    assert (summary["page_start"], summary["page_end"]) == (1, 2)


def test_a_reading_of_plain_text_is_sent_without_pictures(client, document, monkeypatch) -> None:
    claude = Claude([])
    run_id, _ = run(monkeypatch, document, claude)

    assert [request.images for request in claude.requests] == [(), ()]
    assert not any("ictures" in request.input_text for request in claude.requests)
    assert study(client, run_id)["pictured_pages"] == []


def test_preflight_counts_and_prices_the_pictures(client, monkeypatch, tmp_path) -> None:
    config = RunConfig(**CHAPTER_TWO).model_dump()

    def check(document_id: str) -> dict:
        body = {"document_id": document_id, "config": config}
        return client.post("/api/v1/preflight", json=body, headers=csrf_headers(client)).json()

    original = page_pdf(tmp_path, LETTERS, LETTERS, LETTERS, "")
    plain = check(seed_document(TEXT, pages=PAGES)[0])
    pictured_id = seed_document(TEXT, pages=PAGES, original=original)[0]
    pictured = check(pictured_id)
    assert (plain["page_pictures"], pictured["page_pictures"]) == (0, 2)
    # Two pictures for the writer and the checker, at the list price.
    dearer = pictured["estimated_cost_usd"] - plain["estimated_cost_usd"]
    assert dearer == pytest.approx(4 * PICTURE_TOKENS * 2 / 1_000_000, abs=2e-4)

    monkeypatch.setattr(study_worker, "MAX_PICTURES", 1)
    refused = check(pictured_id)
    assert not refused["ok"]
    assert "This part has 2 pages with formulas" in refused["errors"][0]["message"]


def test_page_marker_lines_are_not_sent(client, monkeypatch) -> None:
    text = "The harbor opened in\n\n--- Page 2 ---\n1901.\n\n--- Page 3 ---\nShips pay."
    claude = Claude([])
    whole = {"reading_start": None, "reading_end": None, "reading_title": ""}
    run_id, _ = run(monkeypatch, seed_document(text, title="Book"), claude, **whole)

    assert "The harbor opened in\n1901.\nShips pay.\n</reading>" in claude.requests[0].input_text
    assert study(client, run_id)["reading_words"] == 7


def test_the_page_gets_marks_passages_pages_and_cost(client, document, monkeypatch) -> None:
    run_id, _ = run(monkeypatch, document, Claude([WRONG, WIDER], [WRONG]))
    result = study(client, run_id)

    assert result["available"] and result["checked"]
    assert (result["title"], result["page_start"], result["page_end"]) == ("Chapter two", 2, 4)
    assert result["unread_pages"] == [3]
    assert [(r["text"], r["correction"]) for r in result["removed"]] == [
        ("The lighthouse was painted green in 1950.", None)
    ]
    heading, paragraph, bullets = result["blocks"]
    assert (heading["kind"], heading["level"]) == ("heading", 1)
    lamp = paragraph["items"][0]
    assert lamp["mark"] is None
    passage = lamp["passages"][0]
    assert "whale oil" in TEXT[passage["start"] : passage["end"]]
    assert passage["quote"] == TEXT[passage["start"] : passage["end"]]
    assert passage["page_start"] == 2
    keeper = bullets["entries"][0]["items"][0]
    assert keeper["mark"] == {"label": "lost_condition", "reading_says": "sleeps by day"}
    assert keeper["passages"][0]["page_start"] == 4
    # Three requests of 10,000 tokens in and 1,000 out.
    assert result["cost_usd"] == pytest.approx(0.09)


def test_a_corrected_sentence_is_published_with_its_passage(client, document, monkeypatch) -> None:
    fixed = "The lighthouse was painted red in 1950."
    run_id, _ = run(monkeypatch, document, Claude([WRONG], [{**WRONG, "correction": fixed}]))
    result = study(client, run_id)

    sentence = result["blocks"][1]["items"][0]
    assert sentence["text"] == fixed and sentence["mark"] is None
    assert "painted red" in sentence["passages"][0]["quote"]
    assert result["removed"][0]["correction"] == fixed
    exported = client.get(f"/api/v1/runs/{run_id}/export/txt").text
    assert fixed in exported and "green" not in exported


def test_exports_carry_the_summary_and_its_marks(client, document, monkeypatch) -> None:
    run_id, _ = run(monkeypatch, document, Claude([WIDER]))
    export = {f: client.get(f"/api/v1/runs/{run_id}/export/{f}") for f in ("txt", "md", "json")}

    assert "painted green" in export["txt"].text and "[check" not in export["txt"].text
    assert "- The keeper always sleeps by day. [check 1]" in export["md"].text
    assert "1. sleeps by day (page 4)" in export["md"].text
    assert export["json"].json()["level"] == "balanced"


def test_speed_writes_with_haiku_and_says_nothing_was_checked(
    client, document, monkeypatch
) -> None:
    claude = Claude()
    run_id, state = run(monkeypatch, document, claude, study_level="speed")

    assert state == "completed"
    assert [r.model for r in claude.requests] == [HAIKU]
    assert study(client, run_id)["checked"] is False
    markdown = client.get(f"/api/v1/runs/{run_id}/export/md").text
    assert "Nothing checked these sentences" in markdown


def test_time_left_comes_from_the_length_of_the_reading(client, document, monkeypatch) -> None:
    class Watched(Claude):
        def generate(self, request: GenerationRequest) -> GenerationResult:
            active = client.get("/api/v1/activity").json()["active_run"]
            seen.append(active["progress"]["eta_seconds"])
            return super().generate(request)

    seen: list[float | None] = []
    run(monkeypatch, document, Watched([]))

    # A short reading: about 10 s of writing and 25 s of checking.
    assert len(seen) == 2 and all(eta is not None and 25 < eta <= 36 for eta in seen)


def test_resume_does_not_write_the_draft_again(client, document, monkeypatch) -> None:
    claude = Claude([])
    claude.error = ProviderConnectionError("gone")
    run_id, state = run(monkeypatch, document, claude)
    failure = client.get(f"/api/v1/runs/{run_id}").json()["failure"]
    assert (state, failure["code"]) == ("failed", "anthropic_unreachable")
    assert study(client, run_id)["available"] is False

    claude.error = None
    monkeypatch.setattr(runs_service, "get_supervisor", lambda: type("S", (), {"enqueue": print})())
    runs_service.resume_run(run_id)
    assert start_attempt(run_id) is not None
    assert runner.run_job(run_id) == "completed"
    steps = [r.operation_id for r in claude.requests]
    assert steps == ["study_write", "study_check", "study_check"]
    assert study(client, run_id)["cost_usd"] == pytest.approx(0.06)


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (SpendLimitError("limit"), "anthropic_spend_limit"),
        (ProviderAuthenticationError("no"), "anthropic_key_invalid"),
    ],
)
def test_failures_say_what_to_do(client, document, monkeypatch, error, code) -> None:
    claude = Claude()
    claude.error = error
    run_id, _ = run(monkeypatch, document, claude)

    assert client.get(f"/api/v1/runs/{run_id}").json()["failure"]["code"] == code


def test_the_key_never_reaches_a_stored_failure(client, document, monkeypatch) -> None:
    claude = Claude()
    claude.error = RuntimeError("header test-key-not-real rejected")
    run_id, _ = run(monkeypatch, document, claude)

    row = get_database().fetchone(
        "SELECT failure_json FROM run_attempts WHERE run_id = ?", (run_id,)
    )
    assert "test-key-not-real" not in row["failure_json"]
    assert "[REDACTED]" in row["failure_json"]


def preflight(client: TestClient, document_id: str, **config) -> dict:
    return client.post(
        "/api/v1/preflight",
        json={"document_id": document_id, "config": {**CHAPTER_TWO, **config}},
        headers=csrf_headers(client),
    ).json()


def test_preflight_estimates_words_cost_and_time(client, document) -> None:
    result = preflight(client, document[0])

    assert result["ok"], result
    assert result["selected_strategy"] == "study"
    assert result["reading_words"] == len((TWO + PART).split())
    assert 0 < result["estimated_cost_usd"] < result["estimated_cost_high_usd"]
    assert result["estimated_seconds"] > 0
    assert result["warnings"] == []


def test_preflight_names_a_missing_key(client, document, monkeypatch) -> None:
    monkeypatch.delenv(API_KEY_ENV)
    result = preflight(client, document[0])

    assert [e["code"] for e in result["errors"]] == ["anthropic_key_missing"]
    assert client.get("/api/v1/anthropic/health").json()["key_set"] is False


def test_preflight_warns_about_long_readings_and_stops_books(client) -> None:
    long_id, _ = seed_document("word " * 20_000)
    book_id, _ = seed_document("word " * 70_000)
    whole = {"reading_start": None, "reading_end": None}

    assert [w["code"] for w in preflight(client, long_id, **whole)["warnings"]] == ["reading_long"]
    assert [e["code"] for e in preflight(client, book_id, **whole)["errors"]] == [
        "reading_unusable"
    ]


def create(client: TestClient, document_id: str, **config):
    return client.post(
        "/api/v1/runs",
        json={"document_id": document_id, "config": {**CHAPTER_TWO, **config}},
        headers=csrf_headers(client),
    )


@pytest.mark.parametrize(
    "config",
    [
        {"reading_end": len(TEXT) + 1},
        {"reading_end": None},
        {"reading_start": 5, "reading_end": 5},
        {"provider": "ollama", "model": "x"},
        {"strategy": "auto"},
    ],
)
def test_a_bad_part_or_a_mixed_configuration_is_refused(client, document, config) -> None:
    assert create(client, document[0], **config).status_code == 422


def test_a_run_needs_the_key(client, document, monkeypatch) -> None:
    monkeypatch.delenv(API_KEY_ENV)
    response = create(client, document[0])

    assert (response.status_code, response.json()["code"]) == (409, "anthropic_key_missing")


def test_the_setting_decides_the_model() -> None:
    config = RunConfig(strategy="study", provider="anthropic", study_level="speed", model="other")

    assert config.model == HAIKU


def test_defaults_cannot_become_a_study_run(client) -> None:
    response = client.patch(
        "/api/v1/settings",
        json={"defaults": {"provider": "anthropic", "strategy": "study"}},
        headers=csrf_headers(client),
    )
    assert response.status_code == 422

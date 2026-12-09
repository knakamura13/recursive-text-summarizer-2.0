"""GET /runs/{id}/export/{txt|md|json}: attachments, footnoted evidence, and availability."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import unquote

import pytest
from fastapi.testclient import TestClient

from tests.support.web_views import (
    SeededDocument,
    audit_segment,
    paged_text,
    sectioned_publication,
    seed_document,
    seed_event,
    seed_node,
    seed_run,
    web_client,
)

PAGES = (
    "The bridge deck spans 200 feet across the river. Engineers inspected it in 1998.",
    "Cracks appeared in the north pier. Repairs began in 2001 and finished in 2003.",
)
PUBLISHED = "The deck spans 200 feet. It was inspected in 1998.\n\nThe pier cracked."
SUMMARY_FILE = PUBLISHED + "\n\nSources: S000001, S000002"


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    with web_client(tmp_path, monkeypatch) as test_client:
        yield test_client


def _document(title: str = "Bridge Report") -> SeededDocument:
    text, page_map = paged_text(PAGES)
    return seed_document(title=title, text=text, page_map=page_map)


def _audit(document: SeededDocument) -> dict:
    sha = document.source_sha256
    first_end = document.page_map[0]["end"] if document.page_map else document.offset("Cracks appeared")[0]
    deck = document.offset("spans 200 feet across the river")
    pier = document.offset("Cracks appeared in the north pier.")
    deck_evidence = {"segment_id": "S000001", "quote": "spans 200 feet across the river", "start": deck[0], "end": deck[1]}
    return {
        "schema_version": "audit/2",
        "source_segments": [
            audit_segment("S000001", 0, 0, first_end, sha),
            audit_segment("S000002", 1, first_end, len(document.text), sha),
        ],
        "citations": [
            {"segment_id": "S000001", "source_id": sha, "order": 0},
            {"segment_id": "S000002", "source_id": sha, "order": 1},
        ],
        "warnings": [],
        "verification": {"enabled": True, "failed": False, "passes": []},
        "publication": {
            "kind": "editorial",
            "sentences": [
                {"index": 0, "paragraph": 0, "text": "The deck spans 200 feet.", "verdict": "supported", "evidence": [deck_evidence]},
                {
                    "index": 1,
                    "paragraph": 0,
                    "text": "It was inspected in 1998.",
                    "verdict": "supported",
                    # The same quote again, and one without a quote.
                    "evidence": [deck_evidence, {"segment_id": "S000001", "quote": None, "start": None, "end": None}],
                },
                {
                    "index": 2,
                    "paragraph": 1,
                    "text": "The pier cracked.",
                    "verdict": "supported",
                    "evidence": [{"segment_id": "S000002", "quote": "Cracks appeared in the north pier.", "start": pier[0], "end": pier[1]}],
                },
            ],
            "removed_sentences": [],
        },
    }


def _filename(response) -> str:
    disposition = response.headers["content-disposition"]
    assert disposition.startswith("attachment;")
    return unquote(disposition.split("filename*=UTF-8''", 1)[1])


def test_txt_export_is_the_published_file(client: TestClient) -> None:
    document = _document()
    seed_run(document, summary=SUMMARY_FILE, audit=_audit(document))

    response = client.get("/api/v1/runs/run-1/export/txt")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == SUMMARY_FILE
    assert _filename(response) == "Bridge Report-summary.txt"


def test_md_export_footnotes_each_distinct_evidence_with_pages(client: TestClient) -> None:
    document = _document()
    seed_run(document, summary=SUMMARY_FILE, audit=_audit(document))

    response = client.get("/api/v1/runs/run-1/export/md")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    assert _filename(response) == "Bridge Report-summary.md"
    lines = response.text.splitlines()
    assert lines[0] == "# Bridge Report"
    paragraphs = [line for line in lines[1:] if line and not line.startswith("[^")]
    assert paragraphs == [
        "The deck spans 200 feet.[^1] It was inspected in 1998.[^1][^2]",
        "The pier cracked.[^3]",
    ]
    footnotes = [line for line in lines if line.startswith("[^")]
    assert footnotes == [
        "[^1]: p. 1: “spans 200 feet across the river”",
        "[^2]: p. 1",
        "[^3]: p. 2: “Cracks appeared in the north pier.”",
    ]


def test_md_export_without_sentence_evidence_lists_the_sources(client: TestClient) -> None:
    document = _document()
    audit = _audit(document)
    for sentence in audit["publication"]["sentences"]:
        sentence["evidence"] = []
    seed_run(document, summary=SUMMARY_FILE, audit=audit)

    text = client.get("/api/v1/runs/run-1/export/md").text

    assert "[^" not in text
    assert text.rstrip().endswith("Sources:\n\n- p. 1\n- p. 2")


def test_md_export_keeps_the_headings_of_a_summary_assembled_by_section(client: TestClient) -> None:
    document = _document()
    audit = _audit(document)
    text = (
        "# Deck\n\nThe deck spans 200 feet. It was inspected in 1998.\n\n"
        "# Piers\n\n## North pier\n\nThe pier cracked.\n\n###### Pier caps"
    )
    sectioned_publication(audit["publication"], text)
    seed_run(document, summary=text + "\n\nSources: S000001, S000002", audit=audit)

    markdown = client.get("/api/v1/runs/run-1/export/md").text

    # Each heading moves one level under the export's title, up to Markdown's six.
    assert markdown.startswith(
        "# Bridge Report\n\n"
        "## Deck\n\n"
        "The deck spans 200 feet.[^1] It was inspected in 1998.[^1][^2]\n\n"
        "## Piers\n\n"
        "### North pier\n\n"
        "The pier cracked.[^3]\n\n"
        "###### Pier caps\n\n"
        "[^1]: p. 1"
    )


def test_json_export_is_the_audit(client: TestClient) -> None:
    document = _document()
    audit = _audit(document)
    seed_run(document, summary=SUMMARY_FILE, audit=audit)

    response = client.get("/api/v1/runs/run-1/export/json")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == audit
    assert _filename(response) == "Bridge Report-summary.json"


def test_filenames_keep_unicode_titles_and_drop_path_characters(client: TestClient) -> None:
    document = _document(title='Brücke: "Nord/Süd" Überblick')
    seed_run(document, summary=SUMMARY_FILE)

    response = client.get("/api/v1/runs/run-1/export/txt")

    assert _filename(response) == "Brücke Nord Süd Überblick-summary.txt"
    fallback = response.headers["content-disposition"].split('filename="', 1)[1].split('"', 1)[0]
    assert fallback.isascii() and "/" not in fallback


def test_exports_are_unavailable_until_the_run_publishes(client: TestClient) -> None:
    document = _document()
    seed_run(document, run_id="run-active", state="running")
    seed_run(document, run_id="run-failed", state="failed")

    for run_id in ("run-active", "run-failed"):
        for export_format in ("txt", "md", "json"):
            response = client.get(f"/api/v1/runs/{run_id}/export/{export_format}")
            assert (response.status_code, response.json()["code"]) == (404, "export_unavailable")

    missing = client.get("/api/v1/runs/missing/export/txt")
    assert (missing.status_code, missing.json()["code"]) == (404, "run_not_found")
    unsupported = client.get("/api/v1/runs/run-active/export/pdf")
    assert (unsupported.status_code, unsupported.json()["code"]) == (422, "invalid_request")


def test_failed_run_audit_can_still_be_exported(client: TestClient) -> None:
    document = _document()
    failure = {"schema_version": "audit/2", "warnings": ["verified_content_unit_fallback_failed"]}
    seed_run(document, state="failed", audit=failure)

    response = client.get("/api/v1/runs/run-1/export/json")
    summary = client.get("/api/v1/runs/run-1/export/txt")

    assert response.status_code == 200
    assert json.loads(response.content) == failure
    assert summary.status_code == 404



def test_md_export_names_passages_readably_when_the_document_has_no_pages(client: TestClient) -> None:
    text = " ".join(PAGES)
    document = seed_document(title="Bridge Report", text=text, page_map=None)
    seed_run(document, summary=SUMMARY_FILE, audit=_audit(document))

    response = client.get("/api/v1/runs/run-1/export/md")

    footnotes = [line for line in response.text.splitlines() if line.startswith("[^")]
    assert footnotes[0] == "[^1]: Segment 1: “spans 200 feet across the river”"
    assert "S000001" not in response.text


def test_md_export_quotes_whole_document_evidence_without_a_location(client: TestClient) -> None:
    text = " ".join(PAGES)
    document = seed_document(title="Bridge Report", text=text, page_map=None)
    deck = document.offset("spans 200 feet across the river")
    audit = {
        "schema_version": "audit/2",
        "source_segments": [audit_segment("D000001", 0, 0, len(text), document.source_sha256)],
        "citations": [{"segment_id": "D000001", "source_id": document.source_sha256, "order": 0}],
        "warnings": [],
        "verification": {"enabled": True, "failed": False, "passes": []},
        "publication": {
            "kind": "editorial",
            "sentences": [
                {
                    "index": 0,
                    "paragraph": 0,
                    "text": "The deck spans 200 feet.",
                    "verdict": "supported",
                    "evidence": [
                        {"segment_id": "D000001", "quote": "spans 200 feet across the river", "start": deck[0], "end": deck[1]},
                        {"segment_id": "D000001", "quote": None, "start": None, "end": None},
                    ],
                }
            ],
            "removed_sentences": [],
        },
    }
    seed_run(document, summary="The deck spans 200 feet.\n\nSources: D000001", audit=audit)

    response = client.get("/api/v1/runs/run-1/export/md")

    footnotes = [line for line in response.text.splitlines() if line.startswith("[^")]
    assert footnotes == ["[^1]: “spans 200 feet across the river”", "[^2]: Whole Document"]


def _seed_split_passage_run() -> None:
    """A Run whose only sentence cites S000003, a verification passage inside leaf S000002."""
    text = " ".join(PAGES)
    document = seed_document(title="Bridge Report", text=text, page_map=None)
    split = document.offset("Cracks appeared")[0]
    pier = document.offset("north pier")
    sha = document.source_sha256
    passage = {**audit_segment("S000003", 2, pier[0], pier[1], sha), "parent_segment_id": "S000002"}
    evidence = {"segment_id": "S000003", "quote": "north pier", "start": pier[0], "end": pier[1]}
    audit = {
        "schema_version": "audit/2",
        "source_segments": [
            audit_segment("S000001", 0, 0, split, sha),
            audit_segment("S000002", 1, split, len(text), sha),
            passage,
        ],
        "citations": [{"segment_id": "S000002", "source_id": sha, "order": 1}],
        "warnings": [],
        "verification": {"enabled": True, "failed": False, "passes": []},
        "publication": {
            "kind": "editorial",
            "sentences": [
                {"index": 0, "paragraph": 0, "text": "The pier cracked.", "verdict": "supported", "evidence": [evidence]}
            ],
            "removed_sentences": [],
        },
    }
    seed_run(document, summary="The pier cracked.\n\nSources: S000002", audit=audit)
    seed_node(
        "run-1",
        "L0N0002",
        level=0,
        order=1,
        label="Segment 2",
        kind="leaf",
        state="completed",
        covered=("S000002",),
        child_ids=(),
        updated_event_id=seed_event("run-1"),
        summary={
            "summary": "The pier cracked.",
            "content_units": [],
            "entities": [],
            "qualifications": [],
            "contradictions": [],
            "quotations": [{"segment_id": "S000003", "quote": "north pier"}],
            "provenance": ["S000002"],
            "level": 0,
        },
    )


def test_md_export_names_a_verification_passage_by_its_leaf_segment(client: TestClient) -> None:
    _seed_split_passage_run()

    response = client.get("/api/v1/runs/run-1/export/md")

    footnotes = [line for line in response.text.splitlines() if line.startswith("[^")]
    assert footnotes == ["[^1]: Segment 2: “north pier”"]


def test_api_labels_a_verification_passage_with_its_leaf_segment(client: TestClient) -> None:
    _seed_split_passage_run()

    summary = client.get("/api/v1/runs/run-1/summary").json()
    node = client.get("/api/v1/runs/run-1/nodes/L0N0002").json()

    [evidence] = summary["sentences"][0]["evidence"]
    assert (evidence["segment_id"], evidence["segment_label"]) == ("S000003", "Segment 2")
    assert [citation["segment_label"] for citation in summary["citations"]] == ["Segment 2"]
    assert [item["segment_label"] for item in node["quotations"]] == ["Segment 2"]

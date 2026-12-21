"""Preservation telemetry: what verification removed from the draft, and why."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from summarizer import cli
from summarizer.audit import (
    AuditArtifact,
    AuditPreservation,
    AuditPublication,
    AuditSectionPublication,
)
from summarizer.compression import word_count
from summarizer.direct import whole_document_segment
from summarizer.finalization import finalize_summary
from summarizer.hierarchy import TreeNode
from summarizer.ingestion import ingest_text
from summarizer.summaries import SummaryNode
from summarizer.tokenization import ConservativeUtf8TokenCounter
from summarizer.verification import VerificationConfig
from tests.test_finalization import (
    _CLOSING,
    _FOLLOWS,
    _LEAD,
    _LEAD_PADDED,
    _finalize_draft,
    _ScriptedVerifier,
)
from tests.test_section_audit import audit_of
from tests.test_section_prose import body


def _decide_orphan_case(claim, request):
    if claim["span_text"].strip() == _LEAD_PADDED:
        return "insufficiently_supported"
    return "supported", next(
        sentence
        for sentence in (_LEAD, _FOLLOWS, _CLOSING)
        if sentence.split()[0] in claim["span_text"]
    )


def _audit(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_verified_run_with_removals_totals_them_by_verdict(tmp_path) -> None:
    draft = f"{_LEAD_PADDED} {_FOLLOWS} {_CLOSING}"
    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_LEAD} {_FOLLOWS} {_CLOSING}",
        draft=draft,
        decide=_decide_orphan_case,
        max_repair_passes=0,
    )

    result = run()

    preservation = _audit(audit_path)["publication"]["preservation"]
    assert preservation == {
        "draft_sentences": 3,
        "draft_words": word_count(draft),
        "published_sentences": 1,
        "published_words": word_count(_CLOSING),
        "removed_sentences": 2,
        "removed_words": word_count(_LEAD_PADDED) + word_count(_FOLLOWS),
        "removed_by_verdict": [
            {
                "verdict": "insufficiently_supported",
                "sentences": 1,
                "words": word_count(_LEAD_PADDED),
            },
            {"verdict": "orphaned_reference", "sentences": 1, "words": word_count(_FOLLOWS)},
        ],
    }
    assert word_count(result.text) == preservation["published_words"]
    assert result.preservation == AuditPreservation.model_validate(preservation)


def test_a_cut_off_last_sentence_is_counted_as_unfinished_draft(tmp_path) -> None:
    cut = "The survey then"
    draft = f"{_LEAD} {_CLOSING} {cut}"
    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_LEAD} {_CLOSING}",
        draft=draft,
        decide=lambda claim, request: "supported",
        max_repair_passes=0,
    )

    run()

    preservation = _audit(audit_path)["publication"]["preservation"]
    assert preservation["draft_sentences"] == 3
    assert preservation["draft_words"] == word_count(draft)
    assert preservation["removed_by_verdict"] == [
        {"verdict": "unfinished", "sentences": 1, "words": word_count(cut)}
    ]
    assert preservation["published_sentences"] == 2


def test_a_verified_run_that_removes_nothing_records_empty_totals(tmp_path) -> None:
    draft = f"{_LEAD} {_CLOSING}"
    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=draft,
        draft=draft,
        decide=lambda claim, request: "supported",
        max_repair_passes=0,
    )

    run()

    preservation = _audit(audit_path)["publication"]["preservation"]
    assert preservation["removed_sentences"] == preservation["removed_words"] == 0
    assert preservation["removed_by_verdict"] == []
    assert preservation["draft_words"] == preservation["published_words"] == word_count(draft)
    assert "unresolved_sentences" not in preservation


def _finalize_unverified(tmp_path):
    counter = ConservativeUtf8TokenCounter()
    draft = f"{_LEAD} {_CLOSING}"
    document = ingest_text(draft)
    segment = whole_document_segment(document, counter)
    summary = SummaryNode.model_validate(
        {
            "summary": draft,
            "content_units": [],
            "entities": [],
            "qualifications": [],
            "contradictions": [],
            "quotations": [],
            "provenance": [segment.segment_id],
            "level": 0,
        }
    )
    root = TreeNode("L0N0001", 0, 0, summary, (), (segment.segment_id,))
    audit_path = tmp_path / "audit.json"
    result = finalize_summary(
        summary,
        _ScriptedVerifier(draft, lambda claim, request: "supported"),
        source_id=document.source_id,
        model="test-model",
        timeout_seconds=30,
        target_words=len(draft.split()),
        strategy="direct",
        segments=(segment,),
        nodes=(root,),
        root_node_id=root.node_id,
        audit_path=audit_path,
        counter=counter,
        source_cores={segment.segment_id: segment.text},
        verification=VerificationConfig(enabled=False),
        verification_context_window_tokens=10_000,
    )
    return result, audit_path


def test_a_run_without_verification_writes_no_preservation_key(tmp_path) -> None:
    result, audit_path = _finalize_unverified(tmp_path)

    assert result.preservation is None
    text = audit_path.read_text(encoding="utf-8")
    assert "preservation" not in text
    artifact = AuditArtifact.model_validate_json(text)
    assert artifact.publication is not None and artifact.publication.preservation is None
    # Serializing the validated artifact again reproduces the file's bytes.
    assert json.dumps(json.loads(text), sort_keys=True) == json.dumps(
        json.loads(artifact.model_dump_json()), sort_keys=True
    )


def test_an_audit_without_the_key_still_validates_and_stays_without_it(tmp_path) -> None:
    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_LEAD} {_CLOSING}",
        draft=f"{_LEAD} {_CLOSING}",
        decide=lambda claim, request: "supported",
        max_repair_passes=0,
    )
    run()
    audit = _audit(audit_path)
    del audit["publication"]["preservation"]

    artifact = AuditArtifact.model_validate(audit)

    assert artifact.publication is not None and artifact.publication.preservation is None
    assert "preservation" not in json.loads(artifact.model_dump_json())["publication"]


def _verified_publication(tmp_path) -> dict:
    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_LEAD} {_FOLLOWS} {_CLOSING}",
        draft=f"{_LEAD_PADDED} {_FOLLOWS} {_CLOSING}",
        decide=_decide_orphan_case,
        max_repair_passes=0,
    )
    run()
    return _audit(audit_path)["publication"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"draft_words": -1}, "greater than or equal to 0"),
        ({"removed_sentences": 3}, "sum to the removed totals"),
        ({"removed_words": 99}, "sum to the removed totals"),
        ({"published_sentences": 2}, "published sentences"),
        (
            {"removed_by_verdict": [{"verdict": "unfinished", "sentences": 1, "words": 1}]},
            "sum to the removed totals",
        ),
        ({"unresolved_sentences": 1}, "recorded together"),
        ({"surplus": 1}, "Extra inputs"),
    ],
)
def test_a_publication_rejects_inconsistent_preservation(tmp_path, change, message) -> None:
    publication = _verified_publication(tmp_path)
    AuditPublication.model_validate(publication)

    with pytest.raises(ValueError, match=message):
        AuditPublication.model_validate(
            {**publication, "preservation": {**publication["preservation"], **change}}
        )


def test_by_verdict_entries_must_follow_the_documented_order_and_match_the_removed_text(
    tmp_path,
) -> None:
    publication = _verified_publication(tmp_path)
    preservation = publication["preservation"]
    reordered = {**preservation, "removed_by_verdict": preservation["removed_by_verdict"][::-1]}
    with pytest.raises(ValueError, match="documented order"):
        AuditPublication.model_validate({**publication, "preservation": reordered})
    # Sums still add up, but the split disagrees with the removed sentences.
    first, second = preservation["removed_by_verdict"]
    swapped = [
        {**first, "verdict": "contradicted"},
        second,
    ]
    with pytest.raises(ValueError, match="match the removed sentences"):
        AuditPublication.model_validate(
            {**publication, "preservation": {**preservation, "removed_by_verdict": swapped}}
        )


def test_preservation_is_refused_when_verification_was_off(tmp_path) -> None:
    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_LEAD} {_CLOSING}",
        draft=f"{_LEAD} {_CLOSING}",
        decide=lambda claim, request: "supported",
        max_repair_passes=0,
    )
    run()
    audit = _audit(audit_path)
    audit["verification"]["enabled"] = False
    with pytest.raises(ValueError):
        AuditArtifact.model_validate(audit)


def test_section_publications_record_preservation_and_the_root_sums_them(tmp_path) -> None:
    audit = audit_of(tmp_path)
    records = {record["heading"]: record["publication"] for record in audit["sections"]}

    beta = records["Beta"]
    assert beta["preservation"]["published_words"] == beta["words"] == 4
    assert beta["preservation"]["published_sentences"] == len(beta["sentences"])
    assert beta["preservation"]["removed_by_verdict"] == [
        {"verdict": "insufficiently_supported", "sentences": 1, "words": 5}
    ]
    gamma = records["Gamma"]
    assert gamma["status"] == "empty"
    assert gamma["preservation"]["published_sentences"] == 0
    assert gamma["preservation"]["published_words"] == 0
    AuditArtifact.model_validate(audit)

    root = audit["publication"]["preservation"]
    kept = [item["preservation"] for item in records.values() if "preservation" in item]
    for key in ("draft_words", "published_words", "removed_words", "removed_sentences"):
        assert root[key] == sum(item[key] for item in kept)
    assert root["published_sentences"] == len(audit["publication"]["sentences"])
    assert root["removed_sentences"] == len(audit["publication"]["removed_sentences"])


def test_a_heading_only_or_unverified_section_has_no_preservation(tmp_path) -> None:
    heading_only = audit_of(
        tmp_path, text="# Parent\n\n## Child\n\n" + body("zebra", 8), drafts={}
    )
    parent = next(item for item in heading_only["sections"] if item["heading"] == "Parent")
    assert "preservation" not in parent["publication"]
    preservation = {
        "draft_sentences": 0,
        "draft_words": 0,
        "published_sentences": 0,
        "published_words": 0,
        "removed_sentences": 0,
        "removed_words": 0,
    }
    with pytest.raises(ValueError, match="verified or empty"):
        AuditSectionPublication.model_validate(
            {**parent["publication"], "preservation": preservation}
        )

    off = audit_of(tmp_path, verification=VerificationConfig(enabled=False))
    assert all("preservation" not in item["publication"] for item in off["sections"])
    assert "preservation" not in off["publication"]


def test_a_section_publication_rejects_preservation_that_disagrees_with_it(tmp_path) -> None:
    audit = audit_of(tmp_path)
    beta = next(item for item in audit["sections"] if item["heading"] == "Beta")["publication"]
    AuditSectionPublication.model_validate(beta)

    for change, message in (
        ({"published_words": 5}, "published prose"),
        ({"published_sentences": 0}, "published prose"),
        ({"removed_words": 1, "removed_by_verdict": []}, "sum to the removed totals"),
        ({"unresolved_sentences": 1, "unresolved_words": 3}, "unresolved sentences"),
    ):
        with pytest.raises(ValueError, match=message):
            AuditSectionPublication.model_validate(
                {**beta, "preservation": {**beta["preservation"], **change}}
            )


def test_a_section_with_unresolved_sentences_counts_them(tmp_path) -> None:
    audit = audit_of(tmp_path)
    beta = next(item for item in audit["sections"] if item["heading"] == "Beta")["publication"]
    unresolved = [{"text": "The heron waded.", "code": "capacity", "reason": "Not checked."}]

    record = AuditSectionPublication.model_validate(
        {
            **beta,
            "unresolved_sentences": unresolved,
            "preservation": {
                **beta["preservation"],
                "unresolved_sentences": 1,
                "unresolved_words": 3,
            },
        }
    )

    dumped = record.model_dump(mode="json")["preservation"]
    assert (dumped["unresolved_sentences"], dumped["unresolved_words"]) == (1, 3)
    with pytest.raises(ValueError, match="unresolved sentences"):
        AuditSectionPublication.model_validate({**beta, "unresolved_sentences": unresolved})


def _preservation(**change) -> AuditPreservation:
    values = {
        "draft_sentences": 10,
        "draft_words": 1500,
        "published_sentences": 4,
        "published_words": 1234,
        "removed_sentences": 6,
        "removed_words": 412,
        "removed_by_verdict": [
            {"verdict": "insufficiently_supported", "sentences": 4, "words": 300},
            {"verdict": "orphaned_reference", "sentences": 2, "words": 112},
        ],
    }
    return AuditPreservation.model_validate({**values, **change})


def test_the_cli_line_names_words_sentences_and_verdicts() -> None:
    assert cli.preservation_notice(_preservation()) == (
        "Verification kept 1,234 of 1,500 draft words; removed 6 sentences (412 words): "
        "insufficiently_supported 4, orphaned_reference 2."
    )
    assert cli.preservation_notice(
        _preservation(
            removed_sentences=1,
            removed_words=1,
            removed_by_verdict=[{"verdict": "unfinished", "sentences": 1, "words": 1}],
        )
    ) == (
        "Verification kept 1,234 of 1,500 draft words; removed 1 sentence (1 word): "
        "unfinished 1."
    )
    assert cli.preservation_notice(
        _preservation(removed_sentences=0, removed_words=0, removed_by_verdict=[])
    ) == "Verification kept 1,234 of 1,500 draft words; removed 0 sentences (0 words)."
    assert cli.preservation_notice(None) is None


def test_the_cli_line_does_not_call_a_published_rewrite_removed() -> None:
    assert cli.preservation_notice(
        _preservation(
            published_words=1000,
            draft_words=1002,
            removed_sentences=0,
            removed_words=0,
            removed_by_verdict=[],
            rewritten_sentences=1,
        )
    ) == (
        "Verification kept 1,000 of 1,002 draft words; removed 0 sentences (0 words); "
        "published 1 sentence in rewritten wording."
    )


def test_main_prints_one_notice_line_only_when_verification_ran(
    tmp_path, monkeypatch, capsys
) -> None:
    source = tmp_path / "input.txt"
    source.write_text("A short source.", encoding="utf-8")

    def fake_pipeline(preservation):
        def run(*args, **kwargs):
            return SimpleNamespace(
                final=SimpleNamespace(text="Summary.", preservation=preservation)
            )

        return run

    class _Provider:
        def generate(self, request):  # pragma: no cover - never called
            raise AssertionError("the pipeline is stubbed")

    counter = SimpleNamespace(
        identity="test", exact=True, monotonic=True, count=lambda text: len(text)
    )
    arguments = ["--input", str(source), "--output", str(tmp_path / "out.txt")]
    for preservation, expected in ((_preservation(), 1), (None, 0)):
        monkeypatch.setattr(cli, "run_pipeline", fake_pipeline(preservation))
        status = cli.main(
            arguments,
            provider_factory=lambda app: _Provider(),
            counter_factory=lambda app: counter,
        )
        err = capsys.readouterr().err
        assert status == 0
        lines = [line for line in err.splitlines() if line.startswith("Verification kept")]
        assert len(lines) == expected
        assert "\n" not in (lines[0] if lines else "")

"""The per-stage position counts, on an invented three-segment run.

These tests prove the counting. They say nothing about why a real run loses
the end of its source.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from summarizer.audit import AuditSegment, _AuditArtifactBase

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "benchmark"
    / "position_counts.py"
)


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("position_counts", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


position = _load_script()

SEGMENTS = [
    {
        "segment_id": "S000001",
        "order": 0,
        "text": "The harbour ledger lists nine barges. Each barge carries gravel upriver daily.",
    },
    {
        "segment_id": "S000002",
        "order": 1,
        "text": "The greenhouse grows tomatoes under glass. Vents open at noon.",
    },
    {
        "segment_id": "S000003",
        "order": 2,
        "text": "The clock tower strikes hourly. Its pendulum was replaced in winter.",
    },
]


def _unit(segment_id: str) -> dict[str, object]:
    return {"text": "x", "evidence": [{"segment_id": segment_id, "quote": None}]}


def _counts(**overrides: object) -> dict[str, object]:
    arguments: dict[str, object] = {
        "segments": SEGMENTS,
        "leaves": [
            {"content_units": [_unit("S000001")] * 2},
            {"content_units": [_unit("S000002")] * 2},
            {"content_units": [_unit("S000003")] * 2},
        ],
        "root": {
            "summary": (
                "The harbour ledger lists nine barges. Each barge carries gravel. "
                "The greenhouse grows tomatoes."
            ),
            "content_units": [_unit("S000001"), _unit("S000001"), _unit("S000002")],
        },
        "editorial": "The ledger lists nine barges. The greenhouse grows tomatoes.",
        "publication": {
            "sentences": [{"text": "The ledger lists nine barges."}],
            "removed_sentences": [
                {
                    "text": "The greenhouse grows tomatoes.",
                    "claims": [
                        {
                            "verdict": "insufficiently_supported",
                            "evidence_ids": ["S000001"],
                        },
                        {
                            "verdict": "insufficiently_supported",
                            "evidence_ids": ["S000002"],
                        },
                        {"verdict": "supported", "evidence_ids": ["S000001"]},
                    ],
                }
            ],
        },
        "passage_parents": {},
    }
    arguments.update(overrides)
    return position.stage_counts(**arguments)


def test_each_stage_is_counted_by_source_segment_in_document_order() -> None:
    counts = _counts()

    assert counts["source_words"] == [12, 10, 11]
    assert counts["leaf_content_units"] == [2, 2, 2]
    assert counts["root_content_units"] == [2, 1, 0]
    assert counts["root_summary_sentences"] == {"by_segment": [2, 1, 0], "unattributed": 0}
    assert counts["editorial_sentences"] == {"by_segment": [1, 1, 0], "unattributed": 0}
    assert counts["published_sentences"] == {"by_segment": [1, 0, 0], "unattributed": 0}
    assert counts["removed_sentences"] == {"by_segment": [0, 1, 0], "unattributed": 0}


def test_an_insufficient_claim_checked_only_against_another_segment_is_counted() -> None:
    """A supported claim and one that saw its own segment are not counted."""
    counts = _counts()

    assert counts["removed_insufficient_claims"] == [0, 2, 0]
    assert counts[
        "removed_insufficient_claims_checked_against_other_segments_only"
    ] == [0, 1, 0]


def test_a_claim_checked_against_a_passage_of_its_own_segment_saw_that_segment() -> None:
    """The verifier splits a long segment into passages with ids of their own."""
    removed = {
        "text": "The greenhouse grows tomatoes.",
        "claims": [
            {"verdict": "insufficiently_supported", "evidence_ids": ["S000005"]},
            {"verdict": "insufficiently_supported", "evidence_ids": ["S000004"]},
        ],
    }

    counts = _counts(
        publication={"sentences": [], "removed_sentences": [removed]},
        passage_parents={"S000004": "S000001", "S000005": "S000002"},
    )

    assert counts["removed_insufficient_claims"] == [0, 2, 0]
    assert counts[
        "removed_insufficient_claims_checked_against_other_segments_only"
    ] == [0, 1, 0]


def test_segments_are_ordered_by_their_order_not_their_listing() -> None:
    counts = _counts(segments=list(reversed(SEGMENTS)))

    assert counts["source_words"] == [12, 10, 11]
    assert counts["root_content_units"] == [2, 1, 0]


def test_a_sentence_no_segment_holds_is_unattributed() -> None:
    pools = [position.content_words(segment["text"]) for segment in SEGMENTS]

    assert position.best_segment("Seven lanterns hang beside every doorway.", pools) is None
    assert position.best_segment("The pendulum was replaced in winter.", pools) == 2
    assert position.best_segment("", pools) is None


def _write_run(cache: Path, run_id: str, payloads: dict[str, object]) -> None:
    (cache / "runs").mkdir(parents=True)
    completed = []
    for number, (work_id, payload) in enumerate(payloads.items()):
        key = f"{number:02d}" + "a" * 62
        (cache / "objects" / key[:2]).mkdir(parents=True, exist_ok=True)
        (cache / "objects" / key[:2] / f"{key}.json").write_text(
            json.dumps({"payload": payload})
        )
        completed.append({"work_id": work_id, "cache_key": key})
    (cache / "runs" / f"{run_id}.json").write_text(json.dumps({"completed": completed}))


def test_a_run_is_read_from_its_cache_record_and_audit(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    payloads = {
        "segmentation": SEGMENTS,
        "S000001": {"content_units": [_unit("S000001")]},
        "S000002": {"content_units": [_unit("S000002")]},
        "S000003": {"content_units": []},
        "L1N0001": {"summary": "Unused first level.", "content_units": []},
        "L2N0001": {
            "summary": "The clock tower strikes hourly.",
            "content_units": [_unit("S000003")],
        },
        "editorial-final": {"text": "The clock tower strikes hourly."},
    }
    _write_run(cache, "invented", payloads)
    audit = tmp_path / "audit.json"
    claim = {"verdict": "insufficiently_supported", "evidence_ids": ["S000004"]}
    audit.write_text(
        json.dumps(
            {
                "source_segments": [
                    *({"segment_id": segment["segment_id"]} for segment in SEGMENTS),
                    {"segment_id": "S000004", "parent_segment_id": "S000002"},
                ],
                "publication": {
                    "sentences": [],
                    "removed_sentences": [
                        {"text": "The greenhouse grows tomatoes.", "claims": [claim]}
                    ],
                },
            }
        )
    )

    counts = position.run_counts(audit, cache, "invented")

    assert counts["leaf_content_units"] == [1, 1, 0]
    # The root is the highest merge level, not the first merge listed.
    assert counts["root_content_units"] == [0, 0, 1]
    assert counts["root_summary_sentences"]["by_segment"] == [0, 0, 1]
    # The claim saw a passage of its own segment, which the audit names.
    assert counts["removed_insufficient_claims"] == [0, 1, 0]
    assert counts[
        "removed_insufficient_claims_checked_against_other_segments_only"
    ] == [0, 0, 0]


def test_the_audit_fields_the_script_reads_exist_in_a_real_audit() -> None:
    """The run above is hand-built, so its field names need a check of their own."""
    assert {"source_segments", "publication"} <= set(_AuditArtifactBase.model_fields)
    assert {"segment_id", "parent_segment_id"} <= set(AuditSegment.model_fields)


def test_a_run_written_section_by_section_is_refused(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    _write_run(
        cache,
        "sections",
        {
            "segmentation": SEGMENTS,
            "L1N0001": {"summary": "One part.", "content_units": []},
            "Qsec-1-editorial": {"text": "The clock tower strikes hourly."},
        },
    )
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"publication": {"sentences": []}}))

    with pytest.raises(SystemExit, match="section by section"):
        position.run_counts(audit, cache, "sections")


def test_a_run_without_a_merge_is_refused(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    (cache / "runs").mkdir(parents=True)
    (cache / "runs" / "direct.json").write_text(json.dumps({"completed": []}))
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"publication": {"sentences": []}}))

    with pytest.raises(SystemExit, match="no merge"):
        position.run_counts(audit, cache, "direct")

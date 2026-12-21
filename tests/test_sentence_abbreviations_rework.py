"""Rework of #240: draft spans keep titles and "et al." whole, nothing else changes."""

from __future__ import annotations

import hashlib
import json
import re

import pytest

import summarizer.verification as verification
from summarizer.cache import CacheStore
from summarizer.providers.base import GenerationRequest, GenerationResult
from summarizer.segmentation import CacheCoordinator
from summarizer.verification import (
    SourceLexicalEntry,
    SourceLexicalIndex,
    VerificationConfig,
    VerificationRuntime,
    split_draft_spans,
    verify_and_repair,
)
from tests.test_summarizer_web_summary import (  # noqa: F401  (fixtures)
    _direct_audit,
    client,
    document,
)
from tests.support.web_views import seed_run

# Invented text.
SAVED = "The deck was rated by Dr. Vell Oran. Traffic rose in the U.S. Repairs finished in 2003."


def _pass_as_recorded(text: str) -> dict:
    spans = split_draft_spans(text, pass_index=1, legacy=True)
    return {
        "pass_index": 1,
        "complete": True,
        "spans": [
            {
                "span_id": span.span_id,
                "ordinal": span.ordinal,
                "start": span.start,
                "end": span.end,
                "content_hash": hashlib.sha256(span.text.encode("utf-8")).hexdigest(),
            }
            for span in spans
        ],
        "claims": [
            {"claim_id": f"V01C{i:06d}", "span_id": span.span_id, "ordinal": 1, "is_fallback": False}
            for i, span in enumerate(spans, start=1)
        ],
        "selections": [],
        "assessments": [
            {
                "claim_id": f"V01C{i:06d}",
                "verdict": "supported",
                "verifier_provider": "ollama",
                "verifier_model": "llama3.2:3b",
                "prompt_version": "verification-classification/6",
                "findings": [
                    {"claim_id": f"V01C{i:06d}", "verdict": "supported", "evidence_ids": ["S000001"]}
                ],
            }
            for i, _ in enumerate(spans, start=1)
        ],
    }


def test_saved_run_keeps_its_verdicts(client, document):
    audit = _direct_audit(document)
    audit["verification"]["passes"] = [_pass_as_recorded(SAVED)]
    seed_run(document, summary=SAVED + "\n\nSources: S000001", audit=audit)
    summary = client.get("/api/v1/runs/run-1/summary").json()
    assert len(summary["sentences"]) == 4
    assert {s["verdict"] for s in summary["sentences"]} == {"supported"}


class _Counter:
    identity = "test:characters"
    exact = True
    monotonic = True

    def count(self, text: str) -> int:
        return len(text)


class _Verifier:
    def __init__(self) -> None:
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)
        operation = request.operation_id or ""
        if operation.startswith("verification-decompose:"):
            ids = list(dict.fromkeys(re.findall(r"V\d\dS\d{6}", request.input_text)))
            response = {"spans": [{"span_id": sid, "anchors": []} for sid in ids]}
        elif operation.startswith("verification-classify:"):
            ids = list(dict.fromkeys(re.findall(r"V\d\dC\d{6}", request.input_text)))
            response = {
                "findings": [
                    {
                        "claim_id": cid,
                        "verdict": "supported",
                        "evidence": [
                            {"segment_id": "S000001", "exact_quote": "the value is 41"}
                        ],
                    }
                    for cid in ids
                ]
            }
        elif operation.startswith("verification-rewrite:"):
            from tests.test_section_prose import unchanged_rewrite

            response = unchanged_rewrite(request)
        else:
            raise AssertionError(f"unexpected operation {operation}")
        return GenerationResult(json.dumps(response), "fake", request.model, 1, 1, "completed")



PASSAGE = (
    "Freight volumes rose across the U.S. The harbor authority closed a second pier "
    "after severe winter storm damage. Rail traffic was flat."
)


class _FloorVerifier(_Verifier):
    def generate(self, request):
        result = super().generate(request)
        return GenerationResult(
            result.text.replace("the value is 41", "Freight volumes rose across the U.S."),
            "fake", request.model, 1, 1, "completed",
        )



def test_source_sentence_ending_in_abbreviation_is_not_joined_to_the_next():
    index = SourceLexicalIndex(
        entries=(
            SourceLexicalEntry(
                segment_id="S000001",
                text=PASSAGE,
                source_order=0,
                terms=frozenset({"freight", "volumes", "rose", "storm", "damage", "severe"}),
            ),
        )
    )
    result = verify_and_repair(
        "Freight volumes rose after severe winter storm damage.",
        source_id="a" * 64,
        source_index=index,
        runtime=VerificationRuntime(
            provider=_FloorVerifier(),
            counter=_Counter(),
            model="verifier-model",
            timeout_seconds=10,
            context_window_tokens=100_000,
        ),
        config=VerificationConfig(enabled=True),
    )
    first = result.pass_results[0]
    assert all(a.verdict.value != "supported" for a in first.assessments)
    assert result.failed


@pytest.mark.parametrize(
    "text",
    [
        "The answer was no.\n\nThe budget fell 4 percent.",
        "The audit covered costs, schedules, etc. The agency rejected it.",
        "- Costs rose in the U.S.\n- Wages fell in Europe.",
        "Tides were charted by Tasker et al.\n\nThe pier closed.",
        "Ferries ran late in the U.K. Buses ran on time.",
    ],
)
def test_draft_splits_at_real_sentence_ends(text):
    spans = split_draft_spans(text, pass_index=1)
    assert len(spans) == 2
    assert "".join(span.text for span in spans) == text


@pytest.mark.parametrize(
    "text",
    [
        'They wrote "Stop.\nGo now." on the gate.',
        "They wrote \u201cStop.\nGo now.\u201d on the gate.",
        '"Stop."\nshe said to the crew.',
    ],
)
def test_a_line_break_in_or_after_a_quotation_keeps_the_sentence_whole(text):
    assert [span.text for span in split_draft_spans(text, pass_index=1)] == [text]


def test_verification_cache_key_is_raised_for_240():
    import inspect

    import re

    versions = re.findall(r'prompt_version="verification/(\d+)"', inspect.getsource(verification))
    assert versions and min(int(v) for v in versions) >= 20


def test_segmentation_and_legacy_chunker_keep_the_base_splitter():
    from summarizer.segmentation import SEGMENTATION_CACHE_VERSION, _SENTENCE_ABBREVS
    from summarizer.text import default_sentence_tokenizer

    assert SEGMENTATION_CACHE_VERSION == "segmentation/1"
    assert "al" not in _SENTENCE_ABBREVS
    assert len(default_sentence_tokenizer("Work by Tasker et al. Tides rose.")) == 2


@pytest.mark.parametrize(
    "text",
    [
        "Prices rose vs. Wages fell.",
        "The rule had one exception, i.e. The fee stayed.",
    ],
)
def test_draft_splits_after_vs_and_ie_as_on_cc33504(text):
    spans = split_draft_spans(text, pass_index=1)
    assert len(spans) == 2
    assert "".join(span.text for span in spans) == text

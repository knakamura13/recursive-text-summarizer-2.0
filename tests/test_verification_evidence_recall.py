"""Evidence left out of a claim's first look gets a second look (#239)."""

import json

from summarizer.grounding import SourcePassage, serialize_source_passage
from summarizer.providers.base import GenerationResult
from summarizer.tokenization import ConservativeUtf8TokenCounter
from summarizer.verification import (
    Claim,
    ClaimVerdict,
    VerificationConfig,
    VerificationRuntime,
    build_source_lexical_index,
    select_claim_evidence,
    verify_draft_once,
)

COUNTER = ConservativeUtf8TokenCounter()
DRAFT = "Alpha sales reached a new high."
DECOMPOSITION = '{"spans":[{"span_id":"V01S000001","anchors":[]}]}'
INSUFFICIENT = (
    '{"findings":[{"claim_id":"V01C000001","verdict":"insufficiently_supported",'
    '"evidence":[]}]}'
)


def supported(segment_id: str, quote: str) -> str:
    return json.dumps({
        "findings": [{
            "claim_id": "V01C000001",
            "verdict": "supported",
            "evidence": [{"segment_id": segment_id, "exact_quote": quote}],
        }]
    })


class ScriptedProvider:
    def __init__(self, *responses: str) -> None:
        self.requests = []
        self.responses = iter(responses)

    def generate(self, request):
        self.requests.append(request)
        return GenerationResult(next(self.responses), "scripted", "model")


def cites(request, segment_id: str) -> bool:
    return f'"segment_id":"{segment_id}"' in request.input_text


def one_passage_budget(source: dict[str, str]) -> int:
    """An evidence budget that holds the largest passage alone, never two."""
    return max(
        COUNTER.count(serialize_source_passage(SourcePassage(segment_id, text)))
        for segment_id, text in source.items()
    )


def verify(provider, source, *, evidence_tokens, context_window=10_000):
    return verify_draft_once(
        DRAFT,
        source_id="a" * 64,
        source_index=build_source_lexical_index(provenance_ids=tuple(source), source=source),
        runtime=VerificationRuntime(provider, COUNTER, "model", 30, context_window),
        config=VerificationConfig(enabled=True, evidence_tokens=evidence_tokens),
        pass_index=1,
        terminalize_errors=True,
    )


def test_sentence_terms_break_a_tie_on_the_anchor() -> None:
    source = {
        "S000001": "Alpha appears in the introduction only.",
        "S000002": "Alpha sales reached a new high this year.",
    }
    index = build_source_lexical_index(provenance_ids=tuple(source), source=source)
    claim = Claim("V01C000001", "V01S000001", 1, "Alpha", False)

    bundle = select_claim_evidence(
        claim,
        span_text=DRAFT,
        source_index=index,
        counter=COUNTER,
        max_tokens=one_passage_budget(source),
    )

    assert bundle.selection.selected_ids == ("S000002",)
    assert bundle.selection.omitted_ids == ("S000001",)


def test_insufficient_claim_is_supported_by_omitted_evidence() -> None:
    # Both cores share the same sentence terms, so source order puts the
    # plan, which does not support the claim, in the first look.
    source = {
        "S000001": "Alpha sales reached a new high, the plan said.",
        "S000002": "Alpha sales reached a new high.",
    }
    provider = ScriptedProvider(
        DECOMPOSITION, INSUFFICIENT, supported("S000002", "Alpha sales reached a new high."),
    )

    result = verify(provider, source, evidence_tokens=one_passage_budget(source))

    assert not result.failed
    assert result.assessments[0].verdict is ClaimVerdict.SUPPORTED
    assert len(provider.requests) == 3
    assert cites(provider.requests[1], "S000001") and not cites(provider.requests[1], "S000002")
    assert cites(provider.requests[2], "S000002")
    assert result.selections[0].retrieval_complete


def test_second_look_takes_only_one_more_evidence_budget() -> None:
    source = {
        "S000001": "Alpha sales reached a new high, the plan said.",
        "S000002": "Alpha sales reached a new high in spring.",
        "S000003": "Alpha sales were reported in a long table.",
        "S000004": "Unrelated closing remarks follow here now.",
    }
    provider = ScriptedProvider(
        DECOMPOSITION, INSUFFICIENT, supported("S000002", "Alpha sales reached a new high"),
    )

    result = verify(provider, source, evidence_tokens=one_passage_budget(source))

    assert result.assessments[0].verdict is ClaimVerdict.SUPPORTED
    escalation = provider.requests[2]
    assert cites(escalation, "S000002")
    assert not cites(escalation, "S000003") and not cites(escalation, "S000004")
    assert set(result.selections[0].omitted_ids) == {"S000003", "S000004"}
    assert not result.selections[0].retrieval_complete


def test_oversized_omitted_evidence_keeps_the_first_look_for_that_claim() -> None:
    source = {
        "S000001": "Alpha sales were discussed.",
        "S000002": "Alpha sales reached a new high. " + "Filler text. " * 1500,
    }
    provider = ScriptedProvider(DECOMPOSITION, INSUFFICIENT)

    result = verify(provider, source, evidence_tokens=4096, context_window=30_000)

    assert not result.failed
    assert len(provider.requests) == 2
    assert result.assessments[0].verdict is ClaimVerdict.INSUFFICIENTLY_SUPPORTED
    assert "escalation_capacity_failed" in result.diagnostic_codes

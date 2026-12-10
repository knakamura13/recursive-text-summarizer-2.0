"""An escalation correction that does not fit stays a problem of its claim (#237)."""

from summarizer.providers.base import GenerationResult
from summarizer.tokenization import ConservativeUtf8TokenCounter
from summarizer.verification import (
    ClaimVerdict,
    VerificationConfig,
    VerificationRuntime,
    _measure_request_tokens,
    build_source_lexical_index,
    verify_draft_once,
)

DECOMPOSITION = '{"spans":[{"span_id":"V01S000001","anchors":[]}]}'
CONTRADICTED = (
    '{"findings":[{"claim_id":"V01C000001","verdict":"contradicted",'
    '"evidence":[{"segment_id":"S000001","exact_quote":"value is 42"}]}]}'
)
SOURCE = {
    "S000001": "The value is 42." * 3,
    "S000002": "The value is 43." * 3,
    "S000003": "The value is 44." * 3,
    "S000004": "The value is 45." * 3,
}


class ScriptedProvider:
    def __init__(self, *responses: str) -> None:
        self.requests = []
        self.responses = iter(responses)

    def generate(self, request):
        self.requests.append(request)
        return GenerationResult(next(self.responses), "scripted", "model")


def verify(provider: ScriptedProvider, *, request_tokens: int = 8192):
    return verify_draft_once(
        "The value is 42.",
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=tuple(SOURCE), source=SOURCE,
        ),
        runtime=VerificationRuntime(
            provider, ConservativeUtf8TokenCounter(), "model", 30, 10_000
        ),
        config=VerificationConfig(
            enabled=True, evidence_tokens=120, request_tokens=request_tokens
        ),
        pass_index=1,
        terminalize_errors=True,
    )


def escalation_request_tokens(escalation_answer: str) -> int:
    """Measure the escalation request so a limit can admit it with no room left."""
    provider = ScriptedProvider(
        DECOMPOSITION, CONTRADICTED, escalation_answer, escalation_answer
    )
    verify(provider)
    escalation = provider.requests[2]
    assert escalation.operation_id == "verification-classify:V01"
    assert "S000002" in escalation.input_text
    return _measure_request_tokens(escalation, ConservativeUtf8TokenCounter())


def test_misquoted_escalation_answer_takes_its_lenient_reading_when_correction_does_not_fit() -> None:
    misquoted = (
        '{"findings":[{"claim_id":"V01C000001","verdict":"contradicted","evidence":['
        '{"segment_id":"S000002","exact_quote":"value is 43"},'
        '{"segment_id":"S000002","exact_quote":"value is 99"}]}]}'
    )
    limit = escalation_request_tokens(misquoted)
    provider = ScriptedProvider(DECOMPOSITION, CONTRADICTED, misquoted)

    result = verify(provider, request_tokens=limit)

    assert not result.failed
    assert len(provider.requests) == 3
    assert result.assessments[0].verdict is ClaimVerdict.CONTRADICTED
    assert "invalid_evidence_quotes_downgraded" in result.diagnostic_codes
    assert result.selections[0].retrieval_complete


def test_unusable_escalation_answer_keeps_first_findings_when_correction_does_not_fit() -> None:
    limit = escalation_request_tokens("not-json")
    provider = ScriptedProvider(DECOMPOSITION, CONTRADICTED, "not-json")

    result = verify(provider, request_tokens=limit)

    assert not result.failed
    assert len(provider.requests) == 3
    assert result.assessments[0].verdict is ClaimVerdict.CONTRADICTED
    assert "escalation_classification_failed" in result.diagnostic_codes
    assert result.selections[0].retrieval_method == "lexical-overlap-required/3"

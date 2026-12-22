import hashlib
import json
from dataclasses import fields, is_dataclass

import pytest

from summarizer.grounding import SourcePassage
from summarizer.providers.base import GenerationResult
from summarizer.providers.base import PromptBudgetExceededError, ProviderError
from summarizer.tokenization import ConservativeUtf8TokenCounter
from summarizer.finalization import _passing_sentence_text
from summarizer.verification import (
    Claim,
    ClaimVerdict,
    DraftSpan,
    GenerationPhase,
    RepairAction,
    RepairProposal,
    RepairWorkItem,
    UnresolvedWork,
    VerificationConfig,
    VerificationResponseError,
    VerificationRuntime,
    apply_repairs,
    build_source_lexical_index,
    build_repair_request,
    parse_repair_proposals,
    parse_rewrite_proposals,
    split_draft_spans,
    verify_and_repair,
    verify_draft_once,
)


class Provider:
    def generate(self, request):  # pragma: no cover - request construction only
        raise AssertionError("not called")


def runtime() -> VerificationRuntime:
    return VerificationRuntime(
        provider=Provider(),
        counter=ConservativeUtf8TokenCounter(),
        model="repair-model",
        timeout_seconds=30,
        context_window_tokens=8192,
    )


def contradicted_atomic_and_fallback(
    pass_index: int, quote: str, *, anchor: str = "42"
) -> tuple[str, str]:
    prefix = f"V{pass_index:02d}"
    return (
        json.dumps({"spans": [{"span_id": f"{prefix}S000001", "anchors": [anchor]}]}),
        json.dumps(
            {
                "findings": [
                    {
                        "claim_id": f"{prefix}C000001",
                        "verdict": "contradicted",
                        "evidence": [{"segment_id": "S000001", "exact_quote": quote}],
                    },
                    {
                        "claim_id": f"{prefix}C000002",
                        "verdict": "contradicted",
                        "evidence": [{"segment_id": "S000001", "exact_quote": quote}],
                    },
                ]
            }
        ),
    )


def retained_strings(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if is_dataclass(value):
        return tuple(
            string
            for field in fields(value)
            for string in retained_strings(getattr(value, field.name))
        )
    if isinstance(value, dict):
        return tuple(
            string
            for item in (*value.keys(), *value.values())
            for string in retained_strings(item)
        )
    if isinstance(value, (tuple, list, set, frozenset)):
        return tuple(string for item in value for string in retained_strings(item))
    return ()


def test_repair_request_preserves_supported_sibling_anchors_without_secrets() -> None:
    span = split_draft_spans("Measured value is 42.", pass_index=1)[0]
    trigger = Claim("V01C000001", span.span_id, 1, "42", False)
    sibling = Claim("V01C000002", span.span_id, 2, "Measured value", False)
    item = RepairWorkItem(
        span=span,
        triggering_claim_ids=(trigger.claim_id,),
        evidence=(SourcePassage("S000001", "The measured value is 41."),),
        preserved_anchors=(sibling.anchor,),
    )

    request = build_repair_request((item,), source_id="a" * 64, runtime=runtime())

    assert request.operation_id == "verification-repair:V01"
    assert request.response_schema is not None
    assert request.schema_name == "verification_repairs"
    assert sibling.anchor in request.input_text
    assert span.content_hash in request.input_text
    assert "endpoint" not in request.input_text.lower()
    assert "credential" not in request.input_text.lower()


def test_a_rewrite_answer_keeps_each_usable_record_and_skips_the_rest() -> None:
    draft = "Output rose to 42 units. Staff grew to 9. Costs fell. Sales doubled."
    spans = split_draft_spans(draft, pass_index=1)
    items = [
        RepairWorkItem(
            span=span,
            triggering_claim_ids=(f"V01C00000{index}",),
            evidence=(SourcePassage("S000001", "Output rose to 42 units."),),
            preserved_anchors=("42",) if index == 1 else (),
        )
        for index, span in enumerate(spans, start=1)
    ]
    numbered, plain, repeated, _unanswered = spans

    def record(span, replacement, action="replace"):
        return {
            "span_id": span.span_id,
            "original_hash": span.content_hash,
            "action": action,
            "replacement": replacement,
        }

    answer = json.dumps({"repairs": [
        record(plain, "Staff grew."),
        record(repeated, "Costs dropped."),
        record(repeated, "Costs declined."),
        {**record(numbered, "Output reached 42 units."), "span_id": "V01S000099"},
    ]})

    # Each record names a span that was asked about, once, and keeps its anchors,
    # or it is skipped. A span with no usable record gets no proposal.
    assert parse_rewrite_proposals(answer, items=items) == (
        RepairProposal(plain.span_id, plain.content_hash, RepairAction.REPLACE, "Staff grew."),
    )
    without_anchor = json.dumps({"repairs": [record(numbered, "Output rose.")]})
    assert parse_rewrite_proposals(without_anchor, items=items) == ()
    with_anchor = json.dumps({"repairs": [record(numbered, "Output reached 42 units.")]})
    assert [item.replacement for item in parse_rewrite_proposals(with_anchor, items=items)] == [
        "Output reached 42 units."
    ]
    with pytest.raises(VerificationResponseError):
        parse_rewrite_proposals("not json", items=items)


def test_apply_repairs_replaces_spans_in_stable_source_order() -> None:
    draft = "First wrong. Second wrong."
    first, second = split_draft_spans(draft, pass_index=1)
    repairs = (
        RepairProposal(second.span_id, second.content_hash, RepairAction.REPLACE, "Second fixed."),
        RepairProposal(first.span_id, first.content_hash, RepairAction.QUALIFY, "First qualified."),
    )

    repaired, events = apply_repairs(
        draft,
        spans=(first, second),
        repairs=repairs,
        triggering_claim_ids={
            first.span_id: ("V01C000001",),
            second.span_id: ("V01C000002",),
        },
    )

    assert repaired == "First qualified.Second fixed."
    assert [event.span_id for event in events] == [first.span_id, second.span_id]
    assert [event.action for event in events] == [RepairAction.QUALIFY, RepairAction.REPLACE]


def test_apply_repairs_rejects_stale_or_missing_supported_anchor() -> None:
    span = split_draft_spans("Value is 42.", pass_index=1)[0]
    stale = RepairProposal(span.span_id, "a" * 64, RepairAction.REPLACE, "Value is 41.")

    with pytest.raises(VerificationResponseError, match="stale"):
        apply_repairs(
            "Value is 42.",
            spans=(span,),
            repairs=(stale,),
            triggering_claim_ids={span.span_id: ("V01C000001",)},
        )

    proposal = RepairProposal(span.span_id, span.content_hash, RepairAction.REPLACE, "Value is 41.")
    with pytest.raises(VerificationResponseError, match="supported anchor"):
        apply_repairs(
            "Value is 42.",
            spans=(span,),
            repairs=(proposal,),
            triggering_claim_ids={span.span_id: ("V01C000001",)},
            preserved_anchors={span.span_id: ("42",)},
        )


def test_apply_repairs_requires_supported_full_fallback_to_survive_unchanged() -> None:
    span = split_draft_spans("The value is 42 in the study.", pass_index=1)[0]
    proposal = RepairProposal(
        span.span_id, span.content_hash, RepairAction.QUALIFY, "The value is 42."
    )

    with pytest.raises(VerificationResponseError, match="supported anchor"):
        apply_repairs(
            span.text,
            spans=(span,),
            repairs=(proposal,),
            triggering_claim_ids={span.span_id: ("V01C000001",)},
            preserved_anchors={span.span_id: (span.text,)},
        )


def test_apply_repairs_rejects_duplicate_and_unknown_span_targets() -> None:
    span = split_draft_spans("Value is 42.", pass_index=1)[0]
    proposal = RepairProposal(span.span_id, span.content_hash, RepairAction.REMOVE, "")

    with pytest.raises(VerificationResponseError, match="duplicate"):
        apply_repairs(
            "Value is 42.",
            spans=(span,),
            repairs=(proposal, proposal),
            triggering_claim_ids={span.span_id: ("V01C000001",)},
        )

    unknown = RepairProposal("V01S000099", hashlib.sha256(b"x").hexdigest(), RepairAction.REMOVE, "")
    with pytest.raises(VerificationResponseError, match="unknown"):
        apply_repairs(
            "Value is 42.",
            spans=(span,),
            repairs=(unknown,),
            triggering_claim_ids={span.span_id: ("V01C000001",)},
        )


def test_verify_and_repair_is_disabled_without_provider_calls() -> None:
    provider = Provider()

    result = verify_and_repair(
        "Value is 42.",
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "Value is 42."}
        ),
        runtime=VerificationRuntime(
            provider=provider,
            counter=ConservativeUtf8TokenCounter(),
            model="repair-model",
            timeout_seconds=30,
            context_window_tokens=8192,
        ),
        config=VerificationConfig(),
    )

    assert result.text == "Value is 42."
    assert not result.failed
    assert result.pass_results == ()


def test_verify_and_repair_does_not_publish_initially_unsupported_factual_claim() -> None:
    class ScriptedProvider:
        def generate(self, request):
            if request.operation_id == "verification-decompose:V01":
                response = {"spans": [{"span_id": "V01S000001", "anchors": ["one person died"]}]}
            elif request.operation_id == "verification-classify:V01":
                response = {
                    "findings": [
                        {"claim_id": claim_id, "verdict": "insufficiently_supported", "evidence": []}
                        for claim_id in ("V01C000001", "V01C000002")
                    ]
                }
            else:
                raise AssertionError(f"unexpected request {request.operation_id}")
            return GenerationResult(json.dumps(response), "fake", request.model)

    draft = "Of the 16 people, one person died."
    # Rewrites before dropping are covered by their own tests.
    result = verify_and_repair(
        draft,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",),
            source={"S000001": "Sixteen people entered Tunnel Creek."},
        ),
        runtime=VerificationRuntime(
            provider=ScriptedProvider(),
            counter=ConservativeUtf8TokenCounter(),
            model="repair-model",
            timeout_seconds=30,
            context_window_tokens=8192,
        ),
        config=VerificationConfig(enabled=True, max_repair_passes=0),
    )

    assert result.failed
    assert result.failure_codes == ("insufficient_support",)
    assert result.text == draft
    assert result.repairs == ()


def test_verify_once_escalates_raw_contradictions_through_omitted_evidence() -> None:
    class ScriptedProvider:
        def __init__(self) -> None:
            self.requests = []
            self.responses = iter(
                (
                    '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
                    '{"findings":[{"claim_id":"V01C000001","verdict":"contradicted","evidence":[{"segment_id":"S000001","exact_quote":"value is 42"}]}]}',
                    '{"findings":[{"claim_id":"V01C000001","verdict":"contradicted","evidence":[{"segment_id":"S000002","exact_quote":"value is 43"}]}]}',
                    '{"findings":[{"claim_id":"V01C000001","verdict":"contradicted","evidence":[{"segment_id":"S000003","exact_quote":"value is 44"}]}]}',
                    '{"findings":[{"claim_id":"V01C000001","verdict":"contradicted","evidence":[{"segment_id":"S000004","exact_quote":"value is 45"}]}]}',
                )
            )

        def generate(self, request):
            self.requests.append(request)
            return GenerationResult(next(self.responses), "scripted", "model")

    provider = ScriptedProvider()
    result = verify_draft_once(
        "The value is 42.",
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001", "S000002", "S000003", "S000004"),
            source={
                "S000001": "The value is 42." * 3,
                "S000002": "The value is 43." * 3,
                "S000003": "The value is 44." * 3,
                "S000004": "The value is 45." * 3,
            },
        ),
        runtime=VerificationRuntime(provider, ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True, evidence_tokens=120),
        pass_index=1,
    )

    assert result.assessments[0].verdict is ClaimVerdict.CONTRADICTED
    assert result.selections[0].retrieval_complete
    assert [request.operation_id for request in provider.requests] == [
        "verification-decompose:V01",
        "verification-classify:V01",
        "verification-classify:V01",
    ]
    escalation_request = provider.requests[-1]
    assert all(segment_id in escalation_request.input_text for segment_id in ("S000002", "S000003", "S000004"))


def test_unusable_escalation_keeps_recorded_verdicts() -> None:
    class ScriptedProvider:
        def __init__(self) -> None:
            self.requests = []
            self.responses = iter(
                (
                    '{"spans":[{"span_id":"V01S000001","anchors":["The value is 42. "]},{"span_id":"V01S000002","anchors":["The total is 99."]}]}',
                    '{"findings":[{"claim_id":"V01C000001","verdict":"supported","evidence":[{"segment_id":"S000001","exact_quote":"The value is 42."}]},{"claim_id":"V01C000002","verdict":"contradicted","evidence":[{"segment_id":"S000002","exact_quote":"The total is 99."}]}]}',
                    "not-json",
                    "not-json",
                )
            )

        def generate(self, request):
            self.requests.append(request)
            return GenerationResult(next(self.responses), "scripted", "model")

    source_index = build_source_lexical_index(
        provenance_ids=("S000001", "S000002", "S000003"),
        source={
            "S000001": "The value is 42.",
            "S000002": "The total is 99.",
            "S000003": "The total is 100.",
        },
    )
    draft = "The value is 42. The total is 99."
    provider = ScriptedProvider()
    checked = verify_draft_once(
        draft,
        source_id="a" * 64,
        source_index=source_index,
        runtime=VerificationRuntime(provider, ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True, evidence_tokens=80),
        pass_index=1,
        terminalize_errors=True,
    )

    assert not checked.failed
    assert [assessment.verdict for assessment in checked.assessments] == [
        ClaimVerdict.SUPPORTED,
        ClaimVerdict.CONTRADICTED,
    ]
    assert "escalation_classification_failed" in checked.diagnostic_codes
    # The verifier's own contradicted verdict stands, so no step downgraded it.
    assert checked.assessments[1].downgrades == ()
    assert checked.selections[1].retrieval_method == "lexical-overlap-required/5"
    assert len(provider.requests) == 4

    published = verify_and_repair(
        draft,
        source_id="a" * 64,
        source_index=source_index,
        runtime=VerificationRuntime(ScriptedProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True, evidence_tokens=80),
    )
    kept = _passing_sentence_text(published)
    assert kept == "The value is 42."


def test_verify_and_repair_reverifies_the_complete_repaired_draft() -> None:
    class ScriptedProvider:
        def __init__(self) -> None:
            self.responses = iter(
                (
                    *contradicted_atomic_and_fallback(1, "value is 41"),
                    '{"repairs":[{"span_id":"V01S000001","original_hash":"%s","action":"replace","replacement":"The value is 41."}]}' % hashlib.sha256(b"The value is 42.").hexdigest(),
                    '{"spans":[{"span_id":"V02S000001","anchors":[]}]}',
                    '{"findings":[{"claim_id":"V02C000001","verdict":"supported","evidence":[{"segment_id":"S000001","exact_quote":"value is 41"}]}]}',
                )
            )

        def generate(self, request):
            return GenerationResult(next(self.responses), "scripted", "model")

    result = verify_and_repair(
        "The value is 42.",
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "The value is 41."}
        ),
        runtime=VerificationRuntime(ScriptedProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True),
    )

    assert result.text == "The value is 41."
    assert not result.failed
    assert [generation.phase for generation in result.phase_generations] == [
        "decomposition", "classification", "repair", "decomposition", "classification",
    ]
    assert len(result.pass_results) == 2


def test_verify_and_repair_retains_attempt_metadata_on_malformed_repair() -> None:
    class ScriptedProvider:
        def __init__(self) -> None:
            self.responses = iter(
                (
                    *contradicted_atomic_and_fallback(1, "value is 41"),
                    "not-json",
                )
            )

        def generate(self, request):
            return GenerationResult(next(self.responses), "scripted", "model")

    draft = "The value is 42."
    result = verify_and_repair(
        draft,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "The value is 41."}
        ),
        runtime=VerificationRuntime(ScriptedProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True),
    )

    assert result.failed
    assert result.text == draft
    assert result.failure_codes == ("repair_failed",)
    assert [generation.phase for generation in result.phase_generations] == [
        "decomposition", "classification", "repair",
    ]


def test_verify_and_repair_terminalizes_malformed_initial_decomposition() -> None:
    class ScriptedProvider:
        def generate(self, request):
            return GenerationResult("not-json", "scripted", "model")

    draft = "The value is 42."
    result = verify_and_repair(
        draft,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "The value is 42."}
        ),
        runtime=VerificationRuntime(ScriptedProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True),
    )

    assert result.failed
    assert result.text == draft
    assert result.failure_codes == ("verification_incomplete",)
    assert result.pass_results[0].unresolved == (
        UnresolvedWork("V01S000001", GenerationPhase.DECOMPOSITION, "invalid_response"),
    )
    assert [(item.phase, item.prompt_version) for item in result.phase_generations] == [
        ("decomposition", "verification-decomposition/3"),
        ("decomposition", "verification-decomposition/3"),
    ]


def test_verify_and_repair_restores_draft_when_repaired_span_is_never_decomposed() -> None:
    """A repaired span the decomposer keeps omitting is unresolved, so the repair is rejected."""
    draft = "The value is 42."

    class ScriptedProvider:
        def __init__(self) -> None:
            self.responses = iter(
                (
                    *contradicted_atomic_and_fallback(1, "value is 41"),
                    '{"repairs":[{"span_id":"V01S000001","original_hash":"%s","action":"replace","replacement":"The value is 41."}]}'
                    % hashlib.sha256(draft.encode()).hexdigest(),
                    '{"spans":[]}',
                    '{"spans":[]}',
                )
            )

        def generate(self, request):
            return GenerationResult(next(self.responses), "scripted", "model")

    result = verify_and_repair(
        draft,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "The value is 41."}
        ),
        runtime=VerificationRuntime(ScriptedProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True, max_repair_passes=2),
    )

    assert result.failed
    assert result.text == draft
    assert result.failure_codes == ("verification_incomplete",)
    assert result.pass_results[-1].unresolved == (
        UnresolvedWork("V02S000001", GenerationPhase.DECOMPOSITION, "omitted"),
    )
    assert [item.phase for item in result.phase_generations] == [
        "decomposition", "classification", "repair", "decomposition", "decomposition",
    ]


def test_verify_and_repair_closes_post_repair_provider_failure_without_retrying() -> None:
    draft = "The value is 42."

    class ScriptedProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.responses = iter(
                (
                    *contradicted_atomic_and_fallback(1, "value is 41"),
                    '{"repairs":[{"span_id":"V01S000001","original_hash":"%s","action":"replace","replacement":"The value is 41."}]}'
                    % hashlib.sha256(draft.encode()).hexdigest(),
                )
            )

        def generate(self, request):
            self.calls += 1
            if self.calls == 4:
                raise ProviderError("offline")
            return GenerationResult(next(self.responses), "scripted", "model")

    result = verify_and_repair(
        draft,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "The value is 41."}
        ),
        runtime=VerificationRuntime(ScriptedProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True, max_repair_passes=2),
    )

    assert result.failed
    assert result.text == draft
    assert result.repairs == ()
    assert result.failure_codes == ("decomposition_provider_failed",)
    assert len(result.phase_generations) == 4
    assert result.phase_generations[-1].generation is None


@pytest.mark.parametrize(
    "failing_call",
    [1, 2, 3, 4],
    ids=["decomposition", "classification", "repair", "post-repair-decomposition"],
)
def test_verify_and_repair_lets_a_prompt_budget_failure_stop_the_run(failing_call: int) -> None:
    """A truncated prompt is a setup error, so no pass turns it into a verdict."""
    draft = "The value is 42."

    class ScriptedProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.responses = iter(
                (
                    *contradicted_atomic_and_fallback(1, "value is 41"),
                    '{"repairs":[{"span_id":"V01S000001","original_hash":"%s","action":"replace","replacement":"The value is 41."}]}'
                    % hashlib.sha256(draft.encode()).hexdigest(),
                )
            )

        def generate(self, request):
            self.calls += 1
            if self.calls == failing_call:
                raise PromptBudgetExceededError("server evaluated 9000 prompt tokens")
            return GenerationResult(next(self.responses), "scripted", "model")

    with pytest.raises(PromptBudgetExceededError):
        verify_and_repair(
            draft,
            source_id="a" * 64,
            source_index=build_source_lexical_index(
                provenance_ids=("S000001",), source={"S000001": "The value is 41."}
            ),
            runtime=VerificationRuntime(
                ScriptedProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000
            ),
            config=VerificationConfig(enabled=True, max_repair_passes=2),
        )


@pytest.mark.parametrize(
    ("provider", "field"),
    [
        ("openai", "ollama_host"),
        ("ollama", "llamacpp_host"),
        ("llamacpp", "openrouter_upstream"),
    ],
)
def test_verification_runtime_refuses_an_endpoint_of_another_provider(
    provider: str, field: str
) -> None:
    with pytest.raises(ValueError, match=f"{field} is only valid"):
        VerificationRuntime(
            object(),  # type: ignore[arg-type]
            ConservativeUtf8TokenCounter(),
            "model",
            30,
            10_000,
            provider_identity=provider,  # type: ignore[arg-type]
            **{field: "http://host:1" if field.endswith("host") else "openai"},
        )


def test_verification_config_bounds_repair_passes_to_available_pass_identifiers() -> None:
    with pytest.raises(ValueError, match="between 0 and 49"):
        VerificationConfig(max_repair_passes=50)


def test_post_repair_malformed_pass_does_not_consume_another_repair_attempt() -> None:
    draft = "The value is 42."

    class ScriptedProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.responses = iter(
                (
                    *contradicted_atomic_and_fallback(1, "value is 41"),
                    '{"repairs":[{"span_id":"V01S000001","original_hash":"%s","action":"replace","replacement":"The value is 41."}]}' % hashlib.sha256(draft.encode()).hexdigest(),
                    "not-json",
                    "not-json",
                )
            )

        def generate(self, request):
            self.calls += 1
            return GenerationResult(next(self.responses), "scripted", "model")

    provider = ScriptedProvider()
    result = verify_and_repair(
        draft,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "The value is 41."}
        ),
        runtime=VerificationRuntime(provider, ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True, max_repair_passes=2),
    )

    assert result.failed
    assert result.text == draft
    assert provider.calls == 5
    assert result.failure_codes == ("verification_incomplete",)


def test_verify_and_repair_uses_each_configured_repair_pass_at_most_once() -> None:
    """Pass 2 continues from pass 1's repaired draft, keeping both fixes in the final text."""
    first = "The value is 42."
    second = "The value is 41."
    third = "The value is 40."

    class ScriptedProvider:
        def __init__(self) -> None:
            self.responses = iter(
                (
                    *contradicted_atomic_and_fallback(1, "value is 40"),
                    '{"repairs":[{"span_id":"V01S000001","original_hash":"%s","action":"replace","replacement":"%s"}]}' % (hashlib.sha256(first.encode()).hexdigest(), second),
                    *contradicted_atomic_and_fallback(2, "value is 40", anchor="41"),
                    *contradicted_atomic_and_fallback(3, "value is 40", anchor="41"),
                    '{"repairs":[{"span_id":"V03S000001","original_hash":"%s","action":"replace","replacement":"%s"}]}' % (hashlib.sha256(second.encode()).hexdigest(), third),
                    '{"spans":[{"span_id":"V04S000001","anchors":[]}]}',
                    '{"findings":[{"claim_id":"V04C000001","verdict":"supported","evidence":[{"segment_id":"S000001","exact_quote":"value is 40"}]}]}',
                )
            )

        def generate(self, request):
            return GenerationResult(next(self.responses), "scripted", "model")

    result = verify_and_repair(
        first,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": third}
        ),
        runtime=VerificationRuntime(ScriptedProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True, max_repair_passes=2),
    )

    assert result.text == third
    assert not result.failed
    assert [event.span_id for event in result.repairs] == ["V01S000001", "V03S000001"]
    assert [item.pass_index for item in result.phase_generations if item.phase == "repair"] == [1, 3]


def test_verify_and_repair_keeps_independent_repairs_in_returned_text() -> None:
    """Pass 1 repairs claim A only and pass 3 repairs claim B; both repairs survive."""
    draft = "Claim A is wrong. Claim B is wrong."
    fully_repaired = "Claim A is fixed. Claim B is fixed."

    def decomposition(pass_index: int, first_anchor: str, second_anchor: str) -> str:
        return json.dumps(
            {
                "spans": [
                    {"span_id": f"V{pass_index:02d}S000001", "anchors": [first_anchor]},
                    {"span_id": f"V{pass_index:02d}S000002", "anchors": [second_anchor]},
                ]
            }
        )

    def findings(pass_index: int, first_verdict: str, second_verdict: str) -> str:
        return json.dumps(
            {
                "findings": [
                    *[
                        {
                            "claim_id": f"V{pass_index:02d}C{claim_number:06d}",
                            "verdict": first_verdict,
                            "evidence": [
                                {"segment_id": "S000001", "exact_quote": "Claim A is fixed."}
                            ],
                        }
                        for claim_number in (1, 2)
                    ],
                    *[
                        {
                            "claim_id": f"V{pass_index:02d}C{claim_number:06d}",
                            "verdict": second_verdict,
                            "evidence": [
                                {"segment_id": "S000001", "exact_quote": "Claim B is fixed."}
                            ],
                        }
                        for claim_number in (3, 4)
                    ],
                ]
            }
        )

    class ScriptedProvider:
        def __init__(self) -> None:
            self.responses = iter(
                (
                    decomposition(1, "Claim A is wrong", "Claim B is wrong"),
                    # The repair answer below leaves claim B out, so pass 3 repairs it.
                    findings(1, "contradicted", "contradicted"),
                    json.dumps(
                        {
                            "repairs": [
                                {
                                    "span_id": "V01S000001",
                                    "original_hash": hashlib.sha256(
                                        "Claim A is wrong. ".encode()
                                    ).hexdigest(),
                                    "action": "replace",
                                    "replacement": "Claim A is fixed. ",
                                }
                            ]
                        }
                    ),
                    decomposition(2, "Claim A is fixed", "Claim B is wrong"),
                    findings(2, "supported", "contradicted"),
                    decomposition(3, "Claim A is fixed", "Claim B is wrong"),
                    findings(3, "supported", "contradicted"),
                    json.dumps(
                        {
                            "repairs": [
                                {
                                    "span_id": "V03S000002",
                                    "original_hash": hashlib.sha256(
                                        "Claim B is wrong.".encode()
                                    ).hexdigest(),
                                    "action": "replace",
                                    "replacement": "Claim B is fixed.",
                                }
                            ]
                        }
                    ),
                    decomposition(4, "Claim A is fixed", "Claim B is fixed"),
                    findings(4, "supported", "supported"),
                )
            )

        def generate(self, request):
            return GenerationResult(next(self.responses), "scripted", "model")

    result = verify_and_repair(
        draft,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": fully_repaired}
        ),
        runtime=VerificationRuntime(ScriptedProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True, max_repair_passes=2),
    )

    assert "Claim A is fixed." in result.text
    assert "Claim B is fixed." in result.text
    assert not result.failed
    assert [event.span_id for event in result.repairs] == ["V01S000001", "V03S000002"]
    assert [item.pass_index for item in result.phase_generations if item.phase == "repair"] == [1, 3]


def test_verify_and_repair_discards_nested_repairs_when_continuation_fails() -> None:
    """The outer pass's own committed repair survives a deeper pass that fails closed."""
    draft = "Claim A is wrong. Claim B is wrong."
    outer_repaired = "Claim A is fixed. Claim B is wrong."

    def decomposition(pass_index: int, first_anchor: str, second_anchor: str) -> str:
        return json.dumps(
            {
                "spans": [
                    {"span_id": f"V{pass_index:02d}S000001", "anchors": [first_anchor]},
                    {"span_id": f"V{pass_index:02d}S000002", "anchors": [second_anchor]},
                ]
            }
        )

    def findings(pass_index: int, first_verdict: str, second_verdict: str) -> str:
        return json.dumps(
            {
                "findings": [
                    *[
                        {
                            "claim_id": f"V{pass_index:02d}C{claim_number:06d}",
                            "verdict": first_verdict,
                            "evidence": [
                                {"segment_id": "S000001", "exact_quote": "Claim A is fixed."}
                            ],
                        }
                        for claim_number in (1, 2)
                    ],
                    *[
                        {
                            "claim_id": f"V{pass_index:02d}C{claim_number:06d}",
                            "verdict": second_verdict,
                            "evidence": [
                                {"segment_id": "S000001", "exact_quote": "Claim B is fixed."}
                            ],
                        }
                        for claim_number in (3, 4)
                    ],
                ]
            }
        )

    class ScriptedProvider:
        def __init__(self) -> None:
            self.responses = iter(
                (
                    decomposition(1, "Claim A is wrong", "Claim B is wrong"),
                    # The repair answer below leaves claim B out, so pass 3 repairs it.
                    findings(1, "contradicted", "contradicted"),
                    json.dumps(
                        {
                            "repairs": [
                                {
                                    "span_id": "V01S000001",
                                    "original_hash": hashlib.sha256(
                                        "Claim A is wrong. ".encode()
                                    ).hexdigest(),
                                    "action": "replace",
                                    "replacement": "Claim A is fixed. ",
                                }
                            ]
                        }
                    ),
                    decomposition(2, "Claim A is fixed", "Claim B is wrong"),
                    findings(2, "supported", "contradicted"),
                    decomposition(3, "Claim A is fixed", "Claim B is wrong"),
                    findings(3, "supported", "contradicted"),
                    json.dumps(
                        {
                            "repairs": [
                                {
                                    "span_id": "V03S000002",
                                    "original_hash": hashlib.sha256(
                                        "Claim B is wrong.".encode()
                                    ).hexdigest(),
                                    "action": "replace",
                                    "replacement": "Claim B is fixed.",
                                }
                            ]
                        }
                    ),
                    "not-json",
                    "not-json",
                    "not-json",
                )
            )

        def generate(self, request):
            return GenerationResult(next(self.responses), "scripted", "model")

    result = verify_and_repair(
        draft,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "Claim A is fixed. Claim B is fixed."}
        ),
        runtime=VerificationRuntime(ScriptedProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True, max_repair_passes=2),
    )

    assert result.failed
    assert result.text == outer_repaired
    assert [event.span_id for event in result.repairs] == ["V01S000001"]


def test_verify_and_repair_never_repairs_a_contradicted_fallback_by_itself() -> None:
    class ScriptedProvider:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, request):
            self.calls += 1
            return GenerationResult(
                (
                    '{"spans":[{"span_id":"V01S000001","anchors":[]}]}'
                    if self.calls == 1
                    else '{"findings":[{"claim_id":"V01C000001","verdict":"contradicted","evidence":[{"segment_id":"S000001","exact_quote":"value is 41"}]}]}'
                ),
                "scripted",
                "model",
            )

    draft = "The value is 42."
    provider = ScriptedProvider()
    result = verify_and_repair(
        draft,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "The value is 41."}
        ),
        runtime=VerificationRuntime(provider, ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True),
    )

    assert result.failed
    assert result.text == draft
    assert result.limitation_codes == ("repair_not_eligible",)
    assert provider.calls == 2


def test_verify_and_repair_refuses_conflicting_atomic_and_fallback_assessments() -> None:
    class ScriptedProvider:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, request):
            self.calls += 1
            return GenerationResult(
                (
                    '{"spans":[{"span_id":"V01S000001","anchors":["42"]}]}'
                    if self.calls == 1
                    else '{"findings":[{"claim_id":"V01C000001","verdict":"contradicted","evidence":[{"segment_id":"S000001","exact_quote":"value is 41"}]},{"claim_id":"V01C000002","verdict":"supported","evidence":[{"segment_id":"S000001","exact_quote":"value is 41"}]}]}'
                ),
                "scripted",
                "model",
            )

    draft = "The value is 42."
    result = verify_and_repair(
        draft,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "The value is 41."}
        ),
        runtime=VerificationRuntime(ScriptedProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True),
    )

    assert result.failed
    assert result.text == draft
    assert result.limitation_codes == ("repair_conflicting_assessment",)


def test_verify_and_repair_terminalizes_provider_response_errors_with_redacted_attempt() -> None:
    class FailingProvider:
        def generate(self, request):
            raise VerificationResponseError("response boundary")

    result = verify_and_repair(
        "The value is 42.",
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "The value is 42."}
        ),
        runtime=VerificationRuntime(FailingProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True),
    )

    assert result.failed
    assert result.failure_codes == ("decomposition_provider_failed",)
    assert [(item.phase, item.generation) for item in result.phase_generations] == [
        ("decomposition", None)
    ]


@pytest.mark.parametrize(
    ("failing_call", "phase", "pass_index", "failure_code"),
    (
        (2, "classification", 1, "classification_provider_failed"),
        (3, "repair", 1, "repair_provider_failed"),
        (4, "decomposition", 2, "decomposition_provider_failed"),
        (5, "classification", 2, "classification_provider_failed"),
    ),
)
def test_verify_and_repair_terminalizes_provider_response_errors_in_every_phase(
    failing_call: int, phase: str, pass_index: int, failure_code: str
) -> None:
    draft = "The value is 42."
    decomposition, findings = contradicted_atomic_and_fallback(1, "value is 41")

    class ScriptedProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.responses = iter(
                (
                    decomposition,
                    findings,
                    '{"repairs":[{"span_id":"V01S000001","original_hash":"%s","action":"replace","replacement":"The value is 41."}]}'
                    % hashlib.sha256(draft.encode()).hexdigest(),
                    '{"spans":[{"span_id":"V02S000001","anchors":[]}]}',
                    '{"findings":[{"claim_id":"V02C000001","verdict":"supported","evidence":[{"segment_id":"S000001","exact_quote":"value is 41"}]}]}',
                )
            )

        def generate(self, request):
            self.calls += 1
            if self.calls == failing_call:
                raise VerificationResponseError("provider response boundary")
            return GenerationResult(next(self.responses), "scripted", "model")

    result = verify_and_repair(
        draft,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "The value is 41."}
        ),
        runtime=VerificationRuntime(ScriptedProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True),
    )

    assert result.failed
    assert result.text == draft
    assert result.failure_codes == (failure_code,)
    assert (result.phase_generations[-1].phase, result.phase_generations[-1].pass_index) == (
        phase,
        pass_index,
    )
    assert result.phase_generations[-1].generation is None


def test_verify_and_repair_redacts_source_passages_from_terminal_results() -> None:
    sentinel = "secret source"
    class ScriptedProvider:
        def __init__(self) -> None:
            self.responses = iter(
                (
                    '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
                    '{"findings":[{"claim_id":"V01C000001","verdict":"contradicted","evidence":[{"segment_id":"S000001","exact_quote":"secret source"}]}]}',
                    "not-json",
                )
            )

        def generate(self, request):
            return GenerationResult(next(self.responses), "scripted", "model")

    result = verify_and_repair(
        "The value is 42.",
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "secret source value is 41."}
        ),
        runtime=VerificationRuntime(ScriptedProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True),
    )

    assert result.failed
    assert result.pass_results[0].bundles[0].passages == ()
    assert result.pass_results[0].bundles[0].selection.selected_ids == ("S000001",)
    assert sentinel not in retained_strings(result)
    assert all(generation.text == "[redacted]" for generation in result.generations)


def test_verify_and_repair_terminalizes_evidence_capacity_failures() -> None:
    class ScriptedProvider:
        def generate(self, request):
            return GenerationResult(
                '{"spans":[{"span_id":"V01S000001","anchors":[]}]}', "scripted", "model"
            )

    result = verify_and_repair(
        "The value is 42.",
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "The value is 42."}
        ),
        runtime=VerificationRuntime(ScriptedProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000),
        config=VerificationConfig(enabled=True, evidence_tokens=1),
    )

    assert result.phase_generations[-1].generation is None


def test_verify_and_repair_exhaustion_with_persistent_contradiction_fails_closed() -> None:
    """Test that exhaustion with persistent contradiction fails closed to original draft.

    This test covers the genuine exhaustion path where max_repair_passes is exhausted
    and a material contradiction remains after re-verification. The baseline behavior
    returns the original draft with failed=True, exhausted=True, and
    failure_codes=('repair_reverification_failed',).

    Mutation 3 (exhaustion fail-open) changes the returned text from draft to repaired,
    which would cause the mutant to publish an unverified repair. This test catches
    that regression.
    """
    source_text = "The value is 41."
    draft = "The value is 42."
    source_hash = hashlib.sha256(draft.encode()).hexdigest()

    def contradicted(pass_index: int, quote: str, *, anchor: str = "42") -> tuple[str, str]:
        prefix = f"V{pass_index:02d}"
        return (
            json.dumps({"spans": [{"span_id": f"{prefix}S000001", "anchors": [anchor]}]}),
            json.dumps(
                {
                    "findings": [
                        {
                            "claim_id": f"{prefix}C000001",
                            "verdict": "contradicted",
                            "evidence": [{"segment_id": "S000001", "exact_quote": quote}],
                        },
                        {
                            "claim_id": f"{prefix}C000002",
                            "verdict": "contradicted",
                            "evidence": [{"segment_id": "S000001", "exact_quote": quote}],
                        },
                    ]
                }
            ),
        )

    def repair_response(span_id: str, original_hash: str, replacement: str) -> str:
        return json.dumps(
            {
                "repairs": [
                    {
                        "span_id": span_id,
                        "original_hash": original_hash,
                        "action": "replace",
                        "replacement": replacement,
                    }
                ]
            }
        )

    class ScriptedProvider:
        def __init__(self) -> None:
            self.responses = iter(
                (
                    *contradicted(1, "value is 41", anchor="42"),
                    repair_response(f"V01S000001", source_hash, source_text),
                    *contradicted(2, "value is 41", anchor="value is 41"),
                )
            )

        def generate(self, request):
            return GenerationResult(next(self.responses), "scripted", "model")

    result = verify_and_repair(
        draft,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": source_text}
        ),
        runtime=VerificationRuntime(
            ScriptedProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000
        ),
        config=VerificationConfig(enabled=True, max_repair_passes=1),
    )

    # Baseline: fails closed to original draft
    assert result.text == draft, "Should return original draft, not repaired text"
    assert result.failed is True
    assert result.exhausted is True
    assert result.failure_codes == ("repair_reverification_failed",)
    assert result.diagnostic_codes == ("repair_reverification_failed",)
    assert len(result.passes) == 2
    assert len(result.repairs) == 0, "Repairs should be discarded in exhaustion"
    assert [item.phase for item in result.phase_generations] == [
        "decomposition",
        "classification",
        "repair",
        "decomposition",
        "classification",
    ]

def test_verify_and_repair_exhaustion_with_insufficiently_supported_fails_closed() -> None:
    """Test that exhaustion with insufficiently supported evidence on re-verification fails closed.

    This test covers the exhaustion path where max_repair_passes is exhausted after a repair
    was triggered by a contradicted claim, but re-verification returns insufficiently_supported.
    The baseline behavior returns the original draft with failed=True, exhausted=True, and
    failure_codes=('repair_reverification_failed',).

    Mutation 4 (exhaustion fail-open with insufficiently supported) changes the returned text
    from draft to repaired, which would cause the mutant to publish an unverified repair.
    This test catches that regression.
    """
    source_text = "The value is 41."
    draft = "The value is 42."
    source_hash = hashlib.sha256(draft.encode()).hexdigest()

    def contradicted(pass_index: int, quote: str, *, anchor: str = "42") -> tuple[str, str]:
        prefix = f"V{pass_index:02d}"
        return (
            json.dumps({"spans": [{"span_id": f"{prefix}S000001", "anchors": [anchor]}]}),
            json.dumps(
                {
                    "findings": [
                        {
                            "claim_id": f"{prefix}C000001",
                            "verdict": "contradicted",
                            "evidence": [{"segment_id": "S000001", "exact_quote": quote}],
                        },
                        {
                            "claim_id": f"{prefix}C000002",
                            "verdict": "contradicted",
                            "evidence": [{"segment_id": "S000001", "exact_quote": quote}],
                        },
                    ]
                }
            ),
        )

    def insufficiently_supported(pass_index: int, quote: str, *, anchor: str = "42") -> tuple[str, str]:
        prefix = f"V{pass_index:02d}"
        return (
            json.dumps({"spans": [{"span_id": f"{prefix}S000001", "anchors": [anchor]}]}),
            json.dumps(
                {
                    "findings": [
                        {
                            "claim_id": f"{prefix}C000001",
                            "verdict": "insufficiently_supported",
                            "evidence": [{"segment_id": "S000001", "exact_quote": quote}],
                        },
                        {
                            "claim_id": f"{prefix}C000002",
                            "verdict": "insufficiently_supported",
                            "evidence": [{"segment_id": "S000001", "exact_quote": quote}],
                        },
                    ]
                }
            ),
        )

    def repair_response(span_id: str, original_hash: str, replacement: str) -> str:
        return json.dumps(
            {
                "repairs": [
                    {
                        "span_id": span_id,
                        "original_hash": original_hash,
                        "action": "replace",
                        "replacement": replacement,
                    }
                ]
            }
        )

    class ScriptedProvider:
        def __init__(self) -> None:
            self.responses = iter(
                (
                    *contradicted(1, "value is 41", anchor="42"),
                    repair_response(f"V01S000001", source_hash, source_text),
                    *insufficiently_supported(2, "value is 41", anchor="value is 41"),
                )
            )

        def generate(self, request):
            return GenerationResult(next(self.responses), "scripted", "model")

    result = verify_and_repair(
        draft,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": source_text}
        ),
        runtime=VerificationRuntime(
            ScriptedProvider(), ConservativeUtf8TokenCounter(), "model", 30, 10_000
        ),
        config=VerificationConfig(
            enabled=True, max_repair_passes=1, strict_numbers=True, strict_names=True
        ),
    )

    # Baseline: fails closed to original draft
    assert result.text == draft, "Should return original draft, not repaired text"
    assert result.failed is True
    assert result.exhausted is True
    assert result.failure_codes == ("repair_reverification_failed",)
    assert result.diagnostic_codes == ("repair_reverification_failed",)
    assert len(result.passes) == 2
    assert len(result.repairs) == 0, "Repairs should be discarded in exhaustion"
    assert [item.phase for item in result.phase_generations] == [
        "decomposition",
        "classification",
        "repair",
        "decomposition",
        "classification",
    ]


def test_a_rewrite_that_removes_every_sentence_ends_verification_instead_of_raising() -> None:
    class RemovingProvider:
        def __init__(self) -> None:
            self.operations = []

        def generate(self, request):
            self.operations.append(request.operation_id)
            if request.operation_id == "verification-decompose:V01":
                response = {"spans": [{"span_id": "V01S000001", "anchors": []}]}
            elif request.operation_id == "verification-classify:V01":
                response = {"findings": [
                    {"claim_id": "V01C000001", "verdict": "insufficiently_supported", "evidence": []}
                ]}
            elif request.operation_id == "verification-rewrite:V01":
                item = json.loads(request.input_text.splitlines()[1])["rewrites"][0]
                response = {"repairs": [{
                    "span_id": item["span_id"],
                    "original_hash": item["original_hash"],
                    "action": "remove",
                    "replacement": "",
                }]}
            else:
                raise AssertionError(f"unexpected request {request.operation_id}")
            return GenerationResult(json.dumps(response), "fake", request.model)

    provider = RemovingProvider()
    draft = "Traders demanded the ferry."
    result = verify_and_repair(
        draft,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",),
            source={"S000001": "The ferry carried timber across the bay."},
        ),
        runtime=VerificationRuntime(
            provider=provider,
            counter=ConservativeUtf8TokenCounter(),
            model="repair-model",
            timeout_seconds=30,
            context_window_tokens=8192,
        ),
        config=VerificationConfig(enabled=True),
    )

    assert provider.operations[-1] == "verification-rewrite:V01"
    assert result.failed
    assert result.text == draft
    assert result.repairs == ()


class _OperationProvider:
    """Answers each verification operation from `answer(operation, payload)`."""

    def __init__(self, answer) -> None:
        self.answer = answer
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        payload = json.loads(request.input_text.splitlines()[1])
        return GenerationResult(
            json.dumps(self.answer(request.operation_id, payload)), "fake", request.model
        )


def _contradiction_and_unsupported_answer(operation, payload):
    """`42` is contradicted (atomic and fallback); `blue` is unsupported."""
    if operation.startswith("verification-decompose:"):
        return {"spans": [
            {"span_id": item["span_id"], "anchors": ["42"] if "42" in item["text"] else []}
            for item in payload
        ]}
    if operation.startswith("verification-classify:"):
        findings = []
        for claim in payload["claims"]:
            text = claim["span_text"]
            if "42" in text:
                verdict, quote = "contradicted", "value is 41"
            elif "blue" in text:
                verdict, quote = "insufficiently_supported", None
            else:
                verdict, quote = "supported", text.strip()
            findings.append({
                "claim_id": claim["claim_id"],
                "verdict": verdict,
                "evidence": [] if quote is None
                else [{"segment_id": "S000001", "exact_quote": quote}],
            })
        return {"findings": findings}
    key = "repairs" if operation.startswith("verification-repair:") else "rewrites"
    # A contradiction repair replaces the span's text whole, its trailing space
    # included; a rewrite keeps the span's spacing itself.
    replacements = {"42": "The value is 41. ", "blue": "The box is red."}
    return {"repairs": [
        {
            "span_id": item["span_id"],
            "original_hash": item["original_hash"],
            "action": "replace",
            "replacement": next(
                text for word, text in replacements.items() if word in item["span_text"]
            ),
        }
        for item in payload[key]
    ]}


def test_contradicted_and_unsupported_spans_are_fixed_in_one_repair_pass() -> None:
    provider = _OperationProvider(_contradiction_and_unsupported_answer)
    draft = "The value is 42. The box is blue."

    result = verify_and_repair(
        draft,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",),
            source={"S000001": "The value is 41. The box is red."},
        ),
        runtime=VerificationRuntime(
            provider, ConservativeUtf8TokenCounter(), "model", 30, 10_000
        ),
        config=VerificationConfig(enabled=True),
    )

    assert not result.failed
    assert result.text == "The value is 41. The box is red."
    operations = [request.operation_id for request in provider.requests]
    assert operations.index("verification-repair:V01") < operations.index(
        "verification-rewrite:V01"
    ) < operations.index("verification-decompose:V02")
    assert "verification-decompose:V03" not in operations
    # The contradicted span's repair request is the one it was before rewrites.
    repair = next(r for r in provider.requests if r.operation_id == "verification-repair:V01")
    spans = split_draft_spans(draft, pass_index=1)
    expected = build_repair_request(
        (
            RepairWorkItem(
                span=spans[0],
                triggering_claim_ids=("V01C000001",),
                evidence=(SourcePassage("S000001", "The value is 41. The box is red."),),
                preserved_anchors=(),
            ),
        ),
        source_id="a" * 64,
        runtime=VerificationRuntime(
            provider, ConservativeUtf8TokenCounter(), "model", 30, 10_000
        ),
        max_output_tokens=VerificationConfig().output_reserve_tokens,
    )
    assert (repair.instructions, repair.input_text) == (expected.instructions, expected.input_text)
    assert {event.span_id: event.triggering_claim_ids for event in result.repairs} == {
        "V01S000001": ("V01C000001",),
        "V01S000002": ("V01C000003",),
    }
    assert [item.prompt_version for item in result.phase_generations if item.phase == "repair"] == [
        "verification-repair/1", "verification-rewrite/3",
    ]


def test_a_rewrite_record_that_removes_its_span_is_not_used() -> None:
    (span,) = split_draft_spans("Costs fell.", pass_index=1)
    item = RepairWorkItem(
        span=span,
        triggering_claim_ids=("V01C000001",),
        evidence=(SourcePassage("S000001", "Output rose to 42 units."),),
        preserved_anchors=(),
    )
    answer = json.dumps({"repairs": [{
        "span_id": span.span_id,
        "original_hash": span.content_hash,
        "action": "remove",
        "replacement": "Costs fell.",
    }]})

    assert parse_rewrite_proposals(answer, items=[item]) == ()


@pytest.mark.parametrize("parse", (parse_rewrite_proposals, parse_repair_proposals))
@pytest.mark.parametrize("replacement", ("Costs fell. ", "Costs fell.", " Costs fell"))
def test_a_record_that_repeats_its_span_is_not_used(parse, replacement) -> None:
    span, _ = split_draft_spans("Costs fell. Sales doubled.", pass_index=1)
    item = RepairWorkItem(
        span=span,
        triggering_claim_ids=("V01C000001",),
        evidence=(SourcePassage("S000001", "Output rose to 42 units."),),
        preserved_anchors=(),
    )
    record = {
        "span_id": span.span_id,
        "original_hash": span.content_hash,
        "action": "replace",
    }

    repeated = json.dumps({"repairs": [{**record, "replacement": replacement}]})
    changed = json.dumps({"repairs": [{**record, "replacement": "Costs fell by 3%."}]})

    assert parse(repeated, items=[item]) == ()
    assert len(parse(changed, items=[item])) == 1


def test_a_draft_whose_only_rewrite_repeats_it_is_not_verified_again() -> None:
    def answer(operation, payload):
        if operation.startswith("verification-rewrite:"):
            return {"repairs": [
                {
                    "span_id": item["span_id"],
                    "original_hash": item["original_hash"],
                    "action": "replace",
                    "replacement": item["span_text"],
                }
                for item in payload["rewrites"]
            ]}
        return _contradiction_and_unsupported_answer(operation, payload)

    provider = _OperationProvider(answer)

    result = verify_and_repair(
        "The box is blue.",
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "The box is red."}
        ),
        runtime=VerificationRuntime(
            provider, ConservativeUtf8TokenCounter(), "model", 30, 10_000
        ),
        config=VerificationConfig(enabled=True),
    )

    assert result.failure_codes == ("repair_failed",)
    assert not any(
        (request.operation_id or "").endswith(":V02") for request in provider.requests
    )


@pytest.mark.parametrize(
    "broken",
    [{"replacement": None}, {"action": "keep"}],
    ids=["null_replacement", "unknown_action"],
)
def test_a_rewrite_record_that_breaks_the_schema_costs_only_its_own_span(broken) -> None:
    bad, good, both = split_draft_spans("Costs fell. Staff grew to 9. Sales doubled.", pass_index=1)
    items = [
        RepairWorkItem(
            span=span,
            triggering_claim_ids=(f"V01C00000{index}",),
            evidence=(SourcePassage("S000001", "Output rose to 42 units."),),
            preserved_anchors=(),
        )
        for index, span in enumerate((bad, good, both), start=1)
    ]

    def record(span, replacement):
        return {
            "span_id": span.span_id,
            "original_hash": span.content_hash,
            "action": "replace",
            "replacement": replacement,
        }

    answer = json.dumps({"repairs": [
        {**record(bad, "Costs dropped."), **broken},
        record(good, "Staff grew."),
        # A span named by a broken record and a sound one is still named twice.
        {**record(both, "Sales rose."), **broken},
        record(both, "Sales rose."),
    ]})

    assert parse_rewrite_proposals(answer, items=items) == (
        RepairProposal(good.span_id, good.content_hash, RepairAction.REPLACE, "Staff grew."),
    )
    # An answer without a list of repairs is still not the schema.
    with pytest.raises(VerificationResponseError):
        parse_rewrite_proposals(json.dumps({"repairs": None}), items=items)


def test_a_contradiction_repair_still_applies_when_the_rewrite_in_its_pass_is_unusable() -> None:
    def answer(operation, payload):
        if operation.startswith("verification-rewrite:"):
            return {"repairs": []}
        return _contradiction_and_unsupported_answer(operation, payload)

    provider = _OperationProvider(answer)
    runtime = VerificationRuntime(provider, ConservativeUtf8TokenCounter(), "model", 30, 10_000)

    result = verify_and_repair(
        "The value is 42. The box is blue.",
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",),
            source={"S000001": "The value is 41. The box is red."},
        ),
        runtime=runtime,
        config=VerificationConfig(enabled=True),
    )

    # Only the repair that was applied is reported; the unrewritten sentence
    # stays in the draft with its verdict, for publication to drop.
    # The repair is not lost: the repaired draft is verified again. The
    # unrewritten sentence keeps failing there, so the pass reports
    # reverification failure and publication picks the sentences that pass.
    operations = [request.operation_id for request in provider.requests]
    assert "verification-decompose:V02" in operations
    decompose = next(r for r in provider.requests if r.operation_id == "verification-decompose:V02")
    assert "The value is 41." in decompose.input_text
    assert "The box is blue." in decompose.input_text
    assert result.failure_codes == ("repair_reverification_failed",)
    assert "rewrite_unusable" in result.diagnostic_codes
    assert "repair_failed" not in result.diagnostic_codes


def test_verification_cache_key_is_raised_for_rewrite_records():
    # Whole verification results are cached by this key. Results cached before
    # per-record rewrite parsing must not be reused.
    import inspect
    import re

    import summarizer.verification as verification_module

    versions = re.findall(r'prompt_version="verification/(\d+)"', inspect.getsource(verification_module))
    assert versions and min(int(v) for v in versions) >= 17


def test_one_unusable_contradiction_repair_record_costs_only_its_own_span() -> None:
    spans = split_draft_spans("Output rose to 42 units. Staff grew to 9.", pass_index=1)
    items = [
        RepairWorkItem(
            span=span,
            triggering_claim_ids=(f"V01C00000{index}",),
            evidence=(SourcePassage("S000001", "Output rose to 41 units. Staff grew to 8."),),
            preserved_anchors=("Output",) if index == 1 else (),
        )
        for index, span in enumerate(spans, start=1)
    ]
    first, second = spans
    good = {"span_id": second.span_id, "original_hash": second.content_hash,
            "action": "replace", "replacement": "Staff grew to 8."}
    usable_only = json.dumps({"repairs": [
        {"span_id": first.span_id, "original_hash": first.content_hash,
         "action": "replace", "replacement": "Output rose to 41 units."}, good]})
    assert len(parse_repair_proposals(usable_only, items=items)) == 2

    unusable_records = [
        {"span_id": first.span_id, "original_hash": first.content_hash,
         "action": "replace", "replacement": "It rose to 41 units."},
        {"span_id": first.span_id, "original_hash": "0" * 64,
         "action": "replace", "replacement": "Output rose to 41 units."},
        {"span_id": first.span_id, "original_hash": first.content_hash, "action": "replace"},
        {"span_id": first.span_id, "original_hash": first.content_hash,
         "action": "rephrase", "replacement": "Output rose to 41 units."},
        {"span_id": "V01S999999", "original_hash": first.content_hash,
         "action": "replace", "replacement": "Output rose to 41 units."},
    ]
    for record in unusable_records:
        answer = json.dumps({"repairs": [record, good]})
        parsed = parse_repair_proposals(answer, items=items)
        assert [proposal.span_id for proposal in parsed] == [second.span_id], record


def test_a_span_named_twice_in_a_repair_answer_gets_no_repair() -> None:
    spans = split_draft_spans("Output rose to 42 units.", pass_index=1)
    (span,) = spans
    items = [RepairWorkItem(
        span=span, triggering_claim_ids=("V01C000001",),
        evidence=(SourcePassage("S000001", "Output rose to 41 units."),),
        preserved_anchors=(),
    )]
    record = {"span_id": span.span_id, "original_hash": span.content_hash,
              "action": "replace", "replacement": "Output rose to 41 units."}
    assert parse_repair_proposals(json.dumps({"repairs": [record, record]}), items=items) == ()
    with pytest.raises(VerificationResponseError):
        parse_repair_proposals(json.dumps([record]), items=items)


def test_a_rewrite_still_applies_when_the_contradiction_repair_in_its_pass_is_unusable() -> None:
    def answer(operation, payload):
        if operation.startswith("verification-repair:"):
            return {"repairs": [
                {"span_id": item["span_id"], "original_hash": "0" * 64,
                 "action": "replace", "replacement": "The value is 41. "}
                for item in payload["repairs"]
            ]}
        return _contradiction_and_unsupported_answer(operation, payload)

    provider = _OperationProvider(answer)
    runtime = VerificationRuntime(provider, ConservativeUtf8TokenCounter(), "model", 30, 10_000)

    result = verify_and_repair(
        "The value is 42. The box is blue.",
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",),
            source={"S000001": "The value is 41. The box is red."},
        ),
        runtime=runtime,
        config=VerificationConfig(enabled=True),
    )

    # The rewrite is verified again. The contradicted sentence keeps its text
    # and fails again, for publication to drop.
    decompose = next(r for r in provider.requests if r.operation_id == "verification-decompose:V02")
    assert "The box is red." in decompose.input_text
    assert "The value is 42." in decompose.input_text
    assert result.failure_codes == ("repair_reverification_failed",)
    assert "repair_unusable" in result.diagnostic_codes
    assert "repair_failed" not in result.diagnostic_codes


def test_verification_cache_key_is_raised_for_repeated_records():
    # Whole verification results are cached by this key. Results cached while a
    # record that repeats its span was applied must not be reused.
    import inspect
    import re

    import summarizer.verification as verification_module

    versions = re.findall(r'prompt_version="verification/(\d+)"', inspect.getsource(verification_module))
    assert versions and min(int(v) for v in versions) >= 25


def test_verification_cache_key_is_raised_for_repair_records():
    # Whole verification results are cached by this key. Results cached before
    # per-record repair parsing must not be reused.
    import inspect
    import re

    import summarizer.verification as verification_module

    versions = re.findall(r'prompt_version="verification/(\d+)"', inspect.getsource(verification_module))
    assert versions and min(int(v) for v in versions) >= 18

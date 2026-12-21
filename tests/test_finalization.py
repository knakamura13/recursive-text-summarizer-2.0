import hashlib
import json
from types import SimpleNamespace

import pytest

from summarizer.direct import whole_document_segment
from summarizer.finalization import (
    FinalizationVerificationError,
    _subset_from_first_pass,
    _verified_content_unit_draft,
    finalize_summary,
)
from summarizer.hierarchy import TreeNode
from summarizer.ingestion import ingest_text
from summarizer.providers.base import GenerationResult
from summarizer.summaries import SummaryNode
from summarizer.tokenization import ConservativeUtf8TokenCounter
from summarizer.verification import (
    BatchFinding,
    Claim,
    ClaimAssessment,
    ClaimVerdict,
    DraftSpan,
    VerificationConfig,
    VerificationPassResult,
    VerificationResult,
    build_source_lexical_index,
    select_claim_evidence,
)


class ScriptedProvider:
    def __init__(self) -> None:
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        if request.operation_id == "editorial-final":
            payload = {"text": "The source fact is correct."}
        elif request.operation_id == "verification-decompose:V01":
            payload = {"spans": [{"span_id": "V01S000001", "anchors": []}]}
        else:
            payload = {
                "findings": [
                    {
                        "claim_id": "V01C000001",
                        "verdict": "supported",
                        "evidence": [
                            {"segment_id": "D000001", "exact_quote": "source fact"}
                        ],
                    }
                ]
            }
        return GenerationResult(json.dumps(payload), "fake", request.model)


def test_finalize_summary_resolves_verification_runtime_without_injection() -> None:
    counter = ConservativeUtf8TokenCounter()
    document = ingest_text("The source fact is correct.")
    segment = whole_document_segment(document, counter)
    summary = SummaryNode.model_validate(
        {
            "summary": "The source fact is correct.",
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
    provider = ScriptedProvider()

    result = finalize_summary(
        summary,
        provider,
        source_id=document.source_id,
        model="test-model",
        timeout_seconds=30,
        target_words=20,
        strategy="direct",
        segments=(segment,),
        nodes=(root,),
        root_node_id=root.node_id,
        counter=counter,
        source_cores={segment.segment_id: segment.text},
        verification=VerificationConfig(enabled=True),
        verification_context_window_tokens=10_000,
    )

    assert result.text == "The source fact is correct."
    assert [request.operation_id for request in provider.requests] == [
        "editorial-final",
        "verification-decompose:V01",
        "verification-classify:V01",
    ]


def test_finalize_keeps_an_editorial_paraphrase_when_verification_is_off() -> None:
    counter = ConservativeUtf8TokenCounter()
    document = ingest_text("The crew counted 16 divers on the reef.")
    segment = whole_document_segment(document, counter)
    summary = SummaryNode.model_validate(
        {
            "summary": document.text,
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

    class Provider:
        def generate(self, request):
            return GenerationResult(
                json.dumps({"text": "The event impacted sixteen divers on the reef."}),
                "fake",
                request.model,
            )

    result = finalize_summary(
        summary,
        Provider(),
        source_id=document.source_id,
        model="test-model",
        timeout_seconds=30,
        target_words=8,
        strategy="direct",
        segments=(segment,),
        nodes=(root,),
        root_node_id=root.node_id,
        counter=counter,
        source_cores={segment.segment_id: document.text},
    )

    assert result.text == "The event impacted sixteen divers on the reef."


def test_verification_sees_the_editorial_paraphrase(monkeypatch) -> None:
    counter = ConservativeUtf8TokenCounter()
    document = ingest_text("The crew counted 16 divers on the reef.")
    segment = whole_document_segment(document, counter)
    summary = SummaryNode.model_validate(
        {
            "summary": document.text,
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
    checked: list[str] = []

    def verify(text, **kwargs):
        checked.append(text)
        return VerificationResult(
            text=text,
            passes=(),
            selections=(),
            repairs=(),
            generations=(),
            diagnostic_codes=(),
            exhausted=False,
            failed=False,
        )

    monkeypatch.setattr("summarizer.finalization.verify_and_repair", verify)

    class Provider:
        def generate(self, request):
            return GenerationResult(
                json.dumps({"text": "The event impacted sixteen divers on the reef."}),
                "fake",
                request.model,
            )

    result = finalize_summary(
        summary,
        Provider(),
        source_id=document.source_id,
        model="test-model",
        timeout_seconds=30,
        target_words=8,
        strategy="direct",
        segments=(segment,),
        nodes=(root,),
        root_node_id=root.node_id,
        counter=counter,
        source_cores={segment.segment_id: document.text},
        verification=VerificationConfig(enabled=True),
        verification_context_window_tokens=10_000,
    )

    assert checked == ["The event impacted sixteen divers on the reef."]
    assert result.text == "The event impacted sixteen divers on the reef."


def test_without_strict_numbers_a_rejected_numbered_paraphrase_is_not_swapped_for_the_source(
    monkeypatch,
) -> None:
    counter = ConservativeUtf8TokenCounter()
    document = ingest_text("The crew counted 16 divers on the reef.")
    segment = whole_document_segment(document, counter)
    summary = SummaryNode.model_validate(
        {
            "summary": document.text,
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
    paraphrase = "The event impacted sixteen divers on the reef."
    checked: list[str] = []

    def verify(text, **kwargs):
        checked.append(text)
        span = _draft_span("V01S000001", 1, text, 0)
        claim = Claim("V01C000001", "V01S000001", 1, text.strip(), False)
        index = build_source_lexical_index(
            provenance_ids=(segment.segment_id,),
            source={segment.segment_id: document.text},
        )
        bundle = select_claim_evidence(
            claim,
            span_text=text,
            source_index=index,
            counter=counter,
            max_tokens=1000,
        )
        assessment = ClaimAssessment(
            claim_id=claim.claim_id,
            verdict=ClaimVerdict.INSUFFICIENTLY_SUPPORTED,
            findings=(
                BatchFinding(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.INSUFFICIENTLY_SUPPORTED,
                    evidence_ids=(),
                    exact_quotes=(),
                ),
            ),
            pass_index=1,
            verifier_provider="test",
            verifier_model="test",
            prompt_version="verification-classification/1",
        )
        passed = VerificationPassResult(
            spans=(span,),
            claims=(claim,),
            assessments=(assessment,),
            selections=(bundle.selection,),
            bundles=(bundle,),
            generations=(),
            phase_generations=(),
            diagnostic_codes=(),
            failed=False,
        )
        return VerificationResult(
            text=text,
            passes=((assessment,),),
            selections=((bundle.selection,),),
            repairs=(),
            generations=(),
            diagnostic_codes=("insufficient_support",),
            exhausted=False,
            failed=True,
            pass_results=(passed,),
        )

    monkeypatch.setattr("summarizer.finalization.verify_and_repair", verify)

    class Provider:
        def generate(self, request):
            return GenerationResult(
                json.dumps({"text": paraphrase}),
                "fake",
                request.model,
            )

    with pytest.raises(FinalizationVerificationError):
        finalize_summary(
            summary,
            Provider(),
            source_id=document.source_id,
            model="test-model",
            timeout_seconds=30,
            target_words=8,
            strategy="direct",
            segments=(segment,),
            nodes=(root,),
            root_node_id=root.node_id,
            counter=counter,
            source_cores={segment.segment_id: document.text},
            verification=VerificationConfig(enabled=True),
            verification_context_window_tokens=10_000,
        )

    assert checked == [paraphrase]


def test_failed_editorial_without_passing_sentences_stays_unpublished(tmp_path) -> None:
    class FallbackProvider:
        def __init__(self) -> None:
            self.requests = []

        def generate(self, request):
            self.requests.append(request)
            if request.operation_id == "editorial-final":
                payload = {"text": "An unsupported outcome occurred."}
            elif request.operation_id == "verification-decompose:V01":
                payload = {"spans": [{"span_id": "V01S000001", "anchors": []}]}
            else:
                claim_text = json.loads(request.input_text.splitlines()[1])["claims"][0]["span_text"]
                supported = claim_text == "The source fact is correct."
                payload = {
                    "findings": [{
                        "claim_id": "V01C000001",
                        "verdict": "supported" if supported else "insufficiently_supported",
                        "evidence": (
                            [{"segment_id": "D000001", "exact_quote": "source fact"}]
                            if supported else []
                        ),
                    }]
                }
            return GenerationResult(json.dumps(payload), "fake", request.model)

    counter = ConservativeUtf8TokenCounter()
    document = ingest_text("The source fact is correct.")
    segment = whole_document_segment(document, counter)
    summary = SummaryNode.model_validate({
        "summary": "The source fact is correct.",
        "content_units": [{
            "text": "The source fact is correct.",
            "kind": "fact",
            "evidence": [{"segment_id": segment.segment_id, "quote": "source fact"}],
            "qualification": None,
            "uncertain": False,
        }],
        "entities": [], "qualifications": [], "contradictions": [],
        "quotations": [], "provenance": [segment.segment_id], "level": 0,
    })
    root = TreeNode("L0N0001", 0, 0, summary, (), (segment.segment_id,))
    provider = FallbackProvider()

    with pytest.raises(FinalizationVerificationError):
        finalize_summary(
            summary, provider,
            source_id=document.source_id,
            model="test-model",
            timeout_seconds=30,
            target_words=5,
            strategy="direct",
            segments=(segment,),
            nodes=(root,),
            root_node_id=root.node_id,
            audit_path=tmp_path / "audit.json",
            counter=counter,
            source_cores={segment.segment_id: segment.text},
            # Rewrites before dropping are covered by their own tests.
            verification=VerificationConfig(enabled=True, max_repair_passes=0),
            verification_context_window_tokens=10_000,
        )


def test_failed_editorial_without_supported_units_stays_unpublished(tmp_path) -> None:
    class RejectingProvider(ScriptedProvider):
        def generate(self, request):
            self.requests.append(request)
            if request.operation_id == "editorial-final":
                payload = {"text": "Unsupported. Also unsupported."}
            elif request.operation_id.startswith("compression:"):
                # The draft cannot be shortened, so it is verified as written.
                payload = {"text": request.input_text.splitlines()[1]}
            elif request.operation_id.startswith("verification-decompose:"):
                spans = json.loads(request.input_text.splitlines()[1])
                payload = {"spans": [{"span_id": span["span_id"], "anchors": []} for span in spans]}
            else:
                claims = json.loads(request.input_text.splitlines()[1])["claims"]
                payload = {"findings": [
                    {"claim_id": claim["claim_id"], "verdict": "insufficiently_supported", "evidence": []}
                    for claim in claims
                ]}
            return GenerationResult(json.dumps(payload), "fake", request.model)

    counter = ConservativeUtf8TokenCounter()
    document = ingest_text("The source fact is correct.")
    segment = whole_document_segment(document, counter)
    summary = SummaryNode.model_validate({
        "summary": "Unsupported.",
        "content_units": [{"text": "Unsupported.", "kind": "fact", "evidence": [], "qualification": None, "uncertain": False}],
        "entities": [], "qualifications": [], "contradictions": [],
        "quotations": [], "provenance": [segment.segment_id], "level": 0,
    })
    root = TreeNode("L0N0001", 0, 0, summary, (), (segment.segment_id,))
    audit_path = tmp_path / "audit.json"
    with pytest.raises(FinalizationVerificationError):
        finalize_summary(
            summary, RejectingProvider(),
            source_id=document.source_id,
            model="test-model",
            timeout_seconds=30,
            target_words=1,
            strategy="direct",
            segments=(segment,),
            nodes=(root,),
            root_node_id=root.node_id,
            audit_path=audit_path,
            counter=counter,
            source_cores={segment.segment_id: segment.text},
            verification=VerificationConfig(enabled=True, max_repair_passes=0),
            verification_context_window_tokens=10_000,
        )

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert "publication" not in audit
    assert audit["verification"]["failed"] is True
    assert audit["warnings"] == []
    assert audit["citations"] == []


def test_fallback_skips_unit_that_breaks_combined_verification(monkeypatch) -> None:
    summary = SummaryNode.model_validate({
        "summary": "First fact. Second fact. Third fact.",
        "content_units": [
            {"text": text, "kind": "fact", "evidence": [], "qualification": None, "uncertain": False}
            for text in ("First fact.", "Second fact.", "Third fact.")
        ],
        "entities": [], "qualifications": [], "contradictions": [],
        "quotations": [], "provenance": ["D000001"], "level": 0,
    })
    checked = []

    def verify(text, **kwargs):
        checked.append(text)
        verdict = (
            ClaimVerdict.INSUFFICIENTLY_SUPPORTED
            if text == "First fact. Second fact."
            else ClaimVerdict.SUPPORTED
        )
        return SimpleNamespace(
            failed=False,
            assessments=(SimpleNamespace(verdict=verdict),),
            generations=(),
        )

    monkeypatch.setattr("summarizer.finalization.verify_draft_once", verify)
    draft, _ = _verified_content_unit_draft(
        summary,
        source_id="a" * 64,
        source_index=None,
        runtime=None,
        config=VerificationConfig(enabled=True),
        target_words=100,
    )

    assert draft == "First fact. Third fact."
    assert "First fact. Second fact." in checked
    assert "First fact. Third fact." in checked


def _verdict(claim_id: str, verdict: ClaimVerdict, *, fallback: bool, anchor: str):
    return (
        SimpleNamespace(claim_id=claim_id, is_fallback=fallback, anchor=anchor),
        SimpleNamespace(claim_id=claim_id, verdict=verdict),
    )


def test_fallback_drops_a_mixed_sentence_instead_of_joining_fragments(monkeypatch) -> None:
    unit = (
        "Elyse Saugstad, a professional skier, deployed her airbag "
        "but remained conscious."
    )
    summary = SummaryNode.model_validate({
        "summary": unit,
        "content_units": [
            {"text": unit, "kind": "fact", "evidence": [], "qualification": None, "uncertain": False}
        ],
        "entities": [], "qualifications": [], "contradictions": [],
        "quotations": [], "provenance": ["D000001"], "level": 0,
    })
    checked = []

    def verify(text, **kwargs):
        checked.append(text)
        claims = []
        assessments = []
        for claim_id, verdict, fallback, anchor in (
            ("V01C000001", ClaimVerdict.SUPPORTED, False, "Elyse Saugstad"),
            ("V01C000002", ClaimVerdict.INSUFFICIENTLY_SUPPORTED, False, "professional skier"),
            ("V01C000003", ClaimVerdict.SUPPORTED, False, "deployed her airbag"),
            ("V01C000004", ClaimVerdict.INSUFFICIENTLY_SUPPORTED, False, "conscious"),
            ("V01C000005", ClaimVerdict.SUPPORTED, True, unit),
        ):
            claim, assessment = _verdict(claim_id, verdict, fallback=fallback, anchor=anchor)
            claims.append(claim)
            assessments.append(assessment)
        return SimpleNamespace(
            failed=False, assessments=tuple(assessments), claims=tuple(claims), generations=()
        )

    monkeypatch.setattr("summarizer.finalization.verify_draft_once", verify)
    draft, _ = _verified_content_unit_draft(
        summary,
        source_id="a" * 64,
        source_index=None,
        runtime=None,
        config=VerificationConfig(enabled=True),
        target_words=100,
    )

    assert draft == ""
    assert checked == [unit]


def test_fallback_keeps_a_supported_sentence_beside_a_mixed_sentence(monkeypatch) -> None:
    kept = "The avalanche slab was approximately 200 feet wide."
    mixed = "Elyse Saugstad, a professional skier, deployed her airbag but remained conscious."
    unit = f"{kept} {mixed}"
    summary = SummaryNode.model_validate({
        "summary": unit,
        "content_units": [
            {"text": unit, "kind": "fact", "evidence": [], "qualification": None, "uncertain": False}
        ],
        "entities": [], "qualifications": [], "contradictions": [],
        "quotations": [], "provenance": ["D000001"], "level": 0,
    })
    checked = []

    def verify(text, **kwargs):
        checked.append(text)
        if text == unit:
            claims = []
            assessments = []
            for claim_id, verdict, fallback, anchor in (
                ("V01C000001", ClaimVerdict.SUPPORTED, False, "200 feet wide"),
                ("V01C000002", ClaimVerdict.SUPPORTED, False, "Elyse Saugstad"),
                ("V01C000003", ClaimVerdict.INSUFFICIENTLY_SUPPORTED, False, "professional skier"),
                ("V01C000004", ClaimVerdict.SUPPORTED, False, "deployed her airbag"),
                ("V01C000005", ClaimVerdict.INSUFFICIENTLY_SUPPORTED, False, "conscious"),
                ("V01C000006", ClaimVerdict.SUPPORTED, True, unit),
            ):
                claim, assessment = _verdict(claim_id, verdict, fallback=fallback, anchor=anchor)
                claims.append(claim)
                assessments.append(assessment)
            return SimpleNamespace(
                failed=False, assessments=tuple(assessments), claims=tuple(claims), generations=()
            )
        return SimpleNamespace(
            failed=False,
            assessments=(SimpleNamespace(verdict=ClaimVerdict.SUPPORTED),),
            claims=(),
            generations=(),
        )

    monkeypatch.setattr("summarizer.finalization.verify_draft_once", verify)
    draft, _ = _verified_content_unit_draft(
        summary,
        source_id="a" * 64,
        source_index=None,
        runtime=None,
        config=VerificationConfig(enabled=True),
        target_words=100,
    )

    assert draft == kept
    assert checked == [unit, kept]


def test_fallback_drops_a_fragment_that_fails_recheck(monkeypatch) -> None:
    unit = "Supported clause but conscious."
    summary = SummaryNode.model_validate({
        "summary": unit,
        "content_units": [
            {"text": unit, "kind": "fact", "evidence": [], "qualification": None, "uncertain": False}
        ],
        "entities": [], "qualifications": [], "contradictions": [],
        "quotations": [], "provenance": ["D000001"], "level": 0,
    })

    def verify(text, **kwargs):
        if text == unit:
            claims = []
            assessments = []
            for claim_id, verdict, fallback, anchor in (
                ("V01C000001", ClaimVerdict.SUPPORTED, False, "Supported clause"),
                ("V01C000002", ClaimVerdict.INSUFFICIENTLY_SUPPORTED, False, "conscious"),
                ("V01C000003", ClaimVerdict.SUPPORTED, True, unit),
            ):
                claim, assessment = _verdict(claim_id, verdict, fallback=fallback, anchor=anchor)
                claims.append(claim)
                assessments.append(assessment)
            return SimpleNamespace(
                failed=False, assessments=tuple(assessments), claims=tuple(claims), generations=()
            )
        return SimpleNamespace(
            failed=False,
            assessments=(SimpleNamespace(verdict=ClaimVerdict.INSUFFICIENTLY_SUPPORTED),),
            claims=(),
            generations=(),
        )

    monkeypatch.setattr("summarizer.finalization.verify_draft_once", verify)
    draft, _ = _verified_content_unit_draft(
        summary,
        source_id="a" * 64,
        source_index=None,
        runtime=None,
        config=VerificationConfig(enabled=True),
        target_words=100,
    )

    assert draft == ""


def test_fallback_continues_after_a_failed_unit(monkeypatch) -> None:
    summary = SummaryNode.model_validate({
        "summary": "Broken fact. Later fact.",
        "content_units": [
            {"text": text, "kind": "fact", "evidence": [], "qualification": None, "uncertain": False}
            for text in ("Broken fact.", "Later fact.")
        ],
        "entities": [], "qualifications": [], "contradictions": [],
        "quotations": [], "provenance": ["D000001"], "level": 0,
    })

    def verify(text, **kwargs):
        failed = text == "Broken fact."
        return SimpleNamespace(
            failed=failed,
            assessments=() if failed else (SimpleNamespace(verdict=ClaimVerdict.SUPPORTED),),
            claims=(),
            generations=(),
        )

    monkeypatch.setattr("summarizer.finalization.verify_draft_once", verify)
    draft, _ = _verified_content_unit_draft(
        summary,
        source_id="a" * 64,
        source_index=None,
        runtime=None,
        config=VerificationConfig(enabled=True),
        target_words=100,
    )

    assert draft == "Later fact."


def test_fallback_drops_a_unit_with_a_contradicted_fragment(monkeypatch) -> None:
    unit = "True clause and a contradicted death."
    summary = SummaryNode.model_validate({
        "summary": unit,
        "content_units": [
            {"text": unit, "kind": "fact", "evidence": [], "qualification": None, "uncertain": False}
        ],
        "entities": [], "qualifications": [], "contradictions": [],
        "quotations": [], "provenance": ["D000001"], "level": 0,
    })
    checked = []

    def verify(text, **kwargs):
        checked.append(text)
        claims = []
        assessments = []
        for claim_id, verdict, fallback, anchor in (
            ("V01C000001", ClaimVerdict.SUPPORTED, False, "True clause"),
            ("V01C000002", ClaimVerdict.CONTRADICTED, False, "contradicted death"),
            ("V01C000003", ClaimVerdict.SUPPORTED, True, unit),
        ):
            claim, assessment = _verdict(claim_id, verdict, fallback=fallback, anchor=anchor)
            claims.append(claim)
            assessments.append(assessment)
        return SimpleNamespace(
            failed=False, assessments=tuple(assessments), claims=tuple(claims), generations=()
        )

    monkeypatch.setattr("summarizer.finalization.verify_draft_once", verify)
    draft, _ = _verified_content_unit_draft(
        summary,
        source_id="a" * 64,
        source_index=None,
        runtime=None,
        config=VerificationConfig(enabled=True),
        target_words=100,
    )

    assert draft == ""
    assert checked == [unit]


def _units(*texts: str) -> SummaryNode:
    return SummaryNode.model_validate({
        "summary": " ".join(texts),
        "content_units": [
            {"text": text, "kind": "fact", "evidence": [], "qualification": None, "uncertain": False}
            for text in texts
        ],
        "entities": [], "qualifications": [], "contradictions": [],
        "quotations": [], "provenance": ["D000001"], "level": 0,
    })


def test_fallback_uses_later_units_without_exceeding_target_words(monkeypatch) -> None:
    def verify(text, **kwargs):
        return SimpleNamespace(
            failed=False,
            assessments=(SimpleNamespace(verdict=ClaimVerdict.SUPPORTED),),
            claims=(),
            spans=(),
            generations=(),
        )

    monkeypatch.setattr("summarizer.finalization.verify_draft_once", verify)
    draft, _ = _verified_content_unit_draft(
        _units(
            "One two three four.",
            "Five six.",
            "Seven eight.",
            "Nine.",
        ),
        source_id="a" * 64,
        source_index=None,
        runtime=None,
        config=VerificationConfig(enabled=True),
        target_words=3,
    )

    assert draft == "Five six. Nine."
    assert len(draft.split()) == 3


def test_fallback_considers_root_units_after_the_first_eight(monkeypatch) -> None:
    last = "Ninth fact."

    def verify(text, **kwargs):
        verdict = (
            ClaimVerdict.SUPPORTED if text == last else ClaimVerdict.INSUFFICIENTLY_SUPPORTED
        )
        return SimpleNamespace(
            failed=text != last,
            assessments=(SimpleNamespace(verdict=verdict),),
            claims=(),
            spans=(),
            generations=(),
        )

    monkeypatch.setattr("summarizer.finalization.verify_draft_once", verify)
    draft, _ = _verified_content_unit_draft(
        _units(*(f"{ordinal}th fact." for ordinal in range(1, 9)), last),
        source_id="a" * 64,
        source_index=None,
        runtime=None,
        config=VerificationConfig(enabled=True),
        target_words=100,
    )

    assert draft == last


def _pass_result(rows: tuple[tuple[str, ClaimVerdict, bool, str, str], ...]):
    claims = []
    assessments = []
    spans = []
    span_ids: dict[str, str] = {}
    for claim_id, verdict, fallback, anchor, span_text in rows:
        span_id = span_ids.setdefault(span_text, f"V01S{len(span_ids) + 1:06d}")
        claims.append(SimpleNamespace(
            claim_id=claim_id, is_fallback=fallback, anchor=anchor, span_id=span_id,
        ))
        assessments.append(SimpleNamespace(claim_id=claim_id, verdict=verdict))
    for span_text, span_id in span_ids.items():
        spans.append(SimpleNamespace(span_id=span_id, text=span_text))
    return SimpleNamespace(
        failed=False,
        assessments=tuple(assessments),
        claims=tuple(claims),
        spans=tuple(spans),
        generations=(),
    )


def test_fallback_adds_a_supported_sentence_when_an_old_fragment_flips(monkeypatch) -> None:
    first = "A massive avalanche occurred in Tunnel Creek on February 19."
    second = "The slab was 200 feet wide."
    checked = []

    def verify(text, **kwargs):
        checked.append(text)
        if text == first or text == second:
            return SimpleNamespace(
                failed=False,
                assessments=(SimpleNamespace(verdict=ClaimVerdict.SUPPORTED),),
                claims=(),
                spans=(),
                generations=(),
            )
        return _pass_result((
            ("V01C000001", ClaimVerdict.INSUFFICIENTLY_SUPPORTED, False, "February 19", first),
            ("V01C000002", ClaimVerdict.SUPPORTED, True, first, first),
            ("V01C000003", ClaimVerdict.SUPPORTED, True, second, second),
        ))

    monkeypatch.setattr("summarizer.finalization.verify_draft_once", verify)
    draft, _ = _verified_content_unit_draft(
        _units(first, second),
        source_id="a" * 64,
        source_index=None,
        runtime=None,
        config=VerificationConfig(enabled=True),
        target_words=100,
    )

    assert draft == f"{first} {second}"
    assert checked[-1] == f"{first} {second}"


def test_fallback_rejects_a_new_insufficient_fragment(monkeypatch) -> None:
    first = "The slab was 200 feet wide."
    second = "The group had socialized the previous night."

    def verify(text, **kwargs):
        if text == first or text == second:
            return SimpleNamespace(
                failed=False,
                assessments=(SimpleNamespace(verdict=ClaimVerdict.SUPPORTED),),
                claims=(),
                spans=(),
                generations=(),
            )
        return _pass_result((
            ("V01C000001", ClaimVerdict.SUPPORTED, True, first, first),
            ("V01C000002", ClaimVerdict.INSUFFICIENTLY_SUPPORTED, False, "socialized the previous night", second),
            ("V01C000003", ClaimVerdict.SUPPORTED, True, second, second),
        ))

    monkeypatch.setattr("summarizer.finalization.verify_draft_once", verify)
    draft, _ = _verified_content_unit_draft(
        _units(first, second),
        source_id="a" * 64,
        source_index=None,
        runtime=None,
        config=VerificationConfig(enabled=True),
        target_words=100,
    )

    assert draft == first


def _sentence_pass(span_id: str, text: str, verdicts: tuple[ClaimVerdict, ...]):
    claims = tuple(
        SimpleNamespace(
            claim_id=f"{span_id}C{index}",
            span_id=span_id,
            is_fallback=index == len(verdicts),
        )
        for index, _ in enumerate(verdicts, start=1)
    )
    return (
        SimpleNamespace(span_id=span_id, text=text),
        claims,
        tuple(
            SimpleNamespace(claim_id=claim.claim_id, verdict=verdict)
            for claim, verdict in zip(claims, verdicts, strict=True)
        ),
    )


def _failed_draft(text: str, sentences: tuple[tuple[str, tuple[ClaimVerdict, ...]], ...]):
    spans = []
    claims = []
    assessments = []
    for index, (sentence, verdicts) in enumerate(sentences, start=1):
        span, span_claims, span_assessments = _sentence_pass(f"V01S{index:06d}", sentence, verdicts)
        spans.append(span)
        claims.extend(span_claims)
        assessments.extend(span_assessments)
    return SimpleNamespace(
        failed=True,
        text=text,
        pass_results=(
            SimpleNamespace(
                failed=False,
                spans=tuple(spans),
                claims=tuple(claims),
                assessments=tuple(assessments),
                bundles=(),
            ),
        ),
    )


def test_subset_publishes_passing_sentences_without_second_verification() -> None:
    draft = "Keep this sentence. Drop this sentence."
    result = _subset_from_first_pass(
        _failed_draft(
            draft,
            (
                ("Keep this sentence.", (ClaimVerdict.SUPPORTED, ClaimVerdict.SUPPORTED)),
                ("Drop this sentence.", (ClaimVerdict.INSUFFICIENTLY_SUPPORTED,)),
            ),
        ),
    )

    assert result is not None
    assert result.failed is False
    assert result.text == "Keep this sentence."


def test_subset_returns_none_when_every_sentence_fails() -> None:
    draft = "First failure. Second failure."
    result = _subset_from_first_pass(
        _failed_draft(
            draft,
            (
                ("First failure.", (ClaimVerdict.SUPPORTED, ClaimVerdict.INSUFFICIENTLY_SUPPORTED)),
                ("Second failure.", (ClaimVerdict.CONTRADICTED,)),
            ),
        ),
    )

    assert result is None


def test_subset_does_not_salvage_a_contract_failure() -> None:
    result = _subset_from_first_pass(
        SimpleNamespace(
            failed=True,
            text="Keep this sentence.",
            pass_results=(
                SimpleNamespace(failed=True, spans=(), claims=(), assessments=(), bundles=()),
            ),
        ),
    )

    assert result is None


def _draft_span(span_id: str, ordinal: int, text: str, start: int) -> DraftSpan:
    return DraftSpan(
        span_id=span_id,
        ordinal=ordinal,
        start=start,
        end=start + len(text),
        text=text,
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


class _ScriptedVerifier:
    """An editor that returns `draft`, and a verifier that asks `decide` per claim.

    `decide(claim, request)` returns a verdict, or a `(verdict, quote)` pair
    naming the quote to cite. A supported or contradicted claim otherwise
    quotes its own sentence when the evidence contains it verbatim.

    `rewrite(span_text)` answers a rewrite request for an insufficiently
    supported sentence with its replacement text; without it the sentence is
    rewritten as itself. Returning None leaves the sentence out of the answer,
    and returning a dict overrides fields of its record, as real models do.
    """

    def __init__(self, draft: str, decide, rewrite=None) -> None:
        self.draft = draft
        self.decide = decide
        self.rewrite = rewrite or (lambda text: text)
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        if request.operation_id == "editorial-final":
            payload = {"text": self.draft}
        elif request.operation_id.startswith("verification-decompose:"):
            spans = json.loads(request.input_text.splitlines()[1])
            payload = {"spans": [{"span_id": span["span_id"], "anchors": []} for span in spans]}
        elif request.operation_id.startswith("verification-rewrite:"):
            items = json.loads(request.input_text.splitlines()[1])["rewrites"]
            repairs = []
            for item in items:
                answer = self.rewrite(item["span_text"])
                if answer is None:
                    continue
                record = {
                    "span_id": item["span_id"],
                    "original_hash": item["original_hash"],
                    "action": "replace",
                    "replacement": answer,
                }
                if isinstance(answer, dict):
                    record.update({"replacement": "", **answer})
                repairs.append(record)
            payload = {"repairs": repairs}
        else:
            claims = json.loads(request.input_text.splitlines()[1])["claims"]
            findings = []
            for claim in claims:
                decision = self.decide(claim, request)
                verdict, chosen = decision if isinstance(decision, tuple) else (decision, None)
                evidence = []
                if verdict in {"supported", "contradicted"}:
                    item = claim["evidence"][0]
                    quote = claim["span_text"].strip()
                    evidence = [{
                        "segment_id": item["segment_id"],
                        "exact_quote": chosen if chosen is not None
                        else quote if quote in item["text"] else item["text"],
                    }]
                findings.append(
                    {"claim_id": claim["claim_id"], "verdict": verdict, "evidence": evidence}
                )
            payload = {"findings": findings}
        return GenerationResult(json.dumps(payload), "fake", request.model)


def _finalize_draft(tmp_path, *, source: str, draft: str, decide, rewrite=None, **switches):
    counter = ConservativeUtf8TokenCounter()
    document = ingest_text(source)
    segment = whole_document_segment(document, counter)
    summary = SummaryNode.model_validate({
        "summary": draft,
        "content_units": [],
        "entities": [], "qualifications": [], "contradictions": [],
        "quotations": [], "provenance": [segment.segment_id], "level": 0,
    })
    root = TreeNode("L0N0001", 0, 0, summary, (), (segment.segment_id,))
    provider = _ScriptedVerifier(draft, decide, rewrite)
    audit_path = tmp_path / "audit.json"

    def run():
        return finalize_summary(
            summary,
            provider,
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
            verification=VerificationConfig(enabled=True, **switches),
            verification_context_window_tokens=10_000,
        )

    return run, provider, audit_path


def _reassessment_requests(provider) -> list:
    return [
        request
        for request in provider.requests
        if "allowed_difference" in request.input_text
    ]


def test_a_reversed_payer_is_not_published_through_matching_words_and_number(
    tmp_path,
) -> None:
    def decide(claim, request):
        if "allowed_difference" in claim:
            return "contradicted"
        return "insufficiently_supported"

    run, provider, audit_path = _finalize_draft(
        tmp_path,
        source="Alpha paid Beta 7 dollars.",
        draft="Beta paid Alpha 7 dollars.",
        decide=decide,
    )

    with pytest.raises(FinalizationVerificationError):
        run()

    assert len(_reassessment_requests(provider)) == 1
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert "publication" not in audit
    assessment = audit["verification"]["passes"][-1]["assessments"][0]
    assert assessment["verdict"] == "contradicted"
    assert assessment["prompt_version"] == "verification-reassessment/1"
    assert assessment["reassessment"]["original_verdict"] == "insufficiently_supported"
    assert assessment["reassessment"]["tolerance"] == "rounded_number"


@pytest.mark.parametrize("strict_numbers", [False, True])
def test_a_rounded_number_publishes_only_on_the_verifiers_second_look(
    tmp_path, strict_numbers
) -> None:
    source = "They built a stunning 963.6 foot skyscraper beside the river."

    def decide(claim, request):
        return "supported" if "allowed_difference" in claim else "insufficiently_supported"

    run, provider, audit_path = _finalize_draft(
        tmp_path,
        source=source,
        draft="They built a stunning nearly 1000 foot skyscraper beside the river.",
        decide=decide,
        strict_numbers=strict_numbers,
    )

    if strict_numbers:
        with pytest.raises(FinalizationVerificationError):
            run()
        assert _reassessment_requests(provider) == []
        return

    result = run()
    assert "nearly 1000 foot" in result.text
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["publication"]["kind"] == "editorial"
    sentence = audit["publication"]["sentences"][0]
    assert sentence["verdict"] == "supported"
    assert sentence["evidence"][0]["quote"] == source
    assessment = audit["verification"]["passes"][-1]["assessments"][0]
    assert assessment["reassessment"]["original_verdict"] == "insufficiently_supported"


_HARBOUR = "The harbour opened in May."
_PARAPHRASE = "The event impacted sixteen divers on the reef."
_SOURCE_SENTENCE = "The crew counted 16 divers on the reef."


@pytest.mark.parametrize("replacement_verdict", ["supported", "insufficiently_supported"])
def test_strict_numbers_publishes_a_source_sentence_only_after_it_is_verified(
    tmp_path, replacement_verdict
) -> None:
    def decide(claim, request):
        text = claim["span_text"].strip()
        if text == _HARBOUR:
            return "supported"
        if text == _SOURCE_SENTENCE:
            return replacement_verdict
        return "insufficiently_supported"

    run, provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_HARBOUR} {_SOURCE_SENTENCE}",
        draft=f"{_HARBOUR} {_PARAPHRASE}",
        decide=decide,
        # Rewrites before dropping are covered by their own tests.
        max_repair_passes=0,
        strict_numbers=True,
    )

    result = run()

    assert "verification-decompose:V02" in [request.operation_id for request in provider.requests]
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    publication = audit["publication"]
    assert publication["kind"] == "verified_subset"
    assert [item["pass_index"] for item in audit["verification"]["passes"]] == [1, 2]
    replaced = replacement_verdict == "supported"
    assert publication["substitutions"] == [{
        "original_text": _PARAPHRASE,
        "original_verdict": "insufficiently_supported",
        "replacement_text": _SOURCE_SENTENCE,
        "replacement_verdict": replacement_verdict,
        "action": "replaced" if replaced else "removed",
    }]
    assert _PARAPHRASE in [item["text"] for item in publication["removed_sentences"]]
    if replaced:
        assert result.text == f"{_HARBOUR} {_SOURCE_SENTENCE}"
        assert publication["sentences"][1]["evidence"][0]["quote"] == _SOURCE_SENTENCE
    else:
        assert result.text == _HARBOUR


def test_without_strict_numbers_a_rejected_numbered_sentence_is_only_dropped(
    tmp_path,
) -> None:
    def decide(claim, request):
        return "supported" if claim["span_text"].strip() == _HARBOUR else "insufficiently_supported"

    run, provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_HARBOUR} {_SOURCE_SENTENCE}",
        draft=f"{_HARBOUR} {_PARAPHRASE}",
        decide=decide,
        # Rewrites before dropping are covered by their own tests.
        max_repair_passes=0,
    )

    result = run()

    assert result.text == _HARBOUR
    assert "verification-decompose:V02" not in [
        request.operation_id for request in provider.requests
    ]
    assert "substitutions" not in json.loads(audit_path.read_text(encoding="utf-8"))["publication"]


def test_a_contradiction_elsewhere_keeps_the_supported_sentence_and_its_quote(
    tmp_path,
) -> None:
    def decide(claim, request):
        return "supported" if claim["span_text"].strip() == _HARBOUR else "contradicted"

    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_HARBOUR} The mayor resigned.",
        draft=f"{_HARBOUR} The mayor stayed.",
        decide=decide,
    )

    result = run()

    assert result.text == _HARBOUR
    publication = json.loads(audit_path.read_text(encoding="utf-8"))["publication"]
    assert publication["sentences"][0]["evidence"][0]["quote"] == _HARBOUR
    assert publication["removed_sentences"][0]["verdict"] == "contradicted"


def test_an_inconclusive_second_look_keeps_the_claim_rejected(tmp_path) -> None:
    def decide(claim, request):
        if "allowed_difference" in claim:
            return "not_meaningfully_verifiable"
        return "insufficiently_supported"

    run, provider, _audit_path = _finalize_draft(
        tmp_path,
        source="They built a stunning 963.6 foot skyscraper beside the river.",
        draft="They built a stunning nearly 1000 foot skyscraper beside the river.",
        decide=decide,
        # Rewrites before dropping are covered by their own tests.
        max_repair_passes=0,
    )

    with pytest.raises(FinalizationVerificationError):
        run()
    assert len(_reassessment_requests(provider)) == 1


def test_a_sentence_the_source_sentence_check_rejects_does_not_publish_on_its_first_verdict(
    tmp_path,
) -> None:
    def decide(claim, request):
        first_pass = "V01C" in claim["claim_id"]
        if claim["span_text"].strip() == _HARBOUR and first_pass:
            return "supported"
        return "insufficiently_supported"

    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_HARBOUR} {_SOURCE_SENTENCE}",
        draft=f"{_HARBOUR} {_PARAPHRASE}",
        decide=decide,
        # Rewrites before dropping are covered by their own tests.
        max_repair_passes=0,
        strict_numbers=True,
    )

    with pytest.raises(FinalizationVerificationError):
        run()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert [item["pass_index"] for item in audit["verification"]["passes"]] == [1, 2]


def test_a_mixed_draft_publishes_only_complete_sentences_at_their_published_offsets(
    tmp_path,
) -> None:
    # "A.B.C." is not a known abbreviation, so the draft splits after it (#240
    # keeps "U.S." whole, which no longer makes a fragment).
    opening = "New research shows a growing number of A.B.C."
    split_rest = "renters struggle with rent."
    closing = "One in five renters paid late."

    def decide(claim, request):
        return "insufficiently_supported" if claim["span_text"].strip() == opening else "supported"

    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{opening} {split_rest} {closing}",
        draft=f"{opening} {split_rest} {closing}",
        decide=decide,
    )

    result = run()

    assert result.text == closing
    sentences = json.loads(audit_path.read_text(encoding="utf-8"))["publication"]["sentences"]
    assert [result.text[item["start"] : item["end"]] for item in sentences] == [closing]


_KEPT = "The harbour opened in May."
_UNSUPPORTED = "Fishermen celebrated with music."
_MISQUOTED = "The ferry carried lumber across the bay."
_OFF_TOPIC = "Gamma wolves crossed frozen northern rivers."


def test_each_removed_sentence_records_why_its_claims_failed(tmp_path) -> None:
    """The verifier's own verdict and each deterministic downgrade are kept per claim."""

    def decide(claim, request):
        text = claim["span_text"].strip()
        if text == _KEPT:
            return "supported"
        if text == _MISQUOTED:
            return "supported", "a quote the evidence never contains"
        if text == _OFF_TOPIC:
            return "supported", _KEPT
        return "insufficiently_supported"

    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} The ferry carried timber across the bay.",
        draft=f"{_KEPT} {_UNSUPPORTED} {_MISQUOTED} {_OFF_TOPIC}",
        decide=decide,
        max_repair_passes=0,
    )

    result = run()

    assert result.text == _KEPT
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    segment_id = audit["source_segments"][0]["segment_id"]
    removed = {item["text"]: item for item in audit["publication"]["removed_sentences"]}

    def claim_of(text: str) -> dict:
        (claim,) = removed[text]["claims"]
        assert claim["claim_id"].startswith("V01C")
        assert claim["evidence_ids"] == [segment_id]
        assert claim["retrieval_complete"] is True
        return claim

    unsupported = claim_of(_UNSUPPORTED)
    assert unsupported["verdict"] == "insufficiently_supported"
    assert unsupported["verifier_verdicts"] == ["insufficiently_supported"]
    assert unsupported["downgrades"] == []

    misquoted = claim_of(_MISQUOTED)
    assert misquoted["verdict"] == "insufficiently_supported"
    assert misquoted["verifier_verdicts"] == ["supported"]
    assert misquoted["downgrades"] == ["invalid_evidence_quotes"]

    off_topic = claim_of(_OFF_TOPIC)
    assert off_topic["verdict"] == "insufficiently_supported"
    assert off_topic["verifier_verdicts"] == ["supported"]
    assert off_topic["downgrades"] == ["evidence_overlap_below_floor"]


def test_a_removed_sentence_without_claim_records_reads_and_writes_as_before() -> None:
    from summarizer.audit import AuditRemovedSentence

    older = {"text": "A sentence.", "verdict": "unverified", "reason": "Not checked."}

    record = AuditRemovedSentence.model_validate(older)

    assert record.model_dump(mode="json") == older


_FERRY = "The ferry carried timber across the bay."
_EMBELLISHED = "The ferry carried timber across the bay because traders demanded it."
_INVENTED = "Fishermen celebrated with music."


def _supported_when_quoted(claim, request):
    """The verifier supports a sentence only when its evidence states it verbatim."""
    text = claim["span_text"].strip()
    return "supported" if text in claim["evidence"][0]["text"] else "insufficiently_supported"


def test_an_unsupported_sentence_is_rewritten_from_its_evidence_once_before_it_is_dropped(
    tmp_path,
) -> None:
    rewrites = {_EMBELLISHED: _FERRY, _INVENTED: "Fishermen celebrated with songs."}

    run, provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} {_FERRY}",
        draft=f"{_KEPT} {_EMBELLISHED} {_INVENTED}",
        decide=_supported_when_quoted,
        rewrite=lambda text: rewrites[text.strip()],
    )

    result = run()

    # The rewrite that states only what the evidence says publishes; the one
    # that still adds a fact is dropped, and the passing sentences still publish.
    assert result.text == f"{_KEPT} {_FERRY}"
    operations = [request.operation_id for request in provider.requests]
    assert operations.count("verification-rewrite:V01") == 1
    assert not any(operation.startswith("verification-repair:") for operation in operations)
    rewrite_request = next(
        request for request in provider.requests
        if request.operation_id == "verification-rewrite:V01"
    )
    items = json.loads(rewrite_request.input_text.splitlines()[1])["rewrites"]
    assert [item["span_text"].strip() for item in items] == [_EMBELLISHED, _INVENTED]
    assert all(item["evidence"][0]["text"] == f"{_KEPT} {_FERRY}" for item in items)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert [item["pass_index"] for item in audit["verification"]["passes"]] == [1, 2]
    assert audit["publication"]["kind"] == "verified_subset"
    # The sentence whose rewrite published is rewritten, not removed. The one
    # whose rewrite was dropped stays removed, and so does its rewrite.
    removed = [item["text"] for item in audit["publication"]["removed_sentences"]]
    assert removed == [_INVENTED, "Fishermen celebrated with songs."]
    assert audit["publication"]["rewritten_sentences"] == [{
        "original_text": _EMBELLISHED,
        "original_verdict": "insufficiently_supported",
        "replacement_text": _FERRY,
    }]
    preservation = audit["publication"]["preservation"]
    assert preservation["removed_sentences"] == 2
    assert preservation["rewritten_sentences"] == 1
    usage = {item["prompt_version"] for item in audit["verification"]["usage"]
             if item["phase"] == "repair"}
    assert usage == {"verification-rewrite/3"}


@pytest.mark.parametrize(
    "unusable",
    [
        pytest.param(None, id="no record for the sentence"),
        pytest.param({"action": "remove"}, id="a remove record"),
        pytest.param({"original_hash": "0" * 64, "replacement": "Fishermen sang."}, id="another hash"),
        pytest.param({"replacement": "   "}, id="a replacement with no text"),
    ],
)
def test_an_unusable_rewrite_costs_only_its_own_sentence(tmp_path, unusable) -> None:
    rewrites = {_EMBELLISHED: _FERRY, _INVENTED: unusable}

    run, provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} {_FERRY}",
        draft=f"{_KEPT} {_EMBELLISHED} {_INVENTED}",
        decide=_supported_when_quoted,
        rewrite=lambda text: rewrites[text.strip()],
    )

    result = run()

    # The usable rewrite is verified and published. The sentence without one
    # is dropped, as it would be with no rewrite step at all.
    assert result.text == f"{_KEPT} {_FERRY}"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert [item["pass_index"] for item in audit["verification"]["passes"]] == [1, 2]
    removed = [item["text"] for item in audit["publication"]["removed_sentences"]]
    assert removed == [_INVENTED]
    rewritten = audit["publication"]["rewritten_sentences"]
    assert [(item["original_text"], item["replacement_text"]) for item in rewritten] == [
        (_EMBELLISHED, _FERRY)
    ]
    assert "rewrite_unusable" in audit["verification"]["warning_codes"]
    assert "repair_failed" not in audit["verification"]["warning_codes"]


def test_a_published_rewrite_is_not_reported_as_removed(tmp_path) -> None:
    run, provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} {_FERRY}",
        draft=f"{_KEPT} {_EMBELLISHED}",
        decide=_supported_when_quoted,
        rewrite=lambda text: _FERRY,
    )

    result = run()

    # Every sentence publishes, one in its rewritten wording, so nothing was removed.
    assert result.text == f"{_KEPT} {_FERRY}"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    publication = audit["publication"]
    assert publication["kind"] == "editorial"
    assert [item["action"] for item in audit["verification"]["repairs"]] == ["replace"]
    assert publication["removed_sentences"] == []
    assert publication["rewritten_sentences"] == [{
        "original_text": _EMBELLISHED,
        "original_verdict": "insufficiently_supported",
        "replacement_text": _FERRY,
    }]
    preservation = publication["preservation"]
    assert preservation["published_sentences"] == 2
    assert preservation["removed_sentences"] == 0
    assert preservation["removed_words"] == 0
    assert preservation["rewritten_sentences"] == 1


def test_a_rewrite_answer_with_no_usable_record_drops_the_sentences_without_a_second_pass(
    tmp_path,
) -> None:
    run, provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} {_FERRY}",
        draft=f"{_KEPT} {_EMBELLISHED} {_INVENTED}",
        decide=_supported_when_quoted,
        rewrite=lambda text: None,
    )

    result = run()

    assert result.text == _KEPT
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert [item["pass_index"] for item in audit["verification"]["passes"]] == [1]
    assert "repair_failed" in audit["verification"]["warning_codes"]


def test_a_rewrite_without_a_full_stop_does_not_swallow_the_next_sentence(tmp_path) -> None:
    following = "Fishermen repaired their nets on the northern pier."

    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} {_FERRY} {following}",
        draft=f"{_KEPT} {_EMBELLISHED} {following}",
        decide=_supported_when_quoted,
        rewrite=lambda text: _FERRY.rstrip("."),
    )

    result = run()

    # The rewrite is closed with the original's full stop, so the supported
    # sentence after it is verified on its own and still publishes.
    assert result.text == f"{_KEPT} {_FERRY} {following}"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    removed = [item["text"] for item in audit["publication"]["removed_sentences"]]
    assert following not in " ".join(removed)


def test_rewrites_whose_answers_overflow_the_output_reserve_go_in_separate_requests(
    tmp_path,
) -> None:
    nets = "Fishermen repaired their nets on the northern pier."
    rewrites = {
        _EMBELLISHED: _FERRY,
        "Fishermen repaired their nets on the northern pier after storms.": nets,
    }

    run, provider, _audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} {_FERRY} {nets}",
        draft=f"{_KEPT} {_EMBELLISHED} Fishermen repaired their nets on the northern pier after storms.",
        decide=_supported_when_quoted,
        rewrite=lambda text: rewrites[text.strip()],
        # One rewrite answer fits this reserve, two do not, though both
        # rewrites fit one request's input.
        output_reserve_tokens=260,
    )

    result = run()

    rewrite_requests = [
        request for request in provider.requests
        if request.operation_id.startswith("verification-rewrite:")
    ]
    assert [
        len(json.loads(request.input_text.splitlines()[1])["rewrites"])
        for request in rewrite_requests
    ] == [1, 1]
    assert result.text == f"{_KEPT} {_FERRY} {nets}"


def test_a_fully_repaired_draft_publishes_whole(tmp_path) -> None:
    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} {_FERRY}",
        draft=f"{_KEPT} {_EMBELLISHED}",
        decide=_supported_when_quoted,
        rewrite=lambda text: _FERRY,
    )

    result = run()

    assert result.text == f"{_KEPT} {_FERRY}"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["verification"]["repairs"][0]["triggering_claim_ids"] == ["V01C000002"]


def test_no_rewrite_is_asked_when_repair_passes_are_off(tmp_path) -> None:
    run, provider, _audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} {_FERRY}",
        draft=f"{_KEPT} {_EMBELLISHED}",
        decide=_supported_when_quoted,
        rewrite=lambda text: _FERRY,
        max_repair_passes=0,
    )

    result = run()

    assert result.text == _KEPT
    assert not any(
        request.operation_id.startswith("verification-rewrite:")
        for request in provider.requests
    )


_STORY = (
    "The harbour opened in May after a long winter.",
    "The ferry carried timber across the bay each week.",
    "Fishermen repaired their nets on the northern pier.",
    "The council paved the coastal road in early June.",
    "A storm damaged the lighthouse roof in late July.",
    "Volunteers rebuilt the roof before the autumn fair.",
)


class _TrimmingVerifier(_ScriptedVerifier):
    """Also answers light-trim requests by dropping the last sentence of the chunk."""

    def generate(self, request):
        if not request.operation_id.startswith("compression:"):
            return super().generate(request)
        self.requests.append(request)
        from summarizer.text import default_sentence_tokenizer

        chunk = "\n".join(request.input_text.splitlines()[1:-1])
        sentences = [item.strip() for item in default_sentence_tokenizer(chunk) if item.strip()]
        kept = sentences[: max(1, len(sentences) - 1)]
        return GenerationResult(json.dumps({"text": " ".join(kept)}), "fake", request.model)


def _finalize_long_editorial(
    tmp_path, *, editorial: str, target_words: int, verified: bool = True, provider_class=None
):
    counter = ConservativeUtf8TokenCounter()
    source = " ".join(_STORY)
    document = ingest_text(source)
    segment = whole_document_segment(document, counter)
    in_band = " ".join(_STORY[:3])
    summary = SummaryNode.model_validate({
        "summary": in_band,
        "content_units": [],
        "entities": [], "qualifications": [], "contradictions": [],
        "quotations": [], "provenance": [segment.segment_id], "level": 0,
    })
    root = TreeNode("L0N0001", 0, 0, summary, (), (segment.segment_id,))
    provider = (provider_class or _TrimmingVerifier)(
        editorial, lambda claim, request: "supported"
    )
    audit_path = tmp_path / "audit.json"
    result = finalize_summary(
        summary,
        provider,
        source_id=document.source_id,
        model="test-model",
        timeout_seconds=30,
        target_words=target_words,
        strategy="direct",
        segments=(segment,),
        nodes=(root,),
        root_node_id=root.node_id,
        audit_path=audit_path,
        counter=counter,
        source_cores={segment.segment_id: segment.text},
        verification=VerificationConfig(enabled=verified),
        verification_context_window_tokens=10_000,
    )
    return result, provider, audit_path


def test_an_editorial_draft_above_the_band_is_lightly_trimmed_before_it_is_verified(
    tmp_path,
) -> None:
    target = len(" ".join(_STORY[:3]).split())

    result, provider, _audit_path = _finalize_long_editorial(
        tmp_path, editorial=" ".join(_STORY), target_words=target
    )

    operations = [request.operation_id for request in provider.requests]
    trims = [operation for operation in operations if operation.startswith("compression:")]
    assert trims == [
        "compression:TC01K000001", "compression:TC02K000001", "compression:TC03K000001"
    ]
    assert operations.index(trims[-1]) < operations.index("verification-decompose:V01")
    decomposition = next(
        request for request in provider.requests
        if request.operation_id == "verification-decompose:V01"
    )
    checked = [item["text"].strip() for item in json.loads(decomposition.input_text.splitlines()[1])]
    assert checked == list(_STORY[:3])
    assert result.text == " ".join(_STORY[:3])


def test_an_editorial_draft_inside_the_band_is_verified_as_written(tmp_path) -> None:
    editorial = " ".join(_STORY[:3])

    result, provider, _audit_path = _finalize_long_editorial(
        tmp_path, editorial=editorial, target_words=len(editorial.split())
    )

    assert not any(
        request.operation_id.startswith("compression:") for request in provider.requests
    )
    assert result.text == editorial


class _CharacterCounter:
    identity = "test:characters"
    exact = True
    monotonic = True

    def count(self, text: str) -> int:
        return len(text)


class _UnshortenableSourceProvider(_ScriptedVerifier):
    """A compressor that cannot shorten, an editor that echoes its record's summary."""

    def generate(self, request):
        if request.operation_id.startswith("compression:"):
            self.requests.append(request)
            chunk = "\n".join(request.input_text.splitlines()[1:-1])
            return GenerationResult(json.dumps({"text": chunk}), "fake", request.model)
        if request.operation_id == "editorial-final":
            self.requests.append(request)
            record = json.loads(request.input_text.splitlines()[1])
            return GenerationResult(
                json.dumps({"text": record["summary"]}), "fake", request.model
            )
        return super().generate(request)


def _finalize_with_an_unshortenable_source(
    tmp_path, *, target_words: int, provider_class=None
):
    """A two-sentence root under the band's floor, over a 79-sentence source
    that the compressor cannot shorten."""
    from summarizer.budget import ContextWindow, RequestLimits
    from summarizer.config import StrategyConfig

    counter = _CharacterCounter()
    sentences = [
        f"The tide gauge at mooring {index} showed a calm and steady morning swell."
        for index in range(1, 80)
    ]
    document = ingest_text(" ".join(sentences))
    segment = whole_document_segment(document, counter)
    short_root = " ".join(sentences[:2])
    summary = SummaryNode.model_validate({
        "summary": short_root,
        "content_units": [],
        "entities": [], "qualifications": [], "contradictions": [],
        "quotations": [], "provenance": [segment.segment_id], "level": 0,
    })
    root = TreeNode("L0N0001", 0, 0, summary, (), (segment.segment_id,))
    provider = (provider_class or _UnshortenableSourceProvider)(
        "", lambda claim, request: "supported"
    )
    audit_path = tmp_path / "audit.json"

    result = finalize_summary(
        summary,
        provider,
        source_id=document.source_id,
        model="test-model",
        timeout_seconds=30,
        target_words=target_words,
        strategy="direct",
        segments=(segment,),
        nodes=(root,),
        root_node_id=root.node_id,
        request_limits=RequestLimits(
            window=ContextWindow(tokens=32_768, assumed=False),
            config=StrategyConfig(),
            counter=counter,
            correction_headroom=0,
        ),
        audit_path=audit_path,
        counter=counter,
        source_cores={segment.segment_id: segment.text},
        verification=VerificationConfig(enabled=True),
        verification_context_window_tokens=32_768,
    )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    return result, provider, audit, short_root


def test_a_compressed_source_that_ends_further_from_the_target_than_the_root_is_not_used(
    tmp_path,
) -> None:
    # The root (28 words) is under the floor of a 60-word target, so the whole
    # source (about 1,000 words) is compressed, and the compressor cannot
    # shorten it. The root is closer to the target, so the editorial is
    # written from the root.
    result, provider, audit, short_root = _finalize_with_an_unshortenable_source(
        tmp_path, target_words=60
    )

    assert any(r.operation_id.startswith("compression:C") for r in provider.requests)
    editorial = next(r for r in provider.requests if r.operation_id == "editorial-final")
    assert json.loads(editorial.input_text.splitlines()[1])["summary"] == short_root
    assert result.text == short_root
    assert "source_compression_stalled" in audit["warnings"]
    assert "editorial_draft_over_allowance" not in audit["warnings"]


class _SlowlyShorteningSourceProvider(_UnshortenableSourceProvider):
    """A compressor that drops one sentence from each chunk per pass."""

    def generate(self, request):
        if request.operation_id.startswith("compression:"):
            self.requests.append(request)
            chunk = "\n".join(request.input_text.splitlines()[1:-1])
            sentences = chunk.split(". ")
            shorter = ". ".join(sentences[:-1]) + "." if len(sentences) > 1 else chunk
            return GenerationResult(json.dumps({"text": shorter}), "fake", request.model)
        return super().generate(request)


def test_source_compression_stops_once_it_cannot_end_closer_than_the_root(tmp_path) -> None:
    # The root (28 words) wins unless the compressed source ends under 92
    # words. The first pass leaves about 900 of 1,000 words, so it stops there.
    result, provider, audit, short_root = _finalize_with_an_unshortenable_source(
        tmp_path, target_words=60, provider_class=_SlowlyShorteningSourceProvider
    )

    passes = {
        request.operation_id.split(":C")[1][:2]
        for request in provider.requests
        if request.operation_id.startswith("compression:C")
    }
    assert passes == {"01"}
    assert result.text == short_root
    assert "source_compression_stalled" in audit["warnings"]


def test_a_compressed_source_too_long_for_the_editorial_falls_back_to_the_root_summary(
    tmp_path,
) -> None:
    # With a 600-word target the compressed source (about 1,000 words) is
    # closer than the root (28 words), so it is kept, but it is too long for
    # the editorial request.
    result, provider, audit, short_root = _finalize_with_an_unshortenable_source(
        tmp_path, target_words=600
    )

    assert any(r.operation_id.startswith("compression:C") for r in provider.requests)
    assert result.text == short_root
    assert "editorial_draft_over_allowance" in audit["warnings"]
    assert "source_compression_stalled" not in audit["warnings"]
    assert audit["publication"]["kind"] == "editorial"


def test_a_root_too_long_for_the_editorial_is_still_refused(tmp_path) -> None:
    from summarizer.budget import BudgetFailure, ContextWindow, RequestBudgetError, RequestLimits
    from summarizer.config import StrategyConfig

    counter = _CharacterCounter()
    sentences = [
        f"The tide gauge at mooring {index} showed a calm and steady morning swell."
        for index in range(1, 80)
    ]
    document = ingest_text(" ".join(sentences))
    segment = whole_document_segment(document, counter)
    # Above the band's ceiling, with no shorter version of it to write from.
    summary = SummaryNode.model_validate({
        "summary": " ".join(sentences),
        "content_units": [],
        "entities": [], "qualifications": [], "contradictions": [],
        "quotations": [], "provenance": [segment.segment_id], "level": 0,
    })
    root = TreeNode("L0N0001", 0, 0, summary, (), (segment.segment_id,))

    class SlightlyShorteningProvider(_UnshortenableSourceProvider):
        """Drops one sentence in the first pass, then cannot shorten any more."""

        def generate(self, request):
            if request.operation_id == "compression:C01K000001":
                self.requests.append(request)
                chunk = "\n".join(request.input_text.splitlines()[1:-1])
                shorter = chunk.rsplit(". ", 1)[0] + "."
                return GenerationResult(json.dumps({"text": shorter}), "fake", request.model)
            return super().generate(request)

    provider = SlightlyShorteningProvider("", lambda claim, request: "supported")

    with pytest.raises(RequestBudgetError) as caught:
        finalize_summary(
            summary,
            provider,
            source_id=document.source_id,
            model="test-model",
            timeout_seconds=30,
            target_words=60,
            strategy="direct",
            segments=(segment,),
            nodes=(root,),
            root_node_id=root.node_id,
            request_limits=RequestLimits(
                window=ContextWindow(tokens=32_768, assumed=False),
                config=StrategyConfig(),
                counter=counter,
                correction_headroom=0,
            ),
            audit_path=tmp_path / "audit.json",
            counter=counter,
            source_cores={segment.segment_id: segment.text},
            verification=VerificationConfig(enabled=True),
            verification_context_window_tokens=32_768,
        )

    assert caught.value.failure is BudgetFailure.OUTPUT_CANNOT_HOLD_DRAFT
    assert not any(r.operation_id == "editorial-final" for r in provider.requests)
    # The refusal names the compressed draft, not the longer root it came from.
    import re

    needed = int(re.search(r"needs (\d+) output tokens", str(caught.value)).group(1))
    assert needed < len(summary.summary) + 64


# Claim verification removal reasons, references and re-checks (#219).
# Synthetic fixtures only.
_LEAD = "Dana Okafor leads the survey team."
_LEAD_PADDED = "Dana Okafor leads the survey team and owns three boats."
_FOLLOWS = "She measured the reservoir in March."
_CLOSING = "The survey ended in May."
_EMBELLISHED_SURVEY = "The survey ended in May after the northern dam failed overnight."


def test_a_sentence_the_floor_removes_names_its_unstated_words_not_a_supported_claim(
    tmp_path,
) -> None:
    def decide(claim, request):
        # The verifier supports both sentences and quotes their source sentence.
        return "supported", _CLOSING

    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_LEAD} {_CLOSING}",
        draft=f"{_LEAD} {_EMBELLISHED_SURVEY}",
        decide=lambda claim, request: (
            "supported" if claim["span_text"].strip() == _LEAD else decide(claim, request)
        ),
        max_repair_passes=0,
    )

    result = run()

    assert result.text == _LEAD
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    (removed,) = audit["publication"]["removed_sentences"]
    assert removed["text"] == _EMBELLISHED_SURVEY
    assert removed["reason"] == (
        'The source sentences cited for this sentence do not state '
        '"northern dam failed overnight".'
    )


def test_a_rewrite_is_told_which_words_its_evidence_leaves_unstated(tmp_path) -> None:
    run, provider, _audit_path = _finalize_draft(
        tmp_path,
        source=f"{_LEAD} {_CLOSING}",
        draft=f"{_LEAD} {_EMBELLISHED_SURVEY}",
        decide=lambda claim, request: (
            ("supported", _CLOSING)
            if _CLOSING.rstrip(".") in claim["span_text"]
            else "supported"
        ),
        rewrite=lambda text: _CLOSING,
    )

    result = run()

    assert result.text == f"{_LEAD} {_CLOSING}"
    rewrite_request = next(
        request for request in provider.requests
        if request.operation_id == "verification-rewrite:V01"
    )
    (item,) = json.loads(rewrite_request.input_text.splitlines()[1])["rewrites"]
    assert item["unstated_text"] == "northern dam failed overnight"
    # Without this sentence a model that finds the span acceptable answers
    # with no record, and the span is dropped.
    assert "exactly one record for every supplied span" in rewrite_request.instructions


@pytest.mark.parametrize("lead_supported", [True, False])
def test_a_sentence_left_without_its_antecedent_is_not_published(
    tmp_path, lead_supported
) -> None:
    source = f"{_LEAD} {_FOLLOWS} {_CLOSING}"
    lead = _LEAD if lead_supported else _LEAD_PADDED

    def decide(claim, request):
        if claim["span_text"].strip() == _LEAD_PADDED:
            return "insufficiently_supported"
        return "supported", next(
            sentence for sentence in (_LEAD, _FOLLOWS, _CLOSING)
            if sentence.split()[0] in claim["span_text"]
        )

    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=source,
        draft=f"{lead} {_FOLLOWS} {_CLOSING}",
        decide=decide,
        max_repair_passes=0,
    )

    result = run()

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    removed = {item["text"]: item for item in audit["publication"]["removed_sentences"]}
    if lead_supported:
        assert result.text == f"{_LEAD} {_FOLLOWS} {_CLOSING}"
        assert removed == {}
        return
    # "She" would name nobody once the sentence naming her is gone; a
    # sentence that does not refer back still publishes.
    assert result.text == _CLOSING
    assert removed[_FOLLOWS]["verdict"] == "orphaned_reference"
    assert removed[_FOLLOWS]["reason"] == "It refers back to a removed sentence."
    assert removed[_LEAD_PADDED]["verdict"] == "insufficiently_supported"


_REWRITTEN = "Dana Okafor leads the survey team."
_STEADY = "The survey ended in May."


@pytest.mark.parametrize("recheck", ["insufficiently_supported", "contradicted"])
def test_an_unchanged_supported_sentence_keeps_its_support_when_a_recheck_only_finds_it_insufficient(
    tmp_path, recheck
) -> None:
    def decide(claim, request):
        text = claim["span_text"].strip()
        second_pass = request.operation_id.endswith(":V02")
        if text == _LEAD_PADDED:
            return "insufficiently_supported"
        if text == _STEADY and second_pass:
            # A second sampled answer on the same, unchanged sentence.
            return recheck
        return "supported"

    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_REWRITTEN} {_STEADY}",
        draft=f"{_LEAD_PADDED} {_STEADY}",
        decide=decide,
        rewrite=lambda text: _REWRITTEN,
    )

    if recheck == "contradicted":
        # A contradiction found on the re-check is never overridden.
        result = run()
        assert _STEADY not in result.text
        return
    result = run()
    assert result.text == f"{_REWRITTEN} {_STEADY}"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["publication"]["kind"] == "editorial"
    assert "supported_sentence_kept_from_earlier_pass" in audit["verification"]["warning_codes"]
    final = audit["verification"]["passes"][-1]
    assert {item["verdict"] for item in final["assessments"]} == {"supported"}


def test_a_recheck_contradiction_hidden_by_reduction_keeps_earlier_support_away(
    tmp_path, monkeypatch
) -> None:
    """A supported and a contradicting finding reduce to insufficient support;
    the unchanged sentence must not inherit its earlier support (#229 review)."""
    import dataclasses

    import summarizer.verification as verification

    real = verification.verify_draft_once

    def recheck_with_conflict(draft, **kwargs):
        result = real(draft, **kwargs)
        if kwargs["pass_index"] != 2:
            return result
        steady = {
            claim.claim_id
            for claim in result.claims
            for span in result.spans
            if claim.span_id == span.span_id and span.text.strip() == _STEADY
        }
        assessments = []
        for assessment in result.assessments:
            if assessment.claim_id in steady:
                supported = assessment.findings[0]
                contradicting = dataclasses.replace(
                    supported, verdict=verification.ClaimVerdict.CONTRADICTED
                )
                findings = (supported, contradicting)
                verdict, codes = verification.reduce_batch_findings(
                    assessment.claim_id, findings, retrieval_complete=True
                )
                assessment = dataclasses.replace(
                    assessment, verdict=verdict, findings=findings, downgrades=codes
                )
            assessments.append(assessment)
        return dataclasses.replace(result, assessments=tuple(assessments))

    monkeypatch.setattr(verification, "verify_draft_once", recheck_with_conflict)

    def decide(claim, request):
        return (
            "insufficiently_supported"
            if claim["span_text"].strip() == _LEAD_PADDED
            else "supported"
        )

    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_REWRITTEN} {_STEADY}",
        draft=f"{_LEAD_PADDED} {_STEADY}",
        decide=decide,
        rewrite=lambda text: _REWRITTEN,
    )

    result = run()

    assert _STEADY not in result.text
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert "supported_sentence_kept_from_earlier_pass" not in audit["verification"]["warning_codes"]
    removed = {item["text"]: item for item in audit["publication"]["removed_sentences"]}
    (claim,) = removed[_STEADY]["claims"]
    assert claim["claim_id"].startswith("V02C")
    assert claim["verifier_verdicts"] == ["supported", "contradicted"]
    assert claim["downgrades"] == ["conflicting_evidence"]


@pytest.mark.parametrize(
    ("follower", "published"),
    [
        ("This year, the survey ended in May.", True),
        ("It rained in March.", True),
        ("She said the reservoir rose in March.", False),
        ("This shows the reservoir rose in March.", False),
    ],
)
def test_only_a_sentence_that_refers_back_is_dropped_after_a_removed_sentence(
    tmp_path, follower, published
) -> None:
    def decide(claim, request):
        text = claim["span_text"].strip()
        if text == _LEAD_PADDED:
            return "insufficiently_supported"
        return "supported", text

    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_LEAD} {follower} {_CLOSING}",
        draft=f"{_LEAD_PADDED} {follower} {_CLOSING}",
        decide=decide,
        max_repair_passes=0,
    )

    result = run()

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    removed = {item["text"]: item for item in audit["publication"]["removed_sentences"]}
    if published:
        assert result.text == f"{follower} {_CLOSING}"
        assert follower not in removed
    else:
        assert result.text == _CLOSING
        assert removed[follower]["verdict"] == "orphaned_reference"


def test_a_removed_sentence_stays_in_the_draft_so_a_sentence_referring_back_to_it_is_dropped(
    tmp_path,
) -> None:
    following = "They played until dawn."

    run, _provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} {_FERRY} {following}",
        draft=f"{_KEPT} {_INVENTED} {following}",
        decide=_supported_when_quoted,
        rewrite=lambda text: {"action": "remove"},
    )

    result = run()

    # Had the remove record been applied, the repaired draft would no longer
    # hold the sentence "They" refers to, and "They" would publish orphaned.
    assert result.text == _KEPT
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    removed = [item["text"] for item in audit["publication"]["removed_sentences"]]
    assert removed == [_INVENTED, following]


def test_a_rewrite_batch_with_an_unreadable_answer_does_not_cost_another_batch_its_rewrite(
    tmp_path, monkeypatch,
) -> None:
    import summarizer.verification as verification_module

    monkeypatch.setattr(
        verification_module,
        "pack_work_items",
        lambda items, **_kwargs: tuple((item,) for item in items),
    )
    rewrites = {_EMBELLISHED: _FERRY, _INVENTED: "unreadable"}
    run, provider, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} {_FERRY}",
        draft=f"{_KEPT} {_EMBELLISHED} {_INVENTED}",
        decide=_supported_when_quoted,
        rewrite=lambda text: rewrites[text.strip()],
    )
    scripted = provider.generate

    def generate(request):
        result = scripted(request)
        if request.operation_id.startswith("verification-rewrite:") and "unreadable" in result.text:
            return GenerationResult("not json", result.provider, result.model)
        return result

    provider.generate = generate

    result = run()

    rewrite_calls = [r for r in provider.requests if r.operation_id.startswith("verification-rewrite:")]
    assert len(rewrite_calls) == 2
    assert result.text == f"{_KEPT} {_FERRY}"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert "rewrite_unusable" in audit["verification"]["warning_codes"]
    assert "repair_failed" not in audit["verification"]["warning_codes"]


def test_unsupported_text_after_a_title_rejects_the_whole_sentence(monkeypatch) -> None:
    kept = "The pier was 40 feet long."
    joined = "Dr. Lee measured the tide at 9 meters."
    unit = f"{kept} {joined}"
    summary = SummaryNode.model_validate({
        "summary": unit,
        "content_units": [
            {"text": unit, "kind": "fact", "evidence": [], "qualification": None, "uncertain": False}
        ],
        "entities": [], "qualifications": [], "contradictions": [],
        "quotations": [], "provenance": ["D000001"], "level": 0,
    })
    checked = []

    def verify(text, **kwargs):
        checked.append(text)
        if text == unit:
            claims = []
            assessments = []
            for claim_id, verdict, fallback, anchor in (
                ("V01C000001", ClaimVerdict.SUPPORTED, False, "40 feet long"),
                ("V01C000002", ClaimVerdict.SUPPORTED, False, "Dr. Lee"),
                ("V01C000003", ClaimVerdict.INSUFFICIENTLY_SUPPORTED, False, "tide at 9 meters"),
            ):
                claim, assessment = _verdict(claim_id, verdict, fallback=fallback, anchor=anchor)
                claims.append(claim)
                assessments.append(assessment)
            return SimpleNamespace(
                failed=False, assessments=tuple(assessments), claims=tuple(claims), generations=()
            )
        return SimpleNamespace(
            failed=False,
            assessments=(SimpleNamespace(verdict=ClaimVerdict.SUPPORTED),),
            claims=(),
            generations=(),
        )

    monkeypatch.setattr("summarizer.finalization.verify_draft_once", verify)
    draft, _ = _verified_content_unit_draft(
        summary,
        source_id="a" * 64,
        source_index=None,
        runtime=None,
        config=VerificationConfig(enabled=True),
        target_words=100,
    )

    assert draft == kept
    assert "Lee" not in draft and "tide" not in draft and "Dr." not in draft


class _EchoTrimmer(_ScriptedVerifier):
    """Answers light-trim requests with the chunk unchanged."""

    def generate(self, request):
        if not request.operation_id.startswith("compression:"):
            return super().generate(request)
        self.requests.append(request)
        chunk = "\n".join(request.input_text.splitlines()[1:-1])
        return GenerationResult(json.dumps({"text": chunk}), "fake", request.model)


def _trim_requests(provider):
    return [r for r in provider.requests if r.operation_id.startswith("compression:")]


def test_an_unverified_whole_document_draft_above_the_band_is_trimmed(tmp_path) -> None:
    target = len(" ".join(_STORY[:3]).split())

    result, provider, _ = _finalize_long_editorial(
        tmp_path, editorial=" ".join(_STORY), target_words=target, verified=False
    )

    assert _trim_requests(provider)
    assert result.text == " ".join(_STORY[:3])


def test_an_unverified_draft_the_trim_cannot_shorten_is_published_long(tmp_path) -> None:
    target = len(" ".join(_STORY[:3]).split())

    result, provider, _ = _finalize_long_editorial(
        tmp_path, editorial=" ".join(_STORY), target_words=target,
        verified=False, provider_class=_EchoTrimmer,
    )

    assert _trim_requests(provider)
    assert result.text == " ".join(_STORY)


class _CollapsingTrimmer(_ScriptedVerifier):
    """Answers every light-trim request with a single word."""

    def generate(self, request):
        if not request.operation_id.startswith("compression:"):
            return super().generate(request)
        self.requests.append(request)
        return GenerationResult(json.dumps({"text": "Harbor."}), "fake", request.model)


def test_an_unverified_draft_is_not_trimmed_under_the_band_floor(tmp_path) -> None:
    target = len(" ".join(_STORY[:3]).split())

    result, provider, _ = _finalize_long_editorial(
        tmp_path, editorial=" ".join(_STORY), target_words=target,
        verified=False, provider_class=_CollapsingTrimmer,
    )

    assert _trim_requests(provider)
    assert result.text == " ".join(_STORY)


def test_an_unverified_draft_inside_the_band_sends_no_trim_request(tmp_path) -> None:
    editorial = " ".join(_STORY[:3])

    result, provider, _ = _finalize_long_editorial(
        tmp_path, editorial=editorial, target_words=len(editorial.split()), verified=False
    )

    assert _trim_requests(provider) == []
    assert result.text == editorial


_GULLS = "Gulls nested on the pier."
_GULLS_LOUD = "Gulls nested loudly on the pier every night."
_CRANE = "A crane lifted the nets."
_CRANE_RED = "A red crane lifted the heavy nets."


def _audit_sentences(audit_path):
    publication = json.loads(audit_path.read_text(encoding="utf-8"))["publication"]
    removed = [item["text"] for item in publication["removed_sentences"]]
    rewritten = [
        (item["original_text"], item["replacement_text"])
        for item in publication.get("rewritten_sentences", [])
    ]
    return removed, rewritten


def test_a_split_rewrite_beside_a_dropped_sentence_does_not_hide_the_drop(tmp_path) -> None:
    rewrites = {_INVENTED: None, _EMBELLISHED: f"{_FERRY} {_GULLS}"}
    run, _, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} {_FERRY} {_GULLS}",
        draft=f"{_KEPT} {_INVENTED} {_EMBELLISHED}",
        decide=_supported_when_quoted,
        rewrite=lambda text: rewrites[text.strip()],
    )

    result = run()

    assert result.text == f"{_KEPT} {_FERRY} {_GULLS}"
    removed, rewritten = _audit_sentences(audit_path)
    # Which new sentence replaced which original is not certain, so neither
    # original is reported as rewritten.
    assert _INVENTED in removed
    assert _EMBELLISHED in removed
    assert rewritten == []


def test_a_rewrite_that_repeats_a_published_sentence_stays_removed(tmp_path) -> None:
    run, _, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} {_FERRY}",
        draft=f"{_KEPT} {_EMBELLISHED}",
        decide=_supported_when_quoted,
        rewrite=lambda text: _KEPT,
    )

    run()

    removed, rewritten = _audit_sentences(audit_path)
    assert removed == [_EMBELLISHED]
    assert rewritten == []


def test_a_rewrite_that_fails_the_second_pass_leaves_the_original_removed(tmp_path) -> None:
    run, _, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} {_FERRY}",
        draft=f"{_KEPT} {_GULLS_LOUD}",
        decide=_supported_when_quoted,
        rewrite=lambda text: "Gulls nested quietly on the pier.",
    )

    result = run()

    assert result.text == _KEPT
    removed, rewritten = _audit_sentences(audit_path)
    assert _GULLS_LOUD in removed
    assert rewritten == []


def test_only_the_published_rewrite_of_two_failed_sentences_is_rewritten(tmp_path) -> None:
    rewrites = {_CRANE_RED: _CRANE, _GULLS_LOUD: "Gulls nested quietly on the pier."}
    run, _, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} {_CRANE}",
        draft=f"{_KEPT} {_CRANE_RED} {_GULLS_LOUD}",
        decide=_supported_when_quoted,
        rewrite=lambda text: rewrites[text.strip()],
    )

    result = run()

    assert result.text == f"{_KEPT} {_CRANE}"
    removed, rewritten = _audit_sentences(audit_path)
    assert rewritten == [(_CRANE_RED, _CRANE)]
    assert _GULLS_LOUD in removed
    assert _CRANE_RED not in removed


def test_a_rewrite_dropped_as_a_back_reference_leaves_the_original_removed(tmp_path) -> None:
    back_reference = "They also lifted the nets."
    rewrites = {_INVENTED: None, _CRANE_RED: back_reference}
    run, _, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} {back_reference}",
        draft=f"{_KEPT} {_INVENTED} {_CRANE_RED}",
        decide=_supported_when_quoted,
        rewrite=lambda text: rewrites[text.strip()],
    )

    result = run()

    assert back_reference not in result.text
    removed, rewritten = _audit_sentences(audit_path)
    assert _CRANE_RED in removed
    assert rewritten == []


def test_a_sentence_repaired_twice_is_rewritten_to_its_published_endpoint(tmp_path) -> None:
    middle = "A red crane lifted the nets."
    rewrites = {_CRANE_RED: middle, middle: _CRANE}
    run, _, audit_path = _finalize_draft(
        tmp_path,
        source=f"{_KEPT} {_CRANE}",
        draft=f"{_KEPT} {_CRANE_RED}",
        decide=_supported_when_quoted,
        rewrite=lambda text: rewrites[text.strip()],
        max_repair_passes=2,
    )

    result = run()

    assert result.text == f"{_KEPT} {_CRANE}"
    removed, rewritten = _audit_sentences(audit_path)
    assert rewritten == [(_CRANE_RED, _CRANE)]
    assert removed == []

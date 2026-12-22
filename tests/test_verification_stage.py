import json
import re

import pytest

from summarizer.providers.base import GenerationRequest, GenerationResult, ProviderResponseError
from summarizer.runtime.observers import RuntimeObserver
from summarizer.tokenization import ConservativeUtf8TokenCounter
from summarizer.verification import (
    BatchFinding,
    ClaimVerdict,
    GenerationPhase,
    UnresolvedWork,
    VerificationConfig,
    VerificationProgress,
    VerificationRuntime,
    _redact_finding,
    build_decomposition_request,
    build_source_lexical_index,
    carry_forward_supported_spans,
    cited_source_sentences,
    evidence_overlap_too_low,
    opens_with_reference,
    reduce_batch_findings,
    split_draft_spans,
    unstated_text,
    verify_draft_once,
)


class Provider:
    def __init__(self, responses: list[str], providers: list[str] | None = None, models: list[str] | None = None) -> None:
        self.responses = iter(responses)
        self.providers = iter(providers or ["scripted"] * len(responses))
        self.models = iter(models or ["model"] * len(responses))
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)
        return GenerationResult(
            text=next(self.responses), provider=next(self.providers), model=next(self.models)
        )


def runtime(provider: Provider) -> VerificationRuntime:
    return VerificationRuntime(
        provider=provider,
        counter=ConservativeUtf8TokenCounter(),
        model="model",
        timeout_seconds=30,
        context_window_tokens=10_000,
    )


def index():
    return build_source_lexical_index(
        provenance_ids=("S000001",),
        source={"S000001": "The measured value is 42."},
    )


def test_terminal_redaction_keeps_distinct_quotes_from_one_segment_valid() -> None:
    finding = BatchFinding(
        claim_id="V01C000001",
        verdict=ClaimVerdict.SUPPORTED,
        evidence_ids=("S000001", "S000001"),
        exact_quotes=("first source quote", "second source quote"),
    )

    redacted = _redact_finding(finding)

    assert redacted.evidence_ids == finding.evidence_ids
    assert redacted.exact_quotes == ("[redacted:1]", "[redacted:2]")
    assert "source quote" not in repr(redacted)


def test_verify_once_decomposes_selects_and_classifies_every_claim() -> None:
    provider = Provider(
        [
            '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
            json.dumps(
                {
                    "findings": [
                        {
                            "claim_id": "V01C000001",
                            "verdict": "supported",
                            "evidence": [
                                {
                                    "segment_id": "S000001",
                                    "exact_quote": "measured value is 42",
                                }
                            ],
                        }
                    ]
                }
            ),
        ]
    )

    result = verify_draft_once(
        "The measured value is 42.",
        source_id="a" * 64,
        source_index=index(),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True),
        pass_index=1,
    )

    assert [assessment.verdict for assessment in result.assessments] == [
        ClaimVerdict.SUPPORTED
    ]
    assert result.assessments[0].findings[0].evidence_ids == ("S000001",)
    assert [request.operation_id for request in provider.requests] == [
        "verification-decompose:V01",
        "verification-classify:V01",
    ]
    assert len(result.generations) == 2


def test_verify_once_is_disabled_without_provider_calls() -> None:
    provider = Provider([])

    result = verify_draft_once(
        "The measured value is 42.",
        source_id="a" * 64,
        source_index=index(),
        runtime=runtime(provider),
        config=VerificationConfig(),
        pass_index=1,
    )

    assert result.assessments == ()
    assert result.generations == ()
    assert provider.requests == []


def test_verify_once_leaves_a_span_unresolved_after_malformed_answers() -> None:
    provider = Provider(["not json", "not json"])

    result = verify_draft_once(
        "The measured value is 42.",
        source_id="a" * 64,
        source_index=index(),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True),
        pass_index=1,
    )

    assert not result.failed
    assert result.claims == ()
    assert result.unresolved == (
        UnresolvedWork("V01S000001", GenerationPhase.DECOMPOSITION, "invalid_response"),
    )
    assert result.diagnostic_codes == ("decomposition_incomplete",)
    assert len(provider.requests) == 2


def test_a_supported_sentence_whose_quotes_share_too_few_of_its_words_is_not_supported() -> None:
    quote = '{"segment_id":"S000001","exact_quote":"measured value is 42"}'
    provider = Provider(
        [
            '{"spans":[{"span_id":"V01S000001","anchors":["The measured value is 42. "]},{"span_id":"V01S000002","anchors":["The harbour in 北京 closed for repairs after the storm."]}]}',
            '{"findings":['
            f'{{"claim_id":"V01C000001","verdict":"supported","evidence":[{quote}]}},'
            f'{{"claim_id":"V01C000002","verdict":"supported","evidence":[{quote}]}}'
            "]}",
        ]
    )

    result = verify_draft_once(
        "The measured value is 42. The harbour in 北京 closed for repairs after the storm.",
        source_id="a" * 64,
        source_index=index(),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True),
        pass_index=1,
    )

    assert [assessment.verdict for assessment in result.assessments] == [
        ClaimVerdict.SUPPORTED,
        ClaimVerdict.INSUFFICIENTLY_SUPPORTED,
    ]
    assert "evidence_overlap_below_floor" in result.diagnostic_codes


@pytest.mark.parametrize(
    ("sentence", "quote"),
    [
        ("The harbour opened in May.", "The harbour opened in May."),
        ("Cities house agencies.", "A city houses an agency."),
        (
            "The harbour opened in May, welcoming boats arriving.",
            "The harbour opened in May and welcomed a boat that arrived.",
        ),
        (
            "The crew painted the harbour under clear skies.",
            "The crew painted the harbour.",
        ),
        (
            "The crew painted the harbour before noon.",
            "The crew painted the harbour before noon.",
        ),
    ],
)
def test_a_fully_quoted_sentence_clears_the_overlap_floor(sentence: str, quote: str) -> None:
    assert evidence_overlap_too_low(sentence, [quote]) is False


SPELLED_SYMBOLS = "The model estimates alpha-hat and beta-hat-1 from the harbour data."


@pytest.mark.parametrize(
    "quote",
    [
        # A PDF text layer puts the modifier circumflex after the letter.
        "The model estimates \u03b1\u02c6 and \u03b2\u02c61 from the harbour data.",
        # A verifier may write the combining circumflex instead.
        "The model estimates \u03b1\u0302 and \u03b2\u03021 from the harbour data.",
        "The model estimates \u0391\u02c6 and \u0392\u02c61 from the harbour data.",
    ],
)
def test_a_spelled_out_symbol_matches_its_glyph_in_the_quote(quote: str) -> None:
    assert evidence_overlap_too_low(SPELLED_SYMBOLS, [quote]) is False
    assert unstated_text(SPELLED_SYMBOLS, [quote]) is None


def test_a_spelled_out_symbol_does_not_match_a_different_glyph() -> None:
    quote = "The model estimates \u03c3 from the harbour data."

    assert evidence_overlap_too_low(SPELLED_SYMBOLS, [quote]) is True
    assert unstated_text(SPELLED_SYMBOLS, [quote]) == "alpha-hat and beta-hat-1"


def test_a_greek_word_is_not_read_as_letter_names() -> None:
    # Only a one-letter Greek word is a symbol. A longer word stays whole, so
    # a quote that names its letters does not state it.
    assert unstated_text(
        "\u03a4\u03bf \u03bb\u03b9\u03bc\u03ac\u03bd\u03b9 \u03ac\u03bd\u03bf\u03b9\u03be\u03b5.",
        ["lambda iota mu alpha nu iota alpha nu omicron xi epsilon"],
    ) == "\u03a4\u03bf \u03bb\u03b9\u03bc\u03ac\u03bd\u03b9 \u03ac\u03bd\u03bf\u03b9\u03be\u03b5"


def test_the_floor_keeps_a_sentence_that_spells_out_a_quoted_symbol() -> None:
    source = "The model estimates \u03b1\u02c6 and \u03b2\u02c61 from the harbour data."
    provider = Provider(
        [
            '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
            json.dumps(
                {
                    "findings": [
                        {
                            "claim_id": "V01C000001",
                            "verdict": "supported",
                            "evidence": [{"segment_id": "S000001", "exact_quote": source}],
                        }
                    ]
                },
                ensure_ascii=False,
            ),
        ]
    )

    result = verify_draft_once(
        SPELLED_SYMBOLS,
        source_id="a" * 64,
        source_index=build_source_lexical_index(provenance_ids=("S000001",), source={"S000001": source}),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True),
        pass_index=1,
    )

    assert [assessment.verdict for assessment in result.assessments] == [ClaimVerdict.SUPPORTED]
    assert "evidence_overlap_below_floor" not in result.diagnostic_codes


@pytest.mark.parametrize(
    ("sentence", "quote"),
    [
        (
            "Stories lasted twenty minutes while the visitors waited outside.",
            "The meetings ran twenty minutes overtime.",
        ),
        (
            "Mayor Chen told the crowd the harbour opened in spring.",
            "The harbour opened in May.",
        ),
        (
            "The harbour opened, for example when the harbour flooded overnight after rain.",
            "The harbour opened in May.",
        ),
        (
            "The harbour opened in May and the northern villages flooded that night.",
            "The harbour opened in May.",
        ),
        (
            "The crew painted the harbour and nine northern villages flooded.",
            "The crew painted the harbour before noon.",
        ),
    ],
)
def test_a_clause_that_reuses_a_few_quote_words_is_not_supported(
    sentence: str, quote: str
) -> None:
    assert evidence_overlap_too_low(sentence, [quote]) is True


@pytest.mark.parametrize(
    ("sentence", "quote"),
    [
        # A true sentence that names its subject in its own words.
        (
            "The village survey found the harbour opened in May.",
            "The harbour opened in May.",
        ),
        # The accepted cost: an invented clause this short passes too, and only
        # the verifier's verdict stands against it.
        (
            "The crew painted the harbour and the northern villages flooded.",
            "The crew painted the harbour before noon.",
        ),
    ],
)
def test_three_unstated_words_in_a_row_do_not_fail_the_floor(sentence: str, quote: str) -> None:
    assert len(unstated_text(sentence, [quote]).split()) == 3
    assert evidence_overlap_too_low(sentence, [quote]) is False


def test_a_supported_sentence_with_an_unquoted_clause_is_not_supported() -> None:
    source = "The harbour opened in May and welcomed a boat that arrived."
    opening = '{"segment_id":"S000001","exact_quote":"The harbour opened in May"}'
    whole = f'{{"segment_id":"S000001","exact_quote":"{source}"}}'
    provider = Provider(
        [
            '{"spans":[{"span_id":"V01S000001","anchors":["The harbour opened in May, after storms flooded the northern villages. "]},{"span_id":"V01S000002","anchors":["The harbour opened in May, welcoming boats arriving."]}]}',
            '{"findings":['
            f'{{"claim_id":"V01C000001","verdict":"supported","evidence":[{opening}]}},'
            f'{{"claim_id":"V01C000002","verdict":"supported","evidence":[{whole}]}}'
            "]}",
        ]
    )

    result = verify_draft_once(
        "The harbour opened in May, after storms flooded the northern villages. "
        "The harbour opened in May, welcoming boats arriving.",
        source_id="a" * 64,
        source_index=build_source_lexical_index(provenance_ids=("S000001",), source={"S000001": source}),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True),
        pass_index=1,
    )

    # The first sentence's second clause is not in its quote. The second
    # sentence's clause differs from its quote only in word forms.
    assert [assessment.verdict for assessment in result.assessments] == [
        ClaimVerdict.INSUFFICIENTLY_SUPPORTED,
        ClaimVerdict.SUPPORTED,
    ]


@pytest.mark.parametrize(
    ("sentence", "source"),
    [
        (
            "The crew had three roles: workers and painters and drivers.",
            "The crew had three roles: worker, painter and driver.",
        ),
        ("Cities house agencies.", "A city houses an agency."),
    ],
)
def test_plural_and_singular_forms_of_a_word_count_as_the_same_word(sentence: str, source: str) -> None:
    provider = Provider(
        [
            '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
            json.dumps(
                {
                    "findings": [
                        {
                            "claim_id": "V01C000001",
                            "verdict": "supported",
                            "evidence": [{"segment_id": "S000001", "exact_quote": source}],
                        }
                    ]
                }
            ),
        ]
    )

    result = verify_draft_once(
        sentence,
        source_id="a" * 64,
        source_index=build_source_lexical_index(provenance_ids=("S000001",), source={"S000001": source}),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True),
        pass_index=1,
    )

    assert [assessment.verdict for assessment in result.assessments] == [ClaimVerdict.SUPPORTED]



@pytest.mark.parametrize(
    ("sentence", "quote"),
    [
        ("港は五月に開港した。", "五月に開港"),
        ("ﾐﾅﾄﾊｺﾞｶﾞﾂﾆｶｲｺｳｼﾀ。", "ｺﾞｶﾞﾂﾆｶｲｺｳ"),
        ("\U00030000\U00030001\U00030002\U00030003。", "\U00030001\U00030002"),
        ("\u3031\u3032\u3033\u3034。", "\u3032\u3033"),
        ("\U0001aff0\U0001aff1\U0001aff2\U0001aff3。", "\U0001aff1\U0001aff2"),
    ],
)
def test_the_floor_keeps_a_supported_sentence_in_a_script_without_word_spaces(
    sentence: str, quote: str
) -> None:
    provider = Provider(
        [
            '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
            json.dumps(
                {
                    "findings": [
                        {
                            "claim_id": "V01C000001",
                            "verdict": "supported",
                            "evidence": [{"segment_id": "S000001", "exact_quote": quote}],
                        }
                    ]
                },
                ensure_ascii=False,
            ),
        ]
    )

    result = verify_draft_once(
        sentence,
        source_id="a" * 64,
        source_index=build_source_lexical_index(provenance_ids=("S000001",), source={"S000001": sentence}),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True),
        pass_index=1,
    )

    assert [assessment.verdict for assessment in result.assessments] == [ClaimVerdict.SUPPORTED]


def test_the_floor_also_rejects_a_poorly_quoted_claim_beside_an_uncheckable_one() -> None:
    provider = Provider(
        [
            '{"spans":[{"span_id":"V01S000001","anchors":["The harbour closed"]}]}',
            '{"findings":['
            '{"claim_id":"V01C000001","verdict":"supported","evidence":'
            '[{"segment_id":"S000001","exact_quote":"measured value is 42"}]},'
            '{"claim_id":"V01C000002","verdict":"not_meaningfully_verifiable","evidence":[]}'
            "]}",
        ]
    )
    events = []

    result = verify_draft_once(
        "The harbour closed for repairs after the storm.",
        source_id="a" * 64,
        source_index=index(),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True),
        pass_index=1,
        progress=VerificationProgress(RuntimeObserver(on_item=events.append)),
    )

    assert [assessment.verdict for assessment in result.assessments] == [
        ClaimVerdict.INSUFFICIENTLY_SUPPORTED,
        ClaimVerdict.NOT_MEANINGFULLY_VERIFIABLE,
    ]
    last_reported = {
        event.work_id: event.message for event in events if event.state == "completed"
    }
    assert last_reported == {
        "V01C000001": "insufficiently_supported",
        "V01C000002": "not_meaningfully_verifiable",
    }


def test_verify_once_retries_invalid_anchor_with_specific_feedback() -> None:
    provider = Provider(
        [
            '{"spans":[{"span_id":"V01S000001","anchors":["wrong value"]}]}',
            '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
            '{"findings":[{"claim_id":"V01C000001","verdict":"supported","evidence":[{"segment_id":"S000001","exact_quote":"measured value is 42"}]}]}',
        ]
    )

    result = verify_draft_once(
        "The measured value is 42.",
        source_id="a" * 64,
        source_index=index(),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True),
        pass_index=1,
    )

    assert not result.failed
    assert len(result.generations) == 3
    assert [request.operation_id for request in provider.requests] == [
        "verification-decompose:V01",
        "verification-decompose:V01",
        "verification-classify:V01",
    ]
    assert "exact substring" in provider.requests[1].instructions
    assert "wrong value" not in provider.requests[1].instructions


def test_verify_once_retries_unselected_evidence_with_specific_feedback() -> None:
    provider = Provider(
        [
            '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
            '{"findings":[{"claim_id":"V01C000001","verdict":"supported","evidence":[{"segment_id":"V01S000001","exact_quote":"measured value is 42"}]}]}',
            '{"findings":[{"claim_id":"V01C000001","verdict":"supported","evidence":[{"segment_id":"S000001","exact_quote":"measured value is 42"}]}]}',
        ]
    )

    result = verify_draft_once(
        "The measured value is 42.",
        source_id="a" * 64,
        source_index=index(),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True),
        pass_index=1,
    )

    assert not result.failed
    assert len(result.generations) == 3
    assert result.assessments[0].verdict is ClaimVerdict.SUPPORTED
    assert "segment_id" in provider.requests[2].instructions
    assert "selected evidence" in provider.requests[2].instructions
    assert "V01S000001" not in provider.requests[2].instructions


def test_verify_once_leaves_a_claim_unresolved_after_one_invalid_classification_retry() -> None:
    provider = Provider(
        [
            '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
            '{"findings":[{"claim_id":"V01C000001","verdict":"supported","evidence":[{"segment_id":"V01S000001","exact_quote":"measured value is 42"}]}]}',
            '{"findings":[{"claim_id":"V01C000001","verdict":"supported","evidence":[{"segment_id":"V01S000001","exact_quote":"measured value is 42"}]}]}',
        ]
    )

    result = verify_draft_once(
        "The measured value is 42.",
        source_id="a" * 64,
        source_index=index(),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True),
        pass_index=1,
        terminalize_errors=True,
    )

    assert not result.failed
    assert result.unresolved == (
        UnresolvedWork("V01C000001", GenerationPhase.CLASSIFICATION, "invalid_response"),
    )
    assert result.diagnostic_codes == ("classification_incomplete",)
    assert len(result.generations) == 3
    assert len(provider.requests) == 3
    assert result.assessments == ()


def test_verify_once_downgrades_nonexact_quotes_after_one_retry() -> None:
    invalid = ('{"findings":[{"claim_id":"V01C000001","verdict":"supported",'
               '"evidence":[{"segment_id":"S000001","exact_quote":"the value was 42"}]}]}')
    provider = Provider([
        '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
        invalid,
        invalid,
    ])

    result = verify_draft_once(
        "The measured value is 42.",
        source_id="a" * 64,
        source_index=index(),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True, strict_numbers=True, strict_names=True),
        pass_index=1,
        terminalize_errors=True,
    )

    assert not result.failed
    assert result.assessments[0].verdict is ClaimVerdict.INSUFFICIENTLY_SUPPORTED
    assert result.assessments[0].findings[0].evidence_ids == ()
    assert result.diagnostic_codes == ("invalid_evidence_quotes_downgraded",)
    assert len(provider.requests) == 3


def test_verify_once_omits_invalid_anchors_after_retry_but_checks_entire_span() -> None:
    provider = Provider(
        [
            '{"spans":[{"span_id":"V01S000001","anchors":["a different value"]}]}',
            '{"spans":[{"span_id":"V01S000001","anchors":["another different value"]}]}',
            '{"findings":[{"claim_id":"V01C000001","verdict":"supported","evidence":[{"segment_id":"S000001","exact_quote":"measured value is 42"}]}]}',
        ]
    )

    result = verify_draft_once(
        "The measured value is 42.",
        source_id="a" * 64,
        source_index=index(),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True),
        pass_index=1,
    )

    assert not result.failed
    assert len(result.claims) == 1
    assert result.claims[0].is_fallback
    assert result.claims[0].anchor == "The measured value is 42."
    assert result.assessments[0].verdict is ClaimVerdict.SUPPORTED
    assert result.diagnostic_codes == ("invalid_anchors_omitted",)


def test_verify_once_rejects_an_oversized_decomposition_span_before_calling() -> None:
    provider = Provider([])

    with pytest.raises(ValueError, match="single work item"):
        verify_draft_once(
            "x" * 200,
            source_id="a" * 64,
            source_index=index(),
            runtime=runtime(provider),
            config=VerificationConfig(enabled=True, request_tokens=20, output_reserve_tokens=1),
            pass_index=1,
        )

    assert provider.requests == []


def test_verify_once_counts_response_schema_before_decomposition_call() -> None:
    provider = Provider([])
    draft = "Small draft."
    request = build_decomposition_request(
        split_draft_spans(draft, pass_index=1),
        source_id="a" * 64,
        runtime=runtime(provider),
    )
    payload_cost = runtime(provider).counter.count(request.instructions) + runtime(provider).counter.count(request.input_text)

    with pytest.raises(ValueError, match="single work item"):
        verify_draft_once(draft, source_id="a" * 64, source_index=index(), runtime=runtime(provider), config=VerificationConfig(enabled=True, request_tokens=payload_cost + 1, output_reserve_tokens=1, safety_margin_tokens=0), pass_index=1)

    assert provider.requests == []


def test_verify_once_keeps_provider_provenance_per_classification_batch() -> None:
    provider = Provider(
        [
            '{"spans":[{"span_id":"V01S000001","anchors":["The measured value is 42. "]},{"span_id":"V01S000002","anchors":["The measured value is 42."]}]}',
            '{"findings":[{"claim_id":"V01C000001","verdict":"supported","evidence":[{"segment_id":"S000001","exact_quote":"measured value is 42"}]}]}',
            '{"findings":[{"claim_id":"V01C000002","verdict":"supported","evidence":[{"segment_id":"S000001","exact_quote":"measured value is 42"}]}]}',
        ],
        providers=["decomposer", "verifier-a", "verifier-b"],
        models=["base", "resolved-a", "resolved-b"],
    )

    result = verify_draft_once(
        "The measured value is 42. The measured value is 42.",
        source_id="a" * 64,
        source_index=index(),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True, request_tokens=2400, output_reserve_tokens=500, safety_margin_tokens=0),
        pass_index=1,
    )

    assert [item.verifier_provider for item in result.assessments] == [
        "verifier-a",
        "verifier-b",
    ]
    assert [item.verifier_model for item in result.assessments] == ["resolved-a", "resolved-b"]


def test_verify_once_merges_multiple_decomposition_batches() -> None:
    sentence = "evidence " + "x" * 1_291 + "."
    provider = Provider(
        [
            '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
            '{"spans":[{"span_id":"V01S000002","anchors":[]}]}',
            '{"findings":[{"claim_id":"V01C000001","verdict":"supported","evidence":[{"segment_id":"S000001","exact_quote":"evidence"}]}]}',
            '{"findings":[{"claim_id":"V01C000002","verdict":"supported","evidence":[{"segment_id":"S000001","exact_quote":"evidence"}]}]}',
        ]
    )

    result = verify_draft_once(
        f"{sentence} {sentence}",
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "evidence"}
        ),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True, request_tokens=3_660, output_reserve_tokens=1, safety_margin_tokens=0),
        pass_index=1,
    )

    assert [claim.claim_id for claim in result.claims] == ["V01C000001", "V01C000002"]
    assert [assessment.verdict for assessment in result.assessments] == [
        ClaimVerdict.SUPPORTED,
        ClaimVerdict.SUPPORTED,
    ]
    assert [request.operation_id for request in provider.requests] == [
        "verification-decompose:V01",
        "verification-decompose:V01",
        "verification-classify:V01",
        "verification-classify:V01",
    ]


def test_verify_once_rejects_oversized_classification_before_its_provider_call() -> None:
    provider = Provider(['{"spans":[{"span_id":"V01S000001","anchors":[]}]}'])
    oversized_index = build_source_lexical_index(
        provenance_ids=("S000001",), source={"S000001": "evidence " * 1_000}
    )

    with pytest.raises(ValueError, match="single work item"):
        verify_draft_once(
            "The measured value is 42.",
            source_id="a" * 64,
            source_index=oversized_index,
            runtime=runtime(provider),
            config=VerificationConfig(enabled=True, evidence_tokens=20_000, request_tokens=2_000, output_reserve_tokens=1, safety_margin_tokens=0),
            pass_index=1,
        )

    assert [request.operation_id for request in provider.requests] == ["verification-decompose:V01"]


@pytest.mark.parametrize(
    ("findings", "retrieval_complete", "expected", "codes"),
    (
        (
            (ClaimVerdict.SUPPORTED, ClaimVerdict.CONTRADICTED),
            True,
            ClaimVerdict.INSUFFICIENTLY_SUPPORTED,
            ("conflicting_evidence",),
        ),
        (
            (ClaimVerdict.CONTRADICTED,),
            False,
            ClaimVerdict.INSUFFICIENTLY_SUPPORTED,
            (),
        ),
        (
            (ClaimVerdict.NOT_MEANINGFULLY_VERIFIABLE,),
            True,
            ClaimVerdict.NOT_MEANINGFULLY_VERIFIABLE,
            (),
        ),
        (
            (ClaimVerdict.NOT_MEANINGFULLY_VERIFIABLE, ClaimVerdict.SUPPORTED),
            True,
            ClaimVerdict.INSUFFICIENTLY_SUPPORTED,
            ("inconsistent_meaningfulness",),
        ),
    ),
)
def test_batch_finding_reducer_is_conservative(
    findings, retrieval_complete: bool, expected: ClaimVerdict, codes: tuple[str, ...]
) -> None:
    batch_findings = tuple(
        BatchFinding(
            claim_id="V01C000001",
            verdict=verdict,
            evidence_ids=("S000001",)
            if verdict in {ClaimVerdict.SUPPORTED, ClaimVerdict.CONTRADICTED}
            else (),
            exact_quotes=("evidence",)
            if verdict in {ClaimVerdict.SUPPORTED, ClaimVerdict.CONTRADICTED}
            else (),
        )
        for verdict in findings
    )

    result, result_codes = reduce_batch_findings(
        "V01C000001", batch_findings, retrieval_complete=retrieval_complete
    )

    assert result is expected
    assert result_codes == codes


class _ByOperation:
    """Answer every span with its whole text and every claim as unsupported.

    `cut_off` decomposition calls raise as a provider does for an answer that
    stopped at its output reserve.
    """

    def __init__(self, cut_off: int = 0) -> None:
        self.cut_off = cut_off
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)
        if request.operation_id.startswith("verification-decompose"):
            if self.cut_off:
                self.cut_off -= 1
                raise ProviderResponseError("Ollama stopped at the configured output token limit")
            spans = [
                {"span_id": span_id, "anchors": []}
                for span_id in dict.fromkeys(re.findall(r"V01S\d{6}", request.input_text))
            ]
            text = json.dumps({"spans": spans})
        else:
            findings = [
                {"claim_id": claim_id, "verdict": "insufficiently_supported", "evidence": []}
                for claim_id in dict.fromkeys(re.findall(r"V01C\d{6}", request.input_text))
            ]
            text = json.dumps({"findings": findings})
        return GenerationResult(text=text, provider="fake", model="model")


def _decompositions(provider: _ByOperation) -> list[list[str]]:
    return [
        list(dict.fromkeys(re.findall(r"V01S\d{6}", request.input_text)))
        for request in provider.requests
        if request.operation_id.startswith("verification-decompose")
    ]


_LONG_DRAFT = " ".join(f"Measurement {index} recorded a value near forty-two units." for index in range(3))


def test_decomposition_batches_are_sized_by_their_expected_answer() -> None:
    spans = split_draft_spans(_LONG_DRAFT, pass_index=1)
    one_answer = ConservativeUtf8TokenCounter().count(json.dumps(
        {"spans": [{"span_id": spans[0].span_id, "anchors": [spans[0].text]}]}, ensure_ascii=False
    ))
    provider = _ByOperation()

    result = verify_draft_once(
        _LONG_DRAFT, source_id="a" * 64, source_index=index(), runtime=runtime(provider),
        config=VerificationConfig(enabled=True, output_reserve_tokens=one_answer + 5, safety_margin_tokens=0),
        pass_index=1,
    )

    assert _decompositions(provider) == [[span.span_id] for span in spans]
    assert not result.failed


def test_a_cut_off_decomposition_answer_is_asked_again_in_smaller_groups() -> None:
    provider = _ByOperation(cut_off=1)

    result = verify_draft_once(
        _LONG_DRAFT, source_id="a" * 64, source_index=index(), runtime=runtime(provider),
        config=VerificationConfig(enabled=True, safety_margin_tokens=0),
        pass_index=1,
    )

    first, *retries = _decompositions(provider)
    assert len(first) == 3
    assert retries and all(len(group) < 3 for group in retries)
    assert not result.failed
    assert len(result.claims) == 3


# Claim verification against a cited passage (#219). Synthetic fixtures only.
_SURVEY_SOURCE = (
    "Dana Okafor, a hydrologist at the Kestrel Institute, said the reservoir rose "
    "12 feet in March."
)


def _short_quote_verdicts(sentence: str, quotes: list[str]) -> list[ClaimVerdict]:
    """Verify `sentence` against `_SURVEY_SOURCE`, the verifier citing only `quotes`."""
    evidence = [{"segment_id": "S000001", "exact_quote": quote} for quote in quotes]
    provider = Provider(
        [
            '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
            json.dumps(
                {"findings": [{"claim_id": "V01C000001", "verdict": "supported", "evidence": evidence}]}
            ),
        ]
    )
    result = verify_draft_once(
        sentence,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": _SURVEY_SOURCE}
        ),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True),
        pass_index=1,
    )
    _short_quote_verdicts.last = result  # type: ignore[attr-defined]
    return [assessment.verdict for assessment in result.assessments]


def test_a_sentence_whose_facts_are_verbatim_in_its_cited_passage_passes_on_short_quotes() -> None:
    # The verifier quotes two short pieces; the rest of the sentence is in the
    # same source sentence, so the overlap floor does not remove it.
    assert _short_quote_verdicts(
        _SURVEY_SOURCE, ["Dana Okafor", "the reservoir rose 12 feet"]
    ) == [ClaimVerdict.SUPPORTED]


def test_a_sentence_with_a_fact_absent_from_the_source_is_still_removed() -> None:
    sentence = _SURVEY_SOURCE.removesuffix(".") + " after the northern dam failed overnight."

    assert _short_quote_verdicts(sentence, [_SURVEY_SOURCE]) == [
        ClaimVerdict.INSUFFICIENTLY_SUPPORTED
    ]
    (assessment,) = _short_quote_verdicts.last.assessments  # type: ignore[attr-defined]
    assert assessment.downgrades == ("evidence_overlap_below_floor",)
    assert assessment.unstated_text == "northern dam failed overnight"


def test_a_cited_source_sentence_stops_at_a_blank_line() -> None:
    passage = "By Dana Okafor\n\nThe reservoir rose 12 feet in March. It fell in May."

    assert cited_source_sentences("By Dana", passage) == "By Dana Okafor"
    assert cited_source_sentences("rose 12 feet", passage) == "The reservoir rose 12 feet in March."
    assert cited_source_sentences("not in the passage", passage) == "not in the passage"


def test_unstated_text_names_the_longest_unquoted_stretch_as_written() -> None:
    assert unstated_text(
        "The harbour opened in May, after storms flooded the northern villages.",
        ["The harbour opened in May."],
    ) == "storms flooded the northern villages"
    assert unstated_text("The harbour opened.", ["The harbour opened in May."]) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("She said the reservoir rose.", True),
        ('"They left," the report said.', True),
        ("This rise was the largest.", True),
        ("Its level fell.", True),
        ("Shepherds moved the flock.", False),
        ("Dana Okafor said the reservoir rose.", False),
        ("Item counts rose.", False),
        ("This year, the survey ended in May.", False),
        ("That same day the gates closed.", False),
        ("It rained in March.", False),
        ("It is unclear whether the gates closed.", False),
        ("It seems that the gates closed.", False),
        ("It appears to have closed.", False),
        ("It was the largest rise.", True),
        ("It rose 12 feet.", True),
        ("This shows the reservoir rose.", True),
    ],
)
def test_a_sentence_that_opens_with_a_reference_word_is_recognized(text: str, expected: bool) -> None:
    assert opens_with_reference(text) is expected


def _survey_pass(pass_index: int, verdicts: tuple[str, str]) -> object:
    """One pass over an unchanged sentence with an anchor claim and its fallback claim."""
    prefix = f"V{pass_index:02d}"
    quote = '{"segment_id":"S000001","exact_quote":"The survey ended in May."}'

    def finding(number: int, verdict: str) -> str:
        evidence = f"[{quote}]" if verdict in {"supported", "contradicted"} else "[]"
        return f'{{"claim_id":"{prefix}C00000{number}","verdict":"{verdict}","evidence":{evidence}}}'

    provider = Provider(
        [
            f'{{"spans":[{{"span_id":"{prefix}S000001","anchors":["The survey ended"]}}]}}',
            '{"findings":[' + ",".join(finding(n, v) for n, v in enumerate(verdicts, 1)) + "]}",
        ]
    )
    return verify_draft_once(
        "The survey ended in May.",
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",), source={"S000001": "The survey ended in May."}
        ),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True),
        pass_index=pass_index,
    )


def test_a_supported_unchanged_sentence_is_not_asked_about_and_keeps_its_claims() -> None:
    first = _survey_pass(1, ("supported", "supported"))
    draft = "The survey ended in May. It covered 12 lakes."
    provider = Provider(
        [
            '{"spans":[{"span_id":"V02S000002","anchors":["12 lakes"]}]}',
            '{"findings":['
            + ",".join(
                f'{{"claim_id":"V02C00000{number}","verdict":"supported","evidence":'
                '[{"segment_id":"S000001","exact_quote":"The survey covered 12 lakes."}]}'
                for number in (1, 2)
            )
            + "]}",
        ]
    )
    second = verify_draft_once(
        draft,
        source_id="a" * 64,
        source_index=build_source_lexical_index(
            provenance_ids=("S000001",),
            source={"S000001": "The survey ended in May. The survey covered 12 lakes."},
        ),
        runtime=runtime(provider),
        config=VerificationConfig(enabled=True),
        pass_index=2,
        supported_texts=frozenset({"The survey ended in May."}),
    )

    # The changed sentence is the only one asked about.
    assert {claim.span_id for claim in second.claims} == {"V02S000002"}
    carried = carry_forward_supported_spans(first, second)

    assert [claim.span_id for claim in carried.claims] == [
        "V02S000001", "V02S000001", "V02S000002", "V02S000002",
    ]
    assert len({claim.claim_id for claim in carried.claims}) == 4
    assert all(claim.claim_id.startswith("V02C") for claim in carried.claims)
    ids = [claim.claim_id for claim in carried.claims]
    assert [assessment.claim_id for assessment in carried.assessments] == ids
    assert [selection.claim_id for selection in carried.selections] == ids
    assert {assessment.verdict for assessment in carried.assessments} == {ClaimVerdict.SUPPORTED}
    assert all(assessment.pass_index == 2 for assessment in carried.assessments)
    assert all(
        finding.claim_id == assessment.claim_id
        for assessment in carried.assessments
        for finding in assessment.findings
    )


@pytest.mark.parametrize(
    "verdicts",
    [
        ("insufficiently_supported", "supported"),
        ("supported", "contradicted"),
        ("not_meaningfully_verifiable", "not_meaningfully_verifiable"),
    ],
)
def test_a_sentence_the_first_pass_did_not_support_gets_no_earlier_claims(
    verdicts: tuple[str, str],
) -> None:
    import dataclasses

    first = _survey_pass(1, verdicts)
    second = _survey_pass(2, ("supported", "supported"))
    unasked = dataclasses.replace(second, claims=(), assessments=(), selections=(), bundles=())

    assert carry_forward_supported_spans(first, unasked) is unasked


def test_a_sentence_the_second_pass_asked_about_keeps_its_new_answer() -> None:
    first = _survey_pass(1, ("supported", "supported"))
    second = _survey_pass(2, ("insufficiently_supported", "contradicted"))

    assert carry_forward_supported_spans(first, second) is second


def test_a_cited_sentence_that_refers_back_brings_the_sentence_before_it() -> None:
    passage = "By Dana Okafor\n\nThe council proposed a levy. Farmers said this could raise prices."

    assert cited_source_sentences("this could raise prices", passage) == (
        "The council proposed a levy. Farmers said this could raise prices."
    )
    # A paragraph break still ends the cited text.
    assert cited_source_sentences("The council proposed", passage) == "The council proposed a levy."


def test_a_present_tense_summary_of_a_past_tense_source_states_the_same_words() -> None:
    sentence = "Farmers say the council's proposed levy could raise prices."
    quotes = ["The council proposed a levy. Farmers said this could raise prices."]

    assert unstated_text(sentence, quotes) is None
    assert evidence_overlap_too_low(sentence, quotes) is False

import json

import pytest

from summarizer.verification import (
    ClaimVerdict,
    VerificationResponseError,
    parse_claim_anchors,
    parse_claim_findings,
    split_draft_spans,
)


def test_claim_parser_assigns_ids_and_reuses_full_span_fallback() -> None:
    spans = split_draft_spans("Alice bought and sold shares.", pass_index=1)
    response = json.dumps(
        {
            "spans": [
                {
                    "span_id": "V01S000001",
                    "anchors": ["Alice bought", "Alice bought and sold shares."],
                }
            ]
        }
    )

    claims = parse_claim_anchors(response, spans=spans, pass_index=1)

    assert [claim.claim_id for claim in claims] == ["V01C000001", "V01C000002"]
    assert [claim.anchor for claim in claims] == [
        "Alice bought",
        "Alice bought and sold shares.",
    ]
    assert [claim.is_fallback for claim in claims] == [False, True]


def test_claim_parser_reuses_full_span_fallback_with_trailing_whitespace() -> None:
    spans = split_draft_spans("A fact. ", pass_index=1)
    response = json.dumps(
        {
            "spans": [
                {
                    "span_id": "V01S000001",
                    "anchors": ["A fact. "],
                }
            ]
        }
    )

    claims = parse_claim_anchors(response, spans=spans, pass_index=1)

    assert [(claim.anchor, claim.is_fallback) for claim in claims] == [
        ("A fact. ", True)
    ]


def test_claim_parser_adds_a_local_fallback_and_allows_overlapping_anchors() -> None:
    spans = split_draft_spans("Alice bought and sold shares.", pass_index=2)
    response = json.dumps(
        {
            "spans": [
                {
                    "span_id": "V02S000001",
                    "anchors": ["Alice bought", "bought and sold"],
                }
            ]
        }
    )

    claims = parse_claim_anchors(response, spans=spans, pass_index=2)

    assert [claim.anchor for claim in claims] == [
        "Alice bought",
        "bought and sold",
        "Alice bought and sold shares.",
    ]
    assert claims[-1].is_fallback


def test_claim_ids_follow_local_span_order_not_response_order() -> None:
    spans = split_draft_spans("First. Second.", pass_index=1)
    response = json.dumps(
        {
            "spans": [
                {"span_id": "V01S000002", "anchors": []},
                {"span_id": "V01S000001", "anchors": []},
            ]
        }
    )

    claims = parse_claim_anchors(response, spans=spans, pass_index=1)

    assert [(claim.claim_id, claim.span_id) for claim in claims] == [
        ("V01C000001", "V01S000001"),
        ("V01C000002", "V01S000002"),
    ]


@pytest.mark.parametrize(
    "payload",
    (
        {"spans": []},
        {"spans": [{"span_id": "unknown", "anchors": ["Fact"]}]},
        {"spans": [{"span_id": "V01S000001", "anchors": ["invented"]}]},
        {"spans": [{"span_id": "V01S000001", "anchors": ["Fact", "Fact"]}]},
        {"spans": [{"span_id": "V01S000001", "anchors": [], "extra": 1}]},
    ),
)
def test_claim_parser_rejects_missing_unknown_invented_or_duplicate_data(payload) -> None:
    spans = split_draft_spans("Fact.", pass_index=1)

    with pytest.raises(VerificationResponseError):
        parse_claim_anchors(json.dumps(payload), spans=spans, pass_index=1)


def test_finding_parser_requires_one_result_per_claim_and_exact_quotes() -> None:
    spans = split_draft_spans("The value is 42.", pass_index=1)
    claims = parse_claim_anchors(
        '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
        spans=spans,
        pass_index=1,
    )
    selected = {claims[0].claim_id: {"S000001": "The measured value is 42."}}
    response = json.dumps(
        {
            "findings": [
                {
                    "claim_id": claims[0].claim_id,
                    "verdict": "supported",
                    "evidence": [
                        {"segment_id": "S000001", "exact_quote": "value is 42"}
                    ],
                }
            ]
        }
    )

    findings = parse_claim_findings(response, claims=claims, selected=selected)

    assert findings[0].verdict is ClaimVerdict.SUPPORTED
    assert findings[0].evidence_ids == ("S000001",)


def test_finding_parser_accepts_distinct_quotes_from_one_selected_segment() -> None:
    spans = split_draft_spans("The value is 42.", pass_index=1)
    claims = parse_claim_anchors(
        '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
        spans=spans,
        pass_index=1,
    )
    response = json.dumps({"findings": [{
        "claim_id": claims[0].claim_id,
        "verdict": "supported",
        "evidence": [
            {"segment_id": "S000001", "exact_quote": "measured value"},
            {"segment_id": "S000001", "exact_quote": "value is 42"},
        ],
    }]})

    findings = parse_claim_findings(
        response,
        claims=claims,
        selected={claims[0].claim_id: {"S000001": "The measured value is 42."}},
    )

    assert findings[0].evidence_ids == ("S000001", "S000001")
    assert findings[0].exact_quotes == ("measured value", "value is 42")


@pytest.mark.parametrize(
    "response",
    (
        "not json",
        "{} {}",
        '{"findings":[]}',
        '{"findings":[{"claim_id":"unknown","verdict":"supported","evidence":[]}]}'
    ),
)
def test_finding_parser_rejects_malformed_missing_and_unknown_results(response: str) -> None:
    spans = split_draft_spans("Fact.", pass_index=1)
    claims = parse_claim_anchors(
        '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
        spans=spans,
        pass_index=1,
    )

    with pytest.raises(VerificationResponseError) as error:
        parse_claim_findings(
            response,
            claims=claims,
            selected={claims[0].claim_id: {"S000001": "Fact."}},
        )

    assert response not in str(error.value)


def test_finding_parser_rejects_unselected_evidence_and_quote_mismatch() -> None:
    spans = split_draft_spans("Fact.", pass_index=1)
    claims = parse_claim_anchors(
        '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
        spans=spans,
        pass_index=1,
    )
    response = json.dumps(
        {
            "findings": [
                {
                    "claim_id": claims[0].claim_id,
                    "verdict": "contradicted",
                    "evidence": [
                        {"segment_id": "S000002", "exact_quote": "not present"}
                    ],
                }
            ]
        }
    )

    with pytest.raises(VerificationResponseError):
        parse_claim_findings(
            response,
            claims=claims,
            selected={claims[0].claim_id: {"S000001": "Fact."}},
        )


@pytest.mark.parametrize(
    "evidence",
    (
        [{"segment_id": "S000001", "exact_quote": " "}],
        [
            {"segment_id": "S000001", "exact_quote": "Fact"},
            {"segment_id": "S000001", "exact_quote": "Fact"},
        ],
    ),
)
def test_finding_parser_rejects_blank_quotes_and_duplicate_evidence(evidence) -> None:
    spans = split_draft_spans("Claim.", pass_index=1)
    claims = parse_claim_anchors(
        '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
        spans=spans,
        pass_index=1,
    )
    response = json.dumps(
        {
            "findings": [
                {
                    "claim_id": claims[0].claim_id,
                    "verdict": "supported",
                    "evidence": evidence,
                }
            ]
        }
    )

    with pytest.raises(VerificationResponseError):
        parse_claim_findings(
            response,
            claims=claims,
            selected={claims[0].claim_id: {"S000001": "irrelevant source passage Fact"}},
        )


def _one_claim_findings(quotes: list[str], passage: str):
    spans = split_draft_spans("Claim.", pass_index=1)
    claims = parse_claim_anchors(
        '{"spans":[{"span_id":"V01S000001","anchors":[]}]}',
        spans=spans,
        pass_index=1,
    )
    response = json.dumps({"findings": [{
        "claim_id": claims[0].claim_id,
        "verdict": "supported",
        "evidence": [{"segment_id": "S000001", "exact_quote": quote} for quote in quotes],
    }]})
    return parse_claim_findings(
        response, claims=claims, selected={claims[0].claim_id: {"S000001": passage}}
    )


# A source extracted from a PDF keeps its line breaks and typographic marks,
# which a model copying a quote returns as spaces and plain characters.
_PASSAGE = "Before.  The group\nhad \u201cone rule\u201d \u2014 it didn\u2019t\n\nbend. After."


@pytest.mark.parametrize(
    "quote",
    (
        'The group had "one rule" - it didn\'t bend.',
        "The group had \u201cone rule\u201d \u2014 it didn\u2019t bend.",
        '  The group\thad "one rule" - it didn\'t  bend.  ',
    ),
)
def test_a_quote_differing_only_in_spacing_or_quote_marks_is_recorded_as_the_source_text(
    quote,
) -> None:
    findings = _one_claim_findings([quote], _PASSAGE)

    assert findings[0].verdict is ClaimVerdict.SUPPORTED
    assert findings[0].exact_quotes == (
        "The group\nhad \u201cone rule\u201d \u2014 it didn\u2019t\n\nbend.",
    )


@pytest.mark.parametrize(
    "quote",
    (
        'The group had "one law" - it didn\'t bend.',
        'The group had "one rule" - it did not bend.',
        "group had one rule it didn't bend",
    ),
)
def test_a_quote_differing_by_any_other_character_is_still_rejected(quote) -> None:
    with pytest.raises(VerificationResponseError, match="quote not in evidence"):
        _one_claim_findings([quote], _PASSAGE)


# A PDF text layer may spell "fi" and "ff" as one ligature character
# (U+FB01, U+FB00) and break a word across lines with a hyphen. A model
# copying a quote writes the letters and joins the word.
_PDF_PASSAGE = (
    "They keep reﬁtting the model and re-\nport the ﬁtted eﬀect. "
    "A well-\n  known case. An e-mail. A new observation\u2014\nthat is, unseen."
)

# One quote can cross several line-end hyphens, keeping some and dropping
# others: "bias-variance" keeps its hyphen and "depends" drops it.
_HYPHENATED_PDF_PASSAGE = (
    "We avoid reﬁtting the model.\nThe bias-\nvariance trade-oﬀ de-\n"
    "pends on k. Its cost is ½ of that."
)


@pytest.mark.parametrize(
    ("quote", "recorded"),
    (
        ("keep refitting the model", "keep reﬁtting the model"),
        ("keep reﬁtting the model", "keep reﬁtting the model"),
        ("report the fitted effect.", "re-\nport the ﬁtted eﬀect."),
        ("re- port the fitted effect.", "re-\nport the ﬁtted eﬀect."),
        ("A well-known case.", "A well-\n  known case."),
        # A dash at a line end is closed up too, whichever dash the quote writes.
        ("observation\u2014that is", "observation\u2014\nthat is"),
        ("observation-that is", "observation\u2014\nthat is"),
    ),
)
def test_a_quote_spelling_out_ligatures_or_joining_a_broken_word_is_recorded_as_the_source_text(
    quote, recorded
) -> None:
    findings = _one_claim_findings([quote], _PDF_PASSAGE)

    assert findings[0].verdict is ClaimVerdict.SUPPORTED
    assert findings[0].exact_quotes == (recorded,)


@pytest.mark.parametrize(
    ("quote", "recorded"),
    (
        ("We avoid refitting the model.", "We avoid reﬁtting the model."),
        ("The bias-variance trade-off", "The bias-\nvariance trade-oﬀ"),
        ("trade-off depends on k.", "trade-oﬀ de-\npends on k."),
        ("trade-off de- pends on k.", "trade-oﬀ de-\npends on k."),
        (
            "The bias-variance trade-off depends on k.",
            "The bias-\nvariance trade-oﬀ de-\npends on k.",
        ),
    ),
)
def test_each_line_end_hyphen_in_one_quote_is_kept_or_dropped_on_its_own(
    quote, recorded
) -> None:
    findings = _one_claim_findings([quote], _HYPHENATED_PDF_PASSAGE)

    assert findings[0].verdict is ClaimVerdict.SUPPORTED
    assert findings[0].exact_quotes == (recorded,)


# PDF import puts a page marker between pages, which can fall inside a
# sentence, and a text layer may put an italic word on its own line, ahead of
# the comma after it. A model copying a quote leaves both out.
_PAGED_PASSAGE = (
    "She kept going for\n\n--- Page 5 ---\n\nseveral years. The old word\n"
    "foo\n,\twhich means\nbar\n."
)


@pytest.mark.parametrize(
    ("quote", "recorded"),
    (
        (
            "She kept going for several years.",
            "She kept going for\n\n--- Page 5 ---\n\nseveral years.",
        ),
        ("for --- Page 5 --- several", "for\n\n--- Page 5 ---\n\nseveral"),
        (
            "The old word foo, which means bar.",
            "The old word\nfoo\n,\twhich means\nbar\n.",
        ),
        ("foo , which", "foo\n,\twhich"),
    ),
)
def test_a_quote_leaving_out_a_page_marker_or_a_space_before_punctuation_is_recorded_as_the_source_text(
    quote, recorded
) -> None:
    findings = _one_claim_findings([quote], _PAGED_PASSAGE)

    assert findings[0].verdict is ClaimVerdict.SUPPORTED
    assert findings[0].exact_quotes == (recorded,)


@pytest.mark.parametrize(
    "quote",
    (
        "keep refiting the model",
        "An email.",
        # Half of a ligature is not its letter: "the f" does not quote "the ﬁ".
        "the f",
    ),
)
def test_a_quote_of_a_pdf_passage_differing_by_any_other_character_is_still_rejected(
    quote,
) -> None:
    with pytest.raises(VerificationResponseError, match="quote not in evidence"):
        _one_claim_findings([quote], _PDF_PASSAGE)


@pytest.mark.parametrize(
    "quote",
    (
        "She kept going for 5 several years.",
        "The old wordfoo, which",
    ),
)
def test_a_quote_of_a_paged_passage_differing_by_any_other_character_is_still_rejected(
    quote,
) -> None:
    with pytest.raises(VerificationResponseError, match="quote not in evidence"):
        _one_claim_findings([quote], _PAGED_PASSAGE)


@pytest.mark.parametrize(
    "quote",
    (
        "We avoid fitting the model.",
        "trade-off de-pends on-k.",
        "We avoid re-fitting the model.",
        "We avoid ref",
        "Its cost is 1/2 of that",
        "or 102 units.",
    ),
)
def test_folding_does_not_accept_a_changed_word_half_a_ligature_or_a_superscript_digit(quote) -> None:
    with pytest.raises(VerificationResponseError, match="quote not in evidence"):
        _one_claim_findings([quote], _HYPHENATED_PDF_PASSAGE)


# A PDF text layer writes a hat as a spacing circumflex before or after its
# letter, and a lunate epsilon.
_MATH_PASSAGE = "We set \u02c6\u03b1 = \u03b2\u02c60 + \u03f5, so \u03c32\nX + y\u02c6 is small and \u02c6y rises."


@pytest.mark.parametrize(
    ("quote", "recorded"),
    (
        ("We set \u03b1\u0302 = \u03b2\u02c60", "We set \u02c6\u03b1 = \u03b2\u02c60"),
        ("\u03b1\u0302 = \u03b2\u03020 + \u03b5,", "\u02c6\u03b1 = \u03b2\u02c60 + \u03f5,"),
        ("\u03c32 X + \u0177 is", "\u03c32\nX + y\u02c6 is"),
        ("and \u0177 rises.", "and \u02c6y rises."),
        ("so \u03c32 X", "so \u03c32\nX"),
    ),
)
def test_a_quote_writing_math_in_another_unicode_form_is_recorded_as_the_source_text(
    quote, recorded
) -> None:
    findings = _one_claim_findings([quote], _MATH_PASSAGE)

    assert findings[0].verdict is ClaimVerdict.SUPPORTED
    assert findings[0].exact_quotes == (recorded,)


@pytest.mark.parametrize(
    "quote",
    (
        # A letter without its hat, or a hat on another letter.
        "We set \u03b1 = \u03b2\u02c60",
        "We set \u03b1\u0302 = \u03b20",
        "We set \u03b1\u0302 = \u03b2\u02c61",
        "\u03b2\u02c60 + \u03b6,",
        "is small and y rises.",
        # Closing a line break up needs a digit beside it.
        "so \u03c32X+",
        "\u03c3 2X",
        # A space the source does not have.
        "\u03b2\u02c6 0",
    ),
)
def test_math_forms_do_not_accept_another_letter_a_missing_hat_or_a_new_space(quote) -> None:
    with pytest.raises(VerificationResponseError, match="quote not in evidence"):
        _one_claim_findings([quote], _MATH_PASSAGE)


# A PDF text layer that lost the space beside each italic word and symbol, and
# one that spells a not-equal sign, mu and an asterisk in its own way.
_SPACELESS_PASSAGE = (
    "One option usesn-gram counts, which growk times. The errors for\u02c6\u03b20 and\n"
    "\u02c6\u03b21 come from n = 3 00 pairs in Z\u22171, where I(y \u0338=\u02c6y) and "
    "\u02c6\u00b5 =0.4213. We ob-\nservek groups."
)


@pytest.mark.parametrize(
    ("quote", "recorded"),
    (
        ("One option uses n-gram counts, which grow k times.", "One option usesn-gram counts, which growk times."),
        ("errors for \u03b2\u03020 and \u03b2\u03021 come", "errors for\u02c6\u03b20 and\n\u02c6\u03b21 come"),
        ("pairs in Z*1, where", "pairs in Z\u22171, where"),
        ("I(y \u2260 y\u0302)", "I(y \u0338=\u02c6y)"),
        ("\u03bc\u0302 = 0.4213", "\u02c6\u00b5 =0.4213"),
        ("We observe k groups", "We ob-\nservek groups"),
        # A stray space inside a word still copies the source's own letters.
        ("One op tion uses", "One option uses"),
    ),
)
def test_a_quote_that_restores_a_lost_space_is_recorded_as_the_source_text(quote, recorded) -> None:
    findings = _one_claim_findings([quote], _SPACELESS_PASSAGE)

    assert findings[0].verdict is ClaimVerdict.SUPPORTED
    assert findings[0].exact_quotes == (recorded,)


@pytest.mark.parametrize(
    "quote",
    (
        # Another word, a word left out, or a word added.
        "One option uses m-gram counts",
        "One option n-gram counts",
        "One option uses the n-gram counts",
        # Another number, or digits that the source keeps apart.
        "n = 300 pairs",
        "\u03bc\u0302 = 0.4231",
        # A symbol without its hat, or an equals sign for a not-equal sign.
        "errors for \u03b20 and",
        "I(y = y\u0302)",
    ),
)
def test_ignoring_spaces_does_not_accept_other_text(quote) -> None:
    with pytest.raises(VerificationResponseError, match="quote not in evidence"):
        _one_claim_findings([quote], _SPACELESS_PASSAGE)


@pytest.mark.parametrize("passage", ("xy\u0302\u03b2 = 1", "x\u0177\u03b2 = 1"))
def test_a_hat_joined_to_its_letter_does_not_move_to_the_next_letter(passage) -> None:
    with pytest.raises(VerificationResponseError, match="quote not in evidence"):
        _one_claim_findings(["xy\u03b2\u0302 = 1"], passage)


def test_two_quotes_of_the_same_source_text_count_once() -> None:
    findings = _one_claim_findings(
        ['it didn\'t bend.', "it didn\u2019t\n\nbend."], _PASSAGE
    )

    assert findings[0].exact_quotes == ("it didn\u2019t\n\nbend.",)


@pytest.mark.parametrize(
    ("quote", "passage"),
    (
        ("Sales rose to 1245 stores.", "Sales rose to 12\n45 stores."),
        ("rate was 3.5 percent", "the rate was 3.\n5 percent"),
        ("total 1245", "total 12\n--- Page 3 ---\n45"),
        ("total 1245", "total 12 45"),
    ),
)
def test_a_line_break_between_numbers_is_not_closed_into_a_new_number(quote, passage) -> None:
    with pytest.raises(VerificationResponseError, match="quote not in evidence"):
        _one_claim_findings([quote], passage)


@pytest.mark.parametrize(
    ("quote", "passage"),
    (
        (
            "Revenue did not grow in 2020.",
            "Revenue did not grow in\n--- Page 3 ---\n2019 but it did grow in\n2020.",
        ),
        (
            "The fee is waived for members.",
            "The fee is\n--- Page 9 ---\nnot charged to anyone under 18\nwaived for members.",
        ),
    ),
)
def test_a_line_after_a_page_marker_is_never_left_out_of_a_quote(quote, passage) -> None:
    with pytest.raises(VerificationResponseError, match="quote not in evidence"):
        _one_claim_findings([quote], passage)


@pytest.mark.parametrize(
    ("quote", "passage"),
    (
        # A plain space next to a digit is not a line break and stays.
        ("the variance σ2X grows", "the variance σ2 X grows"),
        # A hat after a letter belongs to that letter, not to the next one.
        ("xβ̂ = 1", "xˆβ = 1"),
    ),
)
def test_math_forms_do_not_close_a_space_or_move_a_hat_off_its_letter(quote, passage) -> None:
    with pytest.raises(VerificationResponseError, match="quote not in evidence"):
        _one_claim_findings([quote], passage)


@pytest.mark.parametrize(
    ("quote", "passage"),
    (
        # A letter without its hat at the end of a quote.
        ("x = \u03b1", "x = \u02c6\u03b1 and"),
        ("is \u03b1", "is \u02c6\u03b1"),
        ("the \u03b1", "the \u02c6\u03b1"),
        # A line break is never closed into a new token.
        ("rose by 5m", "rose by 5\nm. Smith"),
        ("in 2019a", "in 2019\na study"),
        ("Table 3b", "Table 3\nb shows"),
        ("costs 10x", "costs 10\nx"),
    ),
)
def test_a_dropped_hat_or_a_closed_line_break_is_not_in_evidence(quote, passage) -> None:
    with pytest.raises(VerificationResponseError, match="quote not in evidence"):
        _one_claim_findings([quote], passage)


@pytest.mark.parametrize(
    ("quote", "passage"),
    (
        ("so y", "so y\u02c6 = 1"),
        ("the \u03b8", "the \u03b8\u02c6 is"),
        ("\u03b8", "\u03b8\u02c6"),
        ("y and z", "y\u02c6 and z"),
        ("\u02c6", "so y\u02c6 = 1"),
    ),
)
def test_a_letter_without_its_hat_or_a_bare_hat_is_not_in_evidence(quote, passage) -> None:
    with pytest.raises(VerificationResponseError, match="quote not in evidence"):
        _one_claim_findings([quote], passage)


def test_verification_cache_key_is_raised_for_quote_forms():
    # Whole verification results are cached by this key. Results cached before
    # the quote forms from #241 must not be reused.
    import inspect
    import re

    import summarizer.verification as verification_module

    versions = re.findall(r'prompt_version="verification/(\d+)"', inspect.getsource(verification_module))
    assert versions and min(int(v) for v in versions) >= 19

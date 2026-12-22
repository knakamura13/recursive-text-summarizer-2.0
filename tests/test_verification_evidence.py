import pytest

from summarizer.grounding import SourcePassage
from summarizer.tokenization import ConservativeUtf8TokenCounter
from summarizer.verification import (
    Claim,
    SourceLexicalIndex,
    VerificationConfig,
    VerificationRuntime,
    build_source_lexical_index,
    pack_work_items,
    required_segment_ids,
    select_claim_evidence,
)


class Provider:
    def generate(self, request):  # pragma: no cover - protocol fixture
        raise AssertionError("not called")


def claim(anchor: str = "Alpha café growth") -> Claim:
    return Claim(
        claim_id="V01C000001",
        span_id="V01S000001",
        ordinal=1,
        anchor=anchor,
        is_fallback=True,
    )


def test_evidence_ranking_uses_overlap_then_source_order() -> None:
    source = {
        "S000001": "Unrelated introduction.",
        "S000002": "The ALPHA café reported growth.",
        "S000003": "Alpha growth continued at the café.",
    }

    index = build_source_lexical_index(
        provenance_ids=("S000001", "S000003", "S000002"), source=source
    )
    bundle = select_claim_evidence(
        claim(),
        span_text=claim().anchor,
        source_index=index,
        counter=ConservativeUtf8TokenCounter(),
        max_tokens=1000,
    )

    assert [passage.segment_id for passage in bundle.passages] == [
        "S000003",
        "S000002",
        "S000001",
    ]
    assert bundle.selection.selected_ids == ("S000003", "S000002", "S000001")
    assert bundle.selection.examined_ids == bundle.selection.selected_ids
    assert bundle.selection.omitted_ids == ()
    assert bundle.selection.retrieval_complete


def test_evidence_selection_packs_only_complete_passages_and_records_omissions() -> None:
    source = {
        "S000001": "Alpha evidence.",
        "S000002": "Alpha " + "large " * 30,
        "S000003": "Other.",
    }

    index = build_source_lexical_index(
        provenance_ids=("S000001", "S000002", "S000003"), source=source
    )
    bundle = select_claim_evidence(
        claim("Alpha"),
        span_text=claim("Alpha").anchor,
        source_index=index,
        counter=ConservativeUtf8TokenCounter(),
        max_tokens=70,
    )

    assert bundle.selection.selected_ids == ("S000001",)
    assert bundle.selection.examined_ids == ("S000001",)
    assert bundle.selection.omitted_ids == ("S000002", "S000003")
    assert not bundle.selection.retrieval_complete
    assert bundle.passages == (SourcePassage("S000001", "Alpha evidence."),)


def test_evidence_selection_deduplicates_provenance_but_preserves_distinct_ids() -> None:
    source = {"S000001": "Same text.", "S000002": "Same text."}

    index = build_source_lexical_index(
        provenance_ids=("S000001", "S000001", "S000002"), source=source
    )
    bundle = select_claim_evidence(
        claim("Same"),
        span_text=claim("Same").anchor,
        source_index=index,
        counter=ConservativeUtf8TokenCounter(),
        max_tokens=1000,
    )

    assert bundle.selection.selected_ids == ("S000001", "S000002")


def test_evidence_selection_rejects_unknown_or_unfittable_provenance() -> None:
    with pytest.raises(ValueError, match="missing"):
        build_source_lexical_index(
            provenance_ids=("S999999",),
            source={},
        )

    index = build_source_lexical_index(
        provenance_ids=("S000001",), source={"S000001": "too large"}
    )
    with pytest.raises(ValueError, match="cannot hold"):
        select_claim_evidence(
            claim(),
            span_text=claim().anchor,
            source_index=index,
            counter=ConservativeUtf8TokenCounter(),
            max_tokens=1,
        )


def test_index_normalizes_composed_and_decomposed_unicode_before_ranking() -> None:
    index = build_source_lexical_index(
        provenance_ids=("S000001", "S000002"),
        source={
            "S000001": "café unrelated",
            "S000002": "cafe\u0301 growth",
        },
    )

    bundle = select_claim_evidence(
        claim("café growth"),
        span_text=claim("café growth").anchor,
        source_index=index,
        counter=ConservativeUtf8TokenCounter(),
        max_tokens=53,
    )

    assert bundle.selection.selected_ids == ("S000002",)


def test_index_is_immutable_and_reused_for_multiple_claims() -> None:
    index = build_source_lexical_index(
        provenance_ids=("S000001",), source={"S000001": "Alpha evidence."}
    )

    assert isinstance(index, SourceLexicalIndex)
    assert index.entries[0].terms == frozenset({"alpha", "evidence"})
    first = select_claim_evidence(
        claim("Alpha"),
        span_text=claim("Alpha").anchor,
        source_index=index,
        counter=ConservativeUtf8TokenCounter(),
        max_tokens=1000,
    )
    second = select_claim_evidence(
        claim("evidence"),
        span_text=claim("evidence").anchor,
        source_index=index,
        counter=ConservativeUtf8TokenCounter(),
        max_tokens=1000,
    )

    assert first.passages == second.passages
    assert first.selection.retrieval_method == "lexical-overlap-required/5"


def runtime(*, context_window_tokens: int = 100) -> VerificationRuntime:
    return VerificationRuntime(
        provider=Provider(),
        counter=ConservativeUtf8TokenCounter(),
        model="model",
        timeout_seconds=30,
        context_window_tokens=context_window_tokens,
    )


def render(items: tuple[str, ...]) -> str:
    return "header:" + ",".join(items)


def test_work_item_packing_is_stable_complete_and_nonduplicating() -> None:
    config = VerificationConfig(
        request_tokens=12,
        output_reserve_tokens=4,
        safety_margin_tokens=2,
    )

    batches = pack_work_items(
        ("aa", "bb", "cc"),
        render_request=render,
        runtime=runtime(),
        config=config,
    )

    assert batches == (("aa", "bb"), ("cc",))
    assert tuple(item for batch in batches for item in batch) == ("aa", "bb", "cc")


def test_work_item_packing_obeys_context_capacity_below_request_budget() -> None:
    config = VerificationConfig(
        request_tokens=100,
        output_reserve_tokens=5,
        safety_margin_tokens=5,
    )

    batches = pack_work_items(
        ("aaa", "bbb"),
        render_request=render,
        runtime=runtime(context_window_tokens=20),
        config=config,
    )

    assert batches == (("aaa",), ("bbb",))


def test_work_item_packing_counts_complete_structured_requests() -> None:
    config = VerificationConfig(
        request_tokens=100,
        output_reserve_tokens=4,
        safety_margin_tokens=2,
    )

    def structured(items: tuple[str, ...]) -> str:
        return '{"instructions":"verify","schema":{"type":"object"},"data":[' + ",".join(items) + "]}"

    batches = pack_work_items(
        ('"decomposition"', '"classification"', '"repair"'),
        render_request=structured,
        runtime=runtime(),
        config=config,
    )

    assert batches == (("\"decomposition\"", "\"classification\""), ("\"repair\"",))


def test_evidence_selection_records_exact_serialized_token_cost() -> None:
    counter = ConservativeUtf8TokenCounter()
    index = build_source_lexical_index(
        provenance_ids=("S000001",), source={"S000001": "Alpha evidence."}
    )

    bundle = select_claim_evidence(
        claim("Alpha"),
        span_text="Alpha",
        source_index=index,
        counter=counter,
        max_tokens=1000,
    )

    assert bundle.selection.token_cost == counter.count(
        '{"segment_id":"S000001","text":"Alpha evidence."}'
    )


def test_evidence_packs_low_overlap_segment_when_claim_number_is_present() -> None:
    source = {
        "S000001": "Unrelated introductory material about the region.",
        "S000002": "The party included 16 skiers and snowboarders on the slope.",
    }
    index = build_source_lexical_index(
        provenance_ids=("S000001", "S000002"), source=source
    )
    bundle = select_claim_evidence(
        claim("The incident involved 16 skiers and snowboarders"),
        span_text=claim("The incident involved 16 skiers and snowboarders").anchor,
        source_index=index,
        counter=ConservativeUtf8TokenCounter(),
        max_tokens=250,
    )
    assert "S000002" in bundle.selection.selected_ids


def test_required_segments_ignore_bare_single_digits() -> None:
    source = {
        "S000001": "Chapter 4 discusses unrelated zoning.",
        "S000002": "The only contested seat is for Ward 4.",
    }
    index = build_source_lexical_index(
        provenance_ids=("S000001", "S000002"), source=source
    )
    claim_text = "only the Ward 4 position is contested"
    required = required_segment_ids(claim(claim_text), index)
    assert "S000002" in required
    assert "S000001" not in required


@pytest.mark.parametrize(
    ("claim_text", "wanted"),
    [
        ("Section 7.4.2 covers the first approach", {"S000002"}),
        ("Section 7.4 holds the lab", {"S000002"}),
        ("the estimate is about 18.46", {"S000003"}),
        ("the area is 1,200 acres", {"S000004"}),
    ],
)
def test_a_number_with_points_requires_the_segment_that_holds_it_whole(
    claim_text: str, wanted: set[str]
) -> None:
    source = {
        "S000001": "Section 7, part 4, has 2 approaches. In 18 of 46 tries it held.",
        "S000002": "7.4.2 The First Approach\n\nWe split the data.",
        "S000003": "The error is approximately 18.46.",
        "S000004": "The park covers 1,200 acres.",
    }
    index = build_source_lexical_index(provenance_ids=tuple(source), source=source)

    assert required_segment_ids(claim(claim_text), index) == wanted


def test_evidence_for_a_section_number_starts_with_that_section() -> None:
    source = {
        "S000001": "The section on approach 7 has 4 parts and 2 covers the first approach.",
        "S000002": "7.4.2 Holdout\n\nWe split the data.",
    }
    bundle = select_claim_evidence(
        claim("Section 7.4.2 covers the first approach"),
        span_text="Section 7.4.2 covers the first approach.",
        source_index=build_source_lexical_index(provenance_ids=tuple(source), source=source),
        counter=ConservativeUtf8TokenCounter(),
        max_tokens=1000,
    )

    assert bundle.selection.selected_ids[0] == "S000002"


def test_work_item_packing_rejects_one_oversized_item_before_provider_use() -> None:
    config = VerificationConfig(
        request_tokens=8,
        output_reserve_tokens=4,
        safety_margin_tokens=2,
    )

    with pytest.raises(ValueError, match="single work item"):
        pack_work_items(
            ("oversized",),
            render_request=render,
            runtime=runtime(),
            config=config,
        )

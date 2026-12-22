"""Each leaf and merge is asked for its share of the target length.

A record's summary used to be 50 to 200 words whatever its source held, so a
long target was missed before the final editor saw the text.
"""

import re

import pytest

from summarizer.budget import ContextWindow, RequestLimits
from summarizer.config import AppConfig, StrategyConfig
from summarizer.editorial import SectionScope, build_editorial_request
from summarizer.hierarchy import build_hierarchy
from summarizer.ingestion import ingest_text
from summarizer.leaf import build_leaf_request, summarize_segments, summary_word_goal
from summarizer.pipeline import PipelineConfig, run_pipeline
from summarizer.segmentation import SegmentationConfig
from summarizer.summaries import SummaryNode
from tests.test_leaf_output_split import (
    DOCUMENT,
    PARAGRAPHS,
    OverflowingProvider,
    _one_segment,
)
from tests.test_pipeline import CharacterCounter, GroundedPipelineProvider

_GOAL = re.compile(r"Give the summary about (\d+) words")


def _goal(instructions: str) -> int | None:
    found = _GOAL.search(instructions)
    return int(found[1]) if found else None


@pytest.mark.parametrize(
    ("source_words", "ratio", "allowance", "expected"),
    [
        (5_000, 0.25, 8_192, 1_250),
        (5_000, 0.25, None, 1_250),
        # A record also holds content units, so the summary gets a share.
        (20_000, 0.25, 8_192, 1_638),
        # A sentence needs more words than a short passage's own share.
        (100, 0.1, 8_192, 40),
        (12, 0.1, 8_192, 12),
        (5_000, None, 8_192, None),
    ],
)
def test_the_goal_is_the_share_of_the_source_that_the_answer_can_hold(
    source_words: int, ratio: float | None, allowance: int | None, expected: int | None
) -> None:
    assert summary_word_goal(source_words, ratio, allowance) == expected


def test_a_leaf_request_without_a_ratio_states_no_length() -> None:
    (segment,) = _one_segment()

    request = build_leaf_request(segment, model="m", timeout_seconds=30)

    assert _goal(request.instructions) is None


def test_each_half_of_a_split_leaf_is_asked_for_its_own_share() -> None:
    provider = OverflowingProvider(limit=len(DOCUMENT) - 1)

    summarize_segments(
        _one_segment(), provider, model="m", timeout_seconds=30, summary_ratio=1.0
    )

    words = [len(paragraph.split()) for paragraph in PARAGRAPHS]
    assert [_goal(request.instructions) for request in provider.requests] == [
        sum(words),
        sum(words[:2]),
        sum(words[2:]),
    ]


def _leaf(segment_id: str) -> SummaryNode:
    return SummaryNode.model_validate(
        {
            "summary": f"Part {segment_id}.",
            "content_units": [],
            "entities": [],
            "qualifications": [],
            "contradictions": [],
            "quotations": [],
            "provenance": [segment_id],
            "level": 0,
        }
    )


def test_a_merge_is_asked_for_its_share_of_the_source_it_covers() -> None:
    provider = GroundedPipelineProvider()
    texts = {f"S00000{n}": f"word{n} " * 200 for n in (1, 2, 3, 4)}
    counter = CharacterCounter()

    build_hierarchy(
        [_leaf(segment_id) for segment_id in texts],
        provider,
        counter,
        source_id="a" * 64,
        covered=[(segment_id,) for segment_id in texts],
        attributable=texts,
        limits=RequestLimits(
            window=ContextWindow(tokens=100_000, assumed=False),
            config=StrategyConfig(context_window=100_000, max_output_tokens=4_000),
            counter=counter,
            correction_headroom=0,
        ),
        model="m",
        timeout_seconds=30,
        max_merge_children=2,
        summary_ratio=0.5,
    )

    goals = {
        request.audit_work_id: _goal(request.instructions) for request in provider.requests
    }
    assert goals == {"L1N0001": 200, "L1N0002": 200, "L2N0001": 400}


@pytest.mark.parametrize("strategy", ("direct", "hierarchical"))
def test_the_pipeline_derives_every_goal_from_its_target(strategy: str) -> None:
    provider = GroundedPipelineProvider()

    run_pipeline(
        ingest_text("alpha beta gamma delta. " * 200),
        provider,
        CharacterCounter(),
        app=AppConfig(model="gpt-4o-mini", timeout_seconds=30),
        strategy=StrategyConfig(
            strategy=strategy, context_window=100_000, max_output_tokens=4_000
        ),
        config=PipelineConfig(
            target_words=200, segmentation=SegmentationConfig(max_tokens=2_500)
        ),
    )

    goals = {
        request.operation_id: _goal(request.instructions)
        for request in provider.requests
        if _goal(request.instructions) is not None
    }
    if strategy == "direct":
        assert goals == {"D000001": 200}
    else:
        assert goals.pop("merge-L1") == 200
        assert len(goals) == 2
        assert sum(goals.values()) == pytest.approx(200, abs=2)


@pytest.mark.parametrize("section", (None, SectionScope(section_id="s1", heading="Methods")))
@pytest.mark.parametrize(("words", "short"), ((89, True), (90, False), (150, False)))
def test_the_editor_is_told_when_the_record_is_short_of_the_target(
    section: SectionScope | None, words: int, short: bool
) -> None:
    record = _leaf("S000001").model_copy(update={"summary": "word " * words})

    instructions = " ".join(
        build_editorial_request(
            record,
            source_id="a" * 64,
            model="m",
            timeout_seconds=30,
            target_words=100,
            section=section,
        ).instructions.split()
    )

    assert ("already near the intended length of about 100 words" in instructions) is not short
    assert (
        f"it has {words} words, short of the intended length of about 100 words"
        in instructions
    ) is short
    assert "Do not drop a number, date, or count" in instructions

"""A merge answer cut off at the output limit merges its children in two halves.

A merge answer tends to restate its children, so a long group can need more
output than the allowance holds, even when the prompt states a word limit.
Re-asking the same request repeats the cut.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

from summarizer.budget import ContextWindow, RequestLimits
from summarizer.cache import CacheStore
from summarizer.checkpoint import CheckpointStore, RunPlan
from summarizer.config import StrategyConfig
from summarizer.grounding import GroundingPolicy
from summarizer.hierarchy import build_hierarchy
from summarizer.providers.base import GenerationRequest, GenerationResult, OutputLimitError
from summarizer.runtime.observers import ItemFailedError, PipelineStopped, RuntimeObserver
from summarizer.segmentation import CacheCoordinator
from summarizer.summaries import SummaryNode

SOURCE_ID = "a" * 64
_CHILD = re.compile(r"Summary of part (\d+)\.")


@dataclass(frozen=True)
class CharacterCounter:
    identity: str = "test:characters"
    exact: bool = True
    monotonic: bool = True

    def count(self, text: str) -> int:
        return len(text)


class CuttingProvider:
    """Stops at the output limit while a merge holds more than `max_children`.

    Otherwise it answers with a record naming the children it was given and
    citing their segments, so each answer shows which half it covered.
    """

    def __init__(self, max_children: int) -> None:
        self.max_children = max_children
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)
        parts = [int(number) for number in _CHILD.findall(request.input_text)]
        if len(parts) > self.max_children:
            raise OutputLimitError(
                "fake stopped at the configured output token limit of 1; "
                "the response is incomplete"
            )
        level = int((request.operation_id or "merge-L1").rsplit("L", 1)[1])
        body = {
            "summary": "Merged " + ", ".join(str(part) for part in parts) + ".",
            "content_units": [],
            "entities": ["archive"],
            "qualifications": [],
            "contradictions": [],
            "quotations": [],
            "provenance": [f"S{part:06d}" for part in parts],
            "level": level,
        }
        return GenerationResult(text=json.dumps(body), provider="fake", model=request.model)


def _children(request: GenerationRequest) -> list[int]:
    return [int(number) for number in _CHILD.findall(request.input_text)]


def _leaves(count: int) -> list[SummaryNode]:
    return [
        SummaryNode.model_validate(
            {
                "summary": f"Summary of part {index}.",
                "content_units": [],
                "entities": [],
                "qualifications": [],
                "contradictions": [],
                "quotations": [],
                "provenance": [f"S{index:06d}"],
                "level": 0,
            }
        )
        for index in range(1, count + 1)
    ]


def _build(
    count: int,
    provider: CuttingProvider,
    coordinator: CacheCoordinator | None = None,
    observer: RuntimeObserver | None = None,
):
    return build_hierarchy(
        _leaves(count),
        provider,
        CharacterCounter(),
        source_id=SOURCE_ID,
        covered=[(f"S{index:06d}",) for index in range(1, count + 1)],
        attributable={
            f"S{index:06d}": f"Part {index} said something." for index in range(1, count + 1)
        },
        limits=RequestLimits(
            window=ContextWindow(tokens=100_001, assumed=False),
            config=StrategyConfig(
                max_output_tokens=1, safety_margin_tokens=0, safety_margin_fraction=0
            ),
            counter=CharacterCounter(),
            correction_headroom=0,
        ),
        model="m",
        timeout_seconds=30,
        max_merge_children=None,
        grounding_policy=GroundingPolicy(max_tokens=1_000),
        coordinator=coordinator,
        observer=observer,
    )


def test_a_merge_cut_off_at_the_output_limit_merges_its_children_in_two_halves() -> None:
    provider = CuttingProvider(max_children=2)

    root, _, report = _build(4, provider)

    assert [_children(request) for request in provider.requests] == [
        [1, 2, 3, 4],
        [1, 2],
        [3, 4],
    ]
    assert root.node_id == "L1N0001"
    assert root.children == ("L0N0001", "L0N0002", "L0N0003", "L0N0004")
    assert root.summary.summary == "Merged 1, 2. Merged 3, 4."
    assert root.summary.provenance == ("S000001", "S000002", "S000003", "S000004")
    assert root.summary.entities == ("archive",)
    assert report.provider_calls == 3


def test_a_cut_off_merge_is_not_reasked() -> None:
    provider = CuttingProvider(max_children=2)

    _build(4, provider)

    assert not any("previous response" in request.instructions for request in provider.requests)


def test_each_half_keeps_the_group_sources_and_output_limit() -> None:
    provider = CuttingProvider(max_children=2)

    _build(4, provider)

    for request in provider.requests:
        assert all(f"Part {index} said something." in request.input_text for index in range(1, 5))
    assert {request.max_output_tokens for request in provider.requests} == {
        provider.requests[0].max_output_tokens
    }
    assert {request.audit_work_id for request in provider.requests} == {"L1N0001"}


def test_a_half_that_is_still_cut_off_is_split_again() -> None:
    provider = CuttingProvider(max_children=1)

    root, _, _ = _build(3, provider)

    assert [_children(request) for request in provider.requests] == [
        [1, 2, 3],
        [1],
        [2, 3],
        [2],
        [3],
    ]
    assert root.summary.summary == "Merged 1. Merged 2. Merged 3."


def test_a_stop_requested_during_a_cut_off_merge_merges_no_half() -> None:
    provider = CuttingProvider(max_children=2)

    with pytest.raises(PipelineStopped):
        _build(4, provider, observer=RuntimeObserver(should_stop=lambda: bool(provider.requests)))

    assert [_children(request) for request in provider.requests] == [[1, 2, 3, 4]]


def test_a_single_child_cut_off_fails_the_merge_as_before() -> None:
    provider = CuttingProvider(max_children=0)

    with pytest.raises(ItemFailedError) as error:
        _build(2, provider)

    assert error.value.work_id == "L1N0001"
    assert "output token limit" in str(error.value)


def test_a_joined_merge_is_cached_and_reused_on_resume(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    checkpoint_store = CheckpointStore(cache_root)
    plan = RunPlan(
        run_id="merge-split-resume",
        descriptor_sha256=hashlib.sha256(b"merge split plan").hexdigest(),
        source_sha256=SOURCE_ID,
        work_ids=("S000001", "S000002", "S000003", "S000004"),
    )

    def coordinator(session) -> CacheCoordinator:
        return CacheCoordinator(
            store=CacheStore(cache_root),
            source_id=SOURCE_ID,
            provider="openai",
            model="m",
            ollama_host="",
            counter_identity="test:characters",
            counter_exact=True,
            context_window_tokens=100_000,
            behavior={},
            session=session,
            max_in_flight=2,
        )

    with checkpoint_store.open(plan, resume=False) as session:
        first, _, _ = _build(4, CuttingProvider(max_children=2), coordinator(session))

    resumed = CuttingProvider(max_children=2)
    with checkpoint_store.open(plan, resume=True) as session:
        again, _, _ = _build(4, resumed, coordinator(session))

    assert resumed.requests == []
    assert again.summary == first.summary

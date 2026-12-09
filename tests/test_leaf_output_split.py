"""An extraction answer cut off at the output limit splits its source in two.

The answer lists the facts of its source, so a dense source can need more
output than the allowance holds. Re-asking the same request repeats the cut.
"""

import json

import pytest

from summarizer.direct import DOCUMENT_SEGMENT_ID, summarize_direct
from summarizer.ingestion import ingest_text
from summarizer.leaf import summarize_segments
from summarizer.providers.base import GenerationRequest, GenerationResult, OutputLimitError
from summarizer.runtime.observers import ItemFailedError, PipelineStopped, RuntimeObserver
from summarizer.segmentation import SegmentationConfig, segment_document
from summarizer.tokenization import ConservativeUtf8TokenCounter

PARAGRAPHS = [
    "The archive moved to the north building in March of that year.",
    "The index was rebuilt afterwards by a team of four archivists.",
    "Staffing was unchanged, and the reading room reopened in May.",
    "Visitors rose by a third once the new catalogue was online.",
]
DOCUMENT = "\n\n".join(PARAGRAPHS)


def _body(request: GenerationRequest) -> str:
    """Return the fenced source of a leaf request."""
    return request.input_text.split("\n", 1)[1].rsplit("\n", 1)[0]


class OverflowingProvider:
    """Stops at the output limit while a request's source is longer than `limit`.

    Otherwise it answers with one content unit that quotes the start of the
    source it was given, so each answer shows which part it covered.
    """

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)
        body = _body(request)
        if len(body) > self.limit:
            raise OutputLimitError(
                "fake stopped at the configured output token limit of 10; "
                "the response is incomplete"
            )
        segment_id = request.operation_id or ""
        quote = body.strip()[:30]
        payload = {
            "summary": f"Covers {quote}.",
            "content_units": [
                {
                    "text": f"Covers {quote}.",
                    "kind": "fact",
                    "evidence": [{"segment_id": segment_id, "quote": quote}],
                    "qualification": None,
                    "uncertain": False,
                }
            ],
            "entities": ["archive"],
            "qualifications": [],
            "contradictions": [],
            "quotations": [{"segment_id": segment_id, "quote": quote}],
            "provenance": [segment_id],
            "level": 0,
        }
        return GenerationResult(text=json.dumps(payload), provider="fake", model=request.model)


def _one_segment():
    return segment_document(
        ingest_text(DOCUMENT),
        ConservativeUtf8TokenCounter(),
        SegmentationConfig(max_tokens=10_000),
    )


def _summarize(provider: OverflowingProvider, observer: RuntimeObserver | None = None):
    segments = _one_segment()
    assert len(segments) == 1
    return summarize_segments(
        segments, provider, model="m", timeout_seconds=30, observer=observer
    )


def test_a_leaf_cut_off_at_the_output_limit_is_extracted_in_two_halves() -> None:
    provider = OverflowingProvider(limit=len(DOCUMENT) - 1)

    (node,) = _summarize(provider)

    assert len(provider.requests) == 3
    first, second = (_body(request) for request in provider.requests[1:])
    assert first.strip() == "\n\n".join(PARAGRAPHS[:2])
    assert second.strip() == "\n\n".join(PARAGRAPHS[2:])
    assert node.provenance == ("S000001",)
    assert [unit.text for unit in node.content_units] == [
        f"Covers {PARAGRAPHS[0][:30]}.",
        f"Covers {PARAGRAPHS[2][:30]}.",
    ]
    assert node.entities == ("archive",)
    assert len(node.quotations) == 2


def test_a_cut_off_answer_is_not_reasked() -> None:
    provider = OverflowingProvider(limit=len(DOCUMENT) - 1)

    _summarize(provider)

    assert not any("previous response" in request.instructions for request in provider.requests)
    assert len({request.input_text for request in provider.requests}) == len(provider.requests)


def test_a_half_that_is_still_cut_off_is_split_again() -> None:
    longest = max(len(paragraph) for paragraph in PARAGRAPHS)
    provider = OverflowingProvider(limit=longest + 2)

    (node,) = _summarize(provider)

    covered = [_body(request).strip() for request in provider.requests if len(_body(request)) <= longest + 2]
    assert covered == PARAGRAPHS
    assert len(node.content_units) == 4


def test_a_source_that_cannot_be_split_further_fails_the_leaf_as_before() -> None:
    provider = OverflowingProvider(limit=0)

    with pytest.raises(ItemFailedError) as error:
        _summarize(provider)

    assert error.value.work_id == "L0N0001"
    assert "output token limit" in str(error.value)


def test_a_direct_request_cut_off_at_the_output_limit_splits_like_a_leaf() -> None:
    provider = OverflowingProvider(limit=len(DOCUMENT) - 1)

    node = summarize_direct(
        ingest_text(DOCUMENT),
        provider,
        ConservativeUtf8TokenCounter(),
        model="m",
        timeout_seconds=30,
    )

    assert len(provider.requests) == 3
    assert node.provenance == (DOCUMENT_SEGMENT_ID,)
    assert len(node.content_units) == 2


def test_a_stop_requested_during_a_cut_off_leaf_extracts_no_half() -> None:
    provider = OverflowingProvider(limit=len(DOCUMENT) - 1)

    with pytest.raises(PipelineStopped):
        _summarize(provider, RuntimeObserver(should_stop=lambda: bool(provider.requests)))

    assert len(provider.requests) == 1

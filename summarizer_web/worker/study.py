"""One Attempt of a study summary Run.

The Run directory holds `study-state.json` (the draft and the finished
requests, so Resume does not pay for the draft again), then `summary.txt` (the
summary as Markdown) and `study.json` (a StudySummaryResponse).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from pathlib import Path

from summarizer.ingestion import PAGE_MARKER
from summarizer.providers.base import GenerationRequest, GenerationResult, ModelProvider
from summarizer.runtime.observers import StageEvent, StageName
from summarizer.study import (
    MAX_READING_WORDS,
    PRESETS,
    CheckedSummary,
    Mark,
    StudyEstimate,
    check_summary,
    cost_usd,
    estimate,
    write_summary,
)
from summarizer.study_links import Passage, PassageFinder
from summarizer.study_text import Block, Item, parse_blocks, to_markdown
from summarizer_web.models.api import (
    RunConfig,
    StudyBlock,
    StudyItem,
    StudyListEntry,
    StudyMark,
    StudyPassage,
    StudyRemoved,
    StudySummaryResponse,
)
from summarizer_web.worker.page_pictures import MAX_PICTURES, draw_pages, pages_to_show
from summarizer_web.worker.projections import PageMap

STATE_FILE = "study-state.json"
SUMMARY_FILE = "study.json"
_PAGE_MARKER_LINE = re.compile(rf"\n*{PAGE_MARKER.pattern}\n")


def reading_span(config: RunConfig, text: str) -> tuple[int, int]:
    """The part of the Document the Run reads, as code points."""
    if config.reading_start is None or config.reading_end is None:
        return 0, len(text)
    return config.reading_start, config.reading_end


def _without_page_markers(text: str) -> str:
    return _PAGE_MARKER_LINE.sub("\n", text).strip()


def reading_text(config: RunConfig, text: str) -> str:
    """The chosen part as the model reads it, without the page marker lines of the import."""
    start, end = reading_span(config, text)
    return _without_page_markers(text[start:end])


def reading_problem(config: RunConfig, revision, text: str) -> str | None:
    """Why this part of the Document cannot be read in one request, or None."""
    if reading_span(config, text)[1] > len(text):
        return "The chosen part ends after the end of the Document."
    words = len(reading_text(config, text).split())
    if not words:
        return "The chosen part of the Document has no text."
    if words > MAX_READING_WORDS:
        return (
            f"This is {words:,} words, and one study summary can cover {MAX_READING_WORDS:,}. "
            "Choose a chapter or a range of pages."
        )
    pictures = len(pages_to_show(revision, text, *reading_span(config, text)))
    if pictures > MAX_PICTURES:
        return (
            f"This part has {pictures:,} pages with formulas, figures or scans, and one study "
            f"summary can cover {MAX_PICTURES:,}. Choose a chapter or a range of pages."
        )
    return None


def _write_atomic(path: Path, content: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


class _State:
    """The draft and the finished requests of every Attempt of the Run."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self.draft: str | None = None
        self.calls: list[dict[str, object]] = []
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            draft, calls = stored["draft"], stored["calls"]
        except (OSError, ValueError, KeyError, TypeError):
            return
        if isinstance(draft, str) and isinstance(calls, list):
            self.draft, self.calls = draft, calls

    def save(self) -> None:
        _write_atomic(self._path, json.dumps({"draft": self.draft, "calls": self.calls}))

    def record(self, request: GenerationRequest, result: GenerationResult) -> None:
        self.calls.append(
            {
                "step": request.operation_id,
                "model": result.model,
                "input_tokens": result.input_tokens or 0,
                "output_tokens": result.output_tokens or 0,
            }
        )
        self.save()

    def cost(self) -> float | None:
        """The list price of every finished request, or None if one has no known price."""
        costs = [
            cost_usd(str(call["model"]), int(call["input_tokens"]), int(call["output_tokens"]))
            for call in self.calls
        ]
        if not costs or None in costs:
            return None
        return round(sum(cost or 0 for cost in costs), 4)


def study_estimate(config: RunConfig, revision, text: str) -> StudyEstimate:
    """What the Run would cost and take. `text` is the Document's canonical text."""
    reading = reading_text(config, text)
    pictures = pages_to_show(revision, text, *reading_span(config, text))
    return estimate(config.study_level, len(reading), len(reading.split()), len(pictures))


def run_study(
    run_dir: Path,
    config: RunConfig,
    revision,
    document_title: str,
    provider: ModelProvider,
    on_stage: Callable[[StageEvent], None],
) -> None:
    preset = PRESETS[config.study_level]
    text = Path(revision["canonical_path"]).read_text(encoding="utf-8")
    problem = reading_problem(config, revision, text)
    if problem is not None:
        raise ValueError(problem)
    start, end = reading_span(config, text)
    reading = reading_text(config, text)
    pictures = draw_pages(revision["original_path"], pages_to_show(revision, text, start, end))
    title = ", ".join(dict.fromkeys(part for part in (document_title, config.reading_title) if part))
    state = _State(run_dir / STATE_FILE)

    def ask(request: GenerationRequest) -> GenerationResult:
        result = provider.generate(request)
        state.record(request, result)
        return result

    on_stage(StageEvent(StageName.PREPARING, "completed", detail="study"))
    for stage in (StageName.SEGMENTING, StageName.SUMMARIZING, StageName.MERGING):
        on_stage(StageEvent(stage, "skipped"))

    on_stage(StageEvent(StageName.WRITING, "active"))
    if state.draft is None:
        state.draft = write_summary(
            ask,
            title=title,
            source=reading,
            preset=preset,
            timeout=config.timeout_seconds,
            pictures=list(pictures.values()),
        )
        state.save()
    on_stage(StageEvent(StageName.WRITING, "completed"))

    if preset.checker is None:
        on_stage(StageEvent(StageName.VERIFYING, "skipped"))
        checked = CheckedSummary(parse_blocks(state.draft), {}, [])
    else:
        on_stage(StageEvent(StageName.VERIFYING, "active"))
        checked = check_summary(
            ask,
            title=title,
            source=reading,
            draft=state.draft,
            checker=preset.checker,
            timeout=config.timeout_seconds,
            pictures=list(pictures.values()),
        )
        on_stage(StageEvent(StageName.VERIFYING, "completed"))

    on_stage(StageEvent(StageName.PUBLISHING, "active"))
    pages = PageMap.from_json(revision["page_map_json"])
    # A page without text has no place in the text, but Claude may have read its picture.
    seen = [*(pages.pages_for(start, end) or ()), *pictures]
    passages = PassageFinder(text[start:end]).link(checked.blocks)
    markdown = to_markdown(checked.blocks)
    published = StudySummaryResponse(
        available=True,
        title=config.reading_title or document_title,
        level=config.study_level,
        checked=preset.checker is not None,
        page_start=min(seen, default=None),
        page_end=max(seen, default=None),
        unread_pages=[
            page
            for page in _unread_pages(revision["page_map_json"], start, end)
            if page not in pictures
        ],
        pictured_pages=sorted(pictures),
        reading_words=len(reading.split()),
        word_count=len(markdown.split()),
        blocks=_blocks(checked.blocks, checked.marks, passages, text, start, pages),
        removed=[
            StudyRemoved(text=item.text, mark=_mark(item.mark), correction=item.correction)
            for item in checked.removed
        ],
        models=list(dict.fromkeys(str(call["model"]) for call in state.calls)),
        cost_usd=state.cost(),
    )
    _write_atomic(run_dir / "summary.txt", markdown)
    _write_atomic(run_dir / SUMMARY_FILE, published.model_dump_json())
    on_stage(StageEvent(StageName.PUBLISHING, "completed"))


def _unread_pages(page_map_json: str | None, start: int, end: int) -> list[int]:
    """Pages without text from `start` to `end`, a first or last one included."""
    if not page_map_json:
        return []
    return [
        entry["page"]
        for entry in json.loads(page_map_json)
        if start <= entry["start"] and entry["end"] <= end
        and (entry.get("blank") or entry["start"] == entry["end"])
    ]


def _mark(mark: Mark) -> StudyMark:
    return StudyMark(label=mark.label, reading_says=mark.reading_says)


def _blocks(
    blocks: list[Block],
    marks: dict[int, Mark],
    passages: dict[int, list[Passage]],
    text: str,
    offset: int,
    pages: PageMap,
) -> list[StudyBlock]:
    def passage(found: Passage) -> StudyPassage:
        start, end = found.start + offset, found.end + offset
        first, last = pages.pages_for(start, end) or (None, None)
        return StudyPassage(
            quote=_without_page_markers(text[start:end]),
            start=start,
            end=end,
            page_start=first,
            page_end=last,
        )

    def item(source: Item) -> StudyItem:
        return StudyItem(
            n=source.n,
            text=source.text,
            cells=list(source.cells),
            mark=_mark(marks[source.n]) if source.n in marks else None,
            passages=[passage(found) for found in passages.get(source.n, [])],
        )

    return [
        StudyBlock(
            kind=block.kind,
            level=block.level,
            items=[item(entry) for entry in block.items],
            header=list(block.header),
            entries=[
                StudyListEntry(
                    depth=entry.depth, marker=entry.marker, items=[item(i) for i in entry.items]
                )
                for entry in block.entries
            ],
        )
        for block in blocks
    ]

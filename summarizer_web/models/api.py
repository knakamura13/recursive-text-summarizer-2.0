"""Versioned API request and response models.

Offsets into document text are Python code-point offsets. Timestamps are
ISO 8601 UTC strings.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from summarizer.config import is_model_identity, normalize_openrouter_upstream
from summarizer.study import PRESETS, MarkLabel, StudyLevel


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- Errors and health -------------------------------------------------------


class ErrorResponse(ApiModel):
    code: str
    message: str
    retryable: bool = False
    details: dict[str, Any] | None = None


class Notice(ApiModel):
    """A coded, human-readable message: preflight, import, or summary notes."""

    code: str
    message: str
    severity: Literal["info", "warning", "error"] = "info"
    # The RunConfig field the message is about, so a form can show it at that field.
    field: str | None = None


class HealthResponse(ApiModel):
    status: Literal["ok"] = "ok"


# --- Ollama ------------------------------------------------------------------


class OllamaHealthResponse(ApiModel):
    connected: bool
    message: str
    host: str
    version: str | None = None


class OllamaModel(ApiModel):
    name: str
    size_bytes: int | None = None
    parameter_size: str | None = None
    family: str | None = None
    quantization: str | None = None
    modified_at: str | None = None


class OllamaModelsResponse(ApiModel):
    models: list[OllamaModel]


class LlamaCppHealthResponse(ApiModel):
    """Whether a llama-server answers, what it serves, and its per-slot context."""

    connected: bool
    message: str
    host: str
    models: list[str] = Field(default_factory=list)
    context_length: int | None = None


class AnthropicStatusResponse(ApiModel):
    """Whether the server has a Claude API key. The key itself is never reported."""

    key_set: bool
    message: str


class OpenRouterStatusResponse(ApiModel):
    """Whether the server can reach OpenRouter. The key itself is never reported."""

    key_set: bool
    message: str


# --- Run configuration and settings -----------------------------------------

PipelineStrategyName = Literal["auto", "direct", "hierarchical"]
# `study` writes a study summary with Claude (summarizer/study.py). The others
# are strategies of the pipeline.
StrategyName = Literal["auto", "direct", "hierarchical", "study"]
SelectedStrategy = Literal["direct", "hierarchical", "study"]
# The web app runs Ollama (the default, so stored Runs are unchanged), a
# llama-server (llama.cpp) or OpenRouter. The OpenRouter key is read from the
# server's environment and is never part of a Run configuration, a setting or a
# response.
PipelineProviderChoice = Literal["ollama", "llamacpp", "openrouter"]
# `anthropic` belongs to the study strategy alone, and its key is read the same way.
ProviderChoice = Literal["ollama", "llamacpp", "openrouter", "anthropic"]


class RunConfig(ApiModel):
    """Run configuration. Validated on input; stored configs load with
    `RunConfig.model_construct` so older rows never fail to render."""

    provider: ProviderChoice = "ollama"
    model: str = ""
    # Pin every OpenRouter request to one upstream provider; empty means no pin.
    openrouter_upstream: str = ""
    target_words: int = Field(300, ge=25, le=5000)
    strategy: StrategyName = "auto"
    verify: bool = True
    max_repair_passes: int = Field(1, ge=0, le=5)
    citations: bool = True
    context_window: int | None = Field(None, ge=1024, le=4_194_304)
    max_output_tokens: int = Field(4096, ge=128, le=131_072)
    safety_margin_tokens: int = Field(256, ge=0, le=131_072)
    safety_margin_fraction: float = Field(0.02, ge=0.0, le=0.5)
    chunk_tokens: int | None = Field(None, ge=128)
    overlap_tokens: int = Field(0, ge=0)
    max_merge_children: int | None = Field(None, ge=2, le=64)
    max_concurrency: int = Field(1, ge=1, le=16)
    timeout_seconds: float = Field(600.0, ge=10.0, le=3600.0)
    max_retries: int = Field(5, ge=1, le=20)
    strict_numbers: bool = False
    strict_names: bool = False
    # Summarize by section when the document has headings: each section gets
    # its own verified prose beside the final summary. Costs extra requests.
    preserve_sections: bool = False
    # Study summaries only: the setting, which decides the model, and the part
    # of the Document to read as code points (end exclusive). Null reads it all.
    study_level: StudyLevel = "balanced"
    reading_start: int | None = Field(None, ge=0)
    reading_end: int | None = Field(None, ge=1)
    reading_title: str = Field("", max_length=300)

    @model_validator(mode="after")
    def _study_is_whole(self) -> RunConfig:
        if (self.strategy == "study") != (self.provider == "anthropic"):
            raise ValueError("the study strategy and the anthropic provider need each other")
        if self.strategy == "study":
            self.model = PRESETS[self.study_level].writer
        elif self.reading_start is not None or self.reading_end is not None:
            raise ValueError("only a study summary can read a part of the Document")
        if (self.reading_start is None) != (self.reading_end is None):
            raise ValueError("reading_start and reading_end must be set together")
        if self.reading_start is not None and self.reading_start >= (self.reading_end or 0):
            raise ValueError("reading_start must be before reading_end")
        return self

    @field_validator("openrouter_upstream")
    @classmethod
    def _upstream_is_a_slug(cls, value: str) -> str:
        return normalize_openrouter_upstream(value)

    @model_validator(mode="after")
    def _overlap_below_chunk(self) -> RunConfig:
        if self.chunk_tokens is not None and self.overlap_tokens >= self.chunk_tokens:
            raise ValueError("overlap_tokens must be smaller than chunk_tokens")
        return self

    @model_validator(mode="after")
    def _openrouter_model_is_recordable(self) -> RunConfig:
        if self.provider == "openrouter":
            self.model = self.model.strip()
            if self.model and not is_model_identity(self.model):
                raise ValueError(
                    "model must be an OpenRouter model ID such as vendor/model, with at most "
                    "three path segments and one :variant tag"
                )
        return self

    @model_validator(mode="after")
    def _llamacpp_model_is_recordable(self) -> RunConfig:
        # The audit and the cache keys record the served name, so a name they
        # would refuse is refused here, before any request.
        if self.provider == "llamacpp":
            self.model = self.model.strip()
            if self.model and not is_model_identity(self.model):
                raise ValueError(
                    "model must be the name llama-server serves, as set by its --alias"
                )
        return self

    @model_validator(mode="after")
    def _upstream_needs_openrouter(self) -> RunConfig:
        if self.openrouter_upstream and self.provider != "openrouter":
            raise ValueError("openrouter_upstream is only valid for the openrouter provider")
        return self


class RunConfigPatch(ApiModel):
    """Partial update of the default run configuration; omitted fields keep
    their stored values."""

    provider: PipelineProviderChoice | None = None
    model: str | None = None
    openrouter_upstream: str | None = None
    target_words: int | None = Field(None, ge=25, le=5000)
    strategy: PipelineStrategyName | None = None
    verify: bool | None = None
    max_repair_passes: int | None = Field(None, ge=0, le=5)
    citations: bool | None = None
    context_window: int | None = Field(None, ge=1024, le=4_194_304)
    max_output_tokens: int | None = Field(None, ge=128, le=131_072)
    safety_margin_tokens: int | None = Field(None, ge=0, le=131_072)
    safety_margin_fraction: float | None = Field(None, ge=0.0, le=0.5)
    chunk_tokens: int | None = Field(None, ge=128)
    overlap_tokens: int | None = Field(None, ge=0)
    max_merge_children: int | None = Field(None, ge=2, le=64)
    max_concurrency: int | None = Field(None, ge=1, le=16)
    timeout_seconds: float | None = Field(None, ge=10.0, le=3600.0)
    max_retries: int | None = Field(None, ge=1, le=20)
    strict_numbers: bool | None = None
    strict_names: bool | None = None
    preserve_sections: bool | None = None
    clear: list[Literal["context_window", "chunk_tokens", "max_merge_children"]] = Field(
        default_factory=list,
        description="Nullable fields to reset to null, since null means 'unchanged' here.",
    )


class SettingsResponse(ApiModel):
    ollama_host: str
    llamacpp_host: str
    defaults: RunConfig


class SettingsUpdate(ApiModel):
    ollama_host: str | None = None
    llamacpp_host: str | None = None
    defaults: RunConfigPatch | None = None


# --- Documents ----------------------------------------------------------------

DocumentFormat = Literal[
    "txt", "md", "pdf", "docx", "odt", "rtf", "html", "epub", "srt", "vtt", "png", "jpeg", "tiff"
]
ImportState = Literal["importing", "ready", "failed"]
ImportPhase = Literal["uploading", "queued", "reading", "extracting", "ocr", "finalizing"]

RunState = Literal[
    "queued", "running", "stopping", "stopped", "failed", "interrupted", "completed"
]
# Where a Run was started: the web app, or a command-line run that records itself.
RunOrigin = Literal["web", "cli"]


class ImportProgress(ApiModel):
    phase: ImportPhase
    done: int = 0
    total: int | None = None
    unit: Literal["pages", "bytes"] | None = None
    message: str | None = None


class ImportReport(ApiModel):
    detected_format: DocumentFormat
    encoding: str | None = None
    page_count: int | None = None
    text_layer_pages: int | None = None
    ocr_pages: list[int] = Field(default_factory=list)
    blank_pages: list[int] = Field(default_factory=list)
    char_count: int
    word_count: int
    # Outline headings placed in the text, and those whose title was not found.
    heading_count: int = 0
    unplaced_headings: int = 0
    notices: list[Notice] = Field(default_factory=list)
    preview: str
    extraction_version: str
    duration_seconds: float | None = None


class RunBrief(ApiModel):
    run_id: str
    state: RunState
    created_at: str
    updated_at: str


class DocumentSummary(ApiModel):
    document_id: str
    title: str
    filename: str
    format: DocumentFormat
    origin: Literal["upload", "paste"] = "upload"
    size_bytes: int
    import_state: ImportState
    import_progress: ImportProgress | None = None
    import_error: str | None = None
    char_count: int | None = None
    page_count: int | None = None
    created_at: str
    updated_at: str
    latest_run: RunBrief | None = None


class DocumentListResponse(ApiModel):
    documents: list[DocumentSummary]


class DocumentCreatedResponse(ApiModel):
    document: DocumentSummary
    already_imported: bool = False


class PasteTextRequest(ApiModel):
    title: str | None = Field(None, max_length=300)
    text: str = Field(min_length=1)


class DocumentDetailResponse(DocumentSummary):
    source_sha256: str | None = None
    import_report: ImportReport | None = None


class DocumentRenameRequest(ApiModel):
    title: str = Field(min_length=1, max_length=300)


class SourceSliceResponse(ApiModel):
    text: str
    offset: int
    total_length: int
    has_more: bool


class SourcePage(ApiModel):
    page: int
    start: int
    end: int
    ocr: bool = False
    blank: bool = False


class SourcePagesResponse(ApiModel):
    pages: list[SourcePage]


class OutlineSection(ApiModel):
    """A heading of the Document and the text up to the next heading of its
    level or a higher one, subsections included (end exclusive)."""

    title: str
    level: int
    start: int
    end: int
    page_start: int | None = None
    page_end: int | None = None
    word_count: int


class OutlineResponse(ApiModel):
    sections: list[OutlineSection]


# --- Preflight and runs -------------------------------------------------------


class PreflightRequest(ApiModel):
    document_id: str
    config: RunConfig


class PreflightResponse(ApiModel):
    ok: bool
    selected_strategy: SelectedStrategy | None = None
    context_window_tokens: int | None = None
    context_window_source: Literal["configured", "model", "assumed"] | None = None
    provider: ProviderChoice | None = None
    # True when the token counts behind these estimates are not exact.
    token_counts_estimated: bool | None = None
    usable_input_capacity: int | None = None
    document_tokens: int | None = None
    estimated_leaf_count: int | None = None
    estimated_model_calls: int | None = None
    # Seconds the Run would take at the pace earlier Runs of this provider and
    # model measured; None before any such Run.
    estimated_seconds: float | None = None
    # Study summaries: the words to read and to expect, and the list price.
    reading_words: int | None = None
    estimated_summary_words: int | None = None
    estimated_cost_usd: float | None = None
    # The same with the second check that a contradicted sentence calls for.
    estimated_cost_high_usd: float | None = None
    # Study summaries: how many pages Claude also reads as pictures.
    page_pictures: int | None = None
    model_installed: bool | None = None
    errors: list[Notice] = Field(default_factory=list)
    warnings: list[Notice] = Field(default_factory=list)


class CreateRunRequest(ApiModel):
    document_id: str
    config: RunConfig


class RunFailure(ApiModel):
    code: str
    message: str
    stage: str | None = None
    item: str | None = None
    detail: str | None = None
    hint: str | None = None


class AttemptInfo(ApiModel):
    attempt_id: str
    attempt_number: int
    state: RunState
    started_at: str | None = None
    ended_at: str | None = None
    failure: RunFailure | None = None


StageNameValue = Literal[
    "preparing", "segmenting", "summarizing", "merging", "writing", "verifying", "publishing"
]


class StageProgress(ApiModel):
    stage: StageNameValue
    state: Literal["pending", "active", "completed", "skipped"]
    completed: int | None = None
    total: int | None = None
    detail: str | None = None


class CountProgress(ApiModel):
    done: int = 0
    total: int | None = None
    reused: int = 0
    failed: int = 0


class LevelProgress(ApiModel):
    level: int
    done: int
    total: int


class CurrentItem(ApiModel):
    kind: str
    work_id: str
    label: str
    started_at: str | None = None
    attempt: int | None = None


class CallPace(ApiModel):
    """Model calls of one kind that an Attempt timed.

    `seconds` is the time at least one call of the kind was running, up to the
    last one that finished, so calls run side by side count once. `items` is
    the claims those calls checked, for claim calls. `call_seconds` sums the
    calls' own durations, and `recent_seconds` is the busy time per call over
    the latest finished calls.
    """

    kind: str
    calls: int
    seconds: float
    items: int = 0
    call_seconds: float = 0.0
    recent_seconds: float | None = None


class RunProgress(ApiModel):
    cursor: int
    attempt_number: int | None = None
    started_at: str | None = None
    elapsed_seconds: float | None = None
    # Time the Run's earlier Attempts ran, so total time is this plus elapsed.
    earlier_attempts_seconds: float = 0.0
    stage: StageNameValue | None = None
    stages: list[StageProgress]
    leaves: CountProgress = Field(default_factory=CountProgress)
    merges: CountProgress = Field(default_factory=CountProgress)
    merge_levels: list[LevelProgress] = Field(default_factory=list)
    claims: CountProgress = Field(default_factory=CountProgress)
    current_items: list[CurrentItem] = Field(default_factory=list)
    eta_seconds: float | None = None
    eta_basis: str | None = None
    call_paces: list[CallPace] = Field(default_factory=list)


class RunResponse(ApiModel):
    run_id: str
    document_id: str
    document_title: str
    state: RunState
    requested_strategy: StrategyName
    selected_strategy: SelectedStrategy | None = None
    config: RunConfig
    origin: RunOrigin = "web"
    created_at: str
    updated_at: str
    attempt: AttemptInfo | None = None
    attempt_count: int = 0
    failure: RunFailure | None = None
    can_stop: bool = False
    can_resume: bool = False
    progress: RunProgress | None = None


class RunListResponse(ApiModel):
    runs: list[RunResponse]


class ActiveRunResponse(ApiModel):
    run: RunResponse | None = None


class ActivityResponse(ApiModel):
    """Snapshot sent on the tab's single SSE stream; `cursor` is the max
    run_events.event_id it reflects."""

    active_run: RunResponse | None = None
    importing: list[DocumentSummary] = Field(default_factory=list)
    cursor: int = 0


# --- Tree and nodes -----------------------------------------------------------

NodeKind = Literal["leaf", "merge", "passthrough"]
NodeState = Literal["pending", "active", "completed", "failed"]


class NodeSection(ApiModel):
    """The section a node belongs to in a section mode Run: the section whose
    reduction built the node. `is_root` marks the node that summarizes the
    section, the top of that reduction. Pages are the section's own text."""

    section_id: str
    heading: str | None = None
    level: int
    page_start: int | None = None
    page_end: int | None = None
    parent_section_id: str | None = None
    is_root: bool = False


class NodeTreeItem(ApiModel):
    node_id: str
    parent_id: str | None = None
    level: int
    order: int
    kind: NodeKind
    label: str
    state: NodeState
    child_count: int = 0
    page_start: int | None = None
    page_end: int | None = None
    duration_seconds: float | None = None
    section: NodeSection | None = None


class NodeTreeResponse(ApiModel):
    nodes: list[NodeTreeItem]
    cursor: int


class EvidenceRef(ApiModel):
    """Source support for an assertion. `start`/`end` locate the quote when
    it was found in the segment, otherwise the segment core."""

    segment_id: str
    # The segment as the tree names it ("Segment 3", "Whole Document"). A
    # verification passage carries its own id but takes its leaf segment's name.
    segment_label: str | None = None
    quote: str | None = None
    quote_found: bool = False
    start: int | None = None
    end: int | None = None
    page_start: int | None = None
    page_end: int | None = None


class NodeContentUnit(ApiModel):
    text: str
    kind: str
    uncertain: bool = False
    qualification: str | None = None
    evidence: list[EvidenceRef] = Field(default_factory=list)


class NodeAnnotation(ApiModel):
    kind: Literal["qualification", "contradiction"]
    text: str
    evidence: list[EvidenceRef] = Field(default_factory=list)


class SegmentRef(ApiModel):
    segment_id: str
    order: int
    start: int
    end: int
    core_start: int
    core_end: int
    page_start: int | None = None
    page_end: int | None = None


class SegmentListResponse(ApiModel):
    segments: list[SegmentRef]


class NodeDetailResponse(ApiModel):
    node_id: str
    parent_id: str | None = None
    level: int
    order: int
    kind: NodeKind
    label: str
    state: NodeState
    summary_text: str | None = None
    content_units: list[NodeContentUnit] = Field(default_factory=list)
    annotations: list[NodeAnnotation] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    quotations: list[EvidenceRef] = Field(default_factory=list)
    covered_segments: list[SegmentRef] = Field(default_factory=list)
    child_ids: list[str] = Field(default_factory=list)
    started_at: str | None = None
    completed_at: str | None = None
    duration_seconds: float | None = None
    error: str | None = None
    section: NodeSection | None = None


# --- Final summary ------------------------------------------------------------


class SummaryCitation(ApiModel):
    citation_id: str
    segment_id: str
    # Named as EvidenceRef.segment_label is.
    segment_label: str | None = None
    start: int | None = None
    end: int | None = None
    page_start: int | None = None
    page_end: int | None = None


class SummarySentence(ApiModel):
    index: int
    paragraph: int
    text: str
    verdict: Literal["supported", "not_meaningfully_verifiable", "unchecked"] = "unchecked"
    evidence: list[EvidenceRef] = Field(default_factory=list)


class RemovedSentence(ApiModel):
    text: str
    verdict: str
    reason: str | None = None


class UnresolvedSentence(ApiModel):
    """A drafted sentence whose verification did not finish, so it was not
    published. It was never judged unsupported. `code` is the closed reason
    from the audit (`omitted`, `invalid_response`, `capacity`, or the verifier
    failure code that ended the check) and `reason` says it in words."""

    text: str
    code: str
    reason: str | None = None


class SummaryHeading(ApiModel):
    """One heading line of a section mode summary, in reading order.

    `level` is the Markdown level of the line (1-6) and `text` the outline
    heading after its marks. `before_sentence` is the position in `sentences`
    of the first sentence after the line, or the sentence count when none
    follows, so a heading with no prose under it keeps its place.
    """

    section_id: str
    level: int
    text: str
    before_sentence: int


class FinalSummaryResponse(ApiModel):
    """The published summary. `text` is the published text as written, heading
    lines included. `headings` is empty for a summary written whole, and
    `word_count` leaves heading lines out."""

    available: bool
    text: str | None = None
    sentences: list[SummarySentence] = Field(default_factory=list)
    headings: list[SummaryHeading] = Field(default_factory=list)
    removed_sentences: list[RemovedSentence] = Field(default_factory=list)
    citations: list[SummaryCitation] = Field(default_factory=list)
    word_count: int | None = None
    target_words: int | None = None
    short_of_target: bool = False
    notices: list[Notice] = Field(default_factory=list)
    verification_state: Literal["not_run", "in_progress", "completed", "failed"] = "not_run"
    publication: Literal["editorial", "verified_subset", "content_unit_fallback"] | None = None


# --- Study summary ------------------------------------------------------------


class StudyPassage(ApiModel):
    """A place in the Document's text, and its words as they were read."""

    quote: str
    start: int
    end: int
    page_start: int | None = None
    page_end: int | None = None


class StudyMark(ApiModel):
    """Why the check doubts an item, and what the reading says instead."""

    label: MarkLabel
    reading_says: str = ""


class StudyItem(ApiModel):
    """One heading, sentence or table row, as inline Markdown. `cells` is set
    for a table row. The first passage is the best one."""

    n: int
    text: str
    cells: list[str] = Field(default_factory=list)
    mark: StudyMark | None = None
    passages: list[StudyPassage] = Field(default_factory=list)


class StudyListEntry(ApiModel):
    depth: int
    marker: str
    items: list[StudyItem]


class StudyBlock(ApiModel):
    kind: Literal["heading", "paragraph", "list", "table"]
    level: int = 0
    items: list[StudyItem] = Field(default_factory=list)
    header: list[str] = Field(default_factory=list)
    entries: list[StudyListEntry] = Field(default_factory=list)


class StudyRemoved(ApiModel):
    """A sentence that two checks called wrong. `correction` is the text that
    took its place, or None when it was taken out."""

    text: str
    mark: StudyMark
    correction: str | None = None


class StudySummaryResponse(ApiModel):
    """A published study summary. `checked` is false when no check was asked
    for, so a sentence without a mark then says nothing about its accuracy."""

    available: bool
    title: str = ""
    level: StudyLevel | None = None
    checked: bool = False
    page_start: int | None = None
    page_end: int | None = None
    # Pages of the reading that held no readable text, so the summary misses them.
    unread_pages: list[int] = Field(default_factory=list)
    # Pages that Claude also read as a picture, for their formulas and figures.
    pictured_pages: list[int] = Field(default_factory=list)
    reading_words: int = 0
    word_count: int = 0
    blocks: list[StudyBlock] = Field(default_factory=list)
    removed: list[StudyRemoved] = Field(default_factory=list)
    models: list[str] = Field(default_factory=list)
    cost_usd: float | None = None


# --- Section publications -----------------------------------------------------


class RunSection(ApiModel):
    """One section of a section mode Run, with the prose written for it.

    `status` is null for a section with no prose record. The prose is written
    from the section's own text only, not its subsections. `verified` prose
    passed verification against this section's own source only; `unverified`
    is the written draft with verification off; `empty` published nothing, and
    `reason` says why; `heading_only` means the section has no own text, or too
    little for one sentence of the target, so its heading stands alone and no
    model was called (`reason` says so). `unresolved_sentences` lists the
    drafted sentences whose verification did not finish; they are not in
    `removed_sentences`. Pages of the section are its own text,
    and `publication_page_*` are the same span, the one the prose is checked
    against.
    """

    section_id: str
    heading: str | None = None
    level: int
    page_start: int | None = None
    page_end: int | None = None
    parent_section_id: str | None = None
    child_section_ids: list[str] = Field(default_factory=list)
    folded_headings: list[str] = Field(default_factory=list)
    node_id: str | None = None
    status: Literal["verified", "unverified", "empty", "heading_only"] | None = None
    reason: str | None = None
    text: str | None = None
    sentences: list[SummarySentence] = Field(default_factory=list)
    removed_sentences: list[RemovedSentence] = Field(default_factory=list)
    unresolved_sentences: list[UnresolvedSentence] = Field(default_factory=list)
    citations: list[SummaryCitation] = Field(default_factory=list)
    publication_page_start: int | None = None
    publication_page_end: int | None = None
    target_words: int | None = None
    word_count: int | None = None


class RunSectionsResponse(ApiModel):
    """`available` is false until the Run has published and when it was not
    summarized by section; `notices` then says why when the toggle was on."""

    available: bool
    sections: list[RunSection] = Field(default_factory=list)
    notices: list[Notice] = Field(default_factory=list)

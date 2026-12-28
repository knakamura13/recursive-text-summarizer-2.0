"""Worker process for one Attempt of a Run.

The supervisor moves an Attempt to running, then spawns `worker_main(run_id,
parent_pid)` in a fresh interpreter. The worker records everything the
pipeline reports (run_events, node projections, run_segments, the selected
strategy, and the progress snapshot) and then how the Attempt ended:
completed, stopped (`stop.flag`), or failed with a classified RunFailure,
which it also writes to `failure.json`.

While alive it holds an exclusive lock on the Run's `worker.lock` (which
names its PID), so startup reconciliation can tell a live worker of this Run
from an unrelated process that reused the PID. It leaves with `os._exit` so
in-flight model calls abandoned by a Stop cannot keep it alive, and it exits
on its own when its parent process dies.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from summarizer.budget import BudgetError
from summarizer.cli import build_counter, build_provider
from summarizer.config import AppConfig, CacheConfig, ReliabilityConfig, RetryPolicy, StrategyConfig
from summarizer.finalization import FinalizationVerificationError
from summarizer.ingestion import SourceDocument
from summarizer.pipeline import PipelineConfig, PipelineResult, run_pipeline
from summarizer.providers.base import (
    ContextWindowProvider,
    GenerationRequest,
    GenerationResult,
    ModelProvider,
    PromptBudgetExceededError,
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderError,
    ProviderRetriesExhaustedError,
    ProviderTimeoutError,
    RetryErrorCategory,
)
from summarizer.providers.llamacpp import ModelNotServedError
from summarizer.providers.anthropic import API_KEY_ENV as ANTHROPIC_API_KEY_ENV
from summarizer.providers.anthropic import AnthropicProvider, RefusedError, SpendLimitError
from summarizer.providers.openrouter import redact_api_key as redact_openrouter_key
from summarizer.providers.retrying import RetryingProvider
from summarizer.runtime.observers import (
    ItemEvent,
    ItemFailedError,
    PipelineStopped,
    RuntimeObserver,
    SegmentInfo,
    StageEvent,
    StageName,
)
from summarizer.sections import SectionOutline
from summarizer.segmentation import SegmentationConfig, SegmentationError
from summarizer.tokenization import estimate_notice
from summarizer.verification import VerificationCapacityError, VerificationConfig
from summarizer_web.config import load_paths
from summarizer_web.db.connection import get_database, init_database
from summarizer_web.models.api import RunConfig, RunFailure
from summarizer_web.services.events_service import (
    ACTIVE_ATTEMPT_STATES,
    checkpoint_manifest_path,
    checkpoint_run_id,
    end_attempt,
    failure_path,
    record_event,
    stop_flag_path,
    worker_lock_path,
)
from summarizer_web.services.progress_service import (
    ProgressTracker,
    earlier_attempt_paces,
    measured_paces,
    now_iso,
)
from summarizer_web.services.settings_service import get_settings
from summarizer_web.worker.study import run_study, study_estimate
from summarizer_web.worker.projections import (
    TREE_KINDS,
    NodeLabeler,
    PageMap,
    apply_item_event,
    label_root,
    parse_node_id,
    reconcile_final_tree,
    replace_segments,
)

EXIT_ORPHANED = 3
PROGRESS_INTERVAL_SECONDS = 0.5
MAX_FAILURE_DETAIL_BYTES = 4096
# One first call plus the two re-asks of D12.
ITEM_TRIES = 3


# --- Configuration mapping (shared with preflight) -------------------------------------


def strategy_config(config: RunConfig) -> StrategyConfig:
    """Strategy inputs of a Run before its context window is resolved with Ollama."""
    return StrategyConfig(
        strategy=config.strategy,
        context_window=config.context_window,
        max_output_tokens=config.max_output_tokens,
        safety_margin_tokens=config.safety_margin_tokens,
        safety_margin_fraction=config.safety_margin_fraction,
    )


def segmentation_config(config: RunConfig) -> SegmentationConfig | None:
    """Explicit segment sizing, or None to let the pipeline size segments from capacity."""
    if config.chunk_tokens is None:
        return None
    return SegmentationConfig(max_tokens=config.chunk_tokens, overlap_tokens=config.overlap_tokens)


# --- Failure classification ------------------------------------------------------------


def _chain(error: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and all(current is not seen for seen in chain):
        chain.append(current)
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    return chain


def _truncate_utf8(text: str, limit: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text
    return encoded[: limit - 3].decode("utf-8", errors="ignore") + "..."


def redact_api_key(text: str) -> str:
    """Replace each provider key of this environment in text bound for a log or a record."""
    key = os.environ.get(ANTHROPIC_API_KEY_ENV, "").strip()
    return redact_openrouter_key(text.replace(key, "[REDACTED]") if key else text)


def _print_traceback() -> None:
    """Print the current exception's traceback with every provider key removed."""
    print(redact_api_key(traceback.format_exc()), file=sys.stderr, end="")


def error_detail(error: BaseException) -> str:
    """The error and its causes, one per line, bounded to 4 KB."""
    lines = [
        "".join(traceback.format_exception_only(type(item), item)).strip() for item in _chain(error)
    ]
    return _truncate_utf8(redact_api_key("\nCaused by: ".join(lines)), MAX_FAILURE_DETAIL_BYTES)


def _last_retry_category(error: BaseException) -> RetryErrorCategory | None:
    if isinstance(error, ProviderRetriesExhaustedError) and error.retry_attempts:
        return error.retry_attempts[-1].error_category
    return None


def _is_unreachable(error: BaseException) -> bool:
    if isinstance(error, (ProviderConnectionError, ConnectionRefusedError)):
        return True
    return _last_retry_category(error) is RetryErrorCategory.CONNECTION or type(error).__name__ in {
        "ConnectError",
        "ConnectTimeout",
    }


def _is_model_missing(error: BaseException) -> bool:
    if getattr(error, "status_code", None) == 404:
        return True
    return isinstance(error, ProviderError) and "not found" in str(error).lower()


def _is_timeout(error: BaseException) -> bool:
    return isinstance(error, ProviderTimeoutError) or (
        _last_retry_category(error) is RetryErrorCategory.TIMEOUT
    )


def classify_failure(
    error: BaseException,
    *,
    host: str,
    model: str,
    timeout_seconds: float,
    stage: str | None,
    item: str | None,
    provider: str = "ollama",
) -> RunFailure:
    """Map an Attempt's exception to a RunFailure the UI can explain (contract 6b).

    `provider` selects the wording for failures that name the service: an
    unreachable host and a missing model are Ollama's or llama-server's, a
    rejected key and an unreachable network are OpenRouter's.
    """
    detail = error_detail(error)
    if isinstance(error, ItemFailedError):
        label = item or error.work_id
        return RunFailure(
            code="item_invalid_output",
            message=f"{label} produced invalid output after {ITEM_TRIES} tries: {error}",
            stage=error.stage.value,
            item=label,
            detail=detail,
            hint="Resume to retry this item, or try another model.",
        )
    chain = _chain(error)

    def failure(code: str, message: str, hint: str) -> RunFailure:
        return RunFailure(
            code=code, message=message, stage=stage, item=item, detail=detail, hint=hint
        )

    if provider == "openrouter":
        if any(isinstance(cause, ProviderAuthenticationError) for cause in chain):
            return failure(
                "openrouter_key_invalid",
                "OpenRouter did not accept the API key.",
                "Check OPENROUTER_API_KEY in the server's environment, restart the "
                "server, then Resume.",
            )
        if any(_is_unreachable(cause) for cause in chain):
            return failure(
                "openrouter_unreachable",
                "OpenRouter is not reachable.",
                "Check the network connection, then Resume.",
            )
    elif provider == "anthropic":
        if any(isinstance(cause, SpendLimitError) for cause in chain):
            return failure(
                "anthropic_spend_limit",
                "The Claude account has reached its spend limit or has no credit left.",
                "Raise the limit or add credit in the Claude Console, then Resume.",
            )
        if any(isinstance(cause, ProviderAuthenticationError) for cause in chain):
            return failure(
                "anthropic_key_invalid",
                "Anthropic did not accept the API key.",
                f"Check {ANTHROPIC_API_KEY_ENV} in the server's environment, restart the "
                "server, then Resume.",
            )
        if any(isinstance(cause, RefusedError) for cause in chain):
            return failure(
                "anthropic_refused",
                "Claude declined to work on this reading.",
                "Start a new Run with a smaller part of the Document, or use a local model.",
            )
        if any(_is_unreachable(cause) for cause in chain):
            return failure(
                "anthropic_unreachable",
                "The Claude API is not reachable.",
                "Check the network connection, then Resume.",
            )
    elif provider == "llamacpp":
        if any(_is_unreachable(cause) for cause in chain):
            return failure(
                "llamacpp_unreachable",
                f"llama-server is not reachable at {host}.",
                "Start llama-server or fix its host in Settings, then Resume.",
            )
        not_served = next((c for c in chain if isinstance(c, ModelNotServedError)), None)
        if not_served is not None:
            names = ", ".join(not_served.served)
            return failure(
                "model_not_served",
                f"llama-server at {host} does not serve {model}."
                + (f" It serves {names}." if names else ""),
                f"Restart llama-server with --alias {model}, then Resume, or start a new Run "
                "with a model it serves.",
            )
    elif any(_is_unreachable(cause) for cause in chain):
        return failure(
            "ollama_unreachable",
            f"Ollama is not reachable at {host}.",
            "Start Ollama with `ollama serve` or fix the host in Settings, then Resume.",
        )
    if provider == "ollama" and any(_is_model_missing(cause) for cause in chain):
        return failure(
            "model_not_found",
            f"Model {model} is not installed.",
            f"Run `ollama pull {model}` or choose another model.",
        )
    if any(_is_timeout(cause) for cause in chain):
        return failure(
            "provider_timeout",
            f"The model did not answer within {timeout_seconds:g} s.",
            "Resume, or raise the timeout for a new Run.",
        )
    if any(isinstance(cause, PromptBudgetExceededError) for cause in chain):
        return failure(
            "prompt_budget_exceeded",
            str(error),
            "Set a larger context window or lower max output tokens for a new Run, "
            "or choose a model with a verified token counter.",
        )
    if isinstance(error, ProviderError):
        return failure("provider_error", str(error), "Resume to retry.")
    if isinstance(error, (BudgetError, SegmentationError, VerificationCapacityError)):
        return failure(
            "budget_error",
            str(error),
            "Lower max output tokens or set a larger context window.",
        )
    if isinstance(error, FinalizationVerificationError):
        return failure(
            "verification_failed",
            "Verification could not confirm any sentence of the summary.",
            "Start a new Run with another model, or turn verification off.",
        )
    return failure("internal_error", f"{type(error).__name__}: {error}", "Check the server log.")


# --- Recording observer callbacks ------------------------------------------------------


@dataclass(frozen=True)
class _Heading:
    """A stored outline entry as the section tree reads it."""

    title: str
    level: int
    start: int


@dataclass(frozen=True)
class _Page:
    """A stored page extent as the section tree reads it."""

    page: int
    start: int
    end: int


# Audit warning codes (see `run_views_service._NOTICE_TEXT`) for a Run that
# asked to preserve sections on a Document with no usable outline: the
# revision's outline is empty, or was never extracted (NULL, imported before
# import/4), so importing the Document again may find headings.
NO_OUTLINE_WARNING = "sections_no_outline"
# Audit warning code (see `run_views_service._NOTICE_TEXT`) for a Run whose
# token counts are estimates, so the Run shows it as the preflight did.
ESTIMATED_COUNTS_WARNING = "token_counts_estimated"
OUTLINE_NOT_EXTRACTED_WARNING = "sections_outline_not_extracted"
# Audit warning code for a Run whose token counts are estimates, so the Run
# shows what preflight showed.
ESTIMATED_COUNTS_WARNING = "token_counts_estimated"


def _json_list(value: str | None) -> list[object]:
    try:
        parsed = json.loads(value) if value else []
    except ValueError:
        return []
    return parsed if isinstance(parsed, list) else []


def section_outline(revision) -> SectionOutline | None:
    """The revision's outline for section mode, or None when it has no headings.

    Headings come from the stored `outline_json` entries as imported; page
    extents come from `page_map_json`. Malformed entries are skipped.
    """
    headings = tuple(
        _Heading(entry["title"], entry["level"], entry["start"])
        for entry in _json_list(revision["outline_json"])
        if isinstance(entry, dict)
        and isinstance(entry.get("title"), str)
        and type(entry.get("level")) is int
        and entry["level"] >= 1
        and type(entry.get("start")) is int
        and entry["start"] >= 0
    )
    if not headings:
        return None
    pages = tuple(
        _Page(entry["page"], entry["start"], entry["end"])
        for entry in _json_list(revision["page_map_json"])
        if isinstance(entry, dict)
        and all(type(entry.get(key)) is int for key in ("page", "start", "end"))
    )
    return SectionOutline(headings, pages or None)


def _item_payload(event: ItemEvent, label: str) -> dict[str, object]:
    return {
        "kind": event.kind,
        "work_id": event.work_id,
        "state": event.state,
        "stage": event.stage.value,
        "label": label,
        "level": event.level,
        "order": event.order,
        "total": event.total,
        "child_ids": list(event.child_ids),
        "covered_segment_ids": list(event.covered_segment_ids),
        "attempt": event.attempt,
        "message": event.message,
    }


class RunRecorder:
    """Persists one Attempt's observer callbacks; safe to call from pipeline threads.

    Each callback is one transaction: the run_events row, then the rows it
    changes (node projections carry the event id). The progress snapshot is
    written with it on stage changes and at most every 0.5 s otherwise; a
    background flush writes the last throttled change.
    """

    def __init__(
        self,
        *,
        run_id: str,
        attempt_id: str,
        tracker: ProgressTracker,
        labeler: NodeLabeler,
        on_error: Callable[[], None] = _print_traceback,
    ) -> None:
        """`on_error` runs inside the `except` of a callback whose write failed."""
        self.run_id = run_id
        self.attempt_id = attempt_id
        self.tracker = tracker
        self.labeler = labeler
        self._lock = threading.Lock()
        self._labels: dict[str, str] = {}
        self._cursor = 0
        self._dirty = False
        self._last_progress_write = float("-inf")
        self._flusher_stop = threading.Event()
        self._on_error = on_error

    # Observer callbacks: they must never raise into the pipeline.

    def on_stage(self, event: StageEvent) -> None:
        self._guarded(self._record_stage, event)

    def on_segments(self, segments: tuple[SegmentInfo, ...]) -> None:
        self._guarded(self._record_segments, segments)

    def on_item(self, event: ItemEvent) -> None:
        self._guarded(self._record_item, event)

    def on_call_started(self, request: GenerationRequest) -> int | None:
        """Time a model call; the snapshot is written by the flusher, not per call."""
        try:
            with self._lock:
                token = self.tracker.on_call_started(request.schema_name)
                self._dirty = True
                return token
        except Exception:
            self._on_error()
            return None

    def on_call_finished(self, token: int | None, *, ok: bool) -> None:
        if token is None:
            return
        try:
            with self._lock:
                self.tracker.on_call_finished(token, ok=ok)
                self._dirty = True
        except Exception:
            self._on_error()

    def _guarded(self, record, argument) -> None:
        try:
            with self._lock:
                record(argument)
        except Exception:
            self._on_error()

    def _record_stage(self, event: StageEvent) -> None:
        changed = self.tracker.on_stage(event)
        with get_database().transaction() as connection:
            event_id = record_event(
                connection,
                self.run_id,
                "stage",
                {
                    "stage": event.stage.value,
                    "state": event.state,
                    "completed": event.completed,
                    "total": event.total,
                    "detail": event.detail,
                },
            )
            if event.stage is StageName.PREPARING and event.state == "completed":
                if event.detail in ("direct", "hierarchical", "study"):
                    connection.execute(
                        "UPDATE runs SET selected_strategy = ?, updated_at = ? WHERE run_id = ?",
                        (event.detail, now_iso(), self.run_id),
                    )
            if event.stage is StageName.MERGING and event.state == "completed":
                label_root(connection, self.run_id, record_event)
            self._progress(connection, event_id, force=changed)

    def _record_segments(self, segments: tuple[SegmentInfo, ...]) -> None:
        self.tracker.on_segments(segments)
        pages = self.labeler.set_segments(segments)
        with get_database().transaction() as connection:
            event_id = record_event(
                connection, self.run_id, "segments", {"count": len(segments)}
            )
            replace_segments(connection, self.run_id, segments, pages)
            self._progress(connection, event_id)

    def _record_item(self, event: ItemEvent) -> None:
        label = self.labeler.label_event(event)
        self._labels[event.work_id] = label
        self.tracker.on_item(event, label)
        with get_database().transaction() as connection:
            event_id = record_event(connection, self.run_id, "item", _item_payload(event, label))
            apply_item_event(connection, self.run_id, event_id, event, label, now_iso())
            self._progress(connection, event_id)

    def _progress(self, connection, event_id: int, *, force: bool = False) -> None:
        self._cursor = event_id
        now = time.monotonic()
        if not force and now - self._last_progress_write < PROGRESS_INTERVAL_SECONDS:
            self._dirty = True
            return
        connection.execute(
            "UPDATE runs SET progress_json = ? WHERE run_id = ?",
            (self.tracker.snapshot(event_id).model_dump_json(), self.run_id),
        )
        self._last_progress_write = now
        self._dirty = False

    def flush(self) -> None:
        """Write a throttled progress change that no later callback carried."""
        try:
            with self._lock:
                if not self._dirty:
                    return
                with get_database().transaction() as connection:
                    self._progress(connection, self._cursor, force=True)
        except Exception:
            self._on_error()

    def start_flusher(self) -> threading.Thread:
        def flush_until_stopped() -> None:
            while not self._flusher_stop.wait(PROGRESS_INTERVAL_SECONDS):
                self.flush()

        thread = threading.Thread(target=flush_until_stopped, name="progress-flush", daemon=True)
        thread.start()
        return thread

    def stop_flusher(self) -> None:
        self._flusher_stop.set()

    # Failure context and the end of the Attempt.

    def item_label(self, error: ItemFailedError) -> str:
        known = self._labels.get(error.work_id)
        if known is not None:
            return known
        if error.kind in TREE_KINDS:
            level, order = parse_node_id(error.work_id) or (0, 0)
            return self.labeler.label(error.kind, level, order, error.covered_segment_ids)
        return "Final summary draft" if error.kind == "editorial" else f"Claim {error.work_id}"

    def finish(
        self,
        state: str,
        failure: RunFailure | None = None,
        result: PipelineResult | None = None,
    ) -> bool:
        """Record how the Attempt ended, with the final projections and progress."""
        with self._lock:
            self.tracker.clear_current()
            with get_database().transaction() as connection:
                if result is not None:
                    attempt = connection.execute(
                        "SELECT state FROM run_attempts WHERE attempt_id = ? AND run_id = ?",
                        (self.attempt_id, self.run_id),
                    ).fetchone()
                    if attempt is None or attempt["state"] not in ACTIVE_ATTEMPT_STATES:
                        return False
                    reconcile_final_tree(
                        connection,
                        self.run_id,
                        record_event,
                        result.root,
                        result.nodes,
                        self.labeler,
                        now_iso(),
                        result.sections,
                        result.section_nodes,
                    )
                event_id = end_attempt(
                    connection,
                    run_id=self.run_id,
                    attempt_id=self.attempt_id,
                    state=state,
                    failure=failure,
                )
                if event_id is None:
                    return False
                connection.execute(
                    "UPDATE runs SET progress_json = ? WHERE run_id = ?",
                    (self.tracker.snapshot(event_id).model_dump_json(), self.run_id),
                )
            self._dirty = False
            return True


class TimedProvider:
    """Reports when each model call starts and ends, for the Run's ETA.

    It wraps the retrying provider, so a call's time includes its retries.
    Cached results never reach it, so only real model calls are timed.
    With `should_stop`, a requested Stop raises PipelineStopped before the
    next call, in any stage (the schedulers poll only between leaf and merge
    items).
    """

    def __init__(
        self,
        provider: ModelProvider,
        recorder: RunRecorder,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self._provider = provider
        self._recorder = recorder
        self._should_stop = should_stop

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if self._should_stop is not None and self._should_stop():
            raise PipelineStopped("stopped before a model call")
        token = self._recorder.on_call_started(request)
        ok = False
        try:
            result = self._provider.generate(request)
            ok = True
            return result
        finally:
            self._recorder.on_call_finished(token, ok=ok)


# --- The Attempt ------------------------------------------------------------------------


def _write_failure_file(run_id: str, failure: RunFailure) -> None:
    path = failure_path(run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(failure.model_dump_json(), encoding="utf-8")
    os.replace(temporary, path)


def _execute(
    run_id: str,
    run_dir: Path,
    config: RunConfig,
    revision,
    host: str,
    observer: RuntimeObserver,
    recorder: RunRecorder | None = None,
) -> PipelineResult:
    text = Path(revision["canonical_path"]).read_text(encoding="utf-8")
    document = SourceDocument(text=text, source_id=revision["source_sha256"])
    provider_name = getattr(config, "provider", "ollama")
    app = AppConfig(
        input_path=run_dir / "source.txt",
        output_path=run_dir / "summary.txt",
        model=config.model,
        provider=provider_name,
        # The cache identity rejects each host for any provider but its own.
        ollama_host=host if provider_name == "ollama" else "",
        timeout_seconds=config.timeout_seconds,
        openrouter_upstream=(
            getattr(config, "openrouter_upstream", "") if provider_name == "openrouter" else ""
        ),
        llamacpp_host=host if provider_name == "llamacpp" else "",
    )
    counter = build_counter(app)
    strategy = strategy_config(config)
    raw_provider = build_provider(app)
    if isinstance(raw_provider, ContextWindowProvider):
        window = raw_provider.configure_context_window(
            app.model, strategy.context_window, timeout_seconds=app.timeout_seconds
        )
        if window is not None:
            strategy = replace(strategy, context_window=window)
    provider: ModelProvider = RetryingProvider(
        raw_provider, RetryPolicy(max_attempts=config.max_retries)
    )
    if recorder is not None:
        provider = TimedProvider(provider, recorder)
    # Resume reuses the checkpoint of earlier Attempts; an Attempt that failed
    # before the pipeline opened its checkpoint leaves none to resume.
    resume = checkpoint_manifest_path(run_id).exists()
    outline = section_outline(revision) if config.preserve_sections else None
    audit_warnings: tuple[str, ...] = ()
    if config.preserve_sections and outline is None:
        audit_warnings = (
            OUTLINE_NOT_EXTRACTED_WARNING
            if revision["outline_json"] is None
            else NO_OUTLINE_WARNING,
        )
    if estimate_notice(counter) is not None:
        audit_warnings = (*audit_warnings, ESTIMATED_COUNTS_WARNING)
    pipeline_config = PipelineConfig(
        target_words=config.target_words,
        segmentation=segmentation_config(config),
        max_merge_children=config.max_merge_children,
        include_citations=config.citations,
        audit_path=run_dir / "audit.json",
        sections=outline,
        audit_warnings=audit_warnings,
        verification=VerificationConfig(
            enabled=config.verify,
            max_repair_passes=config.max_repair_passes,
            strict_numbers=config.strict_numbers,
            strict_names=config.strict_names,
        ),
        cache=CacheConfig(enabled=True, root=load_paths().cache),
        reliability=ReliabilityConfig(
            max_in_flight=config.max_concurrency,
            run_mode="resume" if resume else "new",
            run_id=checkpoint_run_id(run_id),
        ),
    )
    # With the cache enabled the pipeline publishes summary.txt and audit.json
    # together, witnessed by the checkpoint manifest.
    return run_pipeline(
        document,
        provider,
        counter,
        app=app,
        strategy=strategy,
        config=pipeline_config,
        observer=observer,
    )


def _prior_paces(db, config: RunConfig, run_id: str, attempt_number: int) -> dict:
    """Paces the Run's earlier Attempts measured, and for kinds they did not
    time, the paces of earlier Runs of this provider and model."""
    try:
        connection = db.connect()
        try:
            return {
                **measured_paces(
                    connection,
                    provider=getattr(config, "provider", "ollama") or "ollama",
                    model=config.model,
                ),
                **earlier_attempt_paces(connection, run_id, attempt_number),
            }
        finally:
            connection.close()
    except Exception:
        _print_traceback()
        return {}


def run_job(run_id: str) -> str | None:
    """Execute the running Attempt of a Run; return the state it ended in.

    Returns None when the Run has no running Attempt (it was stopped or
    deleted before the worker started).
    """
    db = init_database(load_paths())
    run = db.fetchone("SELECT * FROM runs WHERE run_id = ?", (run_id,))
    attempt = db.fetchone(
        "SELECT * FROM run_attempts WHERE run_id = ? ORDER BY attempt_number DESC LIMIT 1",
        (run_id,),
    )
    if run is None or attempt is None or attempt["state"] not in ("running", "stopping"):
        return None
    config = RunConfig.model_construct(**json.loads(run["config_json"]))
    revision = db.fetchone(
        "SELECT * FROM source_revisions WHERE revision_id = ?", (run["revision_id"],)
    )
    run_dir = load_paths().runs / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    tracker = ProgressTracker(
        attempt_number=attempt["attempt_number"],
        started_at=attempt["started_at"] or now_iso(),
        verify=bool(config.verify),
        target_words=config.target_words,
        max_merge_children=config.max_merge_children,
        max_repair_passes=int(getattr(config, "max_repair_passes", 0) or 0),
        prior_paces=_prior_paces(db, config, run_id, attempt["attempt_number"]),
    )
    recorder = RunRecorder(
        run_id=run_id,
        attempt_id=attempt["attempt_id"],
        tracker=tracker,
        labeler=NodeLabeler(PageMap.from_json(revision["page_map_json"] if revision else None)),
    )
    stop_flag = stop_flag_path(run_id)
    observer = RuntimeObserver(
        on_stage=recorder.on_stage,
        on_segments=recorder.on_segments,
        on_item=recorder.on_item,
        should_stop=stop_flag.exists,
    )
    host = ""
    recorder.start_flusher()
    try:
        # Provider setup belongs to preparing, so failures there name it.
        recorder.on_stage(StageEvent(StageName.PREPARING, "active"))
        settings = get_settings()
        host = (
            settings.llamacpp_host
            if getattr(config, "provider", "ollama") == "llamacpp"
            else settings.ollama_host
        )
        observer.raise_if_stopped("before preparing")
        if revision is None:
            raise RuntimeError("the Document's source revision is missing")
        result = None
        if config.strategy == "study":
            provider = TimedProvider(AnthropicProvider(), recorder, observer.should_stop)
            document = db.fetchone(
                "SELECT title FROM documents WHERE document_id = ?", (run["document_id"],)
            )
            title = document["title"] if document is not None else ""
            source = Path(revision["canonical_path"]).read_text(encoding="utf-8")
            tracker.expected_seconds = study_estimate(config, revision, source).seconds
            run_study(run_dir, config, revision, title, provider, recorder.on_stage)
        else:
            result = _execute(run_id, run_dir, config, revision, host, observer, recorder)
    except PipelineStopped:
        recorder.finish("stopped")
        return "stopped"
    except Exception as error:
        if stop_flag.exists():
            # A Stop can surface as an error from an abandoned call.
            recorder.finish("stopped")
            return "stopped"
        _print_traceback()
        item = recorder.item_label(error) if isinstance(error, ItemFailedError) else tracker.current_label()
        failure = classify_failure(
            error,
            host=host,
            model=config.model,
            timeout_seconds=config.timeout_seconds,
            stage=tracker.stage,
            item=item,
            provider=getattr(config, "provider", "ollama"),
        )
        failure = failure.model_copy(update={"message": redact_api_key(failure.message)})
        _write_failure_file(run_id, failure)
        recorder.finish("failed", failure)
        return "failed"
    finally:
        recorder.stop_flusher()
    recorder.finish("completed", result=result)
    return "completed"


def watch_parent(parent_pid: int, *, interval_seconds: float = 1.0) -> threading.Thread:
    """Exit this process once its parent is gone (the worker gets re-parented)."""

    def watch() -> None:
        while True:
            if os.getppid() != parent_pid:
                os._exit(EXIT_ORPHANED)
            time.sleep(interval_seconds)

    thread = threading.Thread(target=watch, name="parent-watch", daemon=True)
    thread.start()
    return thread


def hold_worker_lock(run_id: str) -> int:
    """Lock the Run's worker.lock for this process's lifetime and record the PID in it.

    The kernel releases the lock when the process dies, however it dies.
    """
    path = worker_lock_path(run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        raise RuntimeError(f"another worker is already running Run {run_id}") from None
    os.ftruncate(descriptor, 0)
    os.write(descriptor, str(os.getpid()).encode())
    return descriptor


def worker_main(run_id: str, parent_pid: int) -> None:
    """Entry point of the spawned worker: run the Attempt, then exit the process."""
    # A new session keeps terminal signals (Ctrl-C) away from the worker; the
    # application's shutdown settles the Run instead.
    os.setsid()
    watch_parent(parent_pid)
    code = 1
    try:
        hold_worker_lock(run_id)
        code = 1 if run_job(run_id) == "failed" else 0
    except BaseException:
        _print_traceback()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        # Abandoned in-flight model calls run on non-daemon threads; exiting
        # here aborts them instead of waiting for their timeouts.
        os._exit(code)

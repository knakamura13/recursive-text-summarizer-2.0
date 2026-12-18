"""Record a command-line run in the web app's database, so the app shows it live.

`summarizer.cli` imports this module only when it records, so the summarizer
package keeps no import-time dependency on the web app. The data directory is
the web app's (`SUMMARIZER_DATA_DIR` or the platform default).

A recorded run is a Run with origin `cli` and one running Attempt. Its
Document is the one whose source revision has the same text (by SHA-256), or a
new Document holding exactly the text the run summarizes, so node offsets match
the source view. The run's process holds the Run's `worker.lock` while it runs,
as a web worker does, and the existing RunRecorder writes the progress events.
A Stop from the web app reaches the run through `stop.flag`.

Recording never fails the run: `start_cli_recording` raises, and the command
line prints a warning and runs without it; later write failures print one
warning and recording keeps trying.
"""

from __future__ import annotations

import os
import shutil
import sys
import uuid
from pathlib import Path

from summarizer.cli import RECORDING_WARNING, ParsedConfig
from summarizer.ingestion import SourceDocument
from summarizer.pipeline import PipelineConfig, PipelineResult
from summarizer.providers.base import ModelProvider
from summarizer.runtime.observers import ItemFailedError, RuntimeObserver, StageEvent, StageName
from summarizer_web.config import load_paths
from summarizer_web.db.connection import init_database
from summarizer_web.ingestion.common import Extraction
from summarizer_web.ingestion.extract import (
    ImportedText,
    anchor_outline,
    build_report,
    count_words,
    markdown_outline_hints,
)
from summarizer_web.models.api import RunConfig
from summarizer_web.services.documents_service import _safe_filename, _title_from_filename
from summarizer_web.services.events_service import (
    cli_interrupted_failure,
    record_event,
    record_run_state,
    run_directory,
    stop_flag_path,
)
from summarizer_web.services.progress_service import ProgressTracker, now_iso
from summarizer_web.worker.imports import insert_revision, write_canonical_text
from summarizer_web.worker.projections import NodeLabeler, PageMap
from summarizer_web.worker.runner import (
    RunRecorder,
    TimedProvider,
    _prior_paces,
    classify_failure,
    hold_worker_lock,
)


def run_config(config: ParsedConfig, pipeline: PipelineConfig) -> RunConfig:
    """The web app's view of a command-line configuration (not validated, as stored rows)."""
    segmentation = pipeline.segmentation
    return RunConfig.model_construct(
        provider=config.app.provider,
        model=config.app.model,
        openrouter_upstream=config.app.openrouter_upstream,
        target_words=pipeline.target_words,
        strategy=config.strategy.strategy,
        verify=pipeline.verification.enabled,
        max_repair_passes=pipeline.verification.max_repair_passes,
        citations=pipeline.include_citations,
        context_window=config.strategy.context_window,
        max_output_tokens=config.strategy.max_output_tokens,
        safety_margin_tokens=config.strategy.safety_margin_tokens,
        safety_margin_fraction=config.strategy.safety_margin_fraction,
        chunk_tokens=segmentation.max_tokens if segmentation is not None else None,
        overlap_tokens=segmentation.overlap_tokens if segmentation is not None else 0,
        max_merge_children=pipeline.max_merge_children,
        max_concurrency=pipeline.reliability.max_in_flight,
        timeout_seconds=config.app.timeout_seconds,
        max_retries=config.retry.max_attempts,
        strict_numbers=pipeline.verification.strict_numbers,
        strict_names=pipeline.verification.strict_names,
        preserve_sections=config.preserve_sections,
    )


def _document_format(path: Path) -> str:
    return "md" if path.suffix.lower() in (".md", ".markdown") else "txt"


def _revision_for(connection, paths, document: SourceDocument, input_path: Path):
    """The newest ready revision with this text, or a new Document holding it."""
    row = connection.execute(
        """
        SELECT r.* FROM source_revisions AS r JOIN documents AS d USING (document_id)
        WHERE r.source_sha256 = ? AND d.import_state = 'ready'
        ORDER BY r.created_at DESC, r.rowid DESC LIMIT 1
        """,
        (document.source_id,),
    ).fetchone()
    if row is not None and Path(row["canonical_path"]).is_file():
        return row
    document_id = str(uuid.uuid4())
    directory = paths.documents / document_id
    directory.mkdir(mode=0o700)
    original = directory / "original.txt"
    original.write_text(document.text, encoding="utf-8", newline="")
    canonical = write_canonical_text(directory, document.text)
    document_format = _document_format(input_path)
    outline, unplaced = anchor_outline(document.text, markdown_outline_hints(document.text), None)
    imported = ImportedText(
        document.text, document.source_id, None, count_words(document.text), outline, unplaced
    )
    report = build_report(
        Extraction(document_format, text=document.text, encoding="utf-8"),
        imported,
        duration_seconds=0.0,
    )
    now = now_iso()
    filename = _safe_filename(input_path.name)
    connection.execute(
        """
        INSERT INTO documents (
            document_id, title, filename, format, size_bytes, import_state, created_at,
            updated_at, upload_path, char_count, page_count
        ) VALUES (?, ?, ?, ?, ?, 'ready', ?, ?, ?, ?, NULL)
        """,
        (
            document_id,
            _title_from_filename(filename),
            filename,
            document_format,
            len(document.text.encode("utf-8")),
            now,
            now,
            str(original),
            report.char_count,
        ),
    )
    insert_revision(
        connection,
        document_id=document_id,
        imported=imported,
        report=report,
        canonical=canonical,
        original=original,
        created_at=now,
    )
    return connection.execute(
        "SELECT * FROM source_revisions WHERE document_id = ?", (document_id,)
    ).fetchone()


class _WarnOnce:
    """Prints the recording warning once per run."""

    def __init__(self) -> None:
        self.printed = False

    def __call__(self, error: BaseException) -> None:
        if not self.printed:
            self.printed = True
            print(RECORDING_WARNING.format(error=f"{type(error).__name__}: {error}"), file=sys.stderr)

    def current_exception(self) -> None:
        """RunRecorder's error hook: it runs inside the failed write's `except`."""
        self(sys.exc_info()[1] or RuntimeError("unknown error"))


class CliRecording:
    """One recorded command-line run: its observer, timed provider, and ending."""

    def __init__(
        self,
        *,
        run_id: str,
        recorder: RunRecorder,
        lock: int,
        config: RunConfig,
        host: str,
        warn: _WarnOnce,
    ) -> None:
        self.run_id = run_id
        self.recorder = recorder
        self._lock = lock
        self._config = config
        self._host = host
        self._warn = warn
        self._ended = False
        self.observer = RuntimeObserver(
            on_stage=self._while_live(recorder.on_stage),
            on_segments=self._while_live(recorder.on_segments),
            on_item=self._while_live(recorder.on_item),
            should_stop=stop_flag_path(run_id).exists,
        )

    @property
    def audit_path(self) -> Path:
        """Where the Run's audit lives, as for a web run."""
        return run_directory(self.run_id) / "audit.json"

    def _while_live(self, callback):
        """Drop callbacks after the Run's end is recorded: after Ctrl-C, pipeline
        threads can still report work, which must not reopen ended nodes."""

        def forward(argument) -> None:
            if not self._ended:
                callback(argument)

        return forward

    def timed(self, provider: ModelProvider) -> ModelProvider:
        """Time each model call for the Run's ETA, and honour a Stop before each call.

        Nothing kills a command-line run after a Stop, as the supervisor kills
        a web worker, so the stop flag is checked here in every stage.
        """
        return TimedProvider(provider, self.recorder, stop_flag_path(self.run_id).exists)

    def _end(self, state: str, failure=None, result: PipelineResult | None = None) -> None:
        if self._ended:
            return
        self._ended = True
        self.recorder.stop_flusher()
        try:
            self.recorder.finish(state, failure, result)
        except Exception as error:
            self._warn(error)
        finally:
            os.close(self._lock)

    def completed(
        self, result: PipelineResult, *, output_path: Path, audit_path: Path | None
    ) -> None:
        """Copy the published files where the app's summary view reads them, then end."""
        try:
            run_dir = run_directory(self.run_id)
            shutil.copyfile(output_path, run_dir / "summary.txt")
            if audit_path is not None and audit_path.is_file():
                shutil.copyfile(audit_path, run_dir / "audit.json")
        except Exception as error:
            self._warn(error)
        self._end("completed", result=result)

    def failed(self, error: BaseException) -> None:
        try:
            tracker = self.recorder.tracker
            item = (
                self.recorder.item_label(error)
                if isinstance(error, ItemFailedError)
                else tracker.current_label()
            )
            failure = classify_failure(
                error,
                host=self._host,
                model=self._config.model,
                timeout_seconds=self._config.timeout_seconds,
                stage=tracker.stage,
                item=item,
                provider=self._config.provider,
            )
        except Exception as classify_error:
            self._warn(classify_error)
            failure = None
        self._end("failed", failure)

    def stopped(self) -> None:
        self._end("stopped")

    def interrupted(self) -> None:
        """Ctrl-C, or an exception the command line does not handle."""
        try:
            failure = cli_interrupted_failure(self.recorder.tracker.stage)
        except Exception:
            failure = None
        self._end("interrupted", failure)


def start_cli_recording(
    config: ParsedConfig, pipeline: PipelineConfig, document: SourceDocument
) -> CliRecording:
    """Create the Document, Run, and running Attempt, holding the Run's worker lock."""
    paths = load_paths()
    db = init_database(paths)
    stored = run_config(config, pipeline)
    run_id = str(uuid.uuid4())
    attempt_id = str(uuid.uuid4())
    warn = _WarnOnce()
    # Lock before the Run row exists, so startup reconciliation never sees
    # this running Run without its live lock.
    lock = hold_worker_lock(run_id)
    try:
        now = now_iso()
        with db.transaction() as connection:
            revision = _revision_for(connection, paths, document, config.app.input_path)
            connection.execute(
                """
                INSERT INTO runs (
                    run_id, document_id, revision_id, state, strategy, config_json,
                    created_at, updated_at, origin
                ) VALUES (?, ?, ?, 'running', ?, ?, ?, ?, 'cli')
                """,
                (
                    run_id,
                    revision["document_id"],
                    revision["revision_id"],
                    stored.strategy,
                    stored.model_dump_json(warnings=False),
                    now,
                    now,
                ),
            )
            connection.execute(
                "INSERT INTO run_attempts (attempt_id, run_id, attempt_number, state, "
                "started_at, worker_pid) VALUES (?, ?, 1, 'running', ?, ?)",
                (attempt_id, run_id, now, os.getpid()),
            )
            record_event(connection, run_id, "attempt", {"attempt_number": 1, "state": "running"})
            record_run_state(connection, run_id, "running")
        tracker = ProgressTracker(
            attempt_number=1,
            started_at=now,
            verify=bool(stored.verify),
            target_words=stored.target_words,
            max_merge_children=stored.max_merge_children,
            max_repair_passes=stored.max_repair_passes,
            prior_paces=_prior_paces(db, stored, run_id, 1),
        )
        recorder = RunRecorder(
            run_id=run_id,
            attempt_id=attempt_id,
            tracker=tracker,
            labeler=NodeLabeler(PageMap.from_json(revision["page_map_json"])),
            on_error=warn.current_exception,
        )
    except BaseException:
        os.close(lock)
        raise
    recording = CliRecording(
        run_id=run_id,
        recorder=recorder,
        lock=lock,
        config=stored,
        host=config.app.ollama_host or config.app.llamacpp_host,
        warn=warn,
    )
    recorder.start_flusher()
    # Provider setup belongs to preparing, as in the web worker.
    recorder.on_stage(StageEvent(StageName.PREPARING, "active"))
    return recording

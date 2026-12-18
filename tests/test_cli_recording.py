"""A command-line run records itself in the web app's database (origin `cli`)."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from summarizer.cli import main
from summarizer.providers.base import GenerationRequest, GenerationResult, ProviderRequestError
from summarizer_web.config import resolve_data_dir
from summarizer_web.errors import ApiError
from summarizer_web.main import create_app
from summarizer_web.services import runs_service
from summarizer_web.worker import reconcile, runner
from summarizer_web.worker.imports import ImportManager
from summarizer_web.worker.reconcile import live_worker_pid, reconcile_on_startup
from summarizer_web.worker.supervisor import RunSupervisor
from tests.test_cli import RecordingProvider, counter_factory

SOURCE = "The harbor moved cargo. The port expanded its docks."


def _rows(query: str, params: tuple = ()) -> list[sqlite3.Row]:
    connection = sqlite3.connect(resolve_data_dir() / "app.db")
    connection.row_factory = sqlite3.Row
    try:
        return connection.execute(query, params).fetchall()
    finally:
        connection.close()


def _run(tmp_path: Path, provider, *arguments: str) -> int:
    source = tmp_path / "harbor-notes.txt"
    source.write_text(SOURCE, encoding="utf-8")
    return main(
        ["--input", str(source), "--output", str(tmp_path / "out.txt"), *arguments],
        provider_factory=lambda _config: provider,
        counter_factory=counter_factory,
    )


class HookProvider(RecordingProvider):
    """Calls `hook` once, on the first model call, while the run is live."""

    def __init__(self, hook, outcome: object = "Cargo moved through the harbor.") -> None:
        super().__init__(outcome)
        self.hook = hook
        self.seen: object = None

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if self.seen is None:
            self.seen = self.hook()
        return super().generate(request)


@pytest.fixture()
def web_api(monkeypatch: pytest.MonkeyPatch):
    """The web app's API over the current data directory, without its workers."""
    monkeypatch.setattr(RunSupervisor, "start", lambda self: None)
    monkeypatch.setattr(ImportManager, "start", lambda self: None)

    def client() -> TestClient:
        return TestClient(create_app())

    return client


def test_a_cli_run_records_a_document_run_and_progress_the_api_serves(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], web_api
) -> None:
    audit = tmp_path / "audit.json"
    assert _run(tmp_path, RecordingProvider("Cargo moved through the harbor."), "--audit", str(audit)) == 0
    assert capsys.readouterr().err == ""

    (document,) = _rows("SELECT * FROM documents")
    assert document["title"] == "harbor-notes"
    assert document["import_state"] == "ready"
    (revision,) = _rows("SELECT * FROM source_revisions")
    assert Path(revision["canonical_path"]).read_text(encoding="utf-8") == SOURCE
    (run,) = _rows("SELECT * FROM runs")
    assert (run["origin"], run["state"], run["document_id"]) == ("cli", "completed", document["document_id"])
    (attempt,) = _rows("SELECT * FROM run_attempts")
    assert (attempt["state"], attempt["worker_pid"]) == ("completed", os.getpid())
    kinds = {row["event_type"] for row in _rows("SELECT event_type FROM run_events")}
    assert {"attempt", "run_state", "stage", "item"} <= kinds

    with web_api() as client:
        served = client.get(f"/api/v1/runs/{run['run_id']}").json()
        assert served["origin"] == "cli"
        assert served["state"] == "completed"
        assert served["can_resume"] is False
        assert served["progress"]["stage"] is not None
        listed = client.get(f"/api/v1/documents/{document['document_id']}/runs").json()
        assert [item["run_id"] for item in listed["runs"]] == [run["run_id"]]
        summary = client.get(f"/api/v1/runs/{run['run_id']}/summary").json()
        assert summary["available"] is True
        assert "Cargo moved through the harbor." in summary["text"]
        assert client.get(f"/api/v1/runs/{run['run_id']}/tree").json()["nodes"]


def test_a_second_run_of_the_same_text_reuses_its_document(tmp_path: Path) -> None:
    assert _run(tmp_path, RecordingProvider()) == 0
    assert _run(tmp_path, RecordingProvider()) == 0

    assert len(_rows("SELECT * FROM documents")) == 1
    assert len(_rows("SELECT * FROM runs WHERE origin = 'cli'")) == 2


def test_a_recorded_run_without_audit_stores_its_audit_in_the_run_directory(tmp_path: Path) -> None:
    assert _run(tmp_path, RecordingProvider("Cargo moved through the harbor.")) == 0

    (run,) = _rows("SELECT run_id FROM runs")
    stored = resolve_data_dir() / "runs" / run["run_id"] / "audit.json"
    assert json.loads(stored.read_text(encoding="utf-8"))
    assert not (tmp_path / "audit.json").exists()


def test_a_markdown_document_entering_the_library_keeps_its_outline(tmp_path: Path) -> None:
    source = tmp_path / "notes.md"
    source.write_text("# Harbor\n\nCargo moved.\n\n## Docks\n\nThe port expanded.\n", encoding="utf-8")
    assert (
        main(
            ["--input", str(source), "--output", str(tmp_path / "out.txt")],
            provider_factory=lambda _config: RecordingProvider("Cargo moved."),
            counter_factory=counter_factory,
        )
        == 0
    )

    (revision,) = _rows("SELECT outline_json FROM source_revisions")
    assert [entry["title"] for entry in json.loads(revision["outline_json"])] == ["Harbor", "Docks"]


def test_no_record_writes_nothing(tmp_path: Path) -> None:
    assert _run(tmp_path, RecordingProvider(), "--no-record") == 0

    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "summary"
    assert not (resolve_data_dir() / "app.db").exists()


def test_an_unusable_data_dir_warns_once_and_the_run_still_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setenv("SUMMARIZER_DATA_DIR", str(blocker / "data"))

    assert _run(tmp_path, RecordingProvider("Short.")) == 0

    err = capsys.readouterr().err
    assert err.count("Recording this run in the web app failed") == 1
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "Short."


def test_a_write_failure_mid_run_warns_once_and_the_run_still_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(*_args, **_kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(runner, "record_event", refuse)

    assert _run(tmp_path, RecordingProvider("Short.")) == 0

    err = capsys.readouterr().err
    assert err.count("Recording this run in the web app failed") == 1
    assert "Traceback" not in err
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "Short."


def test_the_run_holds_its_worker_lock_so_reconciliation_leaves_it_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reconciliation terminates a live worker it does not leave alone; here
    # that would be this test process.
    terminated: list[int] = []
    monkeypatch.setattr(reconcile, "terminate_orphan", terminated.append)

    def while_running():
        (run,) = _rows("SELECT run_id, state FROM runs")
        holder = live_worker_pid(run["run_id"])
        reconcile_on_startup()
        (after,) = _rows("SELECT state FROM runs")
        active = runs_service.get_active_run().run
        return run["run_id"], run["state"], holder, after["state"], active

    provider = HookProvider(while_running)
    assert _run(tmp_path, provider) == 0

    run_id, state, holder, after_reconcile, active = provider.seen
    assert (state, holder, after_reconcile) == ("running", os.getpid(), "running")
    assert terminated == []
    assert active is not None and active.run_id == run_id and active.progress is not None
    (run,) = _rows("SELECT state FROM runs")
    assert run["state"] == "completed"
    assert live_worker_pid(run_id) is None


def test_a_run_whose_process_is_gone_is_interrupted_by_reconciliation(tmp_path: Path) -> None:
    assert _run(tmp_path, RecordingProvider()) == 0
    # Stand in for a process killed mid-run: the Run is active, nobody holds the lock.
    connection = sqlite3.connect(resolve_data_dir() / "app.db")
    with connection:
        connection.execute("UPDATE runs SET state = 'running'")
        connection.execute("UPDATE run_attempts SET state = 'running'")
    connection.close()

    reconcile_on_startup()

    (run,) = _rows("SELECT state FROM runs")
    (attempt,) = _rows("SELECT failure_json FROM run_attempts")
    assert run["state"] == "interrupted"
    assert json.loads(attempt["failure_json"])["code"] == "cli_interrupted"


def test_a_stop_from_the_web_app_stops_the_cli_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def stop():
        (run,) = _rows("SELECT run_id FROM runs")
        runs_service.stop_run(run["run_id"])
        return run["run_id"]

    assert _run(tmp_path, HookProvider(stop)) == 1

    assert "stopped from the web app" in capsys.readouterr().err
    (run,) = _rows("SELECT state FROM runs")
    assert run["state"] == "stopped"


def test_a_failed_cli_run_records_its_failure(tmp_path: Path) -> None:
    assert _run(tmp_path, RecordingProvider(ProviderRequestError("invalid request"))) == 1

    (run,) = _rows("SELECT state FROM runs")
    (attempt,) = _rows("SELECT failure_json FROM run_attempts")
    assert run["state"] == "failed"
    assert "invalid request" in attempt["failure_json"]


def test_ctrl_c_records_the_run_as_interrupted(tmp_path: Path) -> None:
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, RecordingProvider(KeyboardInterrupt()))

    (run,) = _rows("SELECT run_id, state FROM runs")
    (attempt,) = _rows("SELECT failure_json FROM run_attempts")
    assert run["state"] == "interrupted"
    failure = json.loads(attempt["failure_json"])
    assert failure["code"] == "cli_interrupted"
    assert failure["message"] == "The command-line run was interrupted."
    assert failure["hint"] == (
        "Run the command again to start a new Run; with the same --cache-dir it reuses finished work."
    )
    assert live_worker_pid(run["run_id"]) is None


def test_web_resume_of_a_cli_run_is_refused(tmp_path: Path) -> None:
    assert _run(tmp_path, RecordingProvider(ProviderRequestError("invalid request"))) == 1
    (run,) = _rows("SELECT run_id FROM runs")

    with pytest.raises(ApiError) as refused:
        runs_service.resume_run(run["run_id"])

    assert refused.value.code == "run_not_resumable"


def test_a_stop_during_compression_takes_effect_before_the_next_model_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The leaf and merge schedulers poll the stop flag only between their
    # items; a Stop during shortening must still end the run before its next call.
    class CompressingProvider(RecordingProvider):
        def __init__(self) -> None:
            super().__init__("Concise summary.")
            self.stopped_at: int | None = None

        def configure_context_window(self, model, requested, *, timeout_seconds):
            return 32_768

        def generate(self, request: GenerationRequest) -> GenerationResult:
            result = super().generate(request)
            if self.stopped_at is None and (request.operation_id or "").startswith("compression:"):
                (run,) = _rows("SELECT run_id FROM runs")
                runs_service.stop_run(run["run_id"])
                self.stopped_at = len(self.calls)
            return result

    source = tmp_path / "long.txt"
    source.write_text("source " * 1_200, encoding="utf-8")
    provider = CompressingProvider()

    exit_code = main(
        [
            "--input", str(source), "--output", str(tmp_path / "out.txt"),
            "--provider", "ollama", "--model", "local-model", "--max-output-tokens", "12288",
        ],
        provider_factory=lambda _config: provider,
        counter_factory=counter_factory,
    )

    assert provider.stopped_at is not None
    assert len(provider.calls) == provider.stopped_at
    assert exit_code == 1
    assert "stopped from the web app" in capsys.readouterr().err
    (run,) = _rows("SELECT state FROM runs")
    assert run["state"] == "stopped"


def _live_threads() -> set[threading.Thread]:
    return {thread for thread in threading.enumerate() if thread.is_alive()}


class StopOnceProvider(RecordingProvider):
    """Asks the web app to Stop the Run on the first call whose id matches."""

    def __init__(self, prefix: str, *, window: int | None = None) -> None:
        super().__init__("Concise summary.")
        self.prefix = prefix
        self.window = window
        self.stopped = threading.Event()
        self._lock = threading.Lock()

    def configure_context_window(self, model, requested, *, timeout_seconds):
        return self.window

    def generate(self, request: GenerationRequest) -> GenerationResult:
        with self._lock:
            result = super().generate(request)
            operation = request.operation_id or ""
            if operation.startswith("S"):
                # A leaf cites its own segment.
                payload = json.loads(result.text)
                result = GenerationResult(
                    json.dumps({**payload, "provenance": [operation]}), "fake", request.model
                )
            if not self.stopped.is_set() and (request.operation_id or "").startswith(self.prefix):
                (run,) = _rows("SELECT run_id FROM runs")
                runs_service.stop_run(run["run_id"])
                self.stopped.set()
        return result


@pytest.mark.parametrize(
    ("stage", "prefix", "text", "arguments", "window"),
    [
        (
            "leaf",
            "S",
            " ".join(f"Sentence {index} says the harbor moved cargo." for index in range(200)),
            ["--strategy", "hierarchical", "--chunk-tokens", "400", "--context-window", "100000"],
            None,
        ),
        (
            "compression",
            "compression:",
            "source " * 1_200,
            ["--provider", "ollama", "--model", "local-model", "--max-output-tokens", "12288"],
            32_768,
        ),
    ],
)
def test_a_stop_with_concurrent_requests_ends_the_run_as_stopped(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    stage: str,
    prefix: str,
    text: str,
    arguments: list[str],
    window: int | None,
) -> None:
    source = tmp_path / "source.txt"
    source.write_text(text, encoding="utf-8")
    provider = StopOnceProvider(prefix, window=window)
    before = _live_threads()

    exit_code = main(
        [
            "--input", str(source), "--output", str(tmp_path / "out.txt"),
            "--max-concurrency", "4", "--cache-dir", str(tmp_path / "cache"),
            "--run-id", f"stop-{stage}", "--audit", str(tmp_path / "audit.json"),
            *arguments,
        ],
        provider_factory=lambda _config: provider,
        counter_factory=counter_factory,
    )

    assert provider.stopped.is_set(), f"no {stage} call was made"
    err = capsys.readouterr().err
    assert exit_code == 1, err
    assert "stopped from the web app" in err
    assert "Summarization failed" not in err
    (run,) = _rows("SELECT state FROM runs")
    (attempt,) = _rows("SELECT state, failure_json FROM run_attempts")
    assert (run["state"], attempt["state"], attempt["failure_json"]) == ("stopped", "stopped", None)
    deadline = time.monotonic() + 5
    while _live_threads() - before and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not (_live_threads() - before), _live_threads() - before

import json
import re
from pathlib import Path

import pytest

from summarizer import cli
from summarizer.cli import main, parse_args
from summarizer.config import PROVIDER_NAMES, AppConfig, StrategyConfig
from summarizer.providers.base import (
    GenerationRequest,
    GenerationResult,
    ModelProvider,
    ProviderConnectionError,
    ProviderRequestError,
)
from tests.support.compression_provider import compression_generation_payload


class CharacterCounter:
    identity = "test:characters"
    exact = True
    monotonic = True

    def count(self, text: str) -> int:
        return len(text)


class RecordingProvider:
    def __init__(self, outcome: object = "summary") -> None:
        self.outcome = outcome
        self.calls: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.calls.append(request)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        if request.operation_id == "editorial-final":
            text = json.dumps({"text": str(self.outcome)})
        elif (request.operation_id or "").startswith("compression:"):
            text = json.dumps(compression_generation_payload(request))
        elif request.operation_id == "D000001":
            text = json.dumps(
                {
                    "summary": str(self.outcome),
                    "content_units": [],
                    "entities": [],
                    "qualifications": [],
                    "contradictions": [],
                    "quotations": [],
                    "provenance": ["D000001"],
                    "level": 0,
                }
            )
        else:
            identifiers = re.findall(r'"segment_id":"([SD]\d+)"', request.input_text)
            text = json.dumps(
                {
                    "summary": str(self.outcome),
                    "content_units": [],
                    "entities": [],
                    "qualifications": [],
                    "contradictions": [],
                    "quotations": [],
                    "provenance": identifiers[-1:] or ["S000001"],
                    "level": 0,
                }
            )
        return GenerationResult(text, "fake", request.model)


def counter_factory(_config: AppConfig) -> CharacterCounter:
    return CharacterCounter()


def test_parse_args_returns_exact_defaults() -> None:
    parsed = parse_args([])

    assert parsed.app.input_path == Path("input.txt")
    assert parsed.app.output_path == Path("output.txt")
    assert parsed.app.model == "gpt-4o-mini"
    assert parsed.app.provider == "openai"
    assert parsed.app.timeout_seconds == 600
    assert parsed.pipeline.verification.strict_numbers is False
    assert parsed.pipeline.verification.strict_names is False
    assert parsed.retry.max_attempts == 5
    assert parsed.pipeline.target_words == 300
    assert parsed.pipeline.segmentation is None
    assert parsed.pipeline.include_citations is False
    assert parsed.pipeline.cache.enabled is False
    assert parsed.dry_run is False


def test_parse_args_supports_pipeline_overrides() -> None:
    parsed = parse_args(
        [
            "--input", "source.txt", "--output", "summary.txt",
            "--model", "qwen3.8", "--provider", "ollama",
            "--ollama-host", "http://ollama.internal:11434", "--timeout", "42.5",
            "--max-retries", "3", "--target-words", "120", "--chunk-tokens", "2048",
            "--overlap-tokens", "64", "--max-merge-children", "7", "--verify",
            "--max-repair-passes", "2", "--citations", "--strict-numbers", "--strict-names",
            "--audit", "audit.json",
            "--cache-dir", "cache", "--run-id", "run-one", "--resume",
            "--max-concurrency", "3", "--dry-run",
        ]
    )

    assert parsed.app.provider == "ollama"
    assert parsed.app.timeout_seconds == 42.5
    assert parsed.pipeline.target_words == 120
    assert parsed.pipeline.segmentation is not None
    assert parsed.pipeline.segmentation.max_tokens == 2048
    assert parsed.pipeline.segmentation.overlap_tokens == 64
    assert parsed.pipeline.max_merge_children == 7
    assert parsed.pipeline.verification.enabled is True
    assert parsed.pipeline.verification.max_repair_passes == 2
    assert parsed.pipeline.verification.strict_numbers is True
    assert parsed.pipeline.verification.strict_names is True
    assert parsed.pipeline.include_citations is True
    assert parsed.pipeline.audit_path == Path("audit.json")
    assert parsed.pipeline.cache.enabled is True
    assert parsed.pipeline.reliability.run_mode == "resume"
    assert parsed.pipeline.reliability.max_in_flight == 3
    assert parsed.dry_run is True


@pytest.mark.parametrize(
    "arguments",
    [
        ["--timeout", "0"],
        ["--max-retries", "0"],
        ["--target-words", "0"],
        ["--chunk-tokens", "0"],
        ["--overlap-tokens", "-1", "--chunk-tokens", "100"],
        ["--max-merge-children", "0"],
        ["--max-repair-passes", "50"],
        ["--max-concurrency", "0"],
        ["--max-concurrency", "2"],
        ["--input", "same.txt", "--output", "same.txt"],
        ["--run-id", "run-one"],
        ["--resume"],
        ["--cache-dir", "cache"],
    ],
)
def test_parse_args_reports_invalid_configuration(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        parse_args(arguments)
    assert exc_info.value.code == 2


def test_parse_args_explains_concurrency_cache_requirement(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--max-concurrency", "2"])

    assert "--max-concurrency > 1 requires --cache-dir" in capsys.readouterr().err


def test_parse_args_rejects_path_conflicts() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--audit", "input.txt"])
    with pytest.raises(SystemExit):
        parse_args(["--cache-dir", "input.txt", "--run-id", "run", "--audit", "audit.json"])


def test_main_runs_default_pipeline_without_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Source.", encoding="utf-8")
    provider = RecordingProvider("Concise summary.")

    exit_code = main(
        [], provider_factory=lambda _config: provider, counter_factory=counter_factory
    )

    assert exit_code == 0
    assert (tmp_path / "output.txt").read_text(encoding="utf-8") == "Concise summary."
    assert [call.operation_id for call in provider.calls] == ["D000001", "editorial-final"]


def test_main_runs_reliable_mode_with_a_non_ollama_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Source.", encoding="utf-8")
    provider = RecordingProvider("Concise summary.")

    exit_code = main(
        [
            "--provider", "openai",
            "--cache-dir", str(tmp_path / "cache"),
            "--run-id", "r1",
            "--audit", str(tmp_path / "audit.json"),
            "--context-window", "100000",
        ],
        provider_factory=lambda _config: provider,
        counter_factory=counter_factory,
    )

    assert capsys.readouterr().err == ""
    assert exit_code == 0
    assert (tmp_path / "output.txt").read_text(encoding="utf-8") == "Concise summary."
    assert (tmp_path / "audit.json").exists()


def test_parse_args_keeps_the_ollama_host_only_for_ollama() -> None:
    assert parse_args(["--provider", "openai"]).app.ollama_host == ""
    assert parse_args(["--provider", "openai", "--ollama-host", "http://gpu:1"]).app.ollama_host == ""
    assert parse_args(["--provider", "ollama"]).app.ollama_host == "http://localhost:11434"
    assert (
        parse_args(["--provider", "ollama", "--ollama-host", "http://gpu:1"]).app.ollama_host
        == "http://gpu:1"
    )


def test_main_uses_discovered_ollama_context_for_budget_and_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ContextProvider(RecordingProvider):
        def __init__(self) -> None:
            super().__init__("Concise summary.")
            self.context_calls: list[tuple[str, int | None, float]] = []

        def configure_context_window(
            self,
            model: str,
            requested: int | None,
            *,
            timeout_seconds: float,
        ) -> int:
            self.context_calls.append((model, requested, timeout_seconds))
            return 32_768

    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("source " * 1_200, encoding="utf-8")
    provider = ContextProvider()

    exit_code = main(
        # An allowance that an assumed 8k window could not hold, and that lets
        # one extraction answer cover the whole source.
        ["--provider", "ollama", "--model", "local-model", "--max-output-tokens", "12288"],
        provider_factory=lambda _config: provider,
        counter_factory=counter_factory,
    )

    assert exit_code == 0
    assert provider.context_calls == [("local-model", None, 600)]
    operation_ids = [call.operation_id for call in provider.calls]
    assert operation_ids[0] == "D000001"
    assert operation_ids[-1] == "editorial-final"
    assert all(
        operation_id.startswith("compression:")
        for operation_id in operation_ids[1:-1]
    )


def test_main_reports_provider_failure_and_preserves_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Source.", encoding="utf-8")
    (tmp_path / "output.txt").write_text("previous", encoding="utf-8")
    provider = RecordingProvider(ProviderRequestError("invalid request"))

    exit_code = main(
        [], provider_factory=lambda _config: provider, counter_factory=counter_factory
    )

    assert exit_code == 1
    assert "invalid request" in capsys.readouterr().err
    assert (tmp_path / "output.txt").read_text(encoding="utf-8") == "previous"


def test_main_reports_missing_input_without_creating_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    exit_code = main([], provider_factory=lambda _config: RecordingProvider(), counter_factory=counter_factory)
    assert exit_code == 1
    assert "input.txt" in capsys.readouterr().err
    assert not (tmp_path / "output.txt").exists()


def test_dry_run_does_not_construct_provider_or_write_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Source.", encoding="utf-8")
    constructions: list[object] = []

    def provider_factory(_config: AppConfig) -> ModelProvider:
        constructions.append(object())
        raise AssertionError("provider constructed during dry run")

    exit_code = main(
        ["--dry-run"], provider_factory=provider_factory, counter_factory=counter_factory
    )
    assert exit_code == 0
    assert constructions == []
    assert not (tmp_path / "output.txt").exists()


def test_main_reports_missing_openai_credential_without_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (tmp_path / "input.txt").write_text("Source.", encoding="utf-8")

    exit_code = main([], counter_factory=counter_factory)
    stderr = capsys.readouterr().err
    assert exit_code == 1
    assert "OPENAI_API_KEY" in stderr
    assert "Traceback" not in stderr
    assert not (tmp_path / "output.txt").exists()


def test_build_provider_selects_openai_without_ollama_construction() -> None:
    constructions: list[tuple[str, object]] = []
    expected = RecordingProvider()
    provider = cli.build_provider(
        AppConfig(provider="openai"),
        openai_factory=lambda: expected,
        ollama_factory=lambda **kwargs: constructions.append(("ollama", kwargs)),
    )
    assert provider is expected
    assert constructions == []


def test_build_provider_selects_ollama_with_configured_host() -> None:
    constructions: list[tuple[str, object]] = []
    expected = RecordingProvider()
    provider = cli.build_provider(
        AppConfig(provider="ollama", model="qwen3.8", ollama_host="http://ollama.internal:11434"),
        openai_factory=lambda: constructions.append(("openai", None)),
        ollama_factory=lambda **kwargs: constructions.append(("ollama", kwargs)) or expected,
    )
    assert provider is expected
    assert constructions == [("ollama", {"host": "http://ollama.internal:11434"})]


def test_main_reports_unavailable_selected_ollama_service(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Source.", encoding="utf-8")
    selected: list[AppConfig] = []

    def provider_factory(config: AppConfig) -> ModelProvider:
        selected.append(config)
        return RecordingProvider(ProviderConnectionError("Ollama connection failed"))

    exit_code = main(
        ["--provider", "ollama", "--max-retries", "1", "--context-window", "32768"],
        provider_factory=provider_factory,
        counter_factory=counter_factory,
    )
    assert exit_code == 1
    assert "Ollama connection failed" in capsys.readouterr().err
    assert selected[0].provider == "ollama"
    assert not (tmp_path / "output.txt").exists()


@pytest.mark.parametrize("strategy", ["auto", "direct", "hierarchical"])
def test_each_strategy_is_accepted(strategy: str) -> None:
    assert parse_args(["--strategy", strategy]).strategy.strategy == strategy


def test_budget_flags_reach_the_strategy_config() -> None:
    parsed = parse_args(
        ["--strategy", "direct", "--context-window", "32768", "--max-output-tokens", "2048", "--safety-margin-tokens", "512", "--safety-margin-fraction", "0.05", "--max-direct-tokens", "5000"]
    )
    assert parsed.strategy == StrategyConfig(strategy="direct", context_window=32768, max_output_tokens=2048, safety_margin_tokens=512, safety_margin_fraction=0.05, max_direct_tokens=5000)


def test_ollama_uses_offline_conservative_counter() -> None:
    counter = cli.build_counter(
        AppConfig(
            provider="ollama",
            model="unknown-local-model",
            ollama_host="http://localhost:11434",
        )
    )
    assert counter.identity == "estimate:utf8-bytes"


class SectionProvider:
    """Answer every stage with a valid node citing the segments the request supplies."""

    def generate(self, request: GenerationRequest) -> GenerationResult:
        operation = request.operation_id or ""
        if operation == "editorial-final" or operation.endswith("-editorial"):
            payload: dict[str, object] = {"text": "Concise summary."}
        elif operation.startswith("compression:"):
            payload = compression_generation_payload(request)
        else:
            level = 0 if operation.startswith("S") else int(operation.rsplit("L", 1)[1])
            identifiers = (
                [operation]
                if operation.startswith("S")
                else list(dict.fromkeys(re.findall(r'"segment_id":"(S\d+)"', request.input_text)))
            )
            payload = {
                "summary": f"Grounded level {level}.",
                "content_units": [],
                "entities": [],
                "qualifications": [],
                "contradictions": [],
                "quotations": [],
                "provenance": identifiers,
                "level": level,
            }
        return GenerationResult(json.dumps(payload), "fake", request.model)


SECTIONED = "# Alpha\n\nAlpha body text here.\n\n# Beta\n\nBeta body text here.\n"


def _capture_results(monkeypatch: pytest.MonkeyPatch) -> list:
    results: list = []
    real = cli.run_pipeline

    def recording(*args, **kwargs):
        result = real(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(cli, "run_pipeline", recording)
    return results


def test_preserve_sections_off_by_default() -> None:
    assert parse_args([]).preserve_sections is False
    assert parse_args(["--preserve-sections"]).preserve_sections is True


def test_preserve_sections_summarizes_markdown_by_heading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text(SECTIONED, encoding="utf-8")
    results = _capture_results(monkeypatch)

    exit_code = main(
        ["--preserve-sections"],
        provider_factory=lambda _config: SectionProvider(),
        counter_factory=counter_factory,
    )

    assert exit_code == 0
    (result,) = results
    assert result.sections is not None
    assert [node.heading for node in result.sections.nodes] == ["Alpha", "Beta"]
    assert set(result.section_nodes) == {node.id for node in result.sections.nodes}
    assert (tmp_path / "output.txt").read_text(encoding="utf-8") == (
        "# Alpha\n\nConcise summary.\n\n# Beta\n\nConcise summary."
    )


def test_preserve_sections_without_headings_prints_notice_and_matches_mode_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Plain text without headings.", encoding="utf-8")
    results = _capture_results(monkeypatch)
    provider = RecordingProvider("Concise summary.")

    exit_code = main(
        ["--preserve-sections"],
        provider_factory=lambda _config: provider,
        counter_factory=counter_factory,
    )

    assert exit_code == 0
    assert (
        "This document has no headings, so it was summarized without preserving sections."
        in capsys.readouterr().err
    )
    assert results[0].sections is None
    assert (tmp_path / "output.txt").read_text(encoding="utf-8") == "Concise summary."
    assert [call.operation_id for call in provider.calls] == ["D000001", "editorial-final"]


def test_mode_off_ignores_headings_and_prints_no_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text(SECTIONED, encoding="utf-8")
    results = _capture_results(monkeypatch)

    exit_code = main(
        [],
        provider_factory=lambda _config: RecordingProvider("Concise summary."),
        counter_factory=counter_factory,
    )

    assert exit_code == 0
    assert capsys.readouterr().err == ""
    assert results[0].sections is None


def test_dry_run_reports_section_count_only_with_the_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text(SECTIONED, encoding="utf-8")

    def refuse(_config: AppConfig) -> ModelProvider:
        raise AssertionError("provider constructed during dry run")

    assert main(["--dry-run"], provider_factory=refuse, counter_factory=counter_factory) == 0
    assert "Sections" not in capsys.readouterr().out

    assert (
        main(
            ["--dry-run", "--preserve-sections", "--target-words", "400"],
            provider_factory=refuse,
            counter_factory=counter_factory,
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Strategy:" in out
    assert "Sections: 2" in out


# --- --target-ratio ---------------------------------------------------------


def _write_words(path: Path, count: int) -> None:
    path.write_text(" ".join(["word"] * count), encoding="utf-8")


def _refuse(_config: AppConfig) -> ModelProvider:
    raise AssertionError("provider constructed during dry run")


def test_target_words_defaults_to_300_and_no_ratio() -> None:
    parsed = parse_args([])

    assert parsed.pipeline.target_words == 300
    assert parsed.pipeline.target_ratio is None
    assert parsed.verifier is None


@pytest.mark.parametrize("ratio", ["0", "-0.5", "1.01", "2", "nan"])
def test_target_ratio_out_of_range_is_rejected(
    ratio: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--target-ratio", ratio])

    assert "--target-ratio must be greater than 0 and at most 1" in capsys.readouterr().err


def test_target_ratio_conflicts_with_target_words(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--target-ratio", "0.1", "--target-words", "100"])

    assert "cannot be used together" in capsys.readouterr().err


def test_target_ratio_one_is_accepted() -> None:
    assert parse_args(["--target-ratio", "1"]).pipeline.target_ratio == 1.0


@pytest.mark.parametrize(
    ("words", "ratio", "expected"),
    [(1000, "0.1", 100), (7, "0.5", 4), (3, "0.01", 1), (1000, "1", 1000)],
)
def test_main_resolves_the_ratio_against_the_source_word_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    words: int,
    ratio: str,
    expected: int,
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_words(tmp_path / "input.txt", words)
    configs = _spy_pipeline(monkeypatch)

    exit_code = main(
        ["--target-ratio", ratio, "--context-window", "100000"],
        provider_factory=lambda _config: RecordingProvider("Summary."),
        counter_factory=counter_factory,
    )

    assert exit_code == 0
    config = configs[0]
    assert config.target_words == expected  # type: ignore[attr-defined]
    assert config.target_ratio == float(ratio)  # type: ignore[attr-defined]


def test_dry_run_reports_the_resolved_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_words(tmp_path / "input.txt", 400)

    assert (
        main(
            ["--dry-run", "--target-ratio", "0.25"],
            provider_factory=_refuse,
            counter_factory=counter_factory,
        )
        == 0
    )

    assert "Target words: 100 (ratio 0.25 of 400 words)" in capsys.readouterr().out

    assert main(["--dry-run"], provider_factory=_refuse, counter_factory=counter_factory) == 0
    assert "Target words" not in capsys.readouterr().out


def test_descriptor_and_audit_record_the_ratio_only_when_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from summarizer import pipeline

    seen: list[str] = []
    real = pipeline.json.dumps

    def spy(obj: object, *args: object, **kwargs: object) -> str:
        if isinstance(obj, dict) and "verification_runtime" in obj and "pipeline" in obj:
            seen.append(json.dumps(obj["pipeline"], sort_keys=True, default=str))
        return real(obj, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pipeline.json, "dumps", spy)
    monkeypatch.chdir(tmp_path)
    _write_words(tmp_path / "input.txt", 50)

    def run(extra: list[str], name: str) -> None:
        assert (
            main(
                [
                    "--cache-dir", str(tmp_path / name), "--run-id", name,
                    "--audit", str(tmp_path / f"{name}.json"),
                    "--context-window", "100000", *extra,
                ],
                provider_factory=lambda _config: RecordingProvider("Summary."),
                counter_factory=counter_factory,
            )
            == 0
        )

    run([], "plain")
    run(["--target-ratio", "0.5"], "ratio")

    assert "target_ratio" not in seen[0]
    assert '"target_ratio": 0.5' in seen[1]
    assert '"target_words": 25' in seen[1]
    plain = json.loads((tmp_path / "plain.json").read_text())["configuration"]["pipeline"]
    ratio = json.loads((tmp_path / "ratio.json").read_text())["configuration"]["pipeline"]
    assert "target_ratio" not in plain
    assert (ratio["target_ratio"], ratio["target_words"]) == (0.5, 25)


def test_resume_with_the_same_ratio_matches_and_a_different_ratio_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_words(tmp_path / "input.txt", 50)

    def run(ratio: str, *extra: str) -> int:
        return main(
            [
                "--cache-dir", str(tmp_path / "cache"), "--run-id", "r1",
                "--audit", str(tmp_path / "audit.json"),
                "--context-window", "100000", "--target-ratio", ratio, *extra,
            ],
            provider_factory=lambda _config: RecordingProvider("Summary."),
            counter_factory=counter_factory,
        )

    assert run("0.5") == 0
    assert run("0.5", "--resume") == 0
    capsys.readouterr()
    assert run("0.4", "--resume") == 1
    assert "Summarization failed" in capsys.readouterr().err


# --- verifier options -------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [
        ["--verifier-model", "m"],
        ["--verifier-provider", "ollama", "--verifier-model", "m"],
        ["--verifier-host", "http://h:1"],
        ["--verifier-context-window", "9000"],
    ],
)
def test_verifier_options_require_verify(
    arguments: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        parse_args(arguments)

    assert "requires --verify" in capsys.readouterr().err


def test_verifier_model_alone_inherits_the_main_provider_and_host() -> None:
    parsed = parse_args(
        ["--verify", "--provider", "ollama", "--model", "big", "--ollama-host", "http://gpu:1",
         "--verifier-model", "small"]
    )

    assert parsed.verifier is not None
    assert parsed.verifier.app.provider == "ollama"
    assert parsed.verifier.app.model == "small"
    assert parsed.verifier.app.ollama_host == "http://gpu:1"
    assert parsed.verifier.context_window is None


def test_verifier_provider_that_differs_requires_a_model(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--verify", "--verifier-provider", "ollama"])

    assert "--verifier-model is required" in capsys.readouterr().err


def test_verifier_provider_equal_to_main_may_omit_the_model() -> None:
    parsed = parse_args(
        ["--verify", "--verifier-provider", "openai", "--verifier-context-window", "1000"]
    )

    assert parsed.verifier is not None
    assert parsed.verifier.app.model == "gpt-4o-mini"
    assert parsed.verifier.context_window == 1000


def test_verifier_host_rules(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--verify", "--verifier-model", "m", "--verifier-host", "http://h:1"])
    assert "only valid with a verifier on ollama or llamacpp" in capsys.readouterr().err

    parsed = parse_args(
        ["--verify", "--verifier-provider", "ollama", "--verifier-model", "m",
         "--verifier-host", "http://v:1"]
    )
    assert parsed.verifier is not None
    assert parsed.verifier.app.ollama_host == "http://v:1"
    assert parsed.app.ollama_host == ""

    default = parse_args(["--verify", "--verifier-provider", "ollama", "--verifier-model", "m"])
    assert default.verifier is not None
    assert default.verifier.app.ollama_host == "http://localhost:11434"

    llama = parse_args(["--verify", "--verifier-provider", "llamacpp", "--verifier-model", "m"])
    assert llama.verifier is not None
    assert llama.verifier.app.llamacpp_host == cli.DEFAULT_LLAMACPP_HOST
    assert llama.verifier.app.ollama_host == ""


def test_verifier_model_rules_follow_the_main_model_rules(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--verify", "--verifier-provider", "openrouter", "--verifier-model", "a b"])
    assert "OpenRouter model ID" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        parse_args(["--verify", "--verifier-context-window", "0"])
    assert "must be positive" in capsys.readouterr().err


def test_openrouter_pin_carries_to_an_openrouter_verifier_only() -> None:
    pinned = ["--verify", "--provider", "openrouter", "--model", "a/b",
              "--openrouter-upstream", "deepinfra"]
    parsed = parse_args([*pinned, "--verifier-model", "c/d"])
    assert parsed.verifier is not None
    assert parsed.verifier.app.openrouter_upstream == "deepinfra"

    other = parse_args([*pinned, "--verifier-provider", "ollama", "--verifier-model", "c"])
    assert other.verifier is not None
    assert other.verifier.app.openrouter_upstream == ""


class _WindowProvider(RecordingProvider):
    def __init__(self, window: int | None) -> None:
        super().__init__("Summary.")
        self.window = window
        self.context_calls: list[tuple[str, int | None, float]] = []

    def configure_context_window(
        self, model: str, requested: int | None, *, timeout_seconds: float
    ) -> int | None:
        self.context_calls.append((model, requested, timeout_seconds))
        return self.window


def _spy_pipeline(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    import types

    configs: list[object] = []

    def fake(*_args: object, **kwargs: object) -> object:
        configs.append(kwargs["config"])
        return types.SimpleNamespace(final=types.SimpleNamespace(text="Summary."))

    monkeypatch.setattr(cli, "run_pipeline", fake)
    return configs


def test_main_hands_the_pipeline_a_separate_verifier_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Source.", encoding="utf-8")
    configs = _spy_pipeline(monkeypatch)
    built: list[AppConfig] = []
    counters: list[AppConfig] = []
    main_provider = RecordingProvider("Summary.")
    verifier_provider = _WindowProvider(40_000)

    def provider_factory(app: AppConfig) -> ModelProvider:
        built.append(app)
        return verifier_provider if app.provider == "ollama" else main_provider

    def counting(app: AppConfig) -> CharacterCounter:
        counters.append(app)
        return CharacterCounter()

    exit_code = main(
        ["--verify", "--context-window", "100000", "--timeout", "42",
         "--verifier-provider", "ollama", "--verifier-model", "judge",
         "--verifier-host", "http://v:1"],
        provider_factory=provider_factory,
        counter_factory=counting,
    )

    assert exit_code == 0
    assert [app.provider for app in built] == ["openai", "ollama"]
    assert [app.provider for app in counters] == ["openai", "ollama"]
    assert built[1].ollama_host == "http://v:1"
    runtime = configs[0].verification_runtime  # type: ignore[attr-defined]
    assert runtime.provider_identity == "ollama"
    assert runtime.model == "judge"
    assert runtime.context_window_tokens == 40_000
    assert runtime.timeout_seconds == 42
    assert runtime.counter.identity == "test:characters"
    assert (runtime.ollama_host, runtime.llamacpp_host, runtime.openrouter_upstream) == (
        "http://v:1",
        "",
        "",
    )
    assert isinstance(runtime.provider, cli.RetryingProvider)
    assert verifier_provider.context_calls == [("judge", None, 42)]
    assert configs[0].verification.enabled is True  # type: ignore[attr-defined]


def test_explicit_verifier_window_is_passed_to_the_provider_and_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Source.", encoding="utf-8")
    configs = _spy_pipeline(monkeypatch)
    verifier_provider = _WindowProvider(None)

    exit_code = main(
        ["--verify", "--provider", "ollama", "--model", "big", "--context-window", "100000",
         "--verifier-model", "small", "--verifier-context-window", "20000"],
        provider_factory=lambda app: (
            verifier_provider if app.model == "small" else RecordingProvider("Summary.")
        ),
        counter_factory=counter_factory,
    )

    assert exit_code == 0
    assert verifier_provider.context_calls == [("small", 20_000, 600)]
    runtime = configs[0].verification_runtime  # type: ignore[attr-defined]
    assert runtime.context_window_tokens == 20_000
    assert runtime.provider_identity == "ollama"


def test_known_openai_verifier_window_comes_from_the_model_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Source.", encoding="utf-8")
    configs = _spy_pipeline(monkeypatch)

    assert (
        main(
            ["--verify", "--provider", "ollama", "--model", "big", "--context-window", "100000",
             "--verifier-provider", "openai", "--verifier-model", "gpt-4o-mini"],
            provider_factory=lambda _app: RecordingProvider("Summary."),
            counter_factory=counter_factory,
        )
        == 0
    )

    runtime = configs[0].verification_runtime  # type: ignore[attr-defined]
    assert runtime.provider_identity == "openai"
    assert runtime.context_window_tokens == 128_000


def test_without_verifier_options_no_runtime_is_injected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Source.", encoding="utf-8")
    configs = _spy_pipeline(monkeypatch)
    built: list[AppConfig] = []

    def provider_factory(app: AppConfig) -> ModelProvider:
        built.append(app)
        return RecordingProvider("Summary.")

    assert (
        main(["--verify"], provider_factory=provider_factory, counter_factory=counter_factory)
        == 0
    )
    assert len(built) == 1
    assert configs[0].verification_runtime is None  # type: ignore[attr-defined]


def test_too_small_verifier_window_fails_before_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Source.", encoding="utf-8")
    configs = _spy_pipeline(monkeypatch)

    exit_code = main(
        ["--verify", "--verifier-model", "gpt-4o-mini", "--verifier-context-window", "9000"],
        provider_factory=lambda _app: RecordingProvider("Summary."),
        counter_factory=counter_factory,
    )

    err = capsys.readouterr().err
    assert exit_code == 1
    assert "cannot hold a verification request" in err
    assert "9000" in err
    assert configs == []
    assert not (tmp_path / "output.txt").exists()


def test_dry_run_reports_the_verifier_without_contacting_a_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Source.", encoding="utf-8")

    exit_code = main(
        ["--dry-run", "--verify", "--verifier-provider", "ollama", "--verifier-model", "judge",
         "--verifier-context-window", "32000"],
        provider_factory=_refuse,
        counter_factory=counter_factory,
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Verifier provider: ollama" in out
    assert "Verifier model: judge" in out
    assert "Verifier token counts: exact (test:characters)" in out
    assert "Verifier context window: 32000 tokens" in out


def test_dry_run_checks_an_assumed_window_the_run_would_also_assume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An OpenAI verifier's window resolves offline in a run too, so the dry run fails as it would."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Source.", encoding="utf-8")

    exit_code = main(
        ["--dry-run", "--verify", "--verifier-model", "unlisted-judge"],
        provider_factory=_refuse,
        counter_factory=counter_factory,
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Verifier context window: 8192 tokens (assumed)" in captured.out
    assert "cannot hold a verification request" in captured.err


@pytest.mark.parametrize("provider", sorted(cli.WINDOW_REPORTING_PROVIDERS))
def test_dry_run_defers_the_capacity_check_to_a_provider_reported_window(
    provider: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Source.", encoding="utf-8")

    exit_code = main(
        ["--dry-run", "--verify", "--verifier-provider", provider, "--verifier-model", "org/judge"],
        provider_factory=_refuse,
        counter_factory=counter_factory,
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Verifier context window: read from the provider when the run starts" in out
    assert "--verifier-context-window to check it now" in out
    assert "tokens (assumed)" not in out


def test_window_reporting_providers_are_the_adapters_that_read_a_window() -> None:
    from summarizer.providers.llamacpp import LlamaCppProvider
    from summarizer.providers.ollama import OllamaProvider
    from summarizer.providers.openai import OpenAIProvider
    from summarizer.providers.openrouter import OpenRouterProvider

    adapters = {
        "openai": OpenAIProvider,
        "ollama": OllamaProvider,
        "openrouter": OpenRouterProvider,
        "llamacpp": LlamaCppProvider,
    }
    assert set(adapters) == set(PROVIDER_NAMES)
    assert cli.WINDOW_REPORTING_PROVIDERS == {
        name for name, adapter in adapters.items() if hasattr(adapter, "configure_context_window")
    }


def test_dry_run_rejects_an_explicit_verifier_window_that_is_too_small(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Source.", encoding="utf-8")

    exit_code = main(
        ["--dry-run", "--verify", "--verifier-context-window", "9000"],
        provider_factory=_refuse,
        counter_factory=counter_factory,
    )

    assert exit_code == 1
    assert "cannot hold a verification request" in capsys.readouterr().err

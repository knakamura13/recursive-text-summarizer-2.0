from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from summarizer.audit import AuditPreservation
from summarizer.budget import BudgetReport, resolve_context_window, select_strategy
from summarizer.config import (
    AppConfig,
    CacheConfig,
    ReliabilityConfig,
    RetryPolicy,
    StrategyConfig,
)
from summarizer.finalization import (
    FinalizationVerificationError,
    PublicationError,
    _atomic_replace,
)
from summarizer.compression import word_count
from summarizer.ingestion import SourceDocument, read_source
from summarizer.pipeline import PipelineConfig, run_pipeline
from summarizer.providers.base import ContextWindowProvider, ModelProvider, ProviderError
from summarizer.providers.openai import OpenAIProvider
from summarizer.providers.llamacpp import DEFAULT_LLAMACPP_HOST, LlamaCppProvider
from summarizer.providers.ollama import OllamaProvider
from summarizer.providers.openrouter import OpenRouterProvider
from summarizer.providers.retrying import RetryingProvider
from summarizer.runtime.observers import ItemFailedError, PipelineStopped
from summarizer.sections import SectionOutline, build_section_tree
from summarizer.segmentation import SegmentationConfig, detect_markdown_headings
from summarizer.tokenization import TokenCounter, estimate_notice, resolve_token_counter
from summarizer.verification import VerificationConfig, VerificationRuntime

if TYPE_CHECKING:
    from summarizer_web.worker.cli_recording import CliRecording


@dataclass(frozen=True)
class VerifierSpec:
    """A separate verifier model chosen on the command line."""

    app: AppConfig
    context_window: int | None = None


@dataclass(frozen=True)
class ParsedConfig:
    app: AppConfig
    retry: RetryPolicy
    strategy: StrategyConfig
    pipeline: PipelineConfig
    dry_run: bool = False
    preserve_sections: bool = False
    verifier: VerifierSpec | None = None
    record: bool = True


DEFAULT_MODEL = "gpt-4o-mini"

DEFAULT_TARGET_WORDS = 300

# Providers whose adapter reads the model's context window when a run starts
# (they implement ContextWindowProvider). A dry run contacts no provider, so
# for these it cannot know a window that was not given explicitly.
WINDOW_REPORTING_PROVIDERS = frozenset({"ollama", "llamacpp", "openrouter"})

RECORDING_WARNING = (
    "Recording this run in the web app failed ({error}); the run continues without it."
)

NO_HEADINGS_NOTICE = (
    "This document has no headings, so it was summarized without preserving sections."
)


def build_provider(
    config: AppConfig,
    *,
    openai_factory: Callable[..., ModelProvider] = OpenAIProvider,
    ollama_factory: Callable[..., ModelProvider] = OllamaProvider,
    openrouter_factory: Callable[..., ModelProvider] = OpenRouterProvider,
    llamacpp_factory: Callable[..., ModelProvider] = LlamaCppProvider,
) -> ModelProvider:
    if config.provider == "ollama":
        return ollama_factory(host=config.ollama_host)
    if config.provider == "llamacpp":
        return llamacpp_factory(host=config.llamacpp_host)
    if config.provider == "openrouter":
        return openrouter_factory(upstream=config.openrouter_upstream)
    return openai_factory()


def build_counter(config: AppConfig) -> TokenCounter:
    """Resolve the provider's local token accounting boundary."""
    return resolve_token_counter(
        provider=config.provider,
        model=config.model,
        ollama_host=config.ollama_host,
        llamacpp_host=config.llamacpp_host,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize a UTF-8 text file")
    parser.add_argument("--input", type=Path, default=Path("input.txt"))
    parser.add_argument("--output", type=Path, default=Path("output.txt"))
    parser.add_argument(
        "--model",
        default=None,
        help=(
            f"model name; defaults to {DEFAULT_MODEL}, and is required for "
            "--provider openrouter, whose names look like vendor/model, and for "
            "--provider llamacpp, where it must be the name llama-server serves"
        ),
    )
    parser.add_argument(
        "--provider", choices=("openai", "ollama", "openrouter", "llamacpp"), default="openai"
    )
    parser.add_argument("--ollama-host", default="http://localhost:11434")
    parser.add_argument(
        "--llamacpp-host",
        default=DEFAULT_LLAMACPP_HOST,
        help="with --provider llamacpp, the llama-server to send requests to",
    )
    parser.add_argument(
        "--openrouter-upstream",
        default="",
        help=(
            "with --provider openrouter, send every request only to this "
            "upstream provider (for example deepinfra) and never fall back"
        ),
    )
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--no-record",
        dest="record",
        action="store_false",
        help=(
            "do not record this run in the web app's database; by default a run "
            "shows in the web app with live progress"
        ),
    )
    parser.add_argument("--preserve-sections", action="store_true")
    parser.add_argument(
        "--target-words",
        type=int,
        default=None,
        help=f"target summary size in words; defaults to {DEFAULT_TARGET_WORDS}",
    )
    parser.add_argument(
        "--target-ratio",
        type=float,
        default=None,
        help=(
            "target summary size as a fraction of the source's word count, "
            "greater than 0 and at most 1; excludes --target-words"
        ),
    )
    parser.add_argument(
        "--chunk-tokens",
        type=int,
        default=None,
        help="maximum tokens in each hierarchical source segment",
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=0,
        help="tokens of context repeated between hierarchical segments",
    )
    parser.add_argument("--max-merge-children", type=int, default=None)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--verifier-provider",
        choices=("openai", "ollama", "openrouter", "llamacpp"),
        default=None,
        help="with --verify, run verification on this provider instead of --provider",
    )
    parser.add_argument(
        "--verifier-model",
        default=None,
        help=(
            "with --verify, the model that verifies; required when "
            "--verifier-provider differs from --provider"
        ),
    )
    parser.add_argument(
        "--verifier-host",
        default=None,
        help=(
            "with a verifier on ollama or llamacpp, the server to send "
            "verification requests to; defaults to the main host option"
        ),
    )
    parser.add_argument(
        "--verifier-context-window",
        type=int,
        default=None,
        help="the verifier model's total context size in tokens",
    )
    parser.add_argument("--strict-numbers", action="store_true")
    parser.add_argument("--strict-names", action="store_true")
    parser.add_argument("--max-repair-passes", type=int, default=1)
    parser.add_argument("--citations", action="store_true")
    parser.add_argument("--audit", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument(
        "--strategy",
        choices=("auto", "direct", "hierarchical"),
        default="auto",
        help=(
            "how to execute: auto picks direct when the document provably "
            "fits, direct requires that it fits, hierarchical always splits"
        ),
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=None,
        help=(
            "the model's total context size in tokens; required to use direct "
            "with a model this project has no table entry for"
        ),
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=4096,
        help="output allowance sent with each summary request and reserved when sizing it",
    )
    parser.add_argument(
        "--safety-margin-tokens",
        type=int,
        default=256,
        help="minimum tokens held back from the context window",
    )
    parser.add_argument(
        "--safety-margin-fraction",
        type=float,
        default=0.02,
        help=(
            "fraction of the context window held back; the larger of this and "
            "--safety-margin-tokens applies"
        ),
    )
    parser.add_argument(
        "--max-direct-tokens",
        type=int,
        default=None,
        help=(
            "with --strategy auto, refuse direct above this document size "
            "even when it fits, to force hierarchical execution"
        ),
    )
    return parser


def _conflicts_with_cache(path: Path, cache_root: Path) -> bool:
    path = path.resolve(strict=False)
    cache_root = cache_root.resolve(strict=False)
    return path == cache_root or cache_root in path.parents or path in cache_root.parents


def _parse_verifier(args: argparse.Namespace, app: AppConfig) -> VerifierSpec | None:
    given = [
        flag
        for flag, value in (
            ("--verifier-provider", args.verifier_provider),
            ("--verifier-model", args.verifier_model),
            ("--verifier-host", args.verifier_host),
            ("--verifier-context-window", args.verifier_context_window),
        )
        if value is not None
    ]
    if not given:
        return None
    if not args.verify:
        raise ValueError(f"{given[0]} requires --verify")
    provider = args.verifier_provider or app.provider
    if args.verifier_model is not None:
        model = args.verifier_model
    elif provider != app.provider:
        raise ValueError(
            "--verifier-model is required when --verifier-provider differs from --provider"
        )
    else:
        model = app.model
    if args.verifier_host is not None and provider not in ("ollama", "llamacpp"):
        raise ValueError("--verifier-host is only valid with a verifier on ollama or llamacpp")
    if args.verifier_context_window is not None and args.verifier_context_window <= 0:
        raise ValueError("--verifier-context-window must be positive")
    ollama_host = ""
    llamacpp_host = ""
    if provider == "ollama":
        ollama_host = args.verifier_host or args.ollama_host
    elif provider == "llamacpp":
        llamacpp_host = args.verifier_host or args.llamacpp_host
    # A pin on the main OpenRouter run keeps applying to an OpenRouter verifier.
    upstream = app.openrouter_upstream if provider == "openrouter" else ""
    verifier_app = replace(
        app,
        model=model,
        provider=provider,
        ollama_host=ollama_host,
        llamacpp_host=llamacpp_host,
        openrouter_upstream=upstream,
    )
    return VerifierSpec(app=verifier_app, context_window=args.verifier_context_window)


def parse_args(argv: list[str] | None = None) -> ParsedConfig:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.target_ratio is not None:
            if args.target_words is not None:
                raise ValueError("--target-ratio and --target-words cannot be used together")
            if not 0 < args.target_ratio <= 1:
                raise ValueError("--target-ratio must be greater than 0 and at most 1")
        target_words = DEFAULT_TARGET_WORDS if args.target_words is None else args.target_words
        if args.model is None:
            if args.provider == "openrouter":
                # The default is an OpenAI name, which OpenRouter would take
                # for a different model or reject.
                raise ValueError("--model is required with --provider openrouter")
            if args.provider == "llamacpp":
                raise ValueError("--model is required with --provider llamacpp")
            args.model = DEFAULT_MODEL
        app = AppConfig(
            input_path=args.input,
            output_path=args.output,
            model=args.model,
            provider=args.provider,
            ollama_host=args.ollama_host if args.provider == "ollama" else "",
            timeout_seconds=args.timeout,
            openrouter_upstream=args.openrouter_upstream,
            llamacpp_host=args.llamacpp_host if args.provider == "llamacpp" else "",
        )
        verifier = _parse_verifier(args, app)
        retry = RetryPolicy(max_attempts=args.max_retries)
        strategy = StrategyConfig(
            strategy=args.strategy,
            context_window=args.context_window,
            max_output_tokens=args.max_output_tokens,
            safety_margin_tokens=args.safety_margin_tokens,
            safety_margin_fraction=args.safety_margin_fraction,
            max_direct_tokens=args.max_direct_tokens,
        )
        if args.chunk_tokens is None:
            if args.overlap_tokens:
                raise ValueError("--overlap-tokens requires --chunk-tokens")
            segmentation = None
        else:
            segmentation = SegmentationConfig(
                max_tokens=args.chunk_tokens, overlap_tokens=args.overlap_tokens
            )
        verification = VerificationConfig(
            enabled=args.verify,
            max_repair_passes=args.max_repair_passes,
            strict_numbers=args.strict_numbers,
            strict_names=args.strict_names,
        )
        if args.max_merge_children is not None and args.max_merge_children <= 0:
            raise ValueError("max_merge_children must be positive when provided")
        cache_enabled = args.cache_dir is not None
        if args.max_concurrency > 1 and not cache_enabled:
            raise ValueError("--max-concurrency > 1 requires --cache-dir")
        if args.resume and not cache_enabled:
            raise ValueError("--resume requires --cache-dir")
        if args.run_id is not None and not cache_enabled:
            raise ValueError("--run-id requires --cache-dir")
        if cache_enabled and not (args.run_id or "").strip():
            raise ValueError("--cache-dir requires --run-id")
        if cache_enabled and args.audit is None and not args.dry_run:
            raise ValueError("--cache-dir requires --audit for paired publication")
        cache_root = args.cache_dir or Path(".summarizer-cache")
        cache = CacheConfig(enabled=cache_enabled, root=cache_root)
        reliability = ReliabilityConfig(
            max_in_flight=args.max_concurrency,
            run_mode="resume" if args.resume else "new",
            run_id=args.run_id,
        )
        if args.audit is not None:
            audit_resolved = args.audit.resolve(strict=False)
            if audit_resolved in {
                app.input_path.resolve(strict=False),
                app.output_path.resolve(strict=False),
            }:
                raise ValueError("audit path must differ from input and output paths")
        if cache_enabled and any(
            _conflicts_with_cache(path, cache.root)
            for path in (app.input_path, app.output_path, args.audit)
            if path is not None
        ):
            raise ValueError("cache directory must not overlap input, output, or audit paths")
        pipeline = PipelineConfig(
            target_words=target_words,
            target_ratio=args.target_ratio,
            segmentation=segmentation,
            max_merge_children=args.max_merge_children,
            include_citations=args.citations,
            audit_path=args.audit,
            verification=verification,
            cache=cache,
            reliability=reliability,
        )
        return ParsedConfig(
            app=app,
            retry=retry,
            strategy=strategy,
            pipeline=pipeline,
            dry_run=args.dry_run,
            preserve_sections=args.preserve_sections,
            verifier=verifier,
            record=args.record,
        )
    except ValueError as error:
        parser.error(str(error))




def _report_dry_run(report: BudgetReport) -> None:
    print(f"Strategy: {report.strategy}")
    print(f"Context window: {report.context_window_tokens} tokens")
    print(f"Usable input capacity: {report.usable_input_capacity} tokens")


def _describe_upstream(app: AppConfig) -> str:
    return f"{app.openrouter_upstream} (pinned)" if app.openrouter_upstream else "not pinned"


def _report_openrouter_dry_run(
    app: AppConfig, report: BudgetReport, counter: TokenCounter, *, explicit_window: bool
) -> None:
    """Say what a dry run could not establish offline about an OpenRouter run.

    A dry run never contacts a provider, so the window is the explicit value or
    an assumed one; the listing is read only by a real run.
    """
    print(f"Provider: {app.provider}")
    print(f"Model: {app.model}")
    print(f"Upstream: {_describe_upstream(app)}")
    if explicit_window:
        print("Context window source: explicit")
    else:
        print(
            "Context window source: assumed; pass --context-window, or run "
            "without --dry-run to read it from OpenRouter's model listing"
        )
    kind = "exact" if counter.exact else "estimate"
    print(f"Token counts: {kind} ({counter.identity})")
    notice = estimate_notice(counter)
    if notice is not None:
        print(notice, file=sys.stderr)


_WINDOW_SOURCE_LABELS = {
    "explicit": "from --context-window",
    "model_listing": "OpenRouter model listing",
    "assumed": "assumed",
}


def _report_openrouter_run(
    app: AppConfig, provider: object, counter: TokenCounter, window: int | None
) -> None:
    source = getattr(provider, "window_source", None)
    if window is not None and source in _WINDOW_SOURCE_LABELS:
        print(
            f"Context window: {window} tokens ({_WINDOW_SOURCE_LABELS[source]})",
            file=sys.stderr,
        )
    elif window is None:
        print(
            "Context window is assumed; pass --context-window to set it.",
            file=sys.stderr,
        )
    caveat = getattr(provider, "window_notice", None)
    if caveat:
        print(caveat, file=sys.stderr)
    print(f"Upstream: {_describe_upstream(app)}", file=sys.stderr)
    notice = estimate_notice(counter)
    if notice is not None:
        print(notice, file=sys.stderr)


def _plural(count: int, noun: str) -> str:
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


def preservation_notice(preservation: AuditPreservation | None) -> str | None:
    """One line on what verification removed from the draft, or None when it did not run."""
    if preservation is None:
        return None
    line = (
        f"Verification kept {preservation.published_words:,} of "
        f"{preservation.draft_words:,} draft words; removed "
        f"{_plural(preservation.removed_sentences, 'sentence')} "
        f"({_plural(preservation.removed_words, 'word')})"
    )
    if preservation.removed_by_verdict:
        line += ": " + ", ".join(
            f"{item.verdict} {item.sentences:,}" for item in preservation.removed_by_verdict
        )
    if preservation.rewritten_sentences:
        line += (
            f"; published {_plural(preservation.rewritten_sentences, 'sentence')} "
            "in rewritten wording"
        )
    if preservation.unresolved_sentences:
        line += (
            f"; {_plural(preservation.unresolved_sentences, 'sentence')} "
            f"({_plural(preservation.unresolved_words or 0, 'word')}) left unresolved"
        )
    return line + "."


def _report_request_count(provider: object) -> None:
    """Log how many chat requests were sent, since each one is billed."""
    count = getattr(provider, "request_count", None)
    if isinstance(count, int):
        print(f"OpenRouter chat requests: {count}", file=sys.stderr)


def resolve_target_ratio(text: str, ratio: float) -> int:
    """The target size in words for a ratio of the source's word count.

    Words are counted with the function the pipeline's length band uses.
    """
    return max(1, round(word_count(text) * ratio))


def _verifier_window(
    spec: VerifierSpec, provider: object | None, timeout_seconds: float
) -> tuple[int, bool]:
    """The verifier's window and whether it is only assumed.

    Resolved as the main window is: an explicit value, else what the provider
    reports (only when one is supplied; a dry run supplies none), else the
    known model table, else the assumed window.
    """
    explicit = spec.context_window
    if provider is not None and isinstance(provider, ContextWindowProvider):
        configured = provider.configure_context_window(
            spec.app.model, explicit, timeout_seconds=timeout_seconds
        )
        if configured is not None:
            explicit = configured
    window = resolve_context_window(
        provider=spec.app.provider, model=spec.app.model, explicit=explicit
    )
    return window.tokens, window.assumed


def _require_verifier_capacity(
    window: int, verification: VerificationConfig
) -> None:
    capacity = window - verification.output_reserve_tokens - verification.safety_margin_tokens
    if capacity < verification.request_tokens:
        raise ValueError(
            f"the verifier's context window of {window} tokens cannot hold a verification "
            f"request: {window} - output reserve {verification.output_reserve_tokens} - "
            f"safety margin {verification.safety_margin_tokens} = {capacity}, below the "
            f"request budget of {verification.request_tokens}; use a larger model or pass "
            "--verifier-context-window"
        )


def _report_verifier_dry_run(
    spec: VerifierSpec, counter: TokenCounter, window: int, assumed: bool, *, deferred: bool
) -> None:
    print(f"Verifier provider: {spec.app.provider}")
    print(f"Verifier model: {spec.app.model}")
    kind = "exact" if counter.exact else "estimate"
    print(f"Verifier token counts: {kind} ({counter.identity})")
    if deferred:
        print(
            "Verifier context window: read from the provider when the run starts, so its "
            "capacity is checked then; pass --verifier-context-window to check it now"
        )
        return
    source = "assumed" if assumed else "explicit or known"
    print(f"Verifier context window: {window} tokens ({source})")


def _start_recording(
    config: ParsedConfig, pipeline: PipelineConfig, document: SourceDocument
) -> CliRecording | None:
    """Record the run in the web app's database, or warn once and run without it.

    The web package is imported here, only when a run records.
    """
    try:
        from summarizer_web.worker.cli_recording import start_cli_recording

        return start_cli_recording(config, pipeline, document)
    except Exception as error:
        print(RECORDING_WARNING.format(error=f"{type(error).__name__}: {error}"), file=sys.stderr)
        return None


def main(
    argv: list[str] | None = None,
    *,
    provider_factory: Callable[[AppConfig], ModelProvider] = build_provider,
    counter_factory: Callable[[AppConfig], TokenCounter] = build_counter,
) -> int:
    config = parse_args(argv)
    raw_provider: ModelProvider | None = None
    recording: CliRecording | None = None
    try:
        document = read_source(config.app.input_path)
        counter = counter_factory(config.app)
        notice = estimate_notice(counter)
        if notice is not None:
            print(notice, file=sys.stderr)
        pipeline_config = config.pipeline
        if pipeline_config.target_ratio is not None:
            pipeline_config = replace(
                pipeline_config,
                target_words=resolve_target_ratio(document.text, pipeline_config.target_ratio),
            )
        outline: SectionOutline | None = None
        if config.preserve_sections:
            headings = tuple(detect_markdown_headings(document.text))
            if headings:
                outline = SectionOutline(headings=headings)
                pipeline_config = replace(pipeline_config, sections=outline)
            else:
                print(NO_HEADINGS_NOTICE, file=sys.stderr)
        verifier_counter: TokenCounter | None = None
        if config.verifier is not None:
            verifier_counter = counter_factory(config.verifier.app)
            notice = estimate_notice(verifier_counter)
            if notice is not None:
                print(notice, file=sys.stderr)
        if config.dry_run:
            report = select_strategy(
                document,
                counter,
                provider=config.app.provider,
                model=config.app.model,
                config=config.strategy,
            )
            _report_dry_run(report)
            if pipeline_config.target_ratio is not None:
                print(
                    f"Target words: {pipeline_config.target_words} "
                    f"(ratio {pipeline_config.target_ratio:g} of "
                    f"{word_count(document.text)} words)"
                )
            if config.verifier is not None and verifier_counter is not None:
                window, assumed = _verifier_window(
                    config.verifier, None, config.app.timeout_seconds
                )
                # Only a window the run will read from the provider is unknown
                # here; any other resolves as the run resolves it, so the check
                # gives the run's answer, an assumed window's failure included.
                deferred = assumed and config.verifier.app.provider in WINDOW_REPORTING_PROVIDERS
                _report_verifier_dry_run(
                    config.verifier, verifier_counter, window, assumed, deferred=deferred
                )
                if not deferred:
                    _require_verifier_capacity(window, config.pipeline.verification)
            if config.app.provider == "openrouter":
                _report_openrouter_dry_run(
                    config.app,
                    report,
                    counter,
                    explicit_window=config.strategy.context_window is not None,
                )
            if outline is not None:
                tree = build_section_tree(
                    document.text,
                    outline.headings,
                    target_words=pipeline_config.target_words,
                )
                print(f"Sections: {len(tree.nodes)}")
            return 0
        if config.record:
            recording = _start_recording(config, pipeline_config, document)
            if recording is not None and pipeline_config.audit_path is None:
                # The web app's summary view reads the Run's own audit, so a
                # recorded run always writes one, as a web run does.
                pipeline_config = replace(pipeline_config, audit_path=recording.audit_path)
        raw_provider = provider_factory(config.app)
        strategy = config.strategy
        if isinstance(raw_provider, ContextWindowProvider):
            context_window = raw_provider.configure_context_window(
                config.app.model,
                strategy.context_window,
                timeout_seconds=config.app.timeout_seconds,
            )
            if context_window is not None:
                strategy = replace(strategy, context_window=context_window)
            if config.app.provider == "openrouter":
                _report_openrouter_run(config.app, raw_provider, counter, context_window)
        provider = RetryingProvider(raw_provider, config.retry)
        if recording is not None:
            provider = recording.timed(provider)
        if config.verifier is not None:
            assert verifier_counter is not None
            raw_verifier = provider_factory(config.verifier.app)
            window, assumed = _verifier_window(
                config.verifier, raw_verifier, config.app.timeout_seconds
            )
            if assumed:
                print(
                    "Verifier context window is assumed; "
                    "pass --verifier-context-window to set it.",
                    file=sys.stderr,
                )
            _require_verifier_capacity(window, config.pipeline.verification)
            pipeline_config = replace(
                pipeline_config,
                verification_runtime=VerificationRuntime(
                    provider=RetryingProvider(raw_verifier, config.retry),
                    counter=verifier_counter,
                    model=config.verifier.app.model,
                    timeout_seconds=config.app.timeout_seconds,
                    context_window_tokens=window,
                    provider_identity=config.verifier.app.provider,
                    ollama_host=config.verifier.app.ollama_host,
                    llamacpp_host=config.verifier.app.llamacpp_host,
                    openrouter_upstream=config.verifier.app.openrouter_upstream,
                ),
            )
        result = run_pipeline(
            document,
            provider,
            counter,
            app=config.app,
            strategy=strategy,
            config=pipeline_config,
            observer=recording.observer if recording is not None else None,
        )
        # Reliable mode publishes the summary and audit together inside the
        # pipeline. The ordinary audit remains an independent atomic file.
        if not config.pipeline.cache.enabled:
            _atomic_replace(config.app.output_path, result.final.text.encode("utf-8"))
        notice = preservation_notice(getattr(result.final, "preservation", None))
        if notice is not None:
            print(notice, file=sys.stderr)
        if config.app.provider == "openrouter":
            _report_request_count(raw_provider)
        if recording is not None:
            recording.completed(
                result, output_path=config.app.output_path, audit_path=config.pipeline.audit_path
            )
        return 0
    except PipelineStopped:
        # Only a recorded run can be stopped: from the web app, via its stop flag.
        print("Summarization stopped from the web app.", file=sys.stderr)
        if recording is not None:
            recording.stopped()
        return 1
    except (
        OSError,
        ProviderError,
        ValueError,
        ItemFailedError,
        FinalizationVerificationError,
        PublicationError,
    ) as error:
        print(f"Summarization failed: {error}", file=sys.stderr)
        if config.app.provider == "openrouter" and raw_provider is not None:
            _report_request_count(raw_provider)
        if recording is not None:
            recording.failed(error)
        return 1
    except Exception as error:
        if recording is not None:
            recording.failed(error)
        raise
    except BaseException:
        # Ctrl-C ends the recorded Run as interrupted.
        if recording is not None:
            recording.interrupted()
        raise

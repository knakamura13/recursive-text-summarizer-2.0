"""Run preflight: what a Run with a given configuration would do, without running it.

Preflight never raises for a bad configuration. Every problem is a coded
Notice; errors make ``ok`` false, warnings do not.

Errors: ``invalid_config`` (the configuration does not validate, or a
configured context window exceeds the model maximum), ``model_required``,
``document_not_found``, ``document_not_ready`` (importing or failed),
``model_not_installed``, ``context_window_unknown`` (no configured window and
no model metadata), ``budget`` (the Run would fail its budget checks).
Warnings: ``ollama_unreachable`` (the installed models could not be fetched),
``context_window_assumed`` (the context lookup failed), ``merge_capacity`` (a merge request may not hold two leaf summaries), and
``budget`` when the only window known is the assumed one.

For a llama.cpp Run the Ollama checks are skipped and the saved llama-server is
asked instead. Errors: ``model_not_served`` (the server answers to other names),
``invalid_config`` (a configured window exceeds its per-slot context). Warnings:
``llamacpp_unreachable`` (the server could not be asked; the assumed window is
used), ``token_counts_estimated`` when its tokenizer could not be reached. The
window is the configured one, else the server's per-slot context, as the worker
resolves it.

For an OpenRouter Run the Ollama checks are skipped. Errors: ``openrouter_key_missing`` (the server's
environment has no key), ``openrouter_key_rejected`` (the model listing refused it). Warnings:
``token_counts_estimated`` (the counts behind every estimate are not exact), ``third_party_processing``
(the document text leaves this machine and each request is billed), ``context_window_note`` (a
caveat about the window: a pinned upstream may have a smaller one, or the model was matched through its base), and ``context_window_assumed``
when the model listing was unusable. The window is the explicit value bounded by the listing, else
the listing, else assumed, as the worker resolves it.

The context window is resolved as the worker resolves it: a configured window
is used as is, otherwise min(model maximum, DEFAULT_OLLAMA_CONTEXT_WINDOW)
from ``/api/show``; an unknown model window blocks preflight unless configured.
Estimates come from the pipeline's own functions: ``select_strategy``
for the strategy and capacity, ``plan_run_requests`` for the editorial and
first merge request budgets, ``leaf_segmentation`` + ``segment_document`` for
the leaf count, ``plan_merge_request`` for the merge fanout, and the progress
service's call estimators, which also drive the Run ETA. The call count is
model requests: one per leaf, merge and editorial, and for verification one
decomposition call and one call per batch of claims, with one repair round
when repair passes are on. The time estimate prices those calls at the pace
the latest Runs of the same provider and model measured, and is absent before
any such Run.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from threading import Lock
from typing import Any

from pydantic import ValidationError

from summarizer.budget import (
    ASSUMED_CONTEXT_WINDOW,
    BudgetError,
    BudgetReport,
    RequestBudgetError,
    RequestLimits,
    resolve_context_window,
    select_strategy,
)
from summarizer.config import LOCAL_SCHEMA_PROVIDERS, AppConfig, StrategyConfig
from summarizer.hierarchy import plan_merge_request
from summarizer.ingestion import SourceDocument
from summarizer.merge import child_fence_tokens
from summarizer.pipeline import leaf_segmentation, plan_run_requests
from summarizer.providers.base import (
    ProviderAuthenticationError,
    ProviderConnectionError,
    ProviderError,
    ProviderTimeoutError,
)
from summarizer.providers.llamacpp import ModelNotServedError, SlotContextTooSmallError
from summarizer.providers.openrouter import ContextWindowTooLargeError
from summarizer.providers.ollama import DEFAULT_OLLAMA_CONTEXT_WINDOW
from summarizer.segmentation import SegmentationConfig, SegmentationError, segment_document
from summarizer.study import MEASURED_READING_WORDS
from summarizer.summaries import MAX_PROVIDER_SUMMARY_SCHEMA_JSON_BYTES
from summarizer.tokenization import TokenCounter, estimate_notice, resolve_token_counter
from summarizer_web.errors import ApiError
from summarizer_web.models.api import Notice, PreflightResponse, RunConfig
from summarizer_web.services.documents_service import (
    canonical_text,
    get_document,
    latest_revision,
)
from summarizer_web.services.ollama_service import (
    OllamaContextLengthUnknownError,
    OllamaError,
    installed_models,
    is_installed,
    model_context_length,
)
from summarizer_web.services import anthropic_service, llamacpp_service, openrouter_service
from summarizer_web.db.connection import get_database
from summarizer_web.services.progress_service import (
    DEFAULT_CLAIMS_PER_CALL,
    claims_per_call,
    estimate_merge_calls,
    estimate_seconds,
    measured_paces,
    planned_calls,
)
from summarizer_web.services.settings_service import get_settings
from summarizer_web.worker.runner import segmentation_config, strategy_config
from summarizer_web.worker.study import reading_problem, reading_text, study_estimate

# A leaf's JSON output is capped at max_output_tokens model tokens, while the
# byte counter the pipeline uses for Ollama charges one unit per UTF-8 byte;
# model output averages about four bytes per token.
_BYTES_PER_OUTPUT_TOKEN = 4
_LEAF_COUNT_CACHE_SIZE = 64
_leaf_counts: OrderedDict[tuple[str, str, int, int], int] = OrderedDict()
_leaf_counts_lock = Lock()

_OPENROUTER_LISTING_TIMEOUT_SECONDS = 15.0
_LLAMACPP_TIMEOUT_SECONDS = 5.0

_FIELD_LABELS = {
    "provider": "Provider",
    "openrouter_upstream": "OpenRouter upstream",
    "model": "Model",
    "target_words": "Target words",
    "strategy": "Strategy",
    "verify": "Verify",
    "max_repair_passes": "Repair passes",
    "citations": "Citations",
    "context_window": "Context window",
    "max_output_tokens": "Max output tokens",
    "safety_margin_tokens": "Safety margin tokens",
    "safety_margin_fraction": "Safety margin fraction",
    "chunk_tokens": "Chunk tokens",
    "overlap_tokens": "Overlap tokens",
    "max_merge_children": "Max merge children",
    "max_concurrency": "Concurrency",
    "timeout_seconds": "Timeout",
    "max_retries": "Retries",
}


def run_preflight(payload: dict[str, Any]) -> PreflightResponse:
    """Check a PreflightRequest body whose ``config`` may be invalid."""
    document_id = payload.get("document_id")
    if not isinstance(document_id, str) or not document_id.strip():
        raise ApiError(422, "invalid_request", "document_id is required.")
    errors: list[Notice] = []
    warnings: list[Notice] = []

    raw_config = payload.get("config")
    config = _validated_config(raw_config, errors)
    model = (config.model if config is not None else _raw_model(raw_config)).strip()
    if not model:
        errors.append(_error("model_required", "Choose a model for this Run."))
    document = _ready_document(document_id, errors)
    if config is not None and config.strategy == "study":
        return _preflight_study(config, document_id, document, errors, warnings)

    provider = config.provider if config is not None else _raw_provider(raw_config)
    if provider == "openrouter":
        return _preflight_openrouter(config, document, model, errors, warnings)
    if provider == "llamacpp":
        return _preflight_llamacpp(config, document, model, errors, warnings)

    host = get_settings().ollama_host
    model_installed: bool | None = None
    if model:
        try:
            model_installed = is_installed(model, installed_models(host))
        except OllamaError as error:
            warnings.append(
                _warning(
                    "ollama_unreachable",
                    f"{error.message} The model and its context window could not be checked.",
                )
            )
        else:
            if not model_installed:
                errors.append(
                    _error(
                        "model_not_installed",
                        f"Model {model} is not installed. Run `ollama pull {model}` "
                        "or choose another model.",
                    )
                )
    if config is None or document is None or not model:
        return PreflightResponse(
            ok=False, model_installed=model_installed, errors=errors, warnings=warnings
        )

    window, source = _context_window(
        host, model, config, check_model=model_installed is True, errors=errors, warnings=warnings
    )
    if any(error.code == "context_window_unknown" for error in errors):
        return PreflightResponse(
            ok=False, model_installed=model_installed, errors=errors, warnings=warnings
        )
    strategy = strategy_config(config)
    if source == "model":
        strategy = replace(strategy, context_window=window)
    counter = resolve_token_counter(provider="ollama", model=model, ollama_host=host)
    notice = estimate_notice(counter)
    if notice is not None:
        warnings.append(_warning("token_counts_estimated", notice))
    response = PreflightResponse(
        ok=False,
        context_window_tokens=resolve_context_window(
            provider="ollama", model=model, explicit=strategy.context_window
        ).tokens,
        context_window_source=source,
        model_installed=model_installed,
    )
    app = AppConfig(model=model, provider="ollama", ollama_host=host)
    return _estimate(
        document,
        counter,
        config,
        strategy=strategy,
        app=app,
        assumed=source == "assumed",
        response=response,
        errors=errors,
        warnings=warnings,
    )


def _preflight_study(
    config: RunConfig,
    document_id: str,
    document: SourceDocument | None,
    errors: list[Notice],
    warnings: list[Notice],
) -> PreflightResponse:
    """Preflight for a study summary: the key, the chosen part, and what it would cost."""
    response = PreflightResponse(ok=False, provider="anthropic", selected_strategy="study")
    if not anthropic_service.key_is_set():
        errors.append(_error("anthropic_key_missing", anthropic_service.KEY_MISSING_MESSAGE))
    if document is None:
        return _finish(response, errors, warnings)
    revision = latest_revision(document_id)
    problem = reading_problem(config, revision, document.text)
    reading = reading_text(config, document.text)
    words = len(reading.split())
    if problem is not None:
        errors.append(_error("reading_unusable", problem))
        return _finish(response.model_copy(update={"reading_words": words}), errors, warnings)
    if words > MEASURED_READING_WORDS:
        warnings.append(
            _warning(
                "reading_long",
                f"Summaries were tested on readings of up to {MEASURED_READING_WORDS:,} words. "
                "A longer one may lose details. One chapter at a time is safer.",
            )
        )
    guess = study_estimate(config, revision, document.text)
    return _finish(
        response.model_copy(
            update={
                "reading_words": words,
                "estimated_summary_words": guess.summary_words,
                "estimated_cost_usd": guess.cost_usd,
                "estimated_cost_high_usd": guess.cost_high_usd,
                "estimated_seconds": guess.seconds,
                "page_pictures": guess.pictures,
            }
        ),
        errors,
        warnings,
    )


def _estimate(
    document: SourceDocument,
    counter: TokenCounter,
    config: RunConfig,
    *,
    strategy: StrategyConfig,
    app: AppConfig,
    assumed: bool,
    response: PreflightResponse,
    errors: list[Notice],
    warnings: list[Notice],
) -> PreflightResponse:
    """The strategy, capacity and call estimates, shared by every provider."""
    try:
        report = select_strategy(
            document, counter, provider=app.provider, model=app.model, config=strategy
        )
        limits = plan_run_requests(
            report,
            counter,
            strategy=strategy,
            source_id=document.source_id,
            target_words=config.target_words,
        )
    except BudgetError as error:
        (warnings if assumed else errors).append(_budget_notice(error, config, assumed=assumed))
        return _finish(response, errors, warnings)

    response = response.model_copy(
        update={
            "selected_strategy": report.strategy,
            "context_window_tokens": report.context_window_tokens,
            "usable_input_capacity": report.usable_input_capacity,
            "document_tokens": report.document_tokens,
        }
    )
    try:
        leaf_count, merge_calls = _tree_estimate(
            document, counter, report, config, strategy=strategy, app=app, limits=limits,
            warnings=warnings,
        )
    except (BudgetError, SegmentationError) as error:
        (warnings if assumed else errors).append(_budget_notice(error, config, assumed=assumed))
        return _finish(response, errors, warnings)
    paces = _earlier_paces(app)
    by_kind = planned_calls(
        leaves=leaf_count,
        merges=merge_calls,
        verify=config.verify,
        target_words=config.target_words,
        max_repair_passes=config.max_repair_passes,
        claims_per_call=claims_per_call(paces) or DEFAULT_CLAIMS_PER_CALL,
    )
    response = response.model_copy(
        update={
            "estimated_leaf_count": leaf_count,
            "estimated_model_calls": sum(by_kind.values()),
            "estimated_seconds": estimate_seconds(by_kind, paces),
        }
    )
    return _finish(response, errors, warnings)


def _earlier_paces(app: AppConfig) -> dict:
    """Call paces that earlier Runs of this provider and model measured."""
    connection = get_database().connect()
    try:
        return measured_paces(connection, provider=app.provider, model=app.model)
    finally:
        connection.close()


def _preflight_openrouter(
    config: RunConfig | None,
    document: SourceDocument | None,
    model: str,
    errors: list[Notice],
    warnings: list[Notice],
) -> PreflightResponse:
    """Preflight for an OpenRouter Run: no Ollama, an estimated counter, a listed window."""
    if config is None or document is None or not model:
        return PreflightResponse(ok=False, provider="openrouter", errors=errors, warnings=warnings)
    if not openrouter_service.key_is_set():
        errors.append(_error("openrouter_key_missing", openrouter_service.key_problem_message()))
        return PreflightResponse(ok=False, provider="openrouter", errors=errors, warnings=warnings)

    window, source = _openrouter_window(config, model, errors, warnings)
    if any(error.code == "openrouter_key_rejected" for error in errors):
        return PreflightResponse(ok=False, provider="openrouter", errors=errors, warnings=warnings)
    strategy = strategy_config(config)
    if window is not None:
        strategy = replace(strategy, context_window=window)
    counter = resolve_token_counter(provider="openrouter", model=model)
    app = AppConfig(
        model=model, provider="openrouter", openrouter_upstream=config.openrouter_upstream
    )
    response = PreflightResponse(
        ok=False,
        provider="openrouter",
        context_window_tokens=resolve_context_window(
            provider="openrouter", model=model, explicit=strategy.context_window
        ).tokens,
        context_window_source=source,
        token_counts_estimated=not counter.exact,
    )
    notice = estimate_notice(counter)
    if notice is not None:
        warnings.append(_warning("token_counts_estimated", notice))
    warnings.append(
        _warning(
            "third_party_processing",
            "This Run sends the Document's text to OpenRouter and its upstream providers, "
            "and each request is billed. Use only a Document that may leave this machine, "
            "and set a spend cap on the key.",
        )
    )
    return _estimate(
        document,
        counter,
        config,
        strategy=strategy,
        app=app,
        assumed=source == "assumed",
        response=response,
        errors=errors,
        warnings=warnings,
    )


def _preflight_llamacpp(
    config: RunConfig | None,
    document: SourceDocument | None,
    model: str,
    errors: list[Notice],
    warnings: list[Notice],
) -> PreflightResponse:
    """Preflight for a llama.cpp Run: the saved llama-server's names, window and tokenizer."""
    if config is None or document is None or not model:
        return PreflightResponse(ok=False, provider="llamacpp", errors=errors, warnings=warnings)
    host = get_settings().llamacpp_host
    window, source, served = _llamacpp_window(host, config, model, errors, warnings)
    strategy = strategy_config(config)
    if window is not None:
        strategy = replace(strategy, context_window=window)
    counter = resolve_token_counter(provider="llamacpp", model=model, llamacpp_host=host)
    response = PreflightResponse(
        ok=False,
        provider="llamacpp",
        context_window_tokens=resolve_context_window(
            provider="llamacpp", model=model, explicit=strategy.context_window
        ).tokens,
        context_window_source=source,
        model_installed=served,
        token_counts_estimated=not counter.exact,
    )
    if any(error.code == "model_not_served" for error in errors):
        return _finish(response, errors, warnings)
    notice = estimate_notice(counter)
    if notice is not None:
        warnings.append(_warning("token_counts_estimated", notice))
    app = AppConfig(model=model, provider="llamacpp", llamacpp_host=host)
    return _estimate(
        document,
        counter,
        config,
        strategy=strategy,
        app=app,
        assumed=source == "assumed",
        response=response,
        errors=errors,
        warnings=warnings,
    )


def _llamacpp_window(
    host: str, config: RunConfig, model: str, errors: list[Notice], warnings: list[Notice]
) -> tuple[int | None, str, bool | None]:
    """Return (window, source, served) the way the worker resolves a llama.cpp Run's window."""
    provider = llamacpp_service.create_provider(host)
    try:
        window = provider.configure_context_window(
            model, config.context_window, timeout_seconds=_LLAMACPP_TIMEOUT_SECONDS
        )
    except ModelNotServedError as error:
        names = ", ".join(error.served)
        serves = f" It serves {names}." if names else ""
        errors.append(
            _error(
                "model_not_served",
                f"llama-server at {host} does not serve {model}.{serves} Choose a model it "
                f"serves, or restart it with --alias {model}.",
            )
        )
        return None, "assumed", False
    except SlotContextTooSmallError as error:
        errors.append(
            _error(
                "invalid_config",
                f"{error.requested:,} tokens is more than llama-server's context of "
                f"{error.maximum:,} tokens per request. Lower it, or restart llama-server "
                "with a larger -c.",
                field="context_window",
            )
        )
        return config.context_window, "configured", True
    except (ProviderConnectionError, ProviderTimeoutError):
        warnings.append(
            _warning(
                "llamacpp_unreachable",
                f"llama-server is not reachable at {host}. {llamacpp_service.START_HINT} "
                "The model and its context window could not be checked, so the assumed "
                f"context window of {ASSUMED_CONTEXT_WINDOW} tokens is used for these estimates.",
            )
        )
        return config.context_window, "configured" if config.context_window else "assumed", None
    except ProviderError as error:
        warnings.append(
            _warning(
                "context_window_assumed",
                f"{str(error).rstrip('.')}. The assumed context window of "
                f"{ASSUMED_CONTEXT_WINDOW} tokens is used for these estimates.",
            )
        )
        return config.context_window, "configured" if config.context_window else "assumed", None
    return window, "configured" if config.context_window else "model", True


def _openrouter_window(
    config: RunConfig, model: str, errors: list[Notice], warnings: list[Notice]
) -> tuple[int | None, str]:
    """Return (window, source) the way the worker resolves an OpenRouter Run's window."""
    provider = openrouter_service.create_provider(config.openrouter_upstream)
    try:
        window = provider.configure_context_window(
            model, config.context_window, timeout_seconds=_OPENROUTER_LISTING_TIMEOUT_SECONDS
        )
    except ProviderAuthenticationError as error:
        errors.append(
            _error(
                "openrouter_key_rejected",
                f"{str(error).rstrip('.')}. Check OPENROUTER_API_KEY, then restart the server.",
            )
        )
        return None, "assumed"
    except ContextWindowTooLargeError as error:
        errors.append(
            _error(
                "invalid_config",
                f"{error.requested:,} tokens is more than the maximum of "
                f"{error.maximum:,} tokens for {model}.",
                field="context_window",
            )
        )
        return config.context_window, "configured"
    except ProviderError as error:
        warnings.append(
            _warning(
                "context_window_assumed",
                f"{error} The assumed context window of {ASSUMED_CONTEXT_WINDOW} tokens "
                "is used for these estimates.",
            )
        )
        return None, "assumed"
    source = {
        "explicit": "configured",
        "model_listing": "model",
        "assumed": "assumed",
    }.get(provider.window_source or "assumed", "assumed")
    if source == "assumed":
        warnings.append(
            _warning(
                "context_window_assumed",
                f"{provider.window_notice or 'OpenRouter did not list a context window for this model.'} "
                f"The assumed context window of {ASSUMED_CONTEXT_WINDOW} tokens is used for these "
                "estimates. Set Context window in Advanced.",
            )
        )
    elif provider.window_notice is not None:
        warnings.append(_warning("context_window_note", provider.window_notice))
    return window, source


def _finish(
    response: PreflightResponse, errors: list[Notice], warnings: list[Notice]
) -> PreflightResponse:
    return response.model_copy(update={"ok": not errors, "errors": errors, "warnings": warnings})


def _validated_config(raw: object, errors: list[Notice]) -> RunConfig | None:
    if not isinstance(raw, dict):
        errors.append(_error("invalid_config", "The run configuration is missing."))
        return None
    try:
        return RunConfig.model_validate(raw)
    except ValidationError as error:
        for item in error.errors():
            location = item.get("loc") or ()
            field = str(location[0]) if location else ""
            message = str(item.get("msg", "invalid value")).removeprefix("Value error, ")
            label = _FIELD_LABELS.get(field, field)
            errors.append(
                _error("invalid_config", f"{label}: {message}." if label else f"{message}.")
            )
        return None


def _raw_provider(raw: object) -> str:
    provider = raw.get("provider") if isinstance(raw, dict) else None
    return provider if provider in ("openrouter", "llamacpp") else "ollama"


def _raw_model(raw: object) -> str:
    model = raw.get("model") if isinstance(raw, dict) else None
    return model if isinstance(model, str) else ""


def _ready_document(document_id: str, errors: list[Notice]) -> SourceDocument | None:
    try:
        document = get_document(document_id)
    except ApiError as error:
        if error.code != "document_not_found":
            raise
        errors.append(_error("document_not_found", "This Document no longer exists."))
        return None
    if document.import_state == "importing":
        errors.append(
            _error(
                "document_not_ready",
                "The Document is still importing. Start the Run when the import finishes.",
            )
        )
        return None
    if document.import_state == "failed":
        reason = (document.import_error or "").strip().rstrip(".")
        errors.append(
            _error(
                "document_not_ready",
                f"The Document failed to import: {reason}." if reason
                else "The Document failed to import.",
            )
        )
        return None
    revision = latest_revision(document_id)
    if revision is None:
        errors.append(_error("document_not_ready", "The Document has no imported text yet."))
        return None
    return SourceDocument(
        text=canonical_text(revision["canonical_path"]), source_id=revision["source_sha256"]
    )


def _context_window(
    host: str,
    model: str,
    config: RunConfig,
    *,
    check_model: bool,
    errors: list[Notice],
    warnings: list[Notice],
) -> tuple[int | None, str]:
    """Return (window, source) the way the worker selects the Run's window."""
    maximum: int | None = None
    if check_model:
        try:
            maximum = model_context_length(host, model)
        except OllamaContextLengthUnknownError as error:
            if config.context_window is None:
                errors.append(
                    _error(
                        "context_window_unknown",
                        f"{error.message} Set Context window in Advanced.",
                    )
                )
        except OllamaError as error:
            if config.context_window is None:
                warnings.append(
                    _warning(
                        "context_window_assumed",
                        f"{error.message} The assumed context window of "
                        f"{ASSUMED_CONTEXT_WINDOW} tokens is used for these estimates.",
                    )
                )
    if config.context_window is not None:
        if maximum is not None and config.context_window > maximum:
            errors.append(
                _error(
                    "invalid_config",
                    f"{config.context_window:,} tokens is more than the maximum of "
                    f"{maximum:,} tokens for {model}.",
                    field="context_window",
                )
            )
        return config.context_window, "configured"
    if maximum is not None:
        return min(maximum, DEFAULT_OLLAMA_CONTEXT_WINDOW), "model"
    return None, "assumed"


def _tree_estimate(
    document: SourceDocument,
    counter: TokenCounter,
    report: BudgetReport,
    config: RunConfig,
    *,
    strategy: StrategyConfig,
    app: AppConfig,
    limits: RequestLimits,
    warnings: list[Notice],
) -> tuple[int, int]:
    """Return (leaf count, merge calls); raises BudgetError/SegmentationError."""
    if report.strategy == "direct":
        return 1, 0
    segmentation = leaf_segmentation(
        report,
        counter,
        app=app,
        strategy=strategy,
        requested=segmentation_config(config),
    )
    leaf_count = _leaf_count(document, counter, segmentation)
    if leaf_count < 2:
        return leaf_count, 0
    budget = plan_merge_request(
        limits,
        level=1,
        provider_schema_reserve=(
            MAX_PROVIDER_SUMMARY_SCHEMA_JSON_BYTES if app.provider in LOCAL_SCHEMA_PROVIDERS else 0
        ),
    )
    # Leaves are not generated yet, so each is sized at its full output
    # allowance; the run measures the real children with the same budget.
    per_token = _output_units_per_token(counter)
    child_tokens = config.max_output_tokens * per_token + child_fence_tokens(counter)
    try:
        budget.require_merge_pair(child_tokens)
    except RequestBudgetError:
        warnings.append(
            _warning(
                "merge_capacity",
                "A merge request may not hold two leaf summaries at this context window, "
                "so the Run can fail while merging. Set a larger context window or lower "
                "max output tokens.",
            )
        )
        fanout = 2
    else:
        fanout = budget.input_capacity // child_tokens
    if config.max_merge_children is not None:
        fanout = min(fanout, config.max_merge_children)
    return leaf_count, estimate_merge_calls(leaf_count, fanout)


def _output_units_per_token(counter: TokenCounter) -> int:
    """How many counter units one model output token can cost.

    An exact counter charges one. The byte counters charge about four per
    token of English output.
    """
    return 1 if counter.exact else _BYTES_PER_OUTPUT_TOKEN


def _leaf_count(
    document: SourceDocument, counter: TokenCounter, segmentation: SegmentationConfig
) -> int:
    """Segment once per (source, counter, budget); large Documents take a while."""
    key = (
        document.source_id,
        counter.identity,
        segmentation.max_tokens,
        segmentation.overlap_tokens,
    )
    with _leaf_counts_lock:
        cached = _leaf_counts.get(key)
        if cached is not None:
            _leaf_counts.move_to_end(key)
            return cached
    count = len(segment_document(document, counter, segmentation))
    with _leaf_counts_lock:
        _leaf_counts[key] = count
        while len(_leaf_counts) > _LEAF_COUNT_CACHE_SIZE:
            _leaf_counts.popitem(last=False)
    return count


def _budget_notice(error: Exception, config: RunConfig, *, assumed: bool) -> Notice:
    text = str(error).strip().rstrip(".")
    message = f"{text[:1].upper()}{text[1:]}."
    if isinstance(error, RequestBudgetError) and error.budget.stage == "editorial":
        hint = (
            "Set a larger context window, or choose fewer target words or lower max "
            "output tokens, whichever sets the editorial allowance."
        )
    elif config.strategy == "direct":
        hint = "Choose the Automatic or Hierarchical strategy, or set a larger context window."
    elif config.chunk_tokens is not None:
        hint = "Lower chunk tokens or max output tokens, or set a larger context window."
    else:
        hint = "Lower max output tokens or set a larger context window."
    if assumed:
        return _warning(
            "budget",
            f"{message} This uses the assumed context window of {ASSUMED_CONTEXT_WINDOW} "
            f"tokens. {hint}",
        )
    return _error("budget", f"{message} {hint}")


def _error(code: str, message: str, *, field: str | None = None) -> Notice:
    return Notice(code=code, message=message, severity="error", field=field)


def _warning(code: str, message: str) -> Notice:
    return Notice(code=code, message=message, severity="warning")

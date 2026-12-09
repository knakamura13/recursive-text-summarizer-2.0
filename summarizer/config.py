from __future__ import annotations

import re
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Literal

from summarizer.safety import redact_text

ProviderName = Literal["openai", "ollama", "openrouter", "llamacpp"]
PROVIDER_NAMES: tuple[str, ...] = ("openai", "ollama", "openrouter", "llamacpp")
# Providers that decode locally under a grammar built from the whole JSON
# schema, so their requests carry the stricter local schema and its reserve.
LOCAL_SCHEMA_PROVIDERS: frozenset[str] = frozenset({"ollama", "llamacpp"})

# An OpenRouter upstream provider slug, optionally with an endpoint variant, as
# in `deepinfra` or `deepinfra/turbo`. Kept strict because the value is sent in
# a routing object and recorded in the audit.
_OPENROUTER_UPSTREAM = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,63})?$"
)


# A model name as the audit and the cache identity both accept it: optionally
# vendor-qualified as `vendor/model` (at most three segments), optionally
# carrying one `:variant` tag or a leading `~` alias marker, as OpenRouter names
# do. One definition, so a name cannot pass one check and fail another after
# the requests it names have been paid for.
MODEL_IDENTITY = re.compile(
    r"^~?[A-Za-z0-9][A-Za-z0-9._-]{0,127}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,127}){0,2}"
    r"(?::[A-Za-z0-9][A-Za-z0-9._-]{0,127})?$"
)


def is_model_identity(value: str) -> bool:
    """Whether a model name is one the audit and the cache can record."""
    return MODEL_IDENTITY.fullmatch(value) is not None and redact_text(value) == value


def normalize_openrouter_upstream(value: str) -> str:
    """Return a valid pinned-upstream slug, or the empty string for no pin."""
    upstream = value.strip()
    if upstream and (
        _OPENROUTER_UPSTREAM.fullmatch(upstream) is None
        or redact_text(upstream) != upstream
    ):
        raise ValueError(
            "openrouter_upstream must be a provider slug such as deepinfra "
            "or deepinfra/turbo"
        )
    return upstream


@dataclass(frozen=True)
class ReliabilityConfig:
    """Conservative library defaults for opt-in cache/resume execution."""

    max_in_flight: int = 1
    run_mode: Literal["new", "resume"] = "new"
    run_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.max_in_flight, int) or isinstance(
            self.max_in_flight, bool
        ) or self.max_in_flight <= 0:
            raise ValueError("max_in_flight must be positive")
        if self.run_mode not in ("new", "resume"):
            raise ValueError("run_mode must be new or resume")
        if self.run_mode == "resume" and not (self.run_id or "").strip():
            raise ValueError("resume requires run_id")


@dataclass(frozen=True)
class CacheConfig:
    """Opt-in local cache configuration for library callers."""

    enabled: bool = False
    root: Path = Path(".summarizer-cache")

    def __post_init__(self) -> None:
        if (
            self.root == Path(".")
            or self.root == Path(self.root.anchor)
            or ".." in self.root.parts
            or self.root.is_symlink()
        ):
            raise ValueError("root must name a contained cache directory")


@dataclass(frozen=True)
class AppConfig:
    input_path: Path = Path("input.txt")
    output_path: Path = Path("output.txt")
    model: str = "gpt-4o-mini"
    timeout_seconds: float = 600
    provider: ProviderName = "openai"
    ollama_host: str = ""
    # Appended last because this record is constructed positionally in tests.
    openrouter_upstream: str = ""
    llamacpp_host: str = ""

    def __post_init__(self) -> None:
        if self.input_path == Path("."):
            raise ValueError("input_path must name a file")
        if self.output_path == Path("."):
            raise ValueError("output_path must name a file")
        if self.input_path.resolve(strict=False) == self.output_path.resolve(
            strict=False
        ):
            raise ValueError("output_path must differ from input_path")
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if self.provider == "openrouter" and not is_model_identity(self.model):
            raise ValueError(
                "model must be an OpenRouter model ID such as vendor/model, with at most "
                "three path segments and one :variant tag"
            )
        if self.provider not in PROVIDER_NAMES:
            raise ValueError("provider must be openai, ollama, openrouter or llamacpp")
        if self.provider == "ollama" and not self.ollama_host.strip():
            raise ValueError("ollama_host must not be empty for ollama provider")
        if self.provider == "llamacpp" and not self.llamacpp_host.strip():
            raise ValueError("llamacpp_host must not be empty for llamacpp provider")
        if self.llamacpp_host and self.provider != "llamacpp":
            raise ValueError("llamacpp_host is only valid for the llamacpp provider")
        if normalize_openrouter_upstream(self.openrouter_upstream) != (
            self.openrouter_upstream
        ):
            raise ValueError("openrouter_upstream must not have surrounding whitespace")
        if self.openrouter_upstream and self.provider != "openrouter":
            raise ValueError(
                "openrouter_upstream is only valid for the openrouter provider"
            )
        if not isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 5
    initial_delay_seconds: float = 1
    backoff_multiplier: float = 2
    max_delay_seconds: float = 60
    jitter_fraction: float = 0

    def __post_init__(self) -> None:
        if self.max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        if (
            not isfinite(self.initial_delay_seconds)
            or self.initial_delay_seconds <= 0
        ):
            raise ValueError("initial_delay_seconds must be positive")
        if (
            not isfinite(self.backoff_multiplier)
            or self.backoff_multiplier <= 0
        ):
            raise ValueError("backoff_multiplier must be positive")
        if not isfinite(self.max_delay_seconds) or self.max_delay_seconds <= 0:
            raise ValueError("max_delay_seconds must be positive")
        if not isfinite(self.jitter_fraction) or not 0 <= self.jitter_fraction <= 1:
            raise ValueError("jitter_fraction must be between 0 and 1")


@dataclass(frozen=True)
class LegacyWorkflowConfig:
    chunk_size: int = 1000
    max_chunks: int = -1
    dry_run: bool = False

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.max_chunks == 0 or self.max_chunks < -1:
            raise ValueError("max_chunks must be -1 or a positive integer")


StrategyName = Literal["auto", "direct", "hierarchical"]


@dataclass(frozen=True)
class StrategyConfig:
    """How to choose an execution path, and what to reserve when sizing it.

    Kept separate from `AppConfig` rather than added to it. `AppConfig` is
    constructed positionally in existing tests, and a commit exists in this
    repository's history solely to repair that after a field moved, so budget
    settings live in their own record instead of re-opening that hazard.
    """

    strategy: StrategyName = "auto"
    context_window: int | None = None
    max_output_tokens: int = 4_096
    safety_margin_tokens: int = 256
    safety_margin_fraction: float = 0.02
    # Unset means capacity alone decides. A cap exists because a window-only
    # rule sends very large documents in one call, which is a quality question
    # this project has not answered; setting it makes hierarchical reachable
    # without a code change.
    max_direct_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.strategy not in ("auto", "direct", "hierarchical"):
            raise ValueError(
                "strategy must be one of auto, direct, or hierarchical"
            )
        if self.context_window is not None and self.context_window <= 0:
            raise ValueError("context_window must be positive when provided")
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        if self.safety_margin_tokens < 0:
            raise ValueError("safety_margin_tokens must not be negative")
        if not isfinite(self.safety_margin_fraction) or not (
            0 <= self.safety_margin_fraction < 1
        ):
            raise ValueError("safety_margin_fraction must be at least 0 and below 1")
        if self.max_direct_tokens is not None and self.max_direct_tokens <= 0:
            raise ValueError("max_direct_tokens must be positive when provided")

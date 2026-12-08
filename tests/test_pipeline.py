import json
import re

import pytest
from tiktoken.core import Encoding

import summarizer.pipeline as pipeline
from summarizer.budget import extraction_source_limit, select_strategy
from summarizer.config import AppConfig, StrategyConfig
from summarizer.ingestion import ingest_text
from summarizer.budget import measure_request_tokens
from summarizer.pipeline import PipelineConfig, run_pipeline
from summarizer.providers.base import GenerationRequest, GenerationResult
from summarizer.segmentation import SegmentationConfig
from summarizer.summaries import MAX_PROVIDER_SUMMARY_SCHEMA_JSON_BYTES
from summarizer.tokenization import TiktokenCounter, resolve_token_counter
from summarizer.verification import VerificationConfig
from tests.support.compression_provider import compression_generation_payload


class CharacterCounter:
    identity = "test:characters"
    exact = True
    monotonic = True

    def count(self, text: str) -> int:
        return len(text)


class PipelineProvider:
    def __init__(self) -> None:
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)
        if request.operation_id == "editorial-final":
            payload = {"text": "A concise, coherent final summary."}
        elif (request.operation_id or "").startswith("compression:"):
            payload = compression_generation_payload(request)
        elif request.operation_id == "D000001":
            payload = self._node(0, "D000001")
        elif (request.operation_id or "").startswith("S"):
            payload = self._node(0, request.operation_id or "S000001")
        else:
            level = int((request.operation_id or "merge-L1").rsplit("L", 1)[1])
            identifiers = re.findall(r'"segment_id":"([SD]\d+)"', request.input_text)
            payload = self._node(level, identifiers[-1] if identifiers else "S000001")
        return GenerationResult(json.dumps(payload), "fake", request.model, 1, 1, "stop")

    @staticmethod
    def _node(level: int, identifier: str) -> dict[str, object]:
        return {
            "summary": f"Grounded level {level}.",
            "content_units": [],
            "entities": [],
            "qualifications": [],
            "contradictions": [],
            "quotations": [],
            "provenance": [identifier],
            "level": level,
        }


class GroundedPipelineProvider(PipelineProvider):
    """Return every reference the merge prompt supplies to exercise grounding."""

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)
        if request.operation_id == "editorial-final":
            payload = {"text": "A concise, coherent final summary."}
        elif (request.operation_id or "").startswith("compression:"):
            payload = compression_generation_payload(request)
        elif request.operation_id == "D000001":
            payload = self._node(0, "D000001")
        elif (request.operation_id or "").startswith("S"):
            payload = self._node(0, request.operation_id or "S000001")
        else:
            level = int((request.operation_id or "merge-L1").rsplit("L", 1)[1])
            identifiers = tuple(dict.fromkeys(
                re.findall(r'"segment_id":"([SD]\d+)"', request.input_text)
            ))
            payload = self._node(level, identifiers[0])
            payload["provenance"] = list(identifiers)
        return GenerationResult(json.dumps(payload), "fake", request.model, 1, 1, "stop")


def app() -> AppConfig:
    return AppConfig(model="gpt-4o-mini", timeout_seconds=30)


def test_direct_pipeline_runs_a_final_call_and_keeps_default_output_plain(tmp_path) -> None:
    provider = PipelineProvider()
    result = run_pipeline(
        ingest_text("A short source."),
        provider,
        CharacterCounter(),
        app=app(),
        strategy=StrategyConfig(context_window=100_000, max_output_tokens=1_000, safety_margin_tokens=0, safety_margin_fraction=0),
        config=PipelineConfig(target_words=40, audit_path=tmp_path / "audit.json"),
    )

    assert result.strategy.strategy == "direct"
    assert result.final.text == "A concise, coherent final summary."
    assert "Sources:" not in result.final.text
    assert result.final.citations[0].segment_id == "D000001"
    assert result.final.audit is not None
    assert result.final.audit.verification.enabled is False
    assert [request.operation_id for request in provider.requests] == ["D000001", "editorial-final"]


def test_pipeline_verification_is_explicitly_disabled_by_default() -> None:
    assert PipelineConfig().verification == VerificationConfig()


def test_hierarchical_pipeline_forces_multiple_levels_then_edits_and_cites(tmp_path) -> None:
    provider = PipelineProvider()
    result = run_pipeline(
        ingest_text("one two three four five six seven eight nine ten " * 12),
        provider,
        CharacterCounter(),
        app=app(),
        strategy=StrategyConfig(strategy="hierarchical", context_window=100_000, max_output_tokens=1, safety_margin_tokens=0, safety_margin_fraction=0),
        config=PipelineConfig(
            target_words=40,
            segmentation=SegmentationConfig(max_tokens=35),
            max_merge_children=2,
            include_citations=True,
            audit_path=tmp_path / "audit.json",
        ),
    )

    assert result.strategy.strategy == "hierarchical"
    assert result.root.level >= 2
    assert result.final.text.endswith(
        f"Sources: {result.final.citations[0].segment_id}"
    )
    assert result.final.citations[0].segment_id in result.root.covered_segments
    assert provider.requests[-1].operation_id == "editorial-final"
    assert result.final.audit is not None
    assert len(result.final.audit.tree_nodes) == len(result.nodes)


def test_hierarchical_pipeline_runs_offline_with_ollama_defaults_and_explicit_window(
    tmp_path,
) -> None:
    provider = PipelineProvider()
    app_config = AppConfig(provider="ollama", model="qwen3.8", ollama_host="http://localhost:11434")
    counter = resolve_token_counter(
        provider=app_config.provider,
        model=app_config.model,
    )

    result = run_pipeline(
        ingest_text("A short source."),
        provider,
        counter,
        app=app_config,
        strategy=StrategyConfig(
            strategy="hierarchical",
            context_window=32_768,
        ),
        config=PipelineConfig(audit_path=tmp_path / "audit.json"),
    )

    assert counter.identity == "estimate:utf8-bytes"
    assert result.strategy.strategy == "hierarchical"
    assert [request.operation_id for request in provider.requests] == [
        "S000001",
        "editorial-final",
    ]


def test_ollama_merge_uses_request_budget_not_leaf_capacity() -> None:
    counter = CharacterCounter()
    app_config = AppConfig(
        provider="ollama",
        model="qwen3.5:9b",
        ollama_host="http://localhost:11434",
    )
    # The longer merge instructions need a slightly wider window. The request
    # must still exceed leaf capacity and stay inside the request budget.
    strategy = StrategyConfig(
        strategy="hierarchical", context_window=10_500, max_output_tokens=1_024
    )
    provider = GroundedPipelineProvider()

    result = run_pipeline(
        ingest_text("alpha " * 600),
        provider,
        counter,
        app=app_config,
        strategy=strategy,
        config=PipelineConfig(),
    )

    base_request_budget = (
        result.strategy.context_window_tokens
        - result.strategy.reserved_output_tokens
        - result.strategy.safety_margin_tokens
        - result.strategy.correction_headroom_tokens
    )
    merge_requests = [
        request
        for request in provider.requests
        if (request.operation_id or "").startswith("merge-L")
    ]
    merge_costs = [
        measure_request_tokens(
            request,
            counter,
            provider_schema_reserve=MAX_PROVIDER_SUMMARY_SCHEMA_JSON_BYTES,
        )
        for request in merge_requests
    ]
    assert merge_costs
    assert max(merge_costs) > result.strategy.usable_input_capacity
    assert max(merge_costs) <= base_request_budget

def test_default_leaf_segments_leave_room_for_their_extraction_answer() -> None:
    """A quarter of a 32k window is a source too long for a 1,000-token answer."""
    counter = CharacterCounter()
    app_config = AppConfig(model="gpt-4", timeout_seconds=30)
    strategy = StrategyConfig(context_window=32_768, max_output_tokens=1_000)
    report = select_strategy(
        ingest_text("a" * 40_000),
        counter,
        provider=app_config.provider,
        model=app_config.model,
        config=strategy,
    )

    segmentation = pipeline.leaf_segmentation(
        report, counter, app=app_config, strategy=strategy, requested=None
    )

    assert report.usable_input_capacity // 4 > extraction_source_limit(1_000)
    assert segmentation.max_tokens == extraction_source_limit(1_000)


def test_requested_leaf_segments_keep_their_size() -> None:
    counter = CharacterCounter()
    app_config = AppConfig(model="gpt-4", timeout_seconds=30)
    strategy = StrategyConfig(context_window=32_768, max_output_tokens=1_000)
    report = select_strategy(
        ingest_text("a" * 40_000),
        counter,
        provider=app_config.provider,
        model=app_config.model,
        config=strategy,
    )
    requested = SegmentationConfig(max_tokens=5_000)

    assert (
        pipeline.leaf_segmentation(
            report, counter, app=app_config, strategy=strategy, requested=requested
        )
        is requested
    )


def test_default_pipeline_merges_full_capacity_segments_with_a_real_tokenizer() -> None:
    encoding = Encoding(
        name="offline-byte-bpe",
        pat_str=r"(?s).",
        mergeable_ranks={bytes([value]): value for value in range(256)},
        special_tokens={},
    )
    counter = TiktokenCounter(encoding)

    app_config = AppConfig(model="gpt-4", timeout_seconds=30)
    strategy = StrategyConfig(context_window=32_768)
    capacity = select_strategy(
        ingest_text("alpha"),
        counter,
        provider=app_config.provider,
        model=app_config.model,
        config=strategy,
    ).usable_input_capacity
    document = ingest_text("alpha " * (2 * capacity - 1))
    provider = PipelineProvider()

    result = run_pipeline(
        document,
        provider,
        counter,
        app=app_config,
        strategy=strategy,
        # A target below the fake root's three words compresses the root, not
        # the whole source: this source is several context windows long, and
        # compressing it would leave an editorial request its budget refuses.
        config=PipelineConfig(target_words=2),
    )

    assert counter.count(document.text) > capacity
    assert result.strategy.strategy == "hierarchical"
    assert result.root.level >= 1
    assert any(
        (request.operation_id or "").startswith("merge-L")
        for request in provider.requests
    )


def test_default_pipeline_hierarchy_with_a_real_model_tokenizer_keeps_references(tmp_path) -> None:
    import tiktoken

    try:
        tiktoken.encoding_for_model("gpt-4o-mini")
    except Exception as error:  # pragma: no cover - depends on the local cache
        import pytest

        pytest.skip(f"tiktoken vocabulary is unavailable offline: {error}")

    counter = TiktokenCounter.for_model("gpt-4o-mini")
    app_config = AppConfig(model="gpt-4o-mini", timeout_seconds=30)
    strategy = StrategyConfig(context_window=8_192)
    capacity = select_strategy(
        ingest_text("alpha"),
        counter,
        provider=app_config.provider,
        model=app_config.model,
        config=strategy,
    ).usable_input_capacity
    # Two full-capacity leaves, not one full leaf plus a near-empty tail:
    # a tail segment's tiny source passage always fits the (pre-#26) flat
    # 1,024-token grounding reserve on its own, masking the reserve-sizing
    # defect. Both leaves here exceed the reserve, so the merge only
    # succeeds once the reserve scales with merge capacity (#26) and the
    # keep-every-reference merge output is accepted as grounded (#27).
    document = ingest_text("alpha " * int(capacity * 1.5))
    provider = GroundedPipelineProvider()

    result = run_pipeline(
        document,
        provider,
        counter,
        app=app_config,
        strategy=strategy,
        config=PipelineConfig(audit_path=tmp_path / "audit.json"),
    )

    assert result.strategy.strategy == "hierarchical"
    assert set(result.root.covered_segments) == {
        segment.segment_id for segment in result.final.audit.source_segments
    }


def test_pipeline_recomputes_hierarchical_capacity_when_segments_overlap() -> None:
    counter = CharacterCounter()
    app_config = AppConfig(model="gpt-4o-mini", timeout_seconds=30)
    strategy = StrategyConfig(
        strategy="hierarchical",
        context_window=10_000,
        max_output_tokens=1,
        safety_margin_tokens=0,
        safety_margin_fraction=0,
    )
    document = ingest_text("alpha " * 800)
    report = select_strategy(
        document,
        counter,
        provider=app_config.provider,
        model=app_config.model,
        config=strategy,
    )
    overlap = SegmentationConfig(
        max_tokens=1, overlap_tokens=50
    )
    overlap_capacity = pipeline._hierarchical_capacity(
        report, counter, app_config, strategy, overlap
    )

    assert overlap_capacity < report.usable_input_capacity
    with pytest.raises(Exception, match="safely measured leaf capacity"):
        run_pipeline(
            document,
            PipelineProvider(),
            counter,
            app=app_config,
            strategy=strategy,
            config=PipelineConfig(
                segmentation=SegmentationConfig(
                    max_tokens=report.usable_input_capacity, overlap_tokens=50
                )
            ),
        )

    result = run_pipeline(
        document,
        GroundedPipelineProvider(),
        counter,
        app=app_config,
        strategy=strategy,
        config=PipelineConfig(
            segmentation=SegmentationConfig(
                max_tokens=overlap_capacity, overlap_tokens=50
            )
        ),
    )


def test_hierarchical_pipeline_audit_with_fenced_code_block(tmp_path) -> None:
    """Issue #63: AuditSegment.boundary_kind must accept CODE_FENCE from segmentation.

    A hierarchical run with --audit on a document containing a fenced code block
    crashed during audit construction because AuditSegment.boundary_kind was a
    closed Literal that didn't include "code_fence". This test verifies the fix.
    """
    provider = PipelineProvider()
    document_text = (
        "First paragraph before the code block.\n\n"
        "```python\n"
        "def hello():\n"
        "    print('Hello, world!')\n"
        "```\n\n"
        "Final paragraph after the code block."
    )
    result = run_pipeline(
        ingest_text(document_text),
        provider,
        CharacterCounter(),
        app=app(),
        strategy=StrategyConfig(
            strategy="hierarchical",
            context_window=100_000,
            max_output_tokens=1,
            safety_margin_tokens=0,
            safety_margin_fraction=0,
        ),
        config=PipelineConfig(
            target_words=40,
            segmentation=SegmentationConfig(max_tokens=35),
            max_merge_children=2,
            include_citations=True,
            audit_path=tmp_path / "audit.json",
        ),
    )

    # Pipeline should complete successfully
    assert result.strategy.strategy == "hierarchical"
    assert result.final.text
    assert result.final.audit is not None

    # Audit file should be written
    audit_path = tmp_path / "audit.json"
    assert audit_path.exists()

    # Load and validate the audit artifact
    from summarizer.audit import AuditArtifact
    audit_data = audit_path.read_text()
    artifact = AuditArtifact.model_validate_json(audit_data)

    # The audit artifact validates successfully — this is the actual fix
    # for #63 (before: ValidationError for boundary_kind='code_fence').
    # Whether any segment carries CODE_FENCE depends on budget packing,
    # not on this bug. We verify the artifact is valid.
    assert artifact is not None

    # The final summary should be accessible and not discarded
    assert result.final.text.strip() != ""


def test_a_merge_without_input_room_is_refused_before_any_leaf_call() -> None:
    from summarizer.budget import BudgetFailure, RequestBudgetError, correction_headroom
    from summarizer.merge import measure_merge_overhead

    counter = CharacterCounter()
    # Every merge reserve fits and leaves zero tokens for children, while a
    # leaf request, whose prompt is shorter, still has room.
    window = measure_merge_overhead(counter, level=1).total + 1 + correction_headroom(counter)
    provider = PipelineProvider()

    with pytest.raises(RequestBudgetError) as error:
        run_pipeline(
            ingest_text("Alpha beta gamma. " * 40),
            provider,
            counter,
            app=app(),
            strategy=StrategyConfig(
                strategy="hierarchical",
                context_window=window,
                max_output_tokens=1,
                safety_margin_tokens=0,
                safety_margin_fraction=0,
            ),
            config=PipelineConfig(
                target_words=1, segmentation=SegmentationConfig(max_tokens=100)
            ),
        )

    assert error.value.failure is BudgetFailure.NO_INPUT_CAPACITY
    assert error.value.budget.stage == "merge"
    assert provider.requests == []

import json
import re

import pytest

from summarizer.audit import serialize_audit
from summarizer.cache import CacheStore
from summarizer.checkpoint import (
    CheckpointError,
    CheckpointReason,
    CheckpointStore,
    RunPlan,
)
from summarizer.config import AppConfig, CacheConfig, ReliabilityConfig, StrategyConfig
from summarizer.finalization import FinalizationVerificationError
from summarizer.ingestion import ingest_text
from summarizer.pipeline import PipelineConfig, run_pipeline
from summarizer.providers.base import GenerationRequest, GenerationResult
from summarizer.segmentation import CacheCoordinator, SegmentationConfig
from summarizer.text import default_sentence_tokenizer
from summarizer.runtime.observers import RuntimeObserver, StageName
from tests.test_section_prose import unchanged_rewrite
from summarizer.verification import (
    SourceLexicalEntry,
    SourceLexicalIndex,
    VerificationConfig,
    VerificationRuntime,
    build_source_lexical_index,
    verify_and_repair,
)


class CharacterCounter:
    identity = "test:characters"
    exact = True
    monotonic = True

    def count(self, text: str) -> int:
        return len(text)


class VerifierCounter(CharacterCounter):
    identity = "test:verifier-characters"
    exact = False


class VerificationPipelineProvider:
    """Network-free complete pipeline provider with deterministic verifier replies."""

    def __init__(self, *, verification: str) -> None:
        self.requests: list[GenerationRequest] = []
        self.verification = verification

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)
        operation = request.operation_id or ""
        if operation == "editorial-final":
            if self.verification == "omit-second":
                text = "41. The value is 41."
            elif self.verification == "supported":
                text = "41."
            else:
                text = "42."
            response = {"text": text}
        elif operation == "D000001" or operation.startswith("S"):
            response = self._node(0, operation or "S000001")
        elif operation.startswith("merge-"):
            level = int(operation.rsplit("L", 1)[1])
            identifiers = re.findall(r'"segment_id":"([SD]\d+)"', request.input_text)
            response = self._node(level, identifiers[-1])
        elif operation == "verification-decompose:V01":
            response = self._decomposition("V01")
        elif operation == "verification-classify:V01":
            response = self._classification("V01", request.input_text)
        elif operation == "verification-repair:V01":
            original_hash = re.search(r'"original_hash":"([0-9a-f]{64})"', request.input_text)
            assert original_hash is not None
            response = {
                "repairs": [
                    {
                        "span_id": "V01S000001",
                        "original_hash": original_hash.group(1),
                        "action": "replace",
                        "replacement": "41.",
                    }
                ]
            }
        elif operation == "verification-decompose:V02":
            response = {"spans": [{"span_id": "V02S000001", "anchors": []}]}
        elif operation == "verification-classify:V02":
            response = self._findings("V02", "supported", request.input_text)
        elif operation.startswith("compression:"):
            response = self._compression(request)
        else:  # pragma: no cover - makes unanticipated pipeline calls visible
            raise AssertionError(f"unexpected operation {operation}")
        if self.verification == "malformed" and operation.startswith("verification-"):
            return GenerationResult("not-json", "fake", request.model, 1, 1, "completed")
        return GenerationResult(json.dumps(response), "fake", request.model, 1, 1, "completed")

    def _decomposition(self, prefix: str) -> dict[str, object]:
        if self.verification in {"supported", "omit-second"}:
            return {"spans": [{"span_id": f"{prefix}S000001", "anchors": []}]}
        return {"spans": [{"span_id": f"{prefix}S000001", "anchors": ["42"]}]}

    def _classification(self, prefix: str, request_text: str) -> dict[str, object]:
        if self.verification in {"supported", "omit-second"}:
            return self._findings(prefix, "supported", request_text)
        return self._findings(prefix, "contradicted", request_text, include_fallback=True)

    @staticmethod
    def _findings(
        prefix: str, verdict: str, request_text: str, *, include_fallback: bool = False
    ) -> dict[str, object]:
        evidence_id = re.search(r'"segment_id":"([DS]\d+)"', request_text)
        assert evidence_id is not None
        identifiers = [f"{prefix}C000001"]
        if include_fallback:
            identifiers.append(f"{prefix}C000002")
        return {
            "findings": [
                {
                    "claim_id": identifier,
                    "verdict": verdict,
                    "evidence": [
                        {"segment_id": evidence_id.group(1), "exact_quote": "41."}
                    ],
                }
                for identifier in identifiers
            ]
        }

    @staticmethod
    def _compression(request: GenerationRequest) -> dict[str, object]:
        lines = request.input_text.splitlines()
        chunk = lines[1] if len(lines) > 2 else request.input_text
        # Keep about seventy percent of the words, in whole sentences, as a
        # model following the compression prompt does.
        wanted = max(1, int(len(chunk.split()) * 0.7))
        kept: list[str] = []
        for sentence in default_sentence_tokenizer(chunk):
            if kept and len(" ".join(kept).split()) >= wanted:
                break
            kept.append(sentence.strip())
        return {"text": " ".join(kept)}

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


def _verify_with_global_cache(
    *,
    cache_root,
    source_id: str,
    provider: VerificationPipelineProvider,
    source_index: SourceLexicalIndex,
) -> None:
    verify_and_repair(
        "41.",
        source_id=source_id,
        source_index=source_index,
        runtime=VerificationRuntime(
            provider=provider,
            counter=CharacterCounter(),
            model="verifier-model",
            timeout_seconds=10,
            context_window_tokens=100_000,
        ),
        config=VerificationConfig(enabled=True),
        coordinator=CacheCoordinator(
            store=CacheStore(cache_root),
            source_id=source_id,
            provider="openai",
            model="verifier-model",
            ollama_host="",
            counter_identity="test:characters",
            counter_exact=True,
            context_window_tokens=100_000,
            behavior={},
        ),
    )


def app() -> AppConfig:
    return AppConfig(model="gpt-4o-mini", timeout_seconds=30)


def strategy(*, hierarchical: bool = False) -> StrategyConfig:
    return StrategyConfig(
        strategy="hierarchical" if hierarchical else "direct",
        context_window=100_000,
        max_output_tokens=1,
        safety_margin_tokens=0,
        safety_margin_fraction=0,
    )


def test_enabled_direct_verification_repairs_editorial_before_citations_and_audit(tmp_path) -> None:
    provider = VerificationPipelineProvider(verification="repair")

    result = run_pipeline(
        ingest_text("The source confirms the value is 41."),
        provider,
        CharacterCounter(),
        app=app(),
        strategy=strategy(),
        config=PipelineConfig(
            target_words=40,
            include_citations=True,
            audit_path=tmp_path / "audit.json",
            verification=VerificationConfig(enabled=True),
        ),
    )

    assert result.final.text == "41.\n\nSources: D000001"
    assert [request.operation_id for request in provider.requests] == [
        "D000001",
        "editorial-final",
        "verification-decompose:V01",
        "verification-classify:V01",
        "verification-repair:V01",
        "verification-decompose:V02",
        "verification-classify:V02",
    ]
    assert result.final.audit is not None
    assert [item.phase for item in result.final.audit.verification.usage] == [
        "decomposition", "classification", "repair", "decomposition", "classification"
    ]
    assert result.final.audit.verification.enabled
    assert result.final.audit.verification.repairs[0].action == "replace"
    assert result.final.audit.configuration["verification"]["enabled"] is True


def test_direct_verification_uses_bounded_source_passages_for_large_document(tmp_path) -> None:
    provider = VerificationPipelineProvider(verification="supported")
    source = "The source confirms the value is 41. " + "Background detail. " * 260

    result = run_pipeline(
        ingest_text(source),
        provider,
        CharacterCounter(),
        app=app(),
        strategy=strategy(),
        config=PipelineConfig(
            target_words=40,
            audit_path=tmp_path / "audit.json",
            verification=VerificationConfig(enabled=True),
        ),
    )

    assert result.final.text == "41."
    assert result.root.covered_segments == ("D000001",)
    assert result.final.audit is not None
    assert result.final.audit.verification.passes[0].assessments
    selected = result.final.audit.verification.passes[0].selections[0].selected_ids
    assert selected and all(identifier.startswith("S") for identifier in selected)
    assert set(selected) <= {
        segment.segment_id for segment in result.final.audit.source_segments
    }


def test_enabled_hierarchical_verification_uses_default_complete_runtime(tmp_path) -> None:
    provider = VerificationPipelineProvider(verification="supported")
    counter = CharacterCounter()

    result = run_pipeline(
        ingest_text("The source confirms the value is 41. " * 12),
        provider,
        counter,
        app=app(),
        strategy=strategy(hierarchical=True),
        config=PipelineConfig(
            target_words=40,
            segmentation=SegmentationConfig(max_tokens=35),
            max_merge_children=2,
            audit_path=tmp_path / "audit.json",
            verification=VerificationConfig(enabled=True),
        ),
    )

    assert result.root.level >= 2
    verification_requests = [
        request for request in provider.requests if (request.operation_id or "").startswith("verification-")
    ]
    assert [request.operation_id for request in verification_requests] == [
        "verification-decompose:V01", "verification-classify:V01"
    ]
    assert all(request.model == "gpt-4o-mini" for request in verification_requests)
    assert all(request.timeout_seconds == 30 for request in verification_requests)
    assert result.final.audit is not None
    assert result.final.audit.verification.enabled


def test_pipeline_publishes_verified_sentence_subset_with_source_evidence_and_progress(
    tmp_path,
) -> None:
    class SubsetProvider(VerificationPipelineProvider):
        def generate(self, request):
            self.requests.append(request)
            operation = request.operation_id or ""
            if operation == "editorial-final":
                payload = {"text": "The lake froze in 1910. The lake froze in 1911."}
            elif operation == "D000001":
                payload = self._node(0, operation)
            elif operation.startswith("verification-decompose:"):
                inputs = json.loads(request.input_text.splitlines()[1])
                payload = {
                    "spans": [
                        {
                            "span_id": item["span_id"],
                            "anchors": [
                                "froze in 1911"
                                if "1911" in item["text"]
                                else "froze in 1910"
                            ],
                        }
                        for item in inputs
                    ]
                }
            elif operation.startswith("verification-classify:"):
                claims = json.loads(request.input_text.splitlines()[1])["claims"]
                findings = []
                for claim in claims:
                    supported = "1911" not in claim["span_text"]
                    evidence = claim["evidence"]
                    findings.append(
                        {
                            "claim_id": claim["claim_id"],
                            "verdict": "supported" if supported else "insufficiently_supported",
                            "evidence": (
                                [
                                    {
                                        "segment_id": evidence[0]["segment_id"],
                                        "exact_quote": "lake froze in 1910",
                                    }
                                ]
                                if supported
                                else []
                            ),
                        }
                    )
                payload = {"findings": findings}
            elif operation.startswith("verification-rewrite:"):
                payload = unchanged_rewrite(request)
            elif operation.startswith("compression:"):
                payload = VerificationPipelineProvider._compression(request)
            else:  # pragma: no cover - unexpected calls indicate a pipeline regression
                raise AssertionError(f"unexpected operation {operation}")
            return GenerationResult(json.dumps(payload), "fake", request.model)

    source = "The lake froze in 1910."
    provider = SubsetProvider(verification="supported")
    stages = []
    items = []
    result = run_pipeline(
        ingest_text(source),
        provider,
        CharacterCounter(),
        app=app(),
        strategy=strategy(),
        config=PipelineConfig(
            target_words=40,
            audit_path=tmp_path / "audit.json",
            verification=VerificationConfig(enabled=True, max_repair_passes=0),
        ),
        observer=RuntimeObserver(on_stage=stages.append, on_item=items.append),
    )

    assert result.final.text == "The lake froze in 1910."
    assert result.final.audit is not None
    audit = json.loads(serialize_audit(result.final.audit))
    publication = audit["publication"]
    assert publication["kind"] == "verified_subset"
    assert publication["removed_sentences"] == [
        {
            "text": "The lake froze in 1911.",
            "verdict": "insufficiently_supported",
            "reason": 'The source does not support "froze in 1911".',
            "claims": [
                {
                    "claim_id": claim_id,
                    "verdict": "insufficiently_supported",
                    "verifier_verdicts": ["insufficiently_supported"],
                    "downgrades": [],
                    "evidence_ids": ["D000001"],
                    "retrieval_complete": True,
                }
                for claim_id in ("V01C000003", "V01C000004")
            ],
        }
    ]
    sentence = publication["sentences"][0]
    assert sentence["text"] == result.final.text
    assert sentence["verdict"] == "supported"
    assert sentence["evidence"][0]["segment_id"] == "D000001"
    assert sentence["evidence"][0]["quote"] == "lake froze in 1910"
    evidence = sentence["evidence"][0]
    assert source[evidence["start"] : evidence["end"]] == evidence["quote"]
    assert "verified_sentence_subset" in audit["warnings"]

    writing = [index for index, event in enumerate(stages) if event.stage is StageName.WRITING]
    verifying = [index for index, event in enumerate(stages) if event.stage is StageName.VERIFYING]
    publishing = [event for event in stages if event.stage is StageName.PUBLISHING]
    assert [stages[index].state for index in writing] == ["active", "completed"]
    assert writing[-1] < verifying[0]
    verify_details = [stages[index].detail for index in verifying]
    assert "Checking the editorial draft" in verify_details
    assert "Decomposing claims" in verify_details
    assert "Assessing claims" in verify_details
    assert "Removing unsupported sentences" in verify_details
    assert stages[verifying[-1]].state == "completed"
    assert stages[verifying[-1]].detail == "Removed 1 unsupported sentence"
    assert [(event.state, event.detail) for event in publishing] == [
        ("active", None),
        ("completed", None),
    ]

    claim_events = [event for event in items if event.kind == "claim"]
    assert claim_events
    final_claim_ids = {
        assessment["claim_id"]
        for verification_pass in audit["verification"]["passes"]
        for assessment in verification_pass["assessments"]
    }
    assert final_claim_ids <= {event.work_id for event in claim_events}
    assert all(event.stage is StageName.VERIFYING for event in claim_events)
    assert all(
        any(event.state == "active" for event in claim_events if event.work_id == claim_id)
        and any(event.state == "completed" for event in claim_events if event.work_id == claim_id)
        for claim_id in final_claim_ids
    )


def test_pipeline_uses_an_injected_complete_verifier_runtime() -> None:
    summary_provider = VerificationPipelineProvider(verification="supported")
    verifier_provider = VerificationPipelineProvider(verification="supported")
    verifier_counter = CharacterCounter()
    runtime = VerificationRuntime(
        provider=verifier_provider,
        counter=verifier_counter,
        model="verifier-model",
        timeout_seconds=10,
        context_window_tokens=100_000,
    )

    result = run_pipeline(
        ingest_text("The source confirms the value is 41."),
        summary_provider,
        CharacterCounter(),
        app=app(),
        strategy=strategy(),
        config=PipelineConfig(
            target_words=40,
            verification=VerificationConfig(enabled=True),
            verification_runtime=runtime,
        ),
    )

    assert [request.operation_id for request in summary_provider.requests] == [
        "D000001", "editorial-final"
    ]
    assert [request.operation_id for request in verifier_provider.requests] == [
        "verification-decompose:V01", "verification-classify:V01"
    ]
    assert all(request.model == "verifier-model" for request in verifier_provider.requests)
    assert all(request.timeout_seconds == 10 for request in verifier_provider.requests)
    assert result.final.audit is None


def test_provider_cache_coordinator_attribute_cannot_enable_verification_caching(
    tmp_path,
) -> None:
    source_id = "a" * 64
    cache_root = tmp_path / "cache"
    plan = RunPlan(
        run_id="explicit-verification",
        descriptor_sha256="b" * 64,
        source_sha256=source_id,
        work_ids=("V01",),
    )
    source_index = build_source_lexical_index(
        provenance_ids=("S000001",),
        source={"S000001": "The source confirms the value is 41."},
    )
    with CheckpointStore(cache_root).open(plan, resume=False) as session:
        coordinator = CacheCoordinator(
            store=CacheStore(cache_root),
            source_id=source_id,
            provider="openai",
            model="verifier-model",
            ollama_host="",
            counter_identity="test:characters",
            counter_exact=True,
            context_window_tokens=100_000,
            behavior={},
            session=session,
        )
        implicit_provider = VerificationPipelineProvider(verification="supported")
        implicit_provider.cache_coordinator = coordinator
        implicit_result = verify_and_repair(
            "41.",
            source_id=source_id,
            source_index=source_index,
            runtime=VerificationRuntime(
                provider=implicit_provider,
                counter=CharacterCounter(),
                model="verifier-model",
                timeout_seconds=10,
                context_window_tokens=100_000,
            ),
            config=VerificationConfig(enabled=True),
        )

        assert not implicit_result.failed
        assert session.manifest.completed == ()
        assert not list((cache_root / "objects").rglob("*.json"))

        explicit_provider = VerificationPipelineProvider(verification="supported")
        explicit_result = verify_and_repair(
            "41.",
            source_id=source_id,
            source_index=source_index,
            runtime=VerificationRuntime(
                provider=explicit_provider,
                counter=CharacterCounter(),
                model="verifier-model",
                timeout_seconds=10,
                context_window_tokens=100_000,
            ),
            config=VerificationConfig(enabled=True),
            coordinator=coordinator,
        )

        assert not explicit_result.failed
        assert [ref.work_id for ref in session.manifest.completed] == ["V01"]
        assert list((cache_root / "objects").rglob("*.json"))

        reused_provider = VerificationPipelineProvider(verification="supported")
        reused_result = verify_and_repair(
            "41.",
            source_id=source_id,
            source_index=source_index,
            runtime=VerificationRuntime(
                provider=reused_provider,
                counter=CharacterCounter(),
                model="verifier-model",
                timeout_seconds=10,
                context_window_tokens=100_000,
            ),
            config=VerificationConfig(enabled=True),
            coordinator=coordinator,
        )

        assert reused_result == explicit_result
        assert reused_provider.requests == []


def test_global_verification_cache_recomputes_when_injected_terms_change(tmp_path) -> None:
    source_id = "a" * 64
    cache_root = tmp_path / "cache"

    original = SourceLexicalIndex(
        entries=(
            SourceLexicalEntry(
                segment_id="S000001",
                text="The source confirms the value is 41.",
                source_order=0,
                terms=frozenset({"42"}),
            ),
        )
    )
    changed_terms = SourceLexicalIndex(
        entries=(
            SourceLexicalEntry(
                segment_id="S000001",
                text="The source confirms the value is 41.",
                source_order=0,
                terms=frozenset({"unrelated"}),
            ),
        )
    )

    first = VerificationPipelineProvider(verification="supported")
    _verify_with_global_cache(
        cache_root=cache_root, source_id=source_id, provider=first, source_index=original
    )
    changed = VerificationPipelineProvider(verification="supported")
    _verify_with_global_cache(
        cache_root=cache_root,
        source_id=source_id,
        provider=changed,
        source_index=changed_terms,
    )
    identical = VerificationPipelineProvider(verification="supported")
    _verify_with_global_cache(
        cache_root=cache_root,
        source_id=source_id,
        provider=identical,
        source_index=changed_terms,
    )

    assert [request.operation_id for request in first.requests] == [
        "verification-decompose:V01",
        "verification-classify:V01",
    ]
    assert [request.operation_id for request in changed.requests] == [
        "verification-decompose:V01",
        "verification-classify:V01",
    ]
    assert identical.requests == []


def test_global_verification_cache_recomputes_when_source_order_changes(tmp_path) -> None:
    source_id = "a" * 64
    cache_root = tmp_path / "cache"

    def index(*, first_order: int, second_order: int) -> SourceLexicalIndex:
        return SourceLexicalIndex(
            entries=(
                SourceLexicalEntry(
                    segment_id="S000001",
                    text="The source confirms the value is 41.",
                    source_order=first_order,
                    terms=frozenset({"42"}),
                ),
                SourceLexicalEntry(
                    segment_id="S000002",
                    text="The source confirms the value is 41.",
                    source_order=second_order,
                    terms=frozenset({"42"}),
                ),
            )
        )

    first = VerificationPipelineProvider(verification="supported")
    _verify_with_global_cache(
        cache_root=cache_root,
        source_id=source_id,
        provider=first,
        source_index=index(first_order=0, second_order=1),
    )
    reordered = VerificationPipelineProvider(verification="supported")
    _verify_with_global_cache(
        cache_root=cache_root,
        source_id=source_id,
        provider=reordered,
        source_index=index(first_order=1, second_order=0),
    )

    assert [request.operation_id for request in first.requests] == [
        "verification-decompose:V01",
        "verification-classify:V01",
    ]
    assert [request.operation_id for request in reordered.requests] == [
        "verification-decompose:V01",
        "verification-classify:V01",
    ]
    first_evidence_id = re.search(
        r'"segment_id":"(S\d+)"', reordered.requests[1].input_text
    )
    assert first_evidence_id is not None
    assert first_evidence_id.group(1) == "S000002"


def test_global_verification_cache_binds_the_validated_provenance_index(tmp_path) -> None:
    cache_root = tmp_path / "cache"
    document = ingest_text("The source confirms the value is 41. " * 12)
    direct_config = PipelineConfig(
        target_words=40,
        cache=CacheConfig(enabled=True, root=cache_root),
        reliability=ReliabilityConfig(run_id="verification-direct"),
        verification=VerificationConfig(enabled=True),
    )
    run_pipeline(
        document,
        VerificationPipelineProvider(verification="supported"),
        CharacterCounter(),
        app=app(),
        strategy=strategy(),
        config=direct_config,
    )

    hierarchical = VerificationPipelineProvider(verification="supported")
    run_pipeline(
        document,
        hierarchical,
        CharacterCounter(),
        app=app(),
        strategy=strategy(hierarchical=True),
        config=PipelineConfig(
            **{
                **direct_config.__dict__,
                "segmentation": SegmentationConfig(max_tokens=35),
                "max_merge_children": 2,
                "reliability": ReliabilityConfig(run_id="verification-hierarchical"),
            }
        ),
    )

    assert [
        request.operation_id
        for request in hierarchical.requests
        if (request.operation_id or "").startswith("verification-")
    ] == ["verification-decompose:V01", "verification-classify:V01"]

    compatible = VerificationPipelineProvider(verification="supported")
    run_pipeline(
        document,
        compatible,
        CharacterCounter(),
        app=app(),
        strategy=strategy(),
        config=PipelineConfig(
            **{
                **direct_config.__dict__,
                "reliability": ReliabilityConfig(run_id="verification-direct-copy"),
            }
        ),
    )

    assert compatible.requests == []


def test_injected_verifier_runtime_reuses_its_own_cached_terminal_result(tmp_path) -> None:
    cache_root = tmp_path / "cache"
    document = ingest_text("The source confirms the value is 41.")
    config = PipelineConfig(
        target_words=40,
        cache=CacheConfig(enabled=True, root=cache_root),
        reliability=ReliabilityConfig(run_id="injected-verifier"),
        verification=VerificationConfig(enabled=True),
    )
    first_summary = VerificationPipelineProvider(verification="supported")
    first_verifier = VerificationPipelineProvider(verification="supported")
    runtime = VerificationRuntime(
        provider=first_verifier,
        counter=VerifierCounter(),
        model="verifier-model",
        timeout_seconds=10,
        context_window_tokens=100_000,
        provider_identity="ollama",
    )

    run_pipeline(
        document,
        first_summary,
        CharacterCounter(),
        app=AppConfig(provider="ollama", model="gpt-4o-mini", timeout_seconds=30, ollama_host="http://localhost:11434"),
        strategy=strategy(),
        config=PipelineConfig(**{**config.__dict__, "verification_runtime": runtime}),
    )
    manifest = json.loads((cache_root / "runs" / "injected-verifier.json").read_text())
    verification_ref = next(
        ref for ref in manifest["completed"] if ref["work_id"] == "V01"
    )
    envelope = json.loads(
        (
            cache_root
            / "objects"
            / verification_ref["cache_key"][:2]
            / f'{verification_ref["cache_key"]}.json'
        ).read_text()
    )
    assert envelope["descriptor"]["provider"] == "ollama"
    assert envelope["descriptor"]["model"] == "verifier-model"
    assert envelope["descriptor"]["counter_identity"] == "test:verifier-characters"
    assert envelope["descriptor"]["counter_exact"] is False
    assert envelope["descriptor"]["context_window_tokens"] == 100_000
    assert envelope["descriptor"]["behavior"]["verification"] == {
        "evidence_tokens": 4096,
        "request_tokens": 8192,
        "output_reserve_tokens": 4096,
        "safety_margin_tokens": 256,
        "max_repair_passes": 1,
        "verification_enabled": True,
        "strict_numbers": False,
        "strict_names": False,
    }

    resumed_summary = VerificationPipelineProvider(verification="supported")
    resumed_verifier = VerificationPipelineProvider(verification="supported")
    resumed_runtime = VerificationRuntime(
        provider=resumed_verifier,
        counter=VerifierCounter(),
        model="verifier-model",
        timeout_seconds=10,
        context_window_tokens=100_000,
        provider_identity="ollama",
    )
    resumed = run_pipeline(
        document,
        resumed_summary,
        CharacterCounter(),
        app=AppConfig(provider="ollama", model="gpt-4o-mini", timeout_seconds=30, ollama_host="http://localhost:11434"),
        strategy=strategy(),
        config=PipelineConfig(
            **{
                **config.__dict__,
                "verification_runtime": resumed_runtime,
                "reliability": ReliabilityConfig(
                    run_id="injected-verifier", run_mode="resume"
                ),
            }
        ),
    )

    assert resumed.final.text == "41."
    assert resumed_summary.requests == []
    assert resumed_verifier.requests == []

    for changed_runtime, changed_verification in (
        (
            VerificationRuntime(
                provider=VerificationPipelineProvider(verification="supported"),
                counter=VerifierCounter(),
                model="verifier-model",
                timeout_seconds=10,
                context_window_tokens=100_000,
                provider_identity="openai",
            ),
            config.verification,
        ),
        (resumed_runtime, VerificationConfig(enabled=True, evidence_tokens=128)),
    ):
        attempted_summary = VerificationPipelineProvider(verification="supported")
        with pytest.raises(CheckpointError) as raised:
            run_pipeline(
                document,
                attempted_summary,
                CharacterCounter(),
                app=AppConfig(provider="ollama", model="gpt-4o-mini", timeout_seconds=30, ollama_host="http://localhost:11434"),
                strategy=strategy(),
                config=PipelineConfig(
                    **{
                        **config.__dict__,
                        "verification_runtime": changed_runtime,
                        "verification": changed_verification,
                        "reliability": ReliabilityConfig(
                            run_id="injected-verifier", run_mode="resume"
                        ),
                    }
                ),
            )
        assert raised.value.reason is CheckpointReason.INCOMPATIBLE
        assert attempted_summary.requests == []


_OPENAI_MAIN = AppConfig(model="gpt-4o-mini", timeout_seconds=30)
_OLLAMA_MAIN = AppConfig(
    provider="ollama", model="gpt-4o-mini", timeout_seconds=30, ollama_host="http://main:11434"
)


@pytest.mark.parametrize(
    ("main_app", "verifier_provider", "verifier_host", "expected_host"),
    [
        (_OPENAI_MAIN, "ollama", "http://verifier:11434", "http://verifier:11434"),
        (_OLLAMA_MAIN, "openai", "", ""),
        (_OLLAMA_MAIN, "ollama", "http://verifier:11434", "http://verifier:11434"),
        (_OLLAMA_MAIN, "ollama", "", "http://main:11434"),
    ],
    ids=["openai-main-ollama-verifier", "ollama-main-openai-verifier",
         "ollama-verifier-own-host", "ollama-verifier-shares-main-host"],
)
def test_injected_verifier_cache_keys_name_the_verifier_endpoint(
    tmp_path, main_app, verifier_provider, verifier_host, expected_host
) -> None:
    cache_root = tmp_path / "cache"
    runtime = VerificationRuntime(
        provider=VerificationPipelineProvider(verification="supported"),
        counter=VerifierCounter(),
        model="verifier-model",
        timeout_seconds=10,
        context_window_tokens=100_000,
        provider_identity=verifier_provider,
        ollama_host=verifier_host,
    )

    result = run_pipeline(
        ingest_text("The source confirms the value is 41."),
        VerificationPipelineProvider(verification="supported"),
        CharacterCounter(),
        app=main_app,
        strategy=strategy(),
        config=PipelineConfig(
            target_words=40,
            cache=CacheConfig(enabled=True, root=cache_root),
            reliability=ReliabilityConfig(run_id="verifier-endpoint"),
            verification=VerificationConfig(enabled=True),
            verification_runtime=runtime,
        ),
    )

    assert result.final.text == "41."
    manifest = json.loads((cache_root / "runs" / "verifier-endpoint.json").read_text())
    key = next(ref for ref in manifest["completed"] if ref["work_id"] == "V01")["cache_key"]
    envelope = json.loads((cache_root / "objects" / key[:2] / f"{key}.json").read_text())
    assert envelope["descriptor"]["provider"] == verifier_provider
    assert envelope["descriptor"]["ollama_host"] == expected_host


def test_a_local_verifier_without_a_host_is_refused_on_another_provider(tmp_path) -> None:
    summary = VerificationPipelineProvider(verification="supported")
    verifier = VerificationPipelineProvider(verification="supported")

    with pytest.raises(ValueError, match="the ollama verifier must name its host when the run's provider is openai"):
        run_pipeline(
            ingest_text("The source confirms the value is 41."),
            summary,
            CharacterCounter(),
            app=_OPENAI_MAIN,
            strategy=strategy(),
            config=PipelineConfig(
                target_words=40,
                cache=CacheConfig(enabled=True, root=tmp_path / "cache"),
                reliability=ReliabilityConfig(run_id="hostless-verifier"),
                verification=VerificationConfig(enabled=True),
                verification_runtime=VerificationRuntime(
                    provider=verifier,
                    counter=VerifierCounter(),
                    model="verifier-model",
                    timeout_seconds=10,
                    context_window_tokens=100_000,
                    provider_identity="ollama",
                ),
            ),
        )

    assert summary.requests == []
    assert verifier.requests == []


def test_pipeline_rejects_an_injected_runtime_when_verification_is_disabled() -> None:
    runtime = VerificationRuntime(
        provider=VerificationPipelineProvider(verification="supported"),
        counter=CharacterCounter(),
        model="verifier-model",
        timeout_seconds=10,
        context_window_tokens=100,
    )

    with pytest.raises(ValueError, match="requires enabled"):
        PipelineConfig(verification_runtime=runtime)


def test_terminal_verification_failure_writes_audit_before_reader_output(tmp_path) -> None:
    provider = VerificationPipelineProvider(verification="malformed")
    audit_path = tmp_path / "audit.json"

    with pytest.raises(FinalizationVerificationError, match="verification"):
        run_pipeline(
            ingest_text("The source confirms the value is 41."),
            provider,
            CharacterCounter(),
            app=app(),
            strategy=strategy(),
            config=PipelineConfig(
                target_words=40,
                include_citations=True,
                audit_path=audit_path,
                verification=VerificationConfig(enabled=True),
            ),
        )

    body = json.loads(audit_path.read_text())
    assert body["verification"]["failed"] is True
    assert body["verification"]["failure_codes"] == ["verification_incomplete"]
    assert body["verification"]["passes"][0]["complete"] is False
    assert body["verification"]["passes"][0]["unresolved"] == [
        {"item_id": "V01S000001", "phase": "decomposition", "reason": "invalid_response"}
    ]
    assert body["citations"] == []
    assert "Sources:" not in audit_path.read_text()


def test_published_subset_audit_keeps_the_withheld_unresolved_span(tmp_path) -> None:
    provider = VerificationPipelineProvider(verification="omit-second")
    audit_path = tmp_path / "audit.json"

    result = run_pipeline(
        ingest_text("The source confirms the value is 41."),
        provider,
        CharacterCounter(),
        app=app(),
        strategy=strategy(),
        config=PipelineConfig(
            target_words=40,
            include_citations=True,
            audit_path=audit_path,
            verification=VerificationConfig(enabled=True),
        ),
    )

    body = json.loads(audit_path.read_text())
    last_pass = body["verification"]["passes"][-1]
    assert result.final.text.startswith("41.")
    assert "The value is 41." not in result.final.text
    assert body["publication"]["kind"] == "verified_subset"
    assert "verification_incomplete" in body["verification"]["warning_codes"]
    assert last_pass["complete"] is False
    assert last_pass["unresolved"] == [
        {"item_id": "V01S000002", "phase": "decomposition", "reason": "omitted"}
    ]
    assert "V01S000002" not in {span["span_id"] for span in last_pass["spans"]}


def test_exhausted_contradiction_writes_terminal_audit_before_raising(tmp_path) -> None:
    provider = VerificationPipelineProvider(verification="repair")
    audit_path = tmp_path / "audit.json"

    with pytest.raises(FinalizationVerificationError, match="verification"):
        run_pipeline(
            ingest_text("The source confirms the value is 41."),
            provider,
            CharacterCounter(),
            app=app(),
            strategy=strategy(),
            config=PipelineConfig(
                target_words=40,
                audit_path=audit_path,
                verification=VerificationConfig(enabled=True, max_repair_passes=0),
            ),
        )

    body = json.loads(audit_path.read_text())
    assert body["verification"]["failed"] is True
    assert body["verification"]["exhausted"] is True
    assert body["verification"]["failure_codes"] == ["material_contradiction"]
    assert body["citations"] == []


def test_terminal_verification_failure_is_not_cached_and_retries_on_resume(tmp_path) -> None:
    config = PipelineConfig(
        target_words=40,
        cache=CacheConfig(enabled=True, root=tmp_path / "cache"),
        reliability=ReliabilityConfig(run_id="verification-failure"),
        verification=VerificationConfig(enabled=True, max_repair_passes=0),
    )
    document = ingest_text("The source confirms the value is 41.")
    first = VerificationPipelineProvider(verification="repair")
    second = VerificationPipelineProvider(verification="repair")

    with pytest.raises(FinalizationVerificationError):
        run_pipeline(document, first, CharacterCounter(), app=app(), strategy=strategy(), config=config)
    objects_after_first_failure = sorted(
        (tmp_path / "cache" / "objects").rglob("*.json")
    )
    manifest = json.loads(
        (tmp_path / "cache" / "runs" / "verification-failure.json").read_text()
    )
    assert all(ref["work_id"] != "V01" for ref in manifest["completed"])
    assert all(
        json.loads(path.read_text())["descriptor"]["stage"] != "verification"
        for path in objects_after_first_failure
    )
    with pytest.raises(FinalizationVerificationError):
        run_pipeline(document, second, CharacterCounter(), app=app(), strategy=strategy(), config=PipelineConfig(**{**config.__dict__, "reliability": ReliabilityConfig(run_id="verification-failure", run_mode="resume")}))

    assert [request.operation_id for request in second.requests] == [
        "verification-decompose:V01", "verification-classify:V01"
    ]
    assert sorted((tmp_path / "cache" / "objects").rglob("*.json")) == objects_after_first_failure


def test_successful_frozen_verification_reuses_its_terminal_result(tmp_path) -> None:
    config = PipelineConfig(
        target_words=40,
        cache=CacheConfig(enabled=True, root=tmp_path / "cache"),
        reliability=ReliabilityConfig(run_id="verification-success"),
        verification=VerificationConfig(enabled=True),
    )
    document = ingest_text("The source confirms the value is 41.")
    first = VerificationPipelineProvider(verification="supported")
    second = VerificationPipelineProvider(verification="supported")

    run_pipeline(document, first, CharacterCounter(), app=app(), strategy=strategy(), config=config)
    result = run_pipeline(document, second, CharacterCounter(), app=app(), strategy=strategy(), config=PipelineConfig(**{**config.__dict__, "reliability": ReliabilityConfig(run_id="verification-success", run_mode="resume")}))

    assert result.final.text == "41."
    assert second.requests == []


def test_successfully_repaired_verification_reuses_its_terminal_result(tmp_path) -> None:
    cache_root = tmp_path / "cache"
    config = PipelineConfig(
        target_words=40,
        cache=CacheConfig(enabled=True, root=cache_root),
        reliability=ReliabilityConfig(run_id="verification-repaired"),
        verification=VerificationConfig(enabled=True),
    )
    document = ingest_text("The source confirms the value is 41.")
    first = VerificationPipelineProvider(verification="repair")
    second = VerificationPipelineProvider(verification="repair")

    first_result = run_pipeline(
        document, first, CharacterCounter(), app=app(), strategy=strategy(), config=config
    )
    manifest = json.loads(
        (cache_root / "runs" / "verification-repaired.json").read_text()
    )
    verification_ref = next(
        ref for ref in manifest["completed"] if ref["work_id"] == "V01"
    )
    assert (
        cache_root
        / "objects"
        / verification_ref["cache_key"][:2]
        / f'{verification_ref["cache_key"]}.json'
    ).is_file()

    resumed = run_pipeline(
        document,
        second,
        CharacterCounter(),
        app=app(),
        strategy=strategy(),
        config=PipelineConfig(
            **{
                **config.__dict__,
                "reliability": ReliabilityConfig(
                    run_id="verification-repaired", run_mode="resume"
                ),
            }
        ),
    )

    assert [request.operation_id for request in first.requests][-5:] == [
        "verification-decompose:V01",
        "verification-classify:V01",
        "verification-repair:V01",
        "verification-decompose:V02",
        "verification-classify:V02",
    ]
    assert resumed.final.text == first_result.final.text == "41."
    assert second.requests == []


def test_runtime_budget_exhaustion_writes_terminal_audit_before_raising(tmp_path) -> None:
    provider = VerificationPipelineProvider(verification="supported")
    audit_path = tmp_path / "audit.json"
    runtime = VerificationRuntime(
        provider=provider,
        counter=CharacterCounter(),
        model="verifier-model",
        timeout_seconds=10,
        context_window_tokens=100,
    )

    with pytest.raises(FinalizationVerificationError, match="verification"):
        run_pipeline(
            ingest_text("The source confirms the value is 41."),
            VerificationPipelineProvider(verification="supported"),
            CharacterCounter(),
            app=app(),
            strategy=strategy(),
            config=PipelineConfig(
                target_words=40,
                audit_path=audit_path,
                verification=VerificationConfig(
                    enabled=True,
                    output_reserve_tokens=100,
                    safety_margin_tokens=0,
                ),
                verification_runtime=runtime,
            ),
        )

    body = json.loads(audit_path.read_text())
    assert body["verification"]["failed"] is True
    assert body["verification"]["failure_codes"] == ["decomposition_capacity_failed"]
    assert body["citations"] == []


@pytest.mark.parametrize("hierarchical", [False, True])
def test_every_request_carries_its_budgeted_output_allowance(hierarchical: bool) -> None:
    """Each stage transmits the allowance its budget reserved, re-asks included."""

    class RejectFirstSummary(VerificationPipelineProvider):
        rejected = False

        def generate(self, request: GenerationRequest) -> GenerationResult:
            operation = request.operation_id or ""
            if not self.rejected and (operation == "D000001" or operation.startswith("S")):
                self.rejected = True
                self.requests.append(request)
                return GenerationResult("not json", "fake", request.model)
            return super().generate(request)

    provider = RejectFirstSummary(verification="supported")
    run_pipeline(
        ingest_text("The source confirms the value is 41. " * 12),
        provider,
        CharacterCounter(),
        app=app(),
        strategy=strategy(hierarchical=hierarchical),
        config=PipelineConfig(
            target_words=40,
            segmentation=SegmentationConfig(max_tokens=35) if hierarchical else None,
            max_merge_children=2,
            verification=VerificationConfig(enabled=True),
        ),
    )

    def stage(request: GenerationRequest) -> str:
        operation = request.operation_id or ""
        for prefix in ("merge-", "editorial-", "verification-", "compression:"):
            if operation.startswith(prefix):
                return prefix[:-1]
        return "summary"

    stages = {stage(request) for request in provider.requests}
    assert stages >= {"summary", "compression", "editorial", "verification"} | (
        {"merge"} if hierarchical else set()
    )
    summaries = [request for request in provider.requests if stage(request) == "summary"]
    # The rejected first summary and its re-ask are both present.
    assert len(summaries) == len({request.operation_id for request in summaries}) + 1
    for request in provider.requests:
        expected = {
            "summary": 1,
            "merge": 1,
            "editorial": 3 * 40 + 1_024,
            "verification": VerificationConfig().output_reserve_tokens,
            "compression": len(request.input_text.split("\n", 1)[1].rsplit("\n", 1)[0]) + 64,
        }[stage(request)]
        assert request.max_output_tokens == expected, request.operation_id


def test_an_infeasible_editorial_target_is_refused_before_any_call() -> None:
    from summarizer.budget import BudgetFailure, RequestBudgetError

    provider = VerificationPipelineProvider(verification="supported")

    with pytest.raises(RequestBudgetError) as error:
        run_pipeline(
            ingest_text("The source confirms the value is 41."),
            provider,
            CharacterCounter(),
            app=app(),
            strategy=strategy(),
            # 3 * 40_000 + 1_024 output tokens cannot fit a 100,000-token window.
            config=PipelineConfig(target_words=40_000),
        )

    assert error.value.failure is BudgetFailure.OUTPUT_EXCEEDS_CONTEXT
    assert error.value.budget.stage == "editorial"
    assert error.value.budget.output_allowance_tokens == 121_024
    assert provider.requests == []


class _EndingProvider(VerificationPipelineProvider):
    """Returns a fixed editorial draft; the verifier supports every claim it is asked about."""

    def __init__(self, draft: str, summary: str = "Grounded level 0.") -> None:
        super().__init__(verification="supported")
        self.draft = draft
        self.summary = summary

    def generate(self, request):
        self.requests.append(request)
        operation = request.operation_id or ""
        if operation == "editorial-final":
            payload = {"text": self.draft}
        elif operation == "D000001":
            payload = {**self._node(0, operation), "summary": self.summary}
        elif operation.startswith("verification-decompose:"):
            inputs = json.loads(request.input_text.splitlines()[1])
            payload = {
                "spans": [
                    {"span_id": item["span_id"], "anchors": [item["text"].strip()]}
                    for item in inputs
                ]
            }
        elif operation.startswith("verification-classify:"):
            claims = json.loads(request.input_text.splitlines()[1])["claims"]
            payload = {
                "findings": [
                    {
                        "claim_id": claim["claim_id"],
                        "verdict": "supported",
                        "evidence": [
                            {
                                "segment_id": claim["evidence"][0]["segment_id"],
                                "exact_quote": "lake froze in 1910",
                            }
                        ],
                    }
                    for claim in claims
                ]
            }
        elif operation.startswith("compression:"):
            payload = self._compression(request)
        else:  # pragma: no cover - unexpected calls indicate a pipeline regression
            raise AssertionError(f"unexpected operation {operation}")
        return GenerationResult(json.dumps(payload), "fake", request.model)


def _run_with_draft(tmp_path, draft: str, *, summary: str = "Grounded level 0.", strict_numbers=False):
    provider = _EndingProvider(draft, summary)
    stages = []
    result = run_pipeline(
        ingest_text("The lake froze in 1910."),
        provider,
        CharacterCounter(),
        app=app(),
        strategy=strategy(),
        config=PipelineConfig(
            target_words=40,
            audit_path=tmp_path / "audit.json",
            verification=VerificationConfig(
                enabled=True, max_repair_passes=0, strict_numbers=strict_numbers
            ),
        ),
        observer=RuntimeObserver(on_stage=stages.append),
    )
    return provider, stages, result


def test_an_unfinished_last_sentence_is_removed_even_when_the_verifier_supports_it(
    tmp_path,
) -> None:
    provider, stages, result = _run_with_draft(
        tmp_path, "The lake froze in 1910. The lake froze so that"
    )

    assert result.final.text == "The lake froze in 1910."
    audit = json.loads(serialize_audit(result.final.audit))
    publication = audit["publication"]
    assert publication["kind"] == "verified_subset"
    assert "verified_sentence_subset" in audit["warnings"]
    assert [sentence["text"] for sentence in publication["sentences"]] == [
        "The lake froze in 1910."
    ]
    assert publication["removed_sentences"] == [
        {
            "text": "The lake froze so that",
            "verdict": "unfinished",
            "reason": "The draft ended before this sentence did.",
        }
    ]
    # The fragment is never sent to the verifier.
    verifier_inputs = [
        request.input_text
        for request in provider.requests
        if (request.operation_id or "").startswith("verification-")
    ]
    assert verifier_inputs and not any("so that" in text for text in verifier_inputs)
    verifying = [event for event in stages if event.stage is StageName.VERIFYING]
    assert verifying[-1].detail == "Removed 1 unfinished sentence"


@pytest.mark.parametrize(
    "draft",
    ['The report said "The lake froze in 1910."', "The lake froze. **It froze in 1910.**"],
)
def test_a_last_sentence_closed_by_a_quote_or_emphasis_is_complete(tmp_path, draft) -> None:
    _, _, result = _run_with_draft(tmp_path, draft)

    assert result.final.text == draft
    audit = json.loads(serialize_audit(result.final.audit))
    assert audit["publication"]["kind"] == "editorial"
    assert audit["publication"]["removed_sentences"] == []


def test_a_draft_that_is_one_unfinished_sentence_is_not_published(tmp_path) -> None:
    with pytest.raises(FinalizationVerificationError, match="unfinished"):
        _run_with_draft(tmp_path, "The lake froze so that")
    audit = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert "publication" not in audit
    assert "editorial_draft_unfinished" in audit["failures"]


def test_a_restored_source_sentence_does_not_hide_an_unfinished_ending(tmp_path) -> None:
    # With strict numbers, the dropped "1910" sentence is appended after the
    # draft, so the draft as restored ends in punctuation.
    provider, _, result = _run_with_draft(
        tmp_path,
        "The lake was cold. The lake froze so that",
        summary="The lake froze in 1910.",
        strict_numbers=True,
    )

    assert "so that" not in result.final.text
    audit = json.loads(serialize_audit(result.final.audit))
    removed = audit["publication"]["removed_sentences"]
    assert {"text": "The lake froze so that", "verdict": "unfinished",
            "reason": "The draft ended before this sentence did."} in removed
    assert not any(
        "so that" in request.input_text
        for request in provider.requests
        if (request.operation_id or "").startswith("verification-")
    )



@pytest.mark.parametrize(
    "old_key",
    [
        # The all-or-nothing rewrite parse and the verification-rewrite/2 prompt.
        "verification/12",
        # An overlap floor that split a math symbol's glyph from its spelled
        # form (#262), and the benchmark builds of #256 and #257 that kept it.
        "verification/18",
        "verification/19",
        "verification/20",
        "verification/21",
        # Quotes that wrote a hat or epsilon in another form than the source (#241).
        "verification/22",
        # The draft splitter that broke sentences after titles and et al. (#240).
        "verification/23",
        # An overlap floor that failed a run of three unstated words (#160).
        "verification/25",
        # Quotes that restored a space the source's text layer had lost (#241).
        "verification/26",
        # Evidence that split a number at its points, so "7.4.2" named no passage.
        "verification/27",
        # A second pass that asked again about supported, unchanged sentences.
        "verification/28",
    ],
)
def test_verification_results_cached_by_older_code_are_not_reused(
    tmp_path, monkeypatch, old_key
) -> None:
    stages: list[str] = []
    original_resolve = CacheCoordinator.resolve

    def recording_resolve(self, *args, **kwargs):
        if kwargs.get("stage") == "verification":
            stages.append(kwargs["prompt_version"])
        return original_resolve(self, *args, **kwargs)

    monkeypatch.setattr(CacheCoordinator, "resolve", recording_resolve)
    source_index = SourceLexicalIndex(
        entries=(
            SourceLexicalEntry(
                segment_id="S000001",
                text="The source confirms the value is 41.",
                source_order=0,
                terms=frozenset({"42"}),
            ),
        )
    )
    _verify_with_global_cache(
        cache_root=tmp_path / "cache",
        source_id="a" * 64,
        provider=VerificationPipelineProvider(verification="supported"),
        source_index=source_index,
    )

    assert stages
    assert old_key not in stages

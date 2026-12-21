"""Compose the final summary: editorial writing, verified publication, and audit.

With verification enabled, an editorial draft more than 10% above its target
is first lightly trimmed (work ids `TC..`), and the trimmed text is what gets
verified. A draft that cannot be shortened without losing facts is verified
at its longer length. If the compressed source is too long for the editorial
request but the root summary fits, the editorial is written from the root
summary (warning `editorial_draft_over_allowance`). When the root is under the
band's floor and compressing the whole source ends further from the target
than the root, the root is kept (warning `source_compression_stalled`).
During verification, a sentence the verifier finds insufficiently supported
is rewritten once from its retrieved evidence (within `max_repair_passes`)
and verified again before it can be dropped. A sentence the overlap floor
lowered is rewritten with the words its cited source sentences leave
unstated, and its removal reason names those words. When the rewritten draft
is verified again, an unchanged sentence that was fully supported before
keeps that support unless the new check finds a contradiction.

With verification enabled, exactly one of two verified texts is published:

1. `editorial`: the editorial draft passes verification, repairs included.
2. `verified_subset`: otherwise the complete sentences the verifier supported
   in the last pass are published and the rest are dropped (warning
   `verified_sentence_subset`). A supported sentence that opens with a word
   referring back ("She", "This") is dropped too when the sentence before it
   was, and recorded as `orphaned_reference`. With `strict_numbers` on, a
   rejected numbered sentence may first be swapped for its source sentence;
   the swapped draft is verified again, and only sentences that pass that
   check publish.

A sentence publishes only on the verifier's own supported verdict. Shared
names, numbers, or words never turn a rejected claim into a supported one.
When nothing passes, a failure audit is written and
`FinalizationVerificationError` is raised. The audit's `publication` records
the kind, each published sentence with its supporting quotations, every
removed sentence with its verdict, and every proposed source-sentence swap.

In section mode no root editorial is written. `finalize_sections` verifies each
section's prose against that section's own source, lightly trims prose more
than 10% above its target (verifying the trimmed text again), and
`assemble_sections` joins the prose in source order under Markdown headings.
The audit's `publication` then also records each heading line and each
section's requested and published words.
"""

from __future__ import annotations

import bisect
import difflib
import hashlib
import re
import threading
import weakref
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from summarizer.audit import (
    _atomic_replace,
    PUBLICATION_WARNINGS,
    MAX_HEADING_LEVEL,
    AuditArtifact,
    AuditHeading,
    AuditPreservation,
    AuditPublication,
    AuditPublishedSentence,
    AuditRemovedClaim,
    AuditRemovedSentence,
    AuditRewrittenSentence,
    AuditRemovedVerdictTotal,
    AuditSection,
    AuditSectionCitation,
    AuditSectionPublication,
    AuditSectionWords,
    AuditSubstitution,
    AuditSentenceEvidence,
    AuditUnresolvedSentence,
    Citation,
    PublicationKind,
    REMOVED_VERDICTS,
    SectionStatus,
    build_audit_artifact,
    removed_verdict_totals,
    citation_provenance_for_summary,
    render_citations,
    resolve_citations,
    serialize_audit,
    with_sections,
    write_audit,
)
from summarizer.checkpoint import (
    CheckpointSession,
    PublicationState,
    RunManifest,
)
from summarizer.budget import BudgetFailure, RequestBudgetError, RequestLimits
from summarizer.compression import (
    compress_to_target,
    overlapping_numbered_source_sentences,
    retain_sentences_with_missing_literals,
    word_count,
    _above_ceiling,
    _in_band,
    _under_floor,
)
from summarizer.editorial import (
    EDITORIAL_WORK_ID,
    EditorialResult,
    SectionScope,
    section_work_id,
    write_editorial,
)
from summarizer.grounding import SourcePassage, serialize_source_passage
from summarizer.hierarchy import TreeNode
from summarizer.ingestion import SourceDocument
from summarizer.leaf import owned_segment_ids, reader_summary_node
from summarizer.providers.base import GenerationResult, ModelProvider
from summarizer.reliability import ReliabilityTracker
from summarizer.runtime.observers import (
    RuntimeObserver,
    StageEvent,
    StageName,
    get_observer,
)
from summarizer.safety import redact_text
from summarizer.sections import HeadingLike, PageExtent, PageLookup, SectionTree
from summarizer.segmentation import (
    BoundaryKind,
    CacheCoordinator,
    SegmentationConfig,
    SourceSegment,
    segment_document,
)
from summarizer.summaries import SummaryNode
from summarizer.text import (
    default_sentence_tokenizer,
    original_sentence_spans,
    split_unfinished_ending,
)
from summarizer.tokenization import TokenCounter
from summarizer.verification import (
    Claim,
    ClaimAssessment,
    DraftSpan,
    RepairAction,
    ClaimVerdict,
    EvidenceSelection,
    SourceLexicalIndex,
    VerificationConfig,
    VerificationPassResult,
    VerificationProgress,
    VerificationResult,
    VerificationRuntime,
    REDACTED_QUOTE_PREFIX,
    build_source_lexical_index,
    opens_with_reference,
    split_draft_spans,
    verify_and_repair,
    verify_draft_once,
)

# Evidence passages are never split below this many tokens.
_MIN_PASSAGE_TOKENS = 32
# A model's trim pass often fails to shorten a section's prose or loses a
# number once and succeeds on the next try, so one rejection does not show
# that the prose cannot be shortened without dropping facts.
SECTION_TRIM_REJECTED_PASS_LIMIT = 3
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)*")
# Work the finalization stage plans for itself: compression passes, the
# editorial call and verification.
_FINALIZATION_WORK_ID = re.compile(r"C\d{2}K\d{6}|editorial-final|V\d+")
# Scopes the light-trim passes over the root's editorial draft apart from the
# pre-editorial compression passes (`TC01K000001` beside `C01K000001`).
_ROOT_TRIM_PREFIX = "T"
_PUBLISHABLE_VERDICTS = frozenset(
    {ClaimVerdict.SUPPORTED, ClaimVerdict.NOT_MEANINGFULLY_VERIFIABLE}
)
_VERDICT_SEVERITY = {
    ClaimVerdict.NOT_MEANINGFULLY_VERIFIABLE: 1,
    ClaimVerdict.INSUFFICIENTLY_SUPPORTED: 2,
    ClaimVerdict.CONTRADICTED: 3,
}
_REMOVAL_REASONS = {
    ClaimVerdict.CONTRADICTED: (
        "The source contradicts this sentence.",
        'The source contradicts "{anchor}".',
    ),
    ClaimVerdict.INSUFFICIENTLY_SUPPORTED: (
        "The source does not support this sentence.",
        'The source does not support "{anchor}".',
    ),
    ClaimVerdict.NOT_MEANINGFULLY_VERIFIABLE: (
        "This sentence cannot be checked against the source.",
        '"{anchor}" cannot be checked against the source.',
    ),
}
_UNVERIFIED_REASON = "Verification could not check this sentence."
_UNSTATED_REASON = 'The source sentences cited for this sentence do not state "{words}".'
_ORPHANED_REASON = "It refers back to a removed sentence."
_UNFINISHED_REASON = "The draft ended before this sentence did."
# Why a sentence's verification did not finish, by unresolved reason or by the
# kind of verifier failure that ended its check.
_UNRESOLVED_PREFIX = "Verification did not finish checking this sentence: "
_UNRESOLVED_REASONS = {
    "capacity": "a request did not fit the context window.",
    "omitted": "the verifier left it unanswered after re-asking.",
    "invalid_response": "the verifier's answers stayed unusable after re-asking.",
    "provider": "the model failed during the check.",
    "unusable": "the verifier's answer was unusable.",
}
_COMPLETED_DETAIL = {
    "editorial": "Editorial draft verified",
    "content_unit_fallback": "Published verified content units",
}

_DEFAULT_VERIFICATION_CONFIG = VerificationConfig()
_PUBLICATION_LOCKS_GUARD = threading.Lock()
_PUBLICATION_LOCKS: weakref.WeakValueDictionary[tuple[str, str], threading.RLock] = (
    weakref.WeakValueDictionary()
)


@dataclass(frozen=True)
class FinalizationResult:
    text: str
    citations: tuple[Citation, ...]
    audit: AuditArtifact | None
    # Set whenever verification ran, whether or not an audit was written.
    preservation: AuditPreservation | None = None


class FinalizationVerificationError(RuntimeError):
    """Verification closed without a safe reader-facing final summary."""


def _all_claims_supported(result: VerificationPassResult) -> bool:
    """Every span was decomposed and every claim was supported."""
    return (
        not result.failed
        and not getattr(result, "unresolved", ())
        and bool(result.assessments)
        and all(
            assessment.verdict is ClaimVerdict.SUPPORTED
            for assessment in result.assessments
        )
    )


def _supported_fragment_text(result: VerificationPassResult, unit_text: str) -> str | None:
    """Return original sentences whose claims are all supported.

    A fully supported unit is returned unchanged. A contradicted claim rejects
    the unit. Mixed support keeps an original sentence only when every claim
    in that sentence is supported. Supported anchors are not joined into a new
    sentence.
    """
    if result.failed or not result.assessments:
        return None
    if any(
        assessment.verdict is ClaimVerdict.CONTRADICTED
        for assessment in result.assessments
    ):
        return None
    if _all_claims_supported(result):
        return unit_text.strip()
    verdicts = {
        assessment.claim_id: assessment.verdict for assessment in result.assessments
    }
    sentences = original_sentence_spans(unit_text)
    if not sentences:
        return None
    located: list[tuple[int, ClaimVerdict]] = []
    cursor = 0
    for claim in result.claims:
        if claim.is_fallback:
            continue
        verdict = verdicts.get(claim.claim_id)
        if verdict is None:
            return None
        index = unit_text.find(claim.anchor, cursor)
        if index < 0:
            index = unit_text.find(claim.anchor)
        if index < 0:
            return None
        located.append((index, verdict))
        cursor = index + len(claim.anchor)
    kept: list[str] = []
    for start, end, sentence in sentences:
        in_sentence = [verdict for index, verdict in located if start <= index < end]
        if not in_sentence:
            continue
        if any(verdict is not ClaimVerdict.SUPPORTED for verdict in in_sentence):
            continue
        if sentence:
            kept.append(sentence)
    if not kept:
        return None
    reduced = " ".join(kept)
    if reduced == unit_text.strip():
        return None
    return reduced


def _assembled_addition_supported(
    result: VerificationPassResult,
    prior_texts: Sequence[str],
) -> bool:
    """Accept a new sentence when only an already kept sentence's fragment flips.

    A new claim, a fallback claim, or a contradiction still rejects the addition.
    """
    if _all_claims_supported(result):
        return True
    claims = getattr(result, "claims", ())
    spans = getattr(result, "spans", ())
    if (
        result.failed
        or getattr(result, "unresolved", ())
        or not result.assessments
        or not claims
        or not spans
    ):
        return False
    if any(
        assessment.verdict is ClaimVerdict.CONTRADICTED
        for assessment in result.assessments
    ):
        return False
    claims_by_id = {claim.claim_id: claim for claim in claims}
    span_text = {span.span_id: span.text.strip() for span in spans}
    prior = {text.strip() for text in prior_texts}
    for assessment in result.assessments:
        if assessment.verdict is ClaimVerdict.SUPPORTED:
            continue
        claim = claims_by_id.get(assessment.claim_id)
        if (
            claim is None
            or claim.is_fallback
            or span_text.get(claim.span_id, "") not in prior
        ):
            return False
    return True


def _span_supported(
    span_id: str,
    claims_by_span: Mapping[str, Sequence[str]],
    verdicts: Mapping[str, ClaimVerdict],
) -> bool:
    """True when the verifier rated every claim in the span supported."""
    claim_ids = claims_by_span.get(span_id, ())
    return bool(claim_ids) and all(
        verdicts.get(claim_id) is ClaimVerdict.SUPPORTED for claim_id in claim_ids
    )


def _pass_verdicts(
    passed: VerificationPassResult,
) -> tuple[dict[str, ClaimVerdict], dict[str, list[str]]]:
    verdicts = {
        assessment.claim_id: assessment.verdict for assessment in passed.assessments
    }
    claims_by_span: dict[str, list[str]] = {}
    for claim in passed.claims:
        claims_by_span.setdefault(claim.span_id, []).append(claim.claim_id)
    return verdicts, claims_by_span


def _sentence_groups(spans: Sequence[DraftSpan]) -> list[list[DraftSpan]]:
    """Draft spans grouped into sentences.

    The span splitter can break inside a sentence, for example after "U.S.";
    a span that starts in lowercase continues the sentence before it.
    """
    groups: list[list[DraftSpan]] = []
    for span in spans:
        text = span.text.strip()
        if not text:
            continue
        if groups and text[0].islower():
            groups[-1].append(span)
        else:
            groups.append([span])
    return groups


def _kept_sentence_groups(
    passed: VerificationPassResult,
) -> list[tuple[list[DraftSpan], bool]]:
    """Each sentence of the pass, and whether it publishes.

    A sentence publishes when every claim in every one of its spans was
    supported, unless the sentence before it is removed and it opens with a
    word that refers back, such as "She" (#219).
    """
    verdicts, claims_by_span = _pass_verdicts(passed)
    groups: list[tuple[list[DraftSpan], bool]] = []
    previous_removed = False
    for group in _sentence_groups(passed.spans):
        kept = all(
            _span_supported(span.span_id, claims_by_span, verdicts) for span in group
        ) and not (previous_removed and opens_with_reference(group[0].text))
        groups.append((group, kept))
        previous_removed = not kept
    return groups


def _orphaned_sentences(passed: VerificationPassResult) -> frozenset[str]:
    """Supported sentences left out because they refer back to a removed one."""
    verdicts, claims_by_span = _pass_verdicts(passed)
    return frozenset(
        span.text.strip()
        for group, kept in _kept_sentence_groups(passed)
        if not kept
        and all(_span_supported(span.span_id, claims_by_span, verdicts) for span in group)
        for span in group
    )


def _published_layout(
    passed: VerificationPassResult,
) -> tuple[str, list[tuple[DraftSpan, int]]] | None:
    """The text of the complete sentences the verifier supported, and where each span sits.

    A sentence publishes as `_kept_sentence_groups` decides. Kept sentences
    stay in order, and a paragraph break survives wherever the dropped text
    crossed one.
    """
    pieces: list[str] = []
    placed: list[tuple[DraftSpan, int]] = []
    cursor = 0
    paragraph_break = False
    for group, kept in _kept_sentence_groups(passed):
        if not kept:
            paragraph_break = paragraph_break or any(
                _PARAGRAPH_BREAK.search(span.text) for span in group
            )
            continue
        for position, span in enumerate(group):
            if pieces:
                separator = "\n\n" if paragraph_break and position == 0 else " "
                pieces.append(separator)
                cursor += len(separator)
            text = span.text.strip()
            placed.append((span, cursor))
            pieces.append(text)
            cursor += len(text)
        paragraph_break = bool(
            _PARAGRAPH_BREAK.search(group[-1].text[len(group[-1].text.rstrip()) :])
        )
    if not placed:
        return None
    return "".join(pieces), placed


def _passing_sentence_text(result: VerificationResult) -> str | None:
    """Keep the complete sentences the verifier supported, and drop the rest.

    A contract failure has no sentence verdicts to trust, so nothing is kept.
    """
    if not result.failed or not result.pass_results:
        return None
    passed = result.pass_results[-1]
    if passed.failed or not passed.spans or not passed.claims or not passed.assessments:
        return None
    layout = _published_layout(passed)
    return layout[0] if layout is not None else None


def _renumber_pass_ordinals(
    spans: tuple[DraftSpan, ...],
    claims: tuple[Claim, ...],
) -> tuple[tuple[DraftSpan, ...], tuple[Claim, ...]]:
    """Audit validation requires contiguous span and per-span claim ordinals."""
    if not spans or not isinstance(spans[0], DraftSpan):
        return spans, claims
    renumbered_spans = tuple(
        replace(span, ordinal=index) for index, span in enumerate(spans, start=1)
    )
    claims_by_span: dict[str, list[Claim]] = {}
    for claim in claims:
        claims_by_span.setdefault(claim.span_id, []).append(claim)
    renumbered_claims: list[Claim] = []
    for span in renumbered_spans:
        for claim_index, claim in enumerate(
            claims_by_span.get(span.span_id, ()), start=1
        ):
            renumbered_claims.append(replace(claim, ordinal=claim_index))
    return renumbered_spans, tuple(renumbered_claims)


def _source_sentence_catalog(
    source_cores: Mapping[str, str] | None,
) -> list[tuple[str, str]]:
    if not source_cores:
        return []
    catalog: list[tuple[str, str]] = []
    for segment_id, core in source_cores.items():
        for sentence in default_sentence_tokenizer(core):
            text = sentence.strip()
            if text:
                catalog.append((text, segment_id))
    return catalog


@dataclass(frozen=True)
class _Substitution:
    """A rejected draft sentence and one source sentence proposed in its place."""

    original: str
    original_verdict: ClaimVerdict
    replacement: str


def _numbered_substitution_draft(
    result: VerificationResult,
    source_cores: Mapping[str, str],
) -> tuple[str, tuple[_Substitution, ...]] | None:
    """The draft with each rejected numbered sentence swapped for source sentences.

    A supported sentence stays as written and a contradicted one stays dropped.
    Another rejected sentence that shares a number and a content word with
    source sentences is replaced by them. This is only a proposal: the new
    draft must pass verification before any of it publishes.
    """
    catalog = _source_sentence_catalog(source_cores)
    if not catalog or not result.failed or not result.pass_results:
        return None
    passed = result.pass_results[-1]
    if passed.failed or not passed.spans or not passed.claims or not passed.assessments:
        return None
    verdicts, claims_by_span = _pass_verdicts(passed)
    source_sentences = [text for text, _segment_id in catalog]
    pieces: list[str] = []
    substitutions: list[_Substitution] = []
    used: set[str] = set()
    for group in _sentence_groups(passed.spans):
        text = " ".join(span.text.strip() for span in group)
        if all(_span_supported(span.span_id, claims_by_span, verdicts) for span in group):
            pieces.append(text)
            used.add(text)
            continue
        span_verdicts = [
            verdicts.get(claim_id)
            for span in group
            for claim_id in claims_by_span.get(span.span_id, ())
        ]
        if not span_verdicts or any(
            verdict is None or verdict is ClaimVerdict.CONTRADICTED
            for verdict in span_verdicts
        ):
            continue
        worst = max(
            (
                verdict
                for verdict in span_verdicts
                if verdict is not None and verdict is not ClaimVerdict.SUPPORTED
            ),
            key=_VERDICT_SEVERITY.__getitem__,
        )
        for sentence in overlapping_numbered_source_sentences(text, source_sentences):
            if sentence in used:
                continue
            used.add(sentence)
            pieces.append(sentence)
            substitutions.append(_Substitution(text, worst, sentence))
    if not substitutions:
        return None
    return " ".join(pieces), tuple(substitutions)


def _substitution_record(
    substitution: _Substitution,
    reassessed: VerificationPassResult | None,
) -> AuditSubstitution:
    """What the verifier decided about one proposed source sentence."""
    verdict = "unverified"
    if reassessed is not None:
        verdicts, claims_by_span = _pass_verdicts(reassessed)
        covering = [
            span
            for span in reassessed.spans
            if span.text.strip()
            and (
                span.text.strip() in substitution.replacement
                or substitution.replacement in span.text
            )
        ]
        if covering and all(
            _span_supported(span.span_id, claims_by_span, verdicts) for span in covering
        ):
            verdict = ClaimVerdict.SUPPORTED.value
        elif covering:
            failing = [
                verdicts.get(claim_id)
                for span in covering
                for claim_id in claims_by_span.get(span.span_id, ())
                if verdicts.get(claim_id) is not ClaimVerdict.SUPPORTED
            ]
            if failing and None not in failing:
                verdict = max(failing, key=_VERDICT_SEVERITY.__getitem__).value
    return AuditSubstitution(
        original_text=substitution.original,
        original_verdict=substitution.original_verdict.value,
        replacement_text=substitution.replacement,
        replacement_verdict=verdict,
        action="replaced" if verdict == ClaimVerdict.SUPPORTED.value else "removed",
    )


def _reassessed_substitutions(
    result: VerificationResult,
    *,
    source_cores: Mapping[str, str],
    source_id: str,
    source_index: SourceLexicalIndex,
    runtime: VerificationRuntime,
    config: VerificationConfig,
    progress: VerificationProgress,
) -> tuple[VerificationResult | None, tuple[AuditSubstitution, ...]]:
    """Verify the draft with source sentences swapped in as one more pass.

    A replacement publishes only when the verifier supports it in that pass,
    and each proposal is recorded with both verdicts and its outcome. With no
    proposal, or when the pass cannot run, nothing is returned to publish.
    """
    proposal = _numbered_substitution_draft(result, source_cores)
    if proposal is None:
        return None, ()
    draft, substitutions = proposal
    pass_index = len(result.pass_results) + 1
    reassessed: VerificationPassResult | None = None
    if pass_index <= 99:
        progress.phase("Checking source sentences")
        reassessed = verify_draft_once(
            draft,
            source_id=source_id,
            source_index=source_index,
            runtime=runtime,
            config=config,
            pass_index=pass_index,
            terminalize_errors=True,
            progress=progress,
        )
    if reassessed is None or reassessed.failed:
        return None, tuple(_substitution_record(item, None) for item in substitutions)
    records = tuple(_substitution_record(item, reassessed) for item in substitutions)
    candidate = VerificationResult(
        text=draft,
        passes=(*result.passes, reassessed.assessments),
        selections=(*result.selections, reassessed.selections),
        repairs=result.repairs,
        generations=(*result.generations, *reassessed.generations),
        diagnostic_codes=(*result.diagnostic_codes, *reassessed.diagnostic_codes),
        exhausted=result.exhausted,
        failed=True,
        pass_results=(*result.pass_results, reassessed),
        phase_generations=(*result.phase_generations, *reassessed.phase_generations),
        warning_codes=result.warning_codes,
        limitation_codes=result.limitation_codes,
        failure_codes=result.failure_codes,
    )
    return candidate, records


def _subset_from_first_pass(
    result: VerificationResult,
    *,
    changed: bool = False,
) -> VerificationResult | None:
    """Publish the sentences the verifier supported in the last pass.

    Earlier passes stay in the result so their verdicts reach the audit.
    `changed` marks a candidate whose text already differs from the editorial
    draft, so it is a subset even when every sentence passed.
    """
    if not result.failed or not result.pass_results:
        return None
    passed = result.pass_results[-1]
    if passed.failed or not passed.spans or not passed.claims or not passed.assessments:
        return None
    layout = _published_layout(passed)
    if layout is None:
        return None
    reduced, placed = layout
    # Each kept span keeps the text the verifier checked; its range moves to
    # where that text sits in the published summary.
    kept_spans = tuple(
        replace(span, start=start, end=start + len(span.text.strip()))
        if isinstance(span, DraftSpan)
        else span
        for span, start in placed
    )
    kept_span_ids = {span.span_id for span in kept_spans}
    kept_claims = tuple(
        claim for claim in passed.claims if claim.span_id in kept_span_ids
    )
    kept_claim_ids = {claim.claim_id for claim in kept_claims}
    kept_assessments = tuple(
        assessment
        for assessment in passed.assessments
        if assessment.claim_id in kept_claim_ids
    )
    kept_bundles = tuple(
        bundle for bundle in passed.bundles if bundle.selection.claim_id in kept_claim_ids
    )
    kept_spans, kept_claims = _renumber_pass_ordinals(kept_spans, kept_claims)
    dropped_a_sentence = len(kept_spans) < len(
        tuple(span for span in passed.spans if span.text.strip())
    )
    subset_codes = (
        ("verified_sentence_subset",) if dropped_a_sentence or changed else ()
    )
    filtered_pass = VerificationPassResult(
        spans=kept_spans,
        claims=kept_claims,
        assessments=kept_assessments,
        selections=tuple(bundle.selection for bundle in kept_bundles),
        bundles=kept_bundles,
        generations=getattr(passed, "generations", ()),
        phase_generations=getattr(passed, "phase_generations", ()),
        diagnostic_codes=getattr(passed, "diagnostic_codes", ()),
        # Unfinished spans and claims are never kept, so each entry names work
        # this publication withheld; the audit keeps its id and reason.
        unresolved=getattr(passed, "unresolved", ()),
    )
    prior = tuple(result.pass_results[:-1])
    return VerificationResult(
        text=reduced,
        passes=(*(item.assessments for item in prior), kept_assessments),
        selections=(*(item.selections for item in prior), filtered_pass.selections),
        repairs=getattr(result, "repairs", ()),
        generations=getattr(result, "generations", ()),
        diagnostic_codes=(
            *getattr(result, "diagnostic_codes", ()),
            *subset_codes,
        ),
        exhausted=getattr(result, "exhausted", False),
        failed=False,
        pass_results=(*prior, filtered_pass),
        phase_generations=getattr(result, "phase_generations", ()),
        warning_codes=(
            *getattr(result, "warning_codes", ()),
            *subset_codes,
        ),
    )


def _ordered_source_cores(
    source_cores: Mapping[str, str] | None,
    segments: Sequence[SourceSegment],
) -> dict[str, str]:
    """Document cores in segment order, used when a numbered paraphrase is rejected."""
    if not source_cores:
        return {}
    ordered: dict[str, str] = {}
    for segment in sorted(segments, key=lambda item: item.order):
        core = source_cores.get(segment.segment_id, "")
        if core.strip():
            ordered[segment.segment_id] = core
    return ordered


def _compression_source_text(
    root: SummaryNode,
    *,
    target_words: int,
    source_cores: Mapping[str, str],
    segments: Sequence[SourceSegment],
) -> str | None:
    """Return text to compress before editorial, or None when no pass is needed."""
    summary_words = word_count(root.summary)
    if _in_band(summary_words, target_words):
        return None
    if _above_ceiling(summary_words, target_words):
        return root.summary
    if _under_floor(summary_words, target_words):
        ordered = sorted(segments, key=lambda segment: segment.order)
        parts = [
            source_cores[segment.segment_id]
            for segment in ordered
            if segment.segment_id in source_cores
        ]
        if not parts:
            return None
        return "\n\n".join(parts)
    return None


def _prepare_root_for_editorial(
    root: SummaryNode,
    provider: ModelProvider,
    *,
    source_id: str,
    model: str,
    timeout_seconds: float,
    target_words: int,
    source_cores: Mapping[str, str],
    segments: Sequence[SourceSegment],
    strict_numbers: bool = False,
    strict_names: bool = False,
    limits: RequestLimits | None = None,
    reserve_work: Callable[[tuple[str, ...]], None] | None = None,
    work_prefix: str = "",
) -> tuple[SummaryNode, tuple[GenerationResult, ...], tuple[str, ...]]:
    """Compress the root, or the whole source when the root is under the band's floor.

    Returns the record the editorial is written from, every compression
    request's result, and warning codes. A compressor can stop shortening the
    whole source far above the target. When the result ends further from the
    target than the root it replaces, the root is kept and the warning
    `source_compression_stalled` says so.
    """
    source_text = _compression_source_text(
        root,
        target_words=target_words,
        source_cores=source_cores,
        segments=segments,
    )
    if source_text is None:
        return root, (), ()
    coordinator = getattr(provider, "cache_coordinator", None)
    if coordinator is not None and not isinstance(coordinator, CacheCoordinator):
        raise TypeError("cache_coordinator must be a CacheCoordinator")
    compressed = compress_to_target(
        source_text,
        provider,
        source_id=source_id,
        model=model,
        timeout_seconds=timeout_seconds,
        target_words=target_words,
        coordinator=coordinator,
        strict_numbers=strict_numbers,
        strict_names=strict_names,
        limits=limits,
        reserve_work=reserve_work,
        work_prefix=work_prefix,
        owned_ids=owned_segment_ids(root),
        # Compressing the whole source only helps if it ends closer to the
        # target than the root under the floor, so under 2 x target - root.
        abandon_above=(
            2 * target_words - word_count(root.summary) if source_text != root.summary else None
        ),
    )
    if source_text != root.summary:
        root_distance = abs(word_count(root.summary) - target_words)
        if abs(word_count(compressed.text) - target_words) >= root_distance:
            return root, compressed.generations, ("source_compression_stalled",)
    return root.model_copy(update={"summary": compressed.text}), compressed.generations, ()


def _verified_content_unit_draft(
    root: SummaryNode,
    *,
    source_id: str,
    source_index: SourceLexicalIndex,
    runtime: VerificationRuntime,
    config: VerificationConfig,
    target_words: int,
    progress: VerificationProgress | None = None,
) -> tuple[str, tuple[GenerationResult, ...]]:
    """Select independently supported root assertions up to target words.

    Every root content unit is a candidate, in order, until the selection
    reaches `target_words`, so later units can fill the target when early
    ones fail. Each unit is examined once and costs at most three single
    verification passes: the unit alone, its supported-sentence reduction
    when only part of it passes, and the assembled draft with it added.
    Verification work is therefore at most 3 x len(root.content_units)
    passes, each over at most target_words plus one unit of text, and the
    root's content units are themselves bounded by its merge's output budget.
    This keeps the cost linear in the root rather than growing without limit
    while still never publishing a unit that failed.
    """
    selected: list[str] = []
    selected_words = 0
    generations: list[GenerationResult] = []

    def _verify(text: str) -> VerificationPassResult:
        result = verify_draft_once(
            text,
            source_id=source_id,
            source_index=source_index,
            runtime=runtime,
            config=config,
            pass_index=1,
            terminalize_errors=True,
            progress=progress,
        )
        generations.extend(result.generations)
        return result

    for unit in root.content_units:
        if unit.uncertain:
            continue
        result = _verify(unit.text)
        if result.failed:
            continue
        candidate = _supported_fragment_text(result, unit.text)
        if candidate is None:
            continue
        candidate_words = len(candidate.split())
        if selected_words + candidate_words > target_words:
            continue
        if candidate != unit.text.strip() and not _all_claims_supported(_verify(candidate)):
            continue
        if selected and not _assembled_addition_supported(
            _verify(" ".join((*selected, candidate))),
            selected,
        ):
            continue
        selected.append(candidate)
        selected_words += candidate_words
        if selected_words >= target_words:
            break
    return " ".join(selected), tuple(generations)


@dataclass(frozen=True)
class _EvidencePassages:
    """The verifier's source passages and where each lies in the document."""

    ids: tuple[str, ...]
    texts: Mapping[str, str]
    starts: Mapping[str, int]
    segments: tuple[SourceSegment, ...]
    parents: Mapping[str, str]


def _passage_start(segment: SourceSegment, text: str) -> int | None:
    """Locate a source-core or context passage of `segment` in the document."""
    core = segment.text[
        segment.core_start - segment.context_start : segment.core_end - segment.context_start
    ]
    if text == core:
        return segment.core_start
    if text == segment.text:
        return segment.context_start
    return None


def _fitting_ranges(
    text: str,
    *,
    source_id: str,
    counter: TokenCounter,
    max_tokens: int,
    fits: Callable[[str], bool],
) -> list[tuple[int, int, BoundaryKind]]:
    """Cover `text` with contiguous ranges whose serialized passages fit."""
    ranges: list[tuple[int, int, BoundaryKind]] = []
    for piece in segment_document(
        SourceDocument(text=text, source_id=source_id),
        counter,
        SegmentationConfig(max_tokens=max_tokens),
    ):
        start, end = piece.core_start, piece.core_end
        # JSON escaping can outgrow the raw token budget, so only a piece that
        # still does not fit is split again, with half the budget, down to
        # the minimum passage size.
        if fits(text[start:end]) or max_tokens // 2 < _MIN_PASSAGE_TOKENS:
            ranges.append((start, end, piece.boundary_kind))
            continue
        ranges.extend(
            (start + inner_start, start + inner_end, kind)
            for inner_start, inner_end, kind in _fitting_ranges(
                text[start:end],
                source_id=source_id,
                counter=counter,
                max_tokens=max_tokens // 2,
                fits=fits,
            )
        )
    return ranges


def _evidence_passages(
    *,
    root: SummaryNode,
    segments: Sequence[SourceSegment],
    source_cores: Mapping[str, str],
    counter: TokenCounter,
    config: VerificationConfig,
) -> _EvidencePassages:
    """Resolve the root's source passages, splitting any too large to cite.

    A claim's evidence bundle holds whole passages up to
    `config.evidence_tokens`, so a source core larger than that could never
    be selected. Such a core is split, like any document, into consecutive
    passages of about half the evidence budget (at least two fit a bundle),
    numbered after the last leaf segment (`S000087`, ... after `S000086`;
    `S000001`, ... for the direct strategy's `D000001`) and recorded with
    their parent segment and document offsets. Splitting only partitions
    text that was already evidence, so each bundle stays within the budget
    and the passage count stays proportional to the source length.
    """

    def fits(passage_id: str, text: str) -> bool:
        passage = serialize_source_passage(SourcePassage(passage_id, text))
        return counter.count(passage) <= config.evidence_tokens

    by_id = {segment.segment_id: segment for segment in segments}
    split_tokens = config.evidence_tokens // 2
    ids: list[str] = []
    texts: dict[str, str] = {}
    starts: dict[str, int] = {}
    passage_segments: list[SourceSegment] = []
    parents: dict[str, str] = {}
    next_order = max((segment.order for segment in segments), default=-1) + 1
    next_number = 1 + max(
        (
            int(segment.segment_id[1:])
            for segment in segments
            if segment.segment_id.startswith("S") and segment.segment_id[1:].isdigit()
        ),
        default=0,
    )
    for segment_id in dict.fromkeys(root.provenance):
        try:
            text = source_cores[segment_id]
        except KeyError as error:
            raise ValueError(f"source text is missing for segment {segment_id}") from error
        segment = by_id.get(segment_id)
        start = _passage_start(segment, text) if segment is not None else None
        if (
            segment is None
            or start is None
            or split_tokens < _MIN_PASSAGE_TOKENS
            or fits(segment_id, text)
        ):
            ids.append(segment_id)
            texts[segment_id] = text
            if start is not None:
                starts[segment_id] = start
            continue
        pieces = _fitting_ranges(
            text,
            source_id=segment.source_id,
            counter=counter,
            max_tokens=split_tokens,
            fits=partial(fits, f"S{next_number:06d}"),
        )
        for piece_start, piece_end, kind in pieces:
            passage_id = f"S{next_number:06d}"
            next_number += 1
            passage_text = text[piece_start:piece_end]
            token_count = counter.count(passage_text)
            passage_segments.append(
                SourceSegment(
                    segment_id=passage_id,
                    source_id=segment.source_id,
                    order=next_order,
                    text=passage_text,
                    core_start=start + piece_start,
                    core_end=start + piece_end,
                    context_start=start + piece_start,
                    context_end=start + piece_end,
                    core_token_count=token_count,
                    token_count=token_count,
                    leading_overlap_tokens=0,
                    trailing_overlap_tokens=0,
                    boundary_kind=kind,
                )
            )
            next_order += 1
            ids.append(passage_id)
            texts[passage_id] = passage_text
            starts[passage_id] = start + piece_start
            parents[passage_id] = segment_id
    return _EvidencePassages(
        ids=tuple(ids),
        texts=texts,
        starts=starts,
        segments=tuple(passage_segments),
        parents=parents,
    )


def _shorten(text: str, limit: int) -> str:
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= limit else f"{collapsed[: limit - 1]}…"


def _sentence_failure(
    claims: Sequence[Claim],
    verdicts: Mapping[str, ClaimVerdict],
    assessments: Mapping[str, ClaimAssessment] | None = None,
) -> tuple[str, str] | None:
    """Return the verdict and reason that remove a sentence, or None if it passes.

    When the verifier supported the sentence and only the overlap floor
    lowered it, the reason names the words its cited source sentences leave
    unstated, not a claim the verifier found supported (#219).
    """
    failing = [
        (claim, verdicts.get(claim.claim_id))
        for claim in claims
        if verdicts.get(claim.claim_id) is not ClaimVerdict.SUPPORTED
    ]
    if not claims or any(verdict is None for _, verdict in failing):
        return "unverified", _UNVERIFIED_REASON
    if not failing:
        return None
    worst = max(
        (verdict for _, verdict in failing if verdict is not None),
        key=_VERDICT_SEVERITY.__getitem__,
    )
    anchor = next(
        (
            claim.anchor
            for claim, verdict in failing
            if verdict is worst and not claim.is_fallback
        ),
        None,
    )
    whole, part = _REMOVAL_REASONS[worst]
    reason = whole if anchor is None else part.format(anchor=_shorten(anchor, 80))
    floored = [
        assessments[claim.claim_id]
        for claim, verdict in failing
        if verdict is worst and assessments is not None and claim.claim_id in assessments
    ]
    if (
        worst is ClaimVerdict.INSUFFICIENTLY_SUPPORTED
        and floored
        and len(floored) == sum(1 for _, verdict in failing if verdict is worst)
        and all(
            "evidence_overlap_below_floor" in assessment.downgrades
            and assessment.unstated_text
            for assessment in floored
        )
    ):
        reason = _UNSTATED_REASON.format(
            words=_shorten(floored[0].unstated_text or "", 80)
        )
    return worst.value, reason


def _removed_claims(
    claims: Sequence[Claim],
    assessments: Mapping[str, ClaimAssessment],
    selections: Mapping[str, EvidenceSelection],
) -> tuple[AuditRemovedClaim, ...]:
    """Why each assessed claim of a failing sentence has the verdict it has."""
    records: list[AuditRemovedClaim] = []
    for claim in claims:
        assessment = assessments.get(claim.claim_id)
        selection = selections.get(claim.claim_id)
        if assessment is None or selection is None:
            continue
        records.append(
            AuditRemovedClaim(
                claim_id=claim.claim_id,
                verdict=assessment.verdict.value,
                verifier_verdicts=tuple(
                    verdict.value for verdict in assessment.verifier_verdicts
                ),
                downgrades=assessment.downgrades,
                evidence_ids=selection.selected_ids,
                retrieval_complete=selection.retrieval_complete,
            )
        )
    return tuple(records)


class _SentenceLedger:
    """Every sentence verification saw, with the latest reason it failed."""

    def __init__(self) -> None:
        self._seen: dict[str, None] = {}
        self._failed: dict[str, tuple[str, str, tuple[AuditRemovedClaim, ...]]] = {}
        # A repaired sentence's text, mapped to the sentence that replaced it
        # in the next pass's draft.
        self._rewrites: dict[str, str] = {}

    def record(self, result: VerificationResult) -> None:
        # A later pass differs from the one before only by its repairs. A
        # changed run pairs its sentences only when certain: every original in
        # it carries a non-removal repair record, so each produced at least one
        # sentence, and the run kept its length, so each produced exactly one.
        # A replacement must also be new text, not a sentence the earlier pass
        # already held. Anything else stays removed.
        rewritten_spans = {
            (event.span_id, event.original_hash)
            for event in (*result.repairs, *result.rejected_repairs)
            if event.action is not RepairAction.REMOVE
        }
        for before, after in zip(result.pass_results, result.pass_results[1:]):
            old = [span.text.strip() for span in before.spans]
            new = [span.text.strip() for span in after.spans]
            matcher = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag != "replace" or i2 - i1 != j2 - j1:
                    continue
                if any(
                    (span.span_id, span.content_hash) not in rewritten_spans
                    for span in before.spans[i1:i2]
                ):
                    continue
                for offset, i in enumerate(range(i1, i2)):
                    original, replacement = old[i], new[j1 + offset]
                    if original and replacement and replacement not in old:
                        # The first pairing stands: a later subset of the same
                        # passes only drops sentences.
                        self._rewrites.setdefault(original, replacement)
        for passed in result.pass_results:
            assessments = {
                assessment.claim_id: assessment for assessment in passed.assessments
            }
            verdicts = {
                claim_id: assessment.verdict for claim_id, assessment in assessments.items()
            }
            selections = {selection.claim_id: selection for selection in passed.selections}
            claims_by_span: dict[str, list[Claim]] = {}
            for claim in passed.claims:
                claims_by_span.setdefault(claim.span_id, []).append(claim)
            for span in passed.spans:
                text = span.text.strip()
                if not text:
                    continue
                self._seen.setdefault(text, None)
                if passed.failed:
                    continue
                span_claims = claims_by_span.get(span.span_id, ())
                failure = _sentence_failure(span_claims, verdicts, assessments)
                if failure is not None:
                    self._failed[text] = (
                        *failure,
                        _removed_claims(span_claims, assessments, selections),
                    )

    def seen(self) -> frozenset[str]:
        return frozenset(self._seen)

    def removed(
        self,
        published: Collection[str],
        *,
        abandoned: Collection[str] = (),
        orphaned: Collection[str] = (),
    ) -> tuple[AuditRemovedSentence, ...]:
        """Sentences left out of `published`, in the order they were first seen.

        A sentence counts once it failed a check, when it belonged to an
        abandoned draft, or when it was `orphaned`: supported, but left out
        because it refers back to a removed sentence. The latest failing
        verdict wins.
        """
        removed: list[AuditRemovedSentence] = []
        for text in self._seen:
            if text in published or self._rewrite_published(text, published):
                continue
            failure = self._failed.get(text)
            if failure is None and text in orphaned:
                failure = ("orphaned_reference", _ORPHANED_REASON, ())
            if failure is None:
                if text not in abandoned:
                    continue
                failure = ("unverified", _UNVERIFIED_REASON, ())
            verdict, reason, claims = failure
            removed.append(
                AuditRemovedSentence(text=text, verdict=verdict, reason=reason, claims=claims)
            )
        return tuple(removed)

    def forget_rewrites(self, texts: Iterable[str]) -> None:
        for text in texts:
            self._rewrites.pop(text.strip(), None)

    def _endpoint(self, text: str) -> str:
        # With several repair passes a sentence can be rewritten more than
        # once. Follow the chain to the last rewrite.
        seen = {text}
        while (following := self._rewrites.get(text)) is not None and following not in seen:
            seen.add(following)
            text = following
        return text

    def _rewrite_published(self, text: str, published: Collection[str]) -> bool:
        endpoint = self._endpoint(text)
        return endpoint != text and endpoint in published

    def rewritten(self, published: Collection[str]) -> tuple[AuditRewrittenSentence, ...]:
        """Failed sentences whose repair rewrite was verified and published, in order.

        A sentence repaired more than once is reported once, from its first
        text to the rewrite that published. The rewrites in between are not
        originals and are not reported.
        """
        intermediate = set(self._rewrites.values())
        rewritten: list[AuditRewrittenSentence] = []
        for text in self._seen:
            failure = self._failed.get(text)
            if (
                text in published
                or text in intermediate
                or failure is None
                or not self._rewrite_published(text, published)
            ):
                continue
            rewritten.append(
                AuditRewrittenSentence(
                    original_text=text,
                    original_verdict=failure[0],
                    replacement_text=self._endpoint(text),
                )
            )
        return tuple(rewritten)


def _unresolved_reason(code: str) -> str:
    if code in _UNRESOLVED_REASONS:
        key = code
    elif code.endswith("_capacity_failed"):
        key = "capacity"
    elif code.endswith("_provider_failed"):
        key = "provider"
    else:
        key = "unusable"
    return _UNRESOLVED_PREFIX + _UNRESOLVED_REASONS[key]


def _unresolved_sentences(
    result: VerificationResult,
    removed: Collection[AuditRemovedSentence],
    published: Collection[str],
) -> tuple[AuditUnresolvedSentence, ...]:
    """The checked draft's sentences whose verification did not finish, in draft order.

    When the last pass failed, none of its sentences finished, and each takes
    the failure code that ended the pass. Otherwise a sentence is unresolved
    when its span, or one of its claims, is the pass's unresolved work. A
    sentence that was published, or removed with a verdict from a check that
    did finish, is not unresolved.
    """
    if not result.pass_results:
        return ()
    last = result.pass_results[-1]
    if last.failed:
        code = last.diagnostic_codes[0] if last.diagnostic_codes else "verification_incomplete"
        codes = {span.span_id: code for span in last.spans}
    else:
        reasons = {work.item_id: work.reason for work in getattr(last, "unresolved", ())}
        codes = {
            span.span_id: reasons[span.span_id] for span in last.spans if span.span_id in reasons
        }
        for claim in last.claims:
            if claim.claim_id in reasons:
                codes.setdefault(claim.span_id, reasons[claim.claim_id])
    # Removed sentences hold redacted text, so they are compared redacted.
    checked = {item.text for item in removed if item.verdict != "unverified"}
    records: dict[str, AuditUnresolvedSentence] = {}
    for span in last.spans:
        text = span.text.strip()
        code = codes.get(span.span_id)
        if code is None or not text or text in published:
            continue
        redacted = redact_text(text)
        if redacted in checked or redacted in records:
            continue
        records[redacted] = AuditUnresolvedSentence(
            text=text, code=code, reason=_unresolved_reason(code)
        )
    return tuple(records.values())


def _published_sentences(
    text: str,
    verification: VerificationResult | None,
    *,
    passages: _EvidencePassages | None,
) -> tuple[AuditPublishedSentence, ...]:
    """Map every published sentence to its verdict and supporting quotations.

    With verification the sentences are the final pass's spans over exactly
    this text; a sentence with a claim that did not pass is refused, so no
    unsupported sentence can be recorded as published.
    """
    if verification is None:
        spans = split_draft_spans(text, pass_index=1)
        claims_by_span: dict[str, list[Claim]] = {}
        assessments: dict[str, ClaimAssessment] = {}
    else:
        final = verification.pass_results[-1] if verification.pass_results else None
        if final is None or final.failed or verification.text != text:
            raise FinalizationVerificationError(
                "the published text lacks its final verification pass"
            )
        spans = final.spans
        claims_by_span = {}
        for claim in final.claims:
            claims_by_span.setdefault(claim.span_id, []).append(claim)
        assessments = {assessment.claim_id: assessment for assessment in final.assessments}
    sentences: list[AuditPublishedSentence] = []
    for span in spans:
        stripped = span.text.strip()
        if not stripped:
            continue
        start = span.start + len(span.text) - len(span.text.lstrip())
        evidence: dict[tuple[str, str], AuditSentenceEvidence] = {}
        verdict = "unchecked"
        if verification is not None:
            claims = claims_by_span.get(span.span_id, [])
            if not claims or any(claim.claim_id not in assessments for claim in claims):
                raise FinalizationVerificationError("a published sentence lacks support")
            verdicts = {assessments[claim.claim_id].verdict for claim in claims}
            if not verdicts <= _PUBLISHABLE_VERDICTS:
                raise FinalizationVerificationError("a published sentence lacks support")
            verdict = (
                "supported"
                if verdicts == {ClaimVerdict.SUPPORTED}
                else "not_meaningfully_verifiable"
            )
            for claim in claims:
                assessment = assessments[claim.claim_id]
                if assessment.verdict is not ClaimVerdict.SUPPORTED:
                    continue
                for finding in assessment.findings:
                    if finding.verdict is not ClaimVerdict.SUPPORTED:
                        continue
                    for segment_id, quote in zip(
                        finding.evidence_ids, finding.exact_quotes, strict=True
                    ):
                        if quote.startswith(REDACTED_QUOTE_PREFIX):
                            raise FinalizationVerificationError(
                                "a published sentence cites redacted evidence"
                            )
                        if (segment_id, quote) not in evidence:
                            evidence[(segment_id, quote)] = _sentence_evidence(
                                segment_id, quote, passages
                            )
        sentences.append(
            AuditPublishedSentence(
                index=len(sentences),
                paragraph=len(_PARAGRAPH_BREAK.findall(text, 0, start)),
                start=start,
                end=start + len(stripped),
                text=stripped,
                verdict=verdict,
                evidence=tuple(evidence.values()),
            )
        )
    return tuple(sentences)


def _sentence_evidence(
    segment_id: str, quote: str, passages: _EvidencePassages | None
) -> AuditSentenceEvidence:
    """Locate a verifier quotation in the canonical document when possible."""
    start = passages.starts.get(segment_id) if passages is not None else None
    offset = (
        passages.texts[segment_id].find(quote)
        if passages is not None and start is not None
        else -1
    )
    if start is None or offset < 0:
        return AuditSentenceEvidence(segment_id=segment_id, quote=quote)
    return AuditSentenceEvidence(
        segment_id=segment_id,
        quote=quote,
        start=start + offset,
        end=start + offset + len(quote),
    )


class PublicationError(RuntimeError):
    """A final output pair is absent, incomplete, or does not match its witness."""


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _path_key(summary_path: Path, audit_path: Path) -> tuple[str, str]:
    summary_key = str(summary_path.resolve(strict=False))
    audit_key = str(audit_path.resolve(strict=False))
    return (
        (summary_key, audit_key)
        if summary_key <= audit_key
        else (audit_key, summary_key)
    )


@contextmanager
def _publication_lock(summary_path: Path, audit_path: Path) -> Iterator[None]:
    key = _path_key(summary_path, audit_path)
    with _PUBLICATION_LOCKS_GUARD:
        lock = _PUBLICATION_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PUBLICATION_LOCKS[key] = lock
    with lock:
        yield


def _read_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


def _matches(path: Path, digest: str) -> bool:
    payload = _read_bytes(path)
    return payload is not None and _sha256(payload) == digest


def publish_final_output(
    result: FinalizationResult,
    *,
    summary_path: Path,
    audit_path: Path,
    session: CheckpointSession,
    atomic_replace: Callable[[Path, bytes], None] = _atomic_replace,
) -> None:
    """Publish a reliable audit before using the summary as its witness."""
    if summary_path.resolve(strict=False) == audit_path.resolve(strict=False):
        raise PublicationError("summary_path and audit_path must differ")
    if (
        result.audit is None
        or result.audit.schema_version not in {"audit/3", "audit/4"}
        or (
            result.audit.schema_version == "audit/4"
            and result.audit.reliability is None
        )
    ):
        raise PublicationError("reliable publication requires a validated reliable audit")
    audit_payload = serialize_audit(result.audit)
    summary_payload = result.text.encode("utf-8")
    audit_digest = _sha256(audit_payload)
    summary_digest = _sha256(summary_payload)
    with _publication_lock(summary_path, audit_path):
        manifest = session.manifest
        expected = (manifest.audit_sha256, manifest.summary_sha256)
        files_match = _matches(audit_path, audit_digest) and _matches(
            summary_path, summary_digest
        )
        if (
            expected == (audit_digest, summary_digest)
            and manifest.publication is PublicationState.COMPLETE
            and files_match
        ):
            return
        if (
            expected == (audit_digest, summary_digest)
            and manifest.publication is PublicationState.AUDIT_STAGED
            and files_match
        ):
            session.complete_publication()
            return

        atomic_replace(audit_path, audit_payload)
        session.stage_publication(
            audit_sha256=audit_digest, summary_sha256=summary_digest
        )
        atomic_replace(summary_path, summary_payload)
        session.complete_publication()


def read_published_summary(
    summary_path: Path, audit_path: Path, manifest: RunManifest
) -> str:
    """Read a final summary only when the manifest witnesses both exact files."""
    with _publication_lock(summary_path, audit_path):
        audit_payload = _read_bytes(audit_path)
        summary_payload = _read_bytes(summary_path)
        if (
            manifest.publication is not PublicationState.COMPLETE
            or manifest.audit_sha256 is None
            or manifest.summary_sha256 is None
            or audit_payload is None
            or summary_payload is None
            or _sha256(audit_payload) != manifest.audit_sha256
            or _sha256(summary_payload) != manifest.summary_sha256
        ):
            raise PublicationError("final output publication is incomplete")
        try:
            return summary_payload.decode("utf-8")
        except UnicodeDecodeError as error:
            raise PublicationError("final summary is unreadable") from error


def _verification_runtime(
    *,
    provider: ModelProvider,
    counter: TokenCounter | None,
    model: str,
    timeout_seconds: float,
    context_window_tokens: int | None,
    injected: VerificationRuntime | None,
) -> VerificationRuntime:
    """Resolve the default dependencies or use an injected complete runtime."""
    if injected is None:
        if counter is None or context_window_tokens is None:
            raise ValueError(
                "enabled verification requires a counter and context window"
            )
        runtime = VerificationRuntime(
            provider=provider,
            counter=counter,
            model=model,
            timeout_seconds=timeout_seconds,
            context_window_tokens=context_window_tokens,
        )
    else:
        runtime = injected
    return runtime


def _build_audit(
    *,
    audit_path: Path | None,
    source_id: str,
    strategy: str,
    model: str,
    audit_configuration: Mapping[str, object] | None,
    segments: Sequence[SourceSegment],
    segment_parents: Mapping[str, str],
    nodes: Sequence[TreeNode],
    root_node_id: str,
    citations: Sequence[Citation],
    generations: Sequence[GenerationResult],
    warnings: Sequence[str],
    failures: Sequence[str],
    verification: VerificationResult | None,
    verification_enabled: bool,
    publication: AuditPublication | None,
    reliability_resume: Mapping[str, object] | None = None,
    reliability_tracker: ReliabilityTracker | None = None,
    materialize: bool,
) -> AuditArtifact | None:
    if audit_path is None:
        return None
    snapshot = reliability_tracker.snapshot() if reliability_tracker else None
    if snapshot is not None:
        reliability_resume = {
            "resumed": snapshot.resumed,
            "reused_count": snapshot.reused_count,
            "recomputed_count": snapshot.recomputed_count,
        }
    artifact = build_audit_artifact(
        source_id=source_id,
        strategy=strategy,
        model=model,
        configuration=audit_configuration or {},
        segments=segments,
        segment_parents=segment_parents,
        nodes=nodes,
        root_node_id=root_node_id,
        citations=citations,
        generations=generations,
        warnings=warnings,
        failures=failures,
        verification=verification,
        verification_enabled=verification_enabled,
        publication=publication,
        reliability_resume=reliability_resume,
        reliability_cache=snapshot.cache if snapshot is not None else None,
        reliability_attempts=snapshot.attempts if snapshot is not None else None,
    )
    if materialize:
        write_audit(audit_path, artifact)
    return artifact


def _sentence_count(text: str) -> int:
    """The sentences of `text`, split as the audit's published sentences are."""
    if not text.strip():
        return 0
    return sum(1 for span in split_draft_spans(text, pass_index=1) if span.text.strip())


def _preservation(
    *,
    draft_sentences: int,
    draft_words: int,
    published_sentences: int,
    published_words: int,
    removed: Sequence[AuditRemovedSentence],
    unresolved: Sequence[AuditUnresolvedSentence] | None = None,
    rewritten: Sequence[AuditRewrittenSentence] = (),
) -> AuditPreservation:
    """What verification kept of a draft, counted with the pipeline's `word_count`.

    Draft words are those of the draft as it entered the first verification
    pass; repairs rewrite sentences, so they need not equal published plus
    removed words. `unresolved` is None where the record lists no unresolved
    sentences.
    """
    return AuditPreservation(
        draft_sentences=draft_sentences,
        draft_words=draft_words,
        published_sentences=published_sentences,
        published_words=published_words,
        removed_sentences=len(removed),
        removed_words=sum(word_count(item.text) for item in removed),
        removed_by_verdict=removed_verdict_totals(removed),
        rewritten_sentences=len(rewritten) or None,
        unresolved_sentences=len(unresolved) if unresolved else None,
        unresolved_words=(
            sum(word_count(item.text) for item in unresolved) if unresolved else None
        ),
    )


def _assembled_preservation(
    publications: Sequence[SectionPublication], sentences: int
) -> AuditPreservation | None:
    """The sum of the sections' records, or None when no section's draft was verified."""
    records = [item.preservation for item in publications if item.preservation is not None]
    if not records:
        return None
    unresolved = any(item.unresolved_sentences for item in records)
    return AuditPreservation(
        draft_sentences=sum(item.draft_sentences for item in records),
        draft_words=sum(item.draft_words for item in records),
        published_sentences=sentences,
        published_words=sum(item.published_words for item in records),
        removed_sentences=sum(item.removed_sentences for item in records),
        removed_words=sum(item.removed_words for item in records),
        removed_by_verdict=_summed_verdicts(records),
        rewritten_sentences=sum(item.rewritten_sentences or 0 for item in records) or None,
        unresolved_sentences=(
            sum(item.unresolved_sentences or 0 for item in records) if unresolved else None
        ),
        unresolved_words=(
            sum(item.unresolved_words or 0 for item in records) if unresolved else None
        ),
    )


def _summed_verdicts(records: Sequence[AuditPreservation]) -> tuple[AuditRemovedVerdictTotal, ...]:
    sentences: dict[str, int] = {}
    words: dict[str, int] = {}
    for record in records:
        for item in record.removed_by_verdict:
            sentences[item.verdict] = sentences.get(item.verdict, 0) + item.sentences
            words[item.verdict] = words.get(item.verdict, 0) + item.words
    return tuple(
        AuditRemovedVerdictTotal(verdict=verdict, sentences=sentences[verdict], words=words[verdict])
        for verdict in REMOVED_VERDICTS
        if verdict in sentences
    )


@dataclass(frozen=True)
class _VerifiedPublication:
    kind: PublicationKind
    result: VerificationResult
    removed: tuple[AuditRemovedSentence, ...]
    generations: tuple[GenerationResult, ...]
    substitutions: tuple[AuditSubstitution, ...] = ()
    # Failed sentences published in their repaired wording; never in `removed`.
    rewritten: tuple[AuditRewrittenSentence, ...] = ()
    # The draft as it entered the first verification pass, with a cut-off last
    # sentence (removed before verification) still counted.
    draft_sentences: int = 0
    draft_words: int = 0
    # Sentences of the checked draft whose verification did not finish. When
    # the last pass itself finished, the ledger also lists them in `removed`
    # as `unverified`; a section moves them out of its removed sentences.
    unresolved: tuple[AuditUnresolvedSentence, ...] = ()

    @property
    def detail(self) -> str:
        """The VERIFYING stage's closing description."""
        if self.kind != "verified_subset":
            return _COMPLETED_DETAIL[self.kind]
        unchecked_texts = {item.text for item in self.unresolved}
        unfinished = sum(1 for item in self.removed if item.verdict == "unfinished")
        orphaned = sum(1 for item in self.removed if item.verdict == "orphaned_reference")
        count = sum(
            1
            for item in self.removed
            if item.verdict not in {"unfinished", "orphaned_reference"}
            and item.text not in unchecked_texts
        )
        parts = [f"{count} unsupported sentence{'' if count == 1 else 's'}"] if count else []
        if orphaned:
            parts.append(
                f"{orphaned} sentence{'' if orphaned == 1 else 's'} that referred back to one"
            )
        if self.unresolved:
            unchecked = len(self.unresolved)
            parts.append(f"{unchecked} unchecked sentence{'' if unchecked == 1 else 's'}")
        if unfinished:
            parts.append("1 unfinished sentence")
        return f"Removed {' and '.join(parts)}"


def _verify_publication(
    draft: str,
    root: SummaryNode,
    *,
    source_id: str,
    source_index: SourceLexicalIndex,
    runtime: VerificationRuntime,
    config: VerificationConfig,
    coordinator: CacheCoordinator | None,
    target_words: int,
    progress: VerificationProgress,
    source_cores: Mapping[str, str] | None = None,
    segments: Sequence[SourceSegment] = (),
    unfinished: str | None = None,
    work_id: str = "V01",
) -> _VerifiedPublication:
    """Verify the editorial draft once, else publish its passing sentences.

    With `strict_numbers` on, a rejected numbered sentence may be swapped for
    its source sentence, but only a verification pass over the new draft can
    publish the swap. `unfinished` is the editorial's cut-off last sentence,
    already removed from `draft`; it is recorded as removed.
    """
    ledger = _SentenceLedger()
    orphaned: frozenset[str] = frozenset()
    progress.phase("Checking the editorial draft")
    result = verify_and_repair(
        draft,
        source_id=source_id,
        source_index=source_index,
        runtime=runtime,
        config=config,
        coordinator=coordinator,
        progress=progress,
        work_id=work_id,
    )
    ledger.record(result)
    kind: PublicationKind = "editorial"
    generations: tuple[GenerationResult, ...] = ()
    substitutions: tuple[AuditSubstitution, ...] = ()
    checked: VerificationResult | None = None
    if result.failed:
        progress.phase("Removing unsupported sentences")
        subset: VerificationResult | None = None
        swapped_draft_checked = False
        ordered_cores = _ordered_source_cores(source_cores, segments)
        if config.strict_numbers and ordered_cores:
            candidate, substitutions = _reassessed_substitutions(
                result,
                source_cores=ordered_cores,
                source_id=source_id,
                source_index=source_index,
                runtime=runtime,
                config=config,
                progress=progress,
            )
            if candidate is not None:
                # The swapped draft was checked, so only that newest check may
                # publish; earlier verdicts on its sentences no longer count.
                ledger.record(candidate)
                result = candidate
                subset = _subset_from_first_pass(candidate, changed=True)
                swapped_draft_checked = True
        if subset is None and not swapped_draft_checked:
            subset = _subset_from_first_pass(result)
        # The subset drops unfinished spans from its last pass, so they are
        # read from the check it was taken from.
        checked = result
        if subset is not None:
            if result.pass_results and not result.pass_results[-1].failed:
                orphaned = _orphaned_sentences(result.pass_results[-1])
            result = subset
            if "verified_sentence_subset" in subset.warning_codes:
                kind = "verified_subset"
            ledger.record(result)
        else:
            substitutions = ()
    published = (
        frozenset(span.text.strip() for span in result.pass_results[-1].spans)
        if not result.failed and result.pass_results
        else frozenset()
    )
    # A sentence swapped for its source sentence is recorded as a substitution
    # and stays removed; only a repair rewrite is credited here.
    ledger.forget_rewrites(item.original_text for item in substitutions)
    removed = ledger.removed(published, orphaned=orphaned)
    rewritten = ledger.rewritten(published)
    # An orphaned sentence was supported in a finished pass, so it is never
    # also unresolved.
    unresolved = (
        _unresolved_sentences(checked, removed, published) if checked is not None else ()
    )
    if unfinished is not None and not result.failed:
        removed = (
            *removed,
            AuditRemovedSentence(
                text=unfinished, verdict="unfinished", reason=_UNFINISHED_REASON
            ),
        )
        if kind == "editorial":
            kind = "verified_subset"
            code = ("verified_sentence_subset",)
            result = replace(
                result,
                diagnostic_codes=(*result.diagnostic_codes, *code),
                warning_codes=(*result.warning_codes, *code),
            )
    draft_spans = _sentence_count(draft)
    return _VerifiedPublication(
        kind=kind,
        result=result,
        removed=removed,
        generations=generations,
        substitutions=substitutions,
        rewritten=rewritten,
        unresolved=unresolved,
        draft_sentences=draft_spans + (1 if unfinished is not None else 0),
        draft_words=word_count(draft) + (word_count(unfinished) if unfinished else 0),
    )


def _finalization_work_planner(
    coordinator: object,
) -> Callable[[tuple[str, ...]], None] | None:
    """Return a callback that appends finalization work to the run's plan.

    Compression, editorial and verification work is planned in the order it
    runs, each pass just before it starts, as merge levels are. The plan is
    append-only and completed work must follow it, so the number of
    compression passes need not be known in advance. On resume the recorded
    plan already holds these ids and every call is a no-op.
    """
    session = getattr(coordinator, "session", None)
    if session is None:
        return None
    plan = session.manifest.work_ids
    first = next(
        (index for index, work_id in enumerate(plan) if _FINALIZATION_WORK_ID.fullmatch(work_id)),
        len(plan),
    )
    prefix = plan[:first]
    planned: list[str] = []

    def reserve(work_ids: tuple[str, ...]) -> None:
        planned.extend(work_ids)
        session.ensure_work_prefix((*prefix, *planned))

    return reserve



@dataclass(frozen=True)
class _SectionStep:
    """What scopes one editorial-and-verification step to a section."""

    scope: SectionScope
    label: str

    @property
    def verification_work_id(self) -> str:
        return section_work_id(self.scope.section_id, "V01")

    @property
    def trim_verification_work_id(self) -> str:
        return section_work_id(self.scope.section_id, "V02")

    @property
    def compression_prefix(self) -> str:
        return section_work_id(self.scope.section_id, "")

    @property
    def trim_prefix(self) -> str:
        """Scopes the post-verification trim passes apart from the pre-editorial ones."""
        return section_work_id(self.scope.section_id, "T")


@dataclass(frozen=True)
class _Drafted:
    """A written editorial and, with verification on, its checked publication.

    `text` is None when the draft was one unfinished sentence, so nothing is
    left to verify. `root` is the record the editorial was written from,
    after any compression. `warnings` are audit warning codes this step
    raised.
    """

    root: SummaryNode
    editorial: EditorialResult
    compression_generations: tuple[GenerationResult, ...]
    text: str | None
    passages: _EvidencePassages | None
    outcome: _VerifiedPublication | None
    warnings: tuple[str, ...] = ()


def _draft_and_verify(
    root: SummaryNode,
    provider: ModelProvider,
    *,
    source_id: str,
    model: str,
    timeout_seconds: float,
    target_words: int,
    segments: Sequence[SourceSegment],
    source_cores: Mapping[str, str] | None,
    request_limits: RequestLimits | None,
    counter: TokenCounter | None,
    verification: VerificationConfig,
    verification_runtime: VerificationRuntime | None,
    verification_context_window_tokens: int | None,
    verification_coordinator: CacheCoordinator | None,
    observer: RuntimeObserver,
    reserve_work: Callable[[tuple[str, ...]], None] | None,
    section: _SectionStep | None = None,
) -> _Drafted:
    """Prepare `root`, write its editorial, and verify the draft against its sources.

    The root's final summary and each section's prose take this one path. It
    plans the work, compresses toward the target, writes, takes the model's
    cut-off ending out and restores sentences that lost a literal. With
    verification on, it then builds the evidence from `root.provenance`
    inside `source_cores` only, so the caller bounds the evidence by what it
    passes, and verifies and repairs the draft. A `section` gives the work its
    own ids and its progress its label. The caller decides what a failed
    verification means.
    """
    scope = section.scope if section is not None else None
    detail = section.label if section is not None else None
    # Labels in the stored summary are not facts to keep or to restore.
    root = reader_summary_node(root)
    uncompressed = root
    compression_generations: tuple[GenerationResult, ...] = ()
    warnings: tuple[str, ...] = ()
    if source_cores is not None:
        root, compression_generations, warnings = _prepare_root_for_editorial(
            root,
            provider,
            source_id=source_id,
            model=model,
            timeout_seconds=timeout_seconds,
            target_words=target_words,
            source_cores=source_cores,
            segments=segments,
            strict_numbers=verification.strict_numbers,
            strict_names=verification.strict_names,
            limits=request_limits,
            reserve_work=reserve_work,
            work_prefix=section.compression_prefix if section is not None else "",
        )
        root = reader_summary_node(root)
    if reserve_work is not None:
        reserve_work(
            (
                EDITORIAL_WORK_ID if section is None else section_work_id(scope.section_id, "editorial"),
                *(
                    (("V01",) if section is None else (section.verification_work_id,))
                    if verification.enabled
                    else ()
                ),
            )
        )
    observer.emit(StageEvent(StageName.WRITING, "active", detail=detail))
    write = partial(
        write_editorial,
        provider=provider,
        source_id=source_id,
        model=model,
        timeout_seconds=timeout_seconds,
        target_words=target_words,
        limits=request_limits,
        observer=observer,
        section=scope,
    )
    try:
        editorial = write(root)
    except RequestBudgetError as error:
        # A root under the band's floor is rebuilt by compressing the whole
        # source, and a compressor that stops shortening can leave that text
        # longer than the editorial can rewrite. The refusal comes before any
        # call, so the editorial is written from the shorter root it replaced
        # instead, and the run publishes a verified summary below the band
        # rather than none.
        if (
            error.failure is not BudgetFailure.OUTPUT_CANNOT_HOLD_DRAFT
            or word_count(uncompressed.summary) >= word_count(root.summary)
        ):
            raise
        root = uncompressed
        warnings = (*warnings, "editorial_draft_over_allowance")
        editorial = write(root)
    observer.emit(StageEvent(StageName.WRITING, "completed", detail=detail))
    # The cut-off ending is taken from the model's own draft, before literal
    # restoration appends source sentences that could hide where it stopped.
    editorial_text, unfinished = (
        split_unfinished_ending(editorial.text)
        if verification.enabled
        else (editorial.text, None)
    )
    if not editorial_text:
        return _Drafted(root, editorial, compression_generations, None, None, None, warnings)
    final_text = retain_sentences_with_missing_literals(
        root.summary,
        editorial_text,
        strict_numbers=verification.strict_numbers,
        strict_names=verification.strict_names,
    )
    if not verification.enabled:
        trimmed, trim_generations = _trim_prose(
            final_text,
            provider,
            source_id=source_id,
            model=model,
            timeout_seconds=timeout_seconds,
            target_words=target_words,
            verification=verification,
            request_limits=request_limits,
            reserve_work=reserve_work,
            work_prefix=_ROOT_TRIM_PREFIX if section is None else section.trim_prefix,
            owned_ids=owned_segment_ids(root),
        )
        compression_generations = (*compression_generations, *trim_generations)
        final_text = trimmed if trimmed is not None else final_text
        return _Drafted(root, editorial, compression_generations, final_text, None, None, warnings)
    if source_cores is None:
        raise ValueError("enabled verification requires root-provenance source cores")
    if section is None:
        # An editorial that grew past the band is lightly trimmed before it is
        # verified, so verification checks text near the target rather than
        # dropping most of an over-long draft. A text that cannot be shortened
        # without dropping facts is verified at its own length.
        trimmed, trim_generations = _trim_prose(
            final_text,
            provider,
            source_id=source_id,
            model=model,
            timeout_seconds=timeout_seconds,
            target_words=target_words,
            verification=verification,
            request_limits=request_limits,
            reserve_work=reserve_work,
            work_prefix=_ROOT_TRIM_PREFIX,
            owned_ids=owned_segment_ids(root),
        )
        compression_generations = (*compression_generations, *trim_generations)
        final_text = trimmed if trimmed is not None else final_text
    runtime = _verification_runtime(
        provider=provider,
        counter=counter,
        model=model,
        timeout_seconds=timeout_seconds,
        context_window_tokens=verification_context_window_tokens,
        injected=verification_runtime,
    )
    observer.raise_if_stopped("before verification")
    passages = _evidence_passages(
        root=root,
        segments=segments,
        source_cores=source_cores,
        counter=runtime.counter,
        config=verification,
    )
    source_index = build_source_lexical_index(
        provenance_ids=passages.ids, source=passages.texts
    )
    progress = VerificationProgress(observer, scope=detail)
    outcome = _verify_publication(
        final_text,
        root,
        source_id=source_id,
        source_index=source_index,
        runtime=runtime,
        config=verification,
        coordinator=verification_coordinator,
        target_words=target_words,
        progress=progress,
        source_cores=source_cores,
        segments=segments,
        unfinished=unfinished,
        work_id="V01" if section is None else section.verification_work_id,
    )
    if section is not None and not outcome.result.failed and outcome.result.text.strip():
        trimmed, trim_generations = _trim_prose(
            outcome.result.text,
            provider,
            source_id=source_id,
            model=model,
            timeout_seconds=timeout_seconds,
            target_words=target_words,
            verification=verification,
            request_limits=request_limits,
            reserve_work=reserve_work,
            work_prefix=section.trim_prefix,
            owned_ids=owned_segment_ids(root),
        )
        compression_generations = (*compression_generations, *trim_generations)
        if trimmed is not None:
            if reserve_work is not None:
                reserve_work((section.trim_verification_work_id,))
            retried = _verify_publication(
                trimmed,
                root,
                source_id=source_id,
                source_index=source_index,
                runtime=runtime,
                config=verification,
                coordinator=verification_coordinator,
                target_words=target_words,
                progress=progress,
                source_cores=source_cores,
                segments=segments,
                work_id=section.trim_verification_work_id,
            )
            # The trimmed prose replaces the verified prose only when every one
            # of its sentences passes and it is shorter. A trim that lost a
            # sentence to verification rewrote a supported fact into an
            # unsupported one, so the longer verified prose stands unchanged and
            # the rejected rewrite stays out of the published record.
            if (
                not retried.result.failed
                and retried.result.text.strip()
                and not retried.removed
                and not retried.unresolved
                and retried.kind == "editorial"
                and word_count(retried.result.text) < word_count(outcome.result.text)
            ):
                outcome = replace(
                    retried,
                    draft_sentences=outcome.draft_sentences,
                    draft_words=outcome.draft_words,
                    kind=outcome.kind,
                    removed=outcome.removed,
                    substitutions=outcome.substitutions,
                    unresolved=outcome.unresolved,
                )
    return _Drafted(
        root, editorial, compression_generations, final_text, passages, outcome, warnings
    )


def _trim_prose(
    text: str,
    provider: ModelProvider,
    *,
    source_id: str,
    model: str,
    timeout_seconds: float,
    target_words: int,
    verification: VerificationConfig,
    request_limits: RequestLimits | None,
    reserve_work: Callable[[tuple[str, ...]], None] | None,
    work_prefix: str,
    owned_ids: Collection[str] = (),
) -> tuple[str | None, tuple[GenerationResult, ...]]:
    """Lightly trim prose when it is above its target band.

    This is the pre-editorial compression loop (`compress_to_target`) run on the
    prose itself: light passes repeat until the prose is within the band. A
    pass that does not shorten it, loses a number, or ends under the band's
    floor is discarded so a fact is never dropped to reach the band, and the loop is retried until
    `SECTION_TRIM_REJECTED_PASS_LIMIT` passes in a row are discarded.
    Returns the shorter text, or None when the prose is in or below the band or
    could not be shortened, with every request's result. `work_prefix` keeps
    these passes' work ids apart from every other compression's.
    The caller verifies a returned text before it publishes.
    """
    if not _above_ceiling(word_count(text), target_words):
        return None, ()
    coordinator = getattr(provider, "cache_coordinator", None)
    if coordinator is not None and not isinstance(coordinator, CacheCoordinator):
        raise TypeError("cache_coordinator must be a CacheCoordinator")
    compressed = compress_to_target(
        text,
        provider,
        source_id=source_id,
        model=model,
        timeout_seconds=timeout_seconds,
        target_words=target_words,
        coordinator=coordinator,
        strict_numbers=verification.strict_numbers,
        strict_names=verification.strict_names,
        limits=request_limits,
        reserve_work=reserve_work,
        work_prefix=work_prefix,
        rejected_pass_limit=SECTION_TRIM_REJECTED_PASS_LIMIT,
        owned_ids=owned_ids,
        keep_floor=True,
    )
    if compressed.passes == 0:
        return None, compressed.generations
    return compressed.text, compressed.generations


@dataclass(frozen=True)
class SectionCitation:
    """A source segment a section's prose cites, with the pages it spans."""

    segment_id: str
    order: int
    page_start: int | None
    page_end: int | None


@dataclass(frozen=True)
class SectionPublication:
    """One section's reader-facing prose, checked against that section's source only.

    `status` is `verified` when verification kept the text, `unverified` when
    verification is off (the text is the written draft), `empty` when nothing
    could be published, and `heading_only` when the section has no own text
    worth a sentence, so no model was asked; `reason` then says why.
    `unresolved_sentences` are drafted sentences whose verification did not
    finish: never published, not in `removed_sentences`, and reported at Run
    level by the `verification_incomplete` warning. The prose
    is written from the section's own text, not its subsections:
    `node_id` is the node it was written from (None without one), `segment_ids`
    are the section's own segments, the only evidence its prose could draw on,
    and every citation is one of them. Pages are those of the own text.
    """

    section_id: str
    node_id: str | None
    heading: str | None
    status: SectionStatus
    text: str
    sentences: tuple[AuditPublishedSentence, ...]
    removed_sentences: tuple[AuditRemovedSentence, ...]
    citations: tuple[SectionCitation, ...]
    segment_ids: tuple[str, ...]
    page_start: int | None
    page_end: int | None
    target_words: int
    words: int
    kind: PublicationKind | None = None
    reason: str | None = None
    # The compression, trim and editorial requests that wrote this prose.
    generations: tuple[GenerationResult, ...] = ()
    # Audit warning codes raised while this prose was written.
    warnings: tuple[str, ...] = ()
    unresolved_sentences: tuple[AuditUnresolvedSentence, ...] = ()
    # Set when this section's draft went through verification.
    preservation: AuditPreservation | None = None
    # Failed sentences published in their repaired wording.
    rewritten_sentences: tuple[AuditRewrittenSentence, ...] = ()


_INCOMPLETE_WARNING = "verification_incomplete"


def _empty_section_reason(
    removed: Collection[AuditRemovedSentence],
    unresolved: Collection[AuditUnresolvedSentence],
) -> str:
    """Why a verified section published nothing: unsupported, incomplete, or both."""
    if not unresolved:
        return "no sentence was supported by the section's source"
    if removed:
        return (
            "no checked sentence was supported by the section's source, "
            "and verification did not finish for the rest"
        )
    return "verification did not finish, so no sentence of the section could be published"


def _append_work_planner(
    coordinator: object,
) -> Callable[[tuple[str, ...]], None] | None:
    """Return a callback that appends not yet planned work ids to the run's plan."""
    session = getattr(coordinator, "session", None)
    if session is None:
        return None

    def reserve(work_ids: tuple[str, ...]) -> None:
        current = session.manifest.work_ids
        fresh = tuple(item for item in dict.fromkeys(work_ids) if item not in current)
        if fresh:
            session.ensure_work_prefix((*current, *fresh))

    return reserve


def _section_label(index: int, total: int, heading: str | None) -> str:
    label = f"Section {index} of {total}"
    return label if heading is None else f"{label}, {_shorten(heading, 40)}"


def _section_citations(
    verification: VerificationResult | None,
    root: SummaryNode,
    *,
    source_id: str,
    segments: Sequence[SourceSegment],
    passages: _EvidencePassages | None,
    pages: PageLookup,
) -> tuple[SectionCitation, ...]:
    """Cite the section's own segments, a split passage by the segment it came from."""
    evidence_segments = (*segments, *(passages.segments if passages is not None else ()))
    cited = resolve_citations(
        citation_provenance_for_summary(
            root.provenance, verification, verification_enabled=verification is not None
        ),
        source_id=source_id,
        segments=evidence_segments,
    )
    parents = passages.parents if passages is not None else {}
    own = {segment.segment_id: segment for segment in segments}
    ids = dict.fromkeys(parents.get(item.segment_id, item.segment_id) for item in cited)
    return tuple(
        SectionCitation(
            segment_id=segment.segment_id,
            order=segment.order,
            page_start=pages.at(segment.core_start),
            page_end=pages.at(max(segment.core_end - 1, segment.core_start)),
        )
        for segment in sorted((own[item] for item in ids), key=lambda item: item.order)
    )


def _leaf_evidence(
    sentences: tuple[AuditPublishedSentence, ...], passages: _EvidencePassages | None
) -> tuple[AuditPublishedSentence, ...]:
    """Name each quotation's leaf segment, not the verification passage it was found in.

    A section's passages are numbered after its own segments only, so their ids
    can collide with other sections' segments; the quotation's offsets still
    locate it in the document.
    """
    if passages is None or not passages.parents:
        return sentences
    return tuple(
        sentence.model_copy(
            update={
                "evidence": tuple(
                    item.model_copy(
                        update={"segment_id": passages.parents.get(item.segment_id, item.segment_id)}
                    )
                    for item in sentence.evidence
                )
            }
        )
        for sentence in sentences
    )


def finalize_sections(
    tree: SectionTree,
    own_text_nodes: Mapping[str, str],
    nodes: Sequence[TreeNode],
    provider: ModelProvider,
    *,
    source_id: str,
    model: str,
    timeout_seconds: float,
    target_words: int,
    segments: Sequence[SourceSegment],
    source_cores: Mapping[str, str],
    pages: Sequence[PageExtent] | None = None,
    request_limits: RequestLimits | None = None,
    counter: TokenCounter | None = None,
    verification: VerificationConfig = _DEFAULT_VERIFICATION_CONFIG,
    verification_runtime: VerificationRuntime | None = None,
    verification_context_window_tokens: int | None = None,
    verification_coordinator: CacheCoordinator | None = None,
    observer: RuntimeObserver | None = None,
) -> dict[str, SectionPublication]:
    """Write and verify each section's prose from that section's own text.

    A section's prose is written from its own-text node (`own_text_nodes`,
    resolved in `nodes`), which covers the section's own leaves and not its
    subsections, and is verified against the source cores of the node's
    covered segments only: a claim that only another section's source
    supports is not supported here, and a subsection's text is no evidence for
    its parent. Each section takes the editorial, verification and repair path
    of the final summary, under work ids of its own, with a target that is its
    own words' share of `target_words`. Sentences that pass are published and
    the rest dropped. A section with no supported sentence publishes nothing
    and is reported with status `empty`, not raised. A sentence whose
    verification did not finish is recorded in `unresolved_sentences`, not as
    removed, and the section carries the `verification_incomplete` warning.
    Without verification the written prose is published as is, marked
    `unverified`.

    Prose more than 10% above its section's target is then lightly trimmed
    (`_trim_prose`) and, with verification on, verified again. The trimmed
    prose replaces the verified prose only when every sentence of it passes;
    prose that cannot be shortened, or whose trim loses a sentence to
    verification, is published at its longer length, unchanged.

    A section with no own text beyond its heading, or whose own share of the
    target is under one sentence, publishes its heading only, with status
    `heading_only`, and no model call.

    `observer` sees WRITING and VERIFYING for every section written, each
    detailed with the section's label, and is polled for Stop before every
    model call.
    """
    runtime_observer = get_observer(observer)
    reserve_work = _append_work_planner(getattr(provider, "cache_coordinator", None))
    by_node = {node.node_id: node for node in nodes}
    lookup = PageLookup(pages)
    written = [
        section
        for section in tree.nodes
        if section.id in own_text_nodes
        and not tree.is_heading_only(section.id, target_words)
    ]
    publications: dict[str, SectionPublication] = {}
    for section in tree.nodes:
        runtime_observer.raise_if_stopped("before a section's prose")
        target = tree.target_words(section.id, target_words)
        own_node_id = own_text_nodes.get(section.id)
        common = dict(
            section_id=section.id,
            node_id=own_node_id,
            heading=section.heading,
            page_start=section.page_start,
            page_end=section.page_end,
            target_words=target,
        )
        if section not in written:
            own_ids = tuple(
                segment.segment_id
                for segment in segments
                if section.start <= segment.core_start < section.end
            )
            publications[section.id] = SectionPublication(
                status="heading_only",
                text="",
                sentences=(),
                removed_sentences=(),
                citations=(),
                segment_ids=own_ids,
                words=0,
                reason=(
                    "the section has no text of its own beyond its heading"
                    if tree.own_share_words(section.id, target_words) == 0
                    else "the section's own text is under one sentence of the target"
                ),
                **common,
            )
            continue
        node = by_node[own_node_id]
        covered = frozenset(node.covered_segments)
        own_segments = tuple(
            segment for segment in segments if segment.segment_id in covered
        )
        cores = {item: source_cores[item] for item in node.covered_segments}
        # The evidence is the node's provenance inside the section, so nothing
        # outside it can ever support a claim.
        provenance = tuple(
            item for item in node.summary.provenance if item in covered
        ) or node.covered_segments
        root = node.summary.model_copy(update={"provenance": provenance})
        label = _section_label(written.index(section) + 1, len(written), section.heading)
        drafted = _draft_and_verify(
            root,
            provider,
            source_id=source_id,
            model=model,
            timeout_seconds=timeout_seconds,
            target_words=target,
            segments=own_segments,
            source_cores=cores,
            request_limits=request_limits,
            counter=counter,
            verification=verification,
            verification_runtime=verification_runtime,
            verification_context_window_tokens=verification_context_window_tokens,
            verification_coordinator=verification_coordinator,
            observer=runtime_observer,
            reserve_work=reserve_work,
            section=_SectionStep(SectionScope(section.id, section.heading), label),
        )
        common["segment_ids"] = tuple(segment.segment_id for segment in own_segments)
        common["warnings"] = drafted.warnings
        common["generations"] = (
            *drafted.compression_generations,
            drafted.editorial.generation,
        )

        def empty(
            reason: str,
            removed: tuple[AuditRemovedSentence, ...] = (),
            unresolved: tuple[AuditUnresolvedSentence, ...] = (),
            preservation: AuditPreservation | None = None,
        ) -> SectionPublication:
            return SectionPublication(
                status="empty",
                text="",
                sentences=(),
                removed_sentences=removed,
                citations=(),
                words=0,
                reason=reason,
                unresolved_sentences=unresolved,
                preservation=preservation,
                **common,
            )

        if drafted.text is None:
            publications[section.id] = empty("the draft was one unfinished sentence")
            continue
        outcome = drafted.outcome
        if outcome is None:
            publications[section.id] = SectionPublication(
                status="unverified",
                text=drafted.text,
                sentences=_published_sentences(drafted.text, None, passages=None),
                removed_sentences=(),
                citations=_section_citations(
                    None,
                    drafted.root,
                    source_id=source_id,
                    segments=own_segments,
                    passages=None,
                    pages=lookup,
                ),
                words=word_count(drafted.text),
                **common,
            )
            continue
        # A sentence whose check did not finish is unresolved, not removed as
        # unsupported, and the Run reports the incomplete verification.
        unresolved = outcome.unresolved
        unresolved_texts = {item.text for item in unresolved}
        removed = tuple(
            item for item in outcome.removed if item.text not in unresolved_texts
        )
        if unresolved:
            common["warnings"] = tuple(dict.fromkeys((*drafted.warnings, _INCOMPLETE_WARNING)))
        if outcome.result.failed or not outcome.result.text.strip():
            closing = "verification incomplete" if unresolved else "nothing supported"
            runtime_observer.emit(
                StageEvent(StageName.VERIFYING, "completed", detail=f"{label}: {closing}")
            )
            publications[section.id] = empty(
                _empty_section_reason(removed, unresolved),
                removed,
                unresolved,
                _preservation(
                    draft_sentences=outcome.draft_sentences,
                    draft_words=outcome.draft_words,
                    published_sentences=0,
                    published_words=0,
                    removed=removed,
                    unresolved=unresolved,
                ),
            )
            continue
        runtime_observer.emit(
            StageEvent(StageName.VERIFYING, "completed", detail=f"{label}: {outcome.detail}")
        )
        text = outcome.result.text
        sentences = _leaf_evidence(
            _published_sentences(text, outcome.result, passages=drafted.passages),
            drafted.passages,
        )
        publications[section.id] = SectionPublication(
            status="verified",
            text=text,
            sentences=sentences,
            removed_sentences=removed,
            citations=_section_citations(
                outcome.result,
                drafted.root,
                source_id=source_id,
                segments=own_segments,
                passages=drafted.passages,
                pages=lookup,
            ),
            words=word_count(text),
            kind=outcome.kind,
            unresolved_sentences=unresolved,
            rewritten_sentences=outcome.rewritten,
            preservation=_preservation(
                draft_sentences=outcome.draft_sentences,
                draft_words=outcome.draft_words,
                published_sentences=len(sentences),
                published_words=word_count(text),
                removed=removed,
                unresolved=unresolved,
                rewritten=outcome.rewritten,
            ),
            **common,
        )
    return publications


def _audit_section_publication(publication: SectionPublication) -> AuditSectionPublication:
    return AuditSectionPublication(
        status=publication.status,
        kind=publication.kind,
        reason=publication.reason,
        sentences=publication.sentences,
        removed_sentences=publication.removed_sentences,
        citations=tuple(
            AuditSectionCitation(
                segment_id=item.segment_id,
                order=item.order,
                page_start=item.page_start,
                page_end=item.page_end,
            )
            for item in publication.citations
        ),
        segment_ids=publication.segment_ids,
        page_start=publication.page_start,
        page_end=publication.page_end,
        target_words=publication.target_words,
        words=publication.words,
        unresolved_sentences=publication.unresolved_sentences,
        preservation=publication.preservation,
    )


def attach_section_records(
    result: FinalizationResult,
    tree: SectionTree,
    section_nodes: Mapping[str, str],
    publications: Mapping[str, SectionPublication],
    segments: Sequence[SourceSegment],
    *,
    rewrite_path: Path | None = None,
) -> FinalizationResult:
    """Add one audit record per section to the run's audit; `rewrite_path` rewrites a written file.

    Pass `rewrite_path` only when `_finalize_summary` already materialized the
    audit; a published (checkpointed) audit is written once, with the records.
    A run without an audit has nowhere to record sections and is returned as is.
    """
    if result.audit is None:
        return result
    records = tuple(
        AuditSection(
            section_id=section.id,
            heading=section.heading,
            level=section.level,
            page_start=section.page_start,
            page_end=section.page_end,
            parent_id=section.parent_id,
            child_ids=section.child_ids,
            folded_headings=section.folded_headings,
            segment_ids=tuple(
                segment.segment_id
                for segment in segments
                if section.start <= segment.core_start < section.end
            ),
            node_id=section_nodes.get(section.id),
            publication=(
                _audit_section_publication(publications[section.id])
                if section.id in publications
                else None
            ),
        )
        for section in tree.nodes
    )
    artifact = with_sections(result.audit, records)
    if rewrite_path is not None:
        write_audit(rewrite_path, artifact)
    return replace(result, audit=artifact)


class HeadingRefusedError(ValueError):
    """A heading line was refused because its text is not an outline heading."""


@dataclass(frozen=True)
class AssembledSummary:
    """The final summary of a section mode run: section prose under source headings.

    Every offset indexes `text`. `sentences` are the sections' published
    sentences, renumbered in reading order, and `headings` place each heading
    line. Heading words count toward no section's words.
    """

    text: str
    headings: tuple[AuditHeading, ...]
    sentences: tuple[AuditPublishedSentence, ...]
    section_words: tuple[AuditSectionWords, ...]


def heading_line(level: int, heading: str, outline: Collection[str]) -> str:
    """The Markdown ATX line for `heading`, or `HeadingRefusedError` when it is not in `outline`.

    `outline` holds the outline's heading texts as the section tree keeps them
    (whitespace collapsed). The text is written verbatim after one `#` per
    level, at most `MAX_HEADING_LEVEL`.
    """
    if heading not in outline:
        raise HeadingRefusedError(f"heading {heading!r} is not a heading of the outline")
    return f"{'#' * min(max(level, 1), MAX_HEADING_LEVEL)} {heading}"


def assemble_sections(
    tree: SectionTree,
    publications: Mapping[str, SectionPublication],
    outline: Sequence[HeadingLike],
) -> AssembledSummary:
    """Join the sections' prose in source order, each titled section under its heading.

    A titled section opens with its heading line, then its prose; the untitled
    opening section's prose comes first with no heading. A `heading_only`
    section, an `empty` one (the reason stays in its audit record) and a
    section with no publication emit the heading alone, and its subsections
    follow in order. A heading that is not an outline heading is refused with
    `HeadingRefusedError`, so no line can enter the summary that the source
    does not hold.

    A section folded into another gets no heading line of its own: its text is
    part of the survivor's prose span, and its heading is listed in the
    survivor's `folded_headings` in the audit.

    Blocks are separated by a blank line, so each heading and each section
    starts a paragraph.
    """
    titles = frozenset(" ".join(item.title.split()) for item in outline)
    pieces: list[str] = []
    length = 0
    headings: list[AuditHeading] = []
    placed: list[tuple[int, AuditPublishedSentence]] = []
    words: list[AuditSectionWords] = []

    def add(block: str) -> int:
        nonlocal length
        if pieces:
            pieces.append("\n\n")
            length += 2
        start = length
        pieces.append(block)
        length += len(block)
        return start

    for section in tree.nodes:
        publication = publications.get(section.id)
        if section.heading is not None:
            line = heading_line(section.level, section.heading, titles)
            start = add(line)
            headings.append(
                AuditHeading(
                    section_id=section.id,
                    level=min(section.level, MAX_HEADING_LEVEL),
                    text=section.heading,
                    start=start,
                    end=start + len(line),
                )
            )
        if publication is None:
            continue
        words.append(
            AuditSectionWords(
                section_id=section.id,
                requested=publication.target_words,
                published=publication.words,
            )
        )
        if publication.status in ("heading_only", "empty") or not publication.text.strip():
            continue
        prose = publication.text.strip()
        base = add(prose) - (len(publication.text) - len(publication.text.lstrip()))
        placed.extend((base, sentence) for sentence in publication.sentences)

    text = "".join(pieces)
    break_ends = [match.end() for match in _PARAGRAPH_BREAK.finditer(text)]
    sentences = tuple(
        sentence.model_copy(
            update={
                "index": index,
                "paragraph": bisect.bisect_right(break_ends, base + sentence.start),
                "start": base + sentence.start,
                "end": base + sentence.end,
            }
        )
        for index, (base, sentence) in enumerate(placed)
    )
    return AssembledSummary(text, tuple(headings), sentences, tuple(words))


def _assembled_kind(
    publications: Mapping[str, SectionPublication], *, verification_enabled: bool
) -> PublicationKind:
    """The publication kind of an assembled summary, from what verification did to its sections."""
    if not verification_enabled:
        return "editorial"
    items = tuple(publications.values())
    if any(item.kind == "content_unit_fallback" for item in items):
        return "content_unit_fallback"
    if any(
        item.kind == "verified_subset"
        or item.removed_sentences
        or item.unresolved_sentences
        or item.status == "empty"
        for item in items
    ):
        return "verified_subset"
    return "editorial"


def finalize_assembled_summary(
    tree: SectionTree,
    publications: Mapping[str, SectionPublication],
    outline: Sequence[HeadingLike],
    *,
    source_id: str,
    model: str,
    strategy: str,
    segments: Sequence[SourceSegment],
    nodes: Sequence[TreeNode],
    root_node_id: str,
    include_citations: bool = False,
    audit_configuration: Mapping[str, object] | None = None,
    audit_path: Path | None = None,
    generations: Sequence[GenerationResult] = (),
    warnings: Sequence[str] = (),
    failures: Sequence[str] = (),
    verification_enabled: bool,
    reliability_resume: Mapping[str, object] | None = None,
    reliability_tracker: ReliabilityTracker | None = None,
    materialize_audit: bool,
) -> FinalizationResult:
    """Build the final summary of a section mode run from its sections' published prose.

    No root editorial is written and nothing is verified here: each section's
    prose was verified against its own source by `finalize_sections`. The
    publication keeps each section's removed sentences, so the audit records
    every sentence verification dropped. A sentence whose verification did not
    finish is kept in its section's record as unresolved, and its
    `verification_incomplete` warning becomes the run's. Citations are the
    source segments the sections cite. When no section has prose to publish, a
    failure audit is written and `FinalizationVerificationError` is raised, as
    for a root summary that verification cannot support.
    """
    assembled = assemble_sections(tree, publications, outline)
    ordered = tuple(publications[node.id] for node in tree.nodes if node.id in publications)
    section_generations = tuple(item for pub in ordered for item in pub.generations)
    # A warning raised by any section is the run's, recorded once.
    warnings = tuple(
        dict.fromkeys((*warnings, *(code for pub in ordered for code in pub.warnings)))
    )
    if not assembled.sentences:
        _build_audit(
            audit_path=audit_path,
            source_id=source_id,
            strategy=strategy,
            model=model,
            audit_configuration=audit_configuration,
            segments=segments,
            segment_parents={},
            nodes=nodes,
            root_node_id=root_node_id,
            citations=(),
            generations=(*generations, *section_generations),
            warnings=tuple(warnings),
            failures=(*failures, "section_prose_empty"),
            verification=None,
            verification_enabled=verification_enabled,
            publication=None,
            reliability_resume=reliability_resume,
            reliability_tracker=reliability_tracker,
            materialize=True,
        )
        raise FinalizationVerificationError("no section has prose that can be published")
    kind = _assembled_kind(publications, verification_enabled=verification_enabled)
    audit_warnings = (
        (*warnings, PUBLICATION_WARNINGS[kind]) if kind in PUBLICATION_WARNINGS else tuple(warnings)
    )
    citations = resolve_citations(
        tuple(item.segment_id for pub in ordered for item in pub.citations),
        source_id=source_id,
        segments=segments,
    )
    text = render_citations(assembled.text, citations) if include_citations else assembled.text
    preservation = (
        _assembled_preservation(ordered, len(assembled.sentences))
        if verification_enabled
        else None
    )
    artifact = _build_audit(
        audit_path=audit_path,
        source_id=source_id,
        strategy=strategy,
        model=model,
        audit_configuration=audit_configuration,
        segments=segments,
        segment_parents={},
        nodes=nodes,
        root_node_id=root_node_id,
        citations=citations,
        generations=(*generations, *section_generations),
        warnings=audit_warnings,
        failures=failures,
        verification=None,
        verification_enabled=verification_enabled,
        publication=(
            AuditPublication(
                kind=kind,
                sentences=assembled.sentences,
                removed_sentences=tuple(
                    removed for pub in ordered for removed in pub.removed_sentences
                ),
                rewritten_sentences=tuple(
                    item for pub in ordered for item in pub.rewritten_sentences
                ),
                headings=assembled.headings,
                section_words=assembled.section_words,
                preservation=preservation,
            )
            if audit_path is not None
            else None
        ),
        reliability_resume=reliability_resume,
        reliability_tracker=reliability_tracker,
        materialize=materialize_audit,
    )
    return FinalizationResult(
        text=text, citations=citations, audit=artifact, preservation=preservation
    )


def _finalize_summary(
    root: SummaryNode,
    provider: ModelProvider,
    *,
    source_id: str,
    model: str,
    timeout_seconds: float,
    target_words: int,
    strategy: str,
    segments: Sequence[SourceSegment],
    nodes: Sequence[TreeNode],
    root_node_id: str,
    request_limits: RequestLimits | None = None,
    include_citations: bool = False,
    audit_configuration: Mapping[str, object] | None = None,
    audit_path: Path | None = None,
    generations: Sequence[GenerationResult] = (),
    warnings: Sequence[str] = (),
    failures: Sequence[str] = (),
    counter: TokenCounter | None = None,
    source_cores: Mapping[str, str] | None = None,
    verification: VerificationConfig = _DEFAULT_VERIFICATION_CONFIG,
    verification_runtime: VerificationRuntime | None = None,
    verification_context_window_tokens: int | None = None,
    verification_coordinator: CacheCoordinator | None = None,
    reliability_resume: Mapping[str, object] | None = None,
    reliability_tracker: ReliabilityTracker | None = None,
    observer: RuntimeObserver | None = None,
    materialize_audit: bool,
) -> FinalizationResult:
    """Run the final editor, verify what is published, and build its audit.

    `observer` sees WRITING around the editorial call, then VERIFYING with a
    detail per phase and one event pair per assessed claim, and is polled for
    Stop before every model call. Citations come from the verifier's evidence
    or the root's own validated provenance, never from the writer, so output
    formatting cannot leave a citation dangling from the recorded sources.
    """
    runtime_observer = get_observer(observer)
    reserve_work = _finalization_work_planner(getattr(provider, "cache_coordinator", None))
    drafted = _draft_and_verify(
        root,
        provider,
        source_id=source_id,
        model=model,
        timeout_seconds=timeout_seconds,
        target_words=target_words,
        segments=segments,
        source_cores=source_cores,
        request_limits=request_limits,
        counter=counter,
        verification=verification,
        verification_runtime=verification_runtime,
        verification_context_window_tokens=verification_context_window_tokens,
        verification_coordinator=verification_coordinator,
        observer=runtime_observer,
        reserve_work=reserve_work,
    )
    root = drafted.root
    editorial = drafted.editorial
    compression_generations = drafted.compression_generations
    if drafted.text is None:
        _build_audit(
            audit_path=audit_path,
            source_id=source_id,
            strategy=strategy,
            model=model,
            audit_configuration=audit_configuration,
            segments=segments,
            segment_parents={},
            nodes=nodes,
            root_node_id=root_node_id,
            citations=(),
            generations=(*generations, *compression_generations, editorial.generation),
            warnings=(*warnings, *drafted.warnings),
            failures=(*failures, "editorial_draft_unfinished"),
            verification=None,
            verification_enabled=True,
            publication=None,
            reliability_resume=reliability_resume,
            reliability_tracker=reliability_tracker,
            materialize=True,
        )
        raise FinalizationVerificationError(
            "the editorial draft is one unfinished sentence, so nothing is left to verify"
        )
    final_text = drafted.text
    audit_warnings = (*warnings, *drafted.warnings)
    audit_segments = tuple(segments)
    passages = drafted.passages
    outcome = drafted.outcome
    if outcome is not None:
        assert passages is not None
        audit_segments = (*segments, *passages.segments)
        if outcome.result.failed:
            _build_audit(
                audit_path=audit_path,
                source_id=source_id,
                strategy=strategy,
                model=model,
                audit_configuration=audit_configuration,
                segments=audit_segments,
                segment_parents=passages.parents,
                nodes=nodes,
                root_node_id=root_node_id,
                citations=(),
                generations=(
                    *generations,
                    *compression_generations,
                    editorial.generation,
                    *outcome.generations,
                ),
                warnings=audit_warnings,
                failures=failures,
                verification=outcome.result,
                verification_enabled=True,
                publication=None,
                reliability_resume=reliability_resume,
                reliability_tracker=reliability_tracker,
                materialize=True,
            )
            raise FinalizationVerificationError(
                "verification did not produce a safe final summary"
            )
        final_text = outcome.result.text
        if outcome.kind in PUBLICATION_WARNINGS:
            audit_warnings = (*audit_warnings, PUBLICATION_WARNINGS[outcome.kind])
        runtime_observer.emit(
            StageEvent(StageName.VERIFYING, "completed", detail=outcome.detail)
        )
    verification_result = outcome.result if outcome is not None else None

    citations = resolve_citations(
        citation_provenance_for_summary(
            root.provenance,
            verification_result,
            verification_enabled=verification.enabled,
        ),
        source_id=source_id,
        segments=audit_segments,
    )
    text = render_citations(final_text, citations) if include_citations else final_text
    published = (
        _published_sentences(final_text, verification_result, passages=passages)
        if audit_path is not None
        else None
    )
    preservation = (
        _preservation(
            draft_sentences=outcome.draft_sentences,
            draft_words=outcome.draft_words,
            # The audit's own sentences when it is written, so the record
            # cannot disagree with them.
            published_sentences=(
                len(published) if published is not None else _sentence_count(final_text)
            ),
            published_words=word_count(final_text),
            removed=outcome.removed,
            rewritten=outcome.rewritten,
        )
        if outcome is not None
        else None
    )

    artifact = _build_audit(
        audit_path=audit_path,
        source_id=source_id,
        strategy=strategy,
        model=model,
        audit_configuration=audit_configuration,
        segments=audit_segments,
        segment_parents=passages.parents if passages is not None else {},
        nodes=nodes,
        root_node_id=root_node_id,
        citations=citations,
        generations=(
            *generations,
            *compression_generations,
            editorial.generation,
            *(outcome.generations if outcome is not None else ()),
        ),
        warnings=audit_warnings,
        failures=failures,
        verification=verification_result,
        verification_enabled=verification.enabled,
        publication=(
            AuditPublication(
                kind=outcome.kind if outcome is not None else "editorial",
                sentences=published,
                removed_sentences=outcome.removed if outcome is not None else (),
                substitutions=outcome.substitutions if outcome is not None else (),
                rewritten_sentences=outcome.rewritten if outcome is not None else (),
                preservation=preservation,
            )
            if published is not None
            else None
        ),
        reliability_resume=reliability_resume,
        reliability_tracker=reliability_tracker,
        materialize=materialize_audit,
    )
    return FinalizationResult(
        text=text, citations=citations, audit=artifact, preservation=preservation
    )


def finalize_summary(
    root: SummaryNode,
    provider: ModelProvider,
    *,
    source_id: str,
    model: str,
    timeout_seconds: float,
    target_words: int,
    strategy: str,
    segments: Sequence[SourceSegment],
    nodes: Sequence[TreeNode],
    root_node_id: str,
    request_limits: RequestLimits | None = None,
    include_citations: bool = False,
    audit_configuration: Mapping[str, object] | None = None,
    audit_path: Path | None = None,
    generations: Sequence[GenerationResult] = (),
    warnings: Sequence[str] = (),
    failures: Sequence[str] = (),
    counter: TokenCounter | None = None,
    source_cores: Mapping[str, str] | None = None,
    verification: VerificationConfig = _DEFAULT_VERIFICATION_CONFIG,
    verification_runtime: VerificationRuntime | None = None,
    verification_context_window_tokens: int | None = None,
    verification_coordinator: CacheCoordinator | None = None,
    reliability_resume: Mapping[str, object] | None = None,
    reliability_tracker: ReliabilityTracker | None = None,
    observer: RuntimeObserver | None = None,
) -> FinalizationResult:
    """Run finalization and materialize its requested audit output."""
    return _finalize_summary(
        root,
        provider,
        source_id=source_id,
        model=model,
        timeout_seconds=timeout_seconds,
        target_words=target_words,
        strategy=strategy,
        segments=segments,
        nodes=nodes,
        root_node_id=root_node_id,
        request_limits=request_limits,
        include_citations=include_citations,
        audit_configuration=audit_configuration,
        audit_path=audit_path,
        generations=generations,
        warnings=warnings,
        failures=failures,
        counter=counter,
        source_cores=source_cores,
        verification=verification,
        verification_runtime=verification_runtime,
        verification_context_window_tokens=verification_context_window_tokens,
        verification_coordinator=verification_coordinator,
        reliability_resume=reliability_resume,
        reliability_tracker=reliability_tracker,
        observer=observer,
        materialize_audit=True,
    )

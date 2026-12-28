"""Run progress: the counters a worker keeps from pipeline observer callbacks,
the ETA estimate, and the snapshot that readers load from `runs.progress_json`.

The worker owns a `ProgressTracker` per Attempt and persists `snapshot()`
(throttled, on stage changes, and at the end); readers never scan run_events.
`elapsed_seconds` is recomputed at read time for active Runs.

The ETA times model calls, not items: the worker wraps the provider and
reports when each call starts and ends. One classification call checks a batch
of claims, and calls with no item (compression, decomposition, repair) are
timed too. Each snapshot keeps the paces it measured, so a Resume and the next
Run of the same model start from them, and preflight uses them for its time
estimate.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import get_ident
from time import monotonic

from pydantic import TypeAdapter, ValidationError

from summarizer.compression import COMPRESSION_SCHEMA_NAME
from summarizer.hierarchy import group_children
from summarizer.runtime.observers import ItemEvent, SegmentInfo, StageEvent, StageName
from summarizer_web.models.api import (
    CallPace,
    CountProgress,
    CurrentItem,
    LevelProgress,
    RunProgress,
    StageProgress,
)

STAGES: tuple[str, ...] = tuple(stage.value for stage in StageName)
ACTIVE_RUN_STATES = frozenset({"queued", "running", "stopping"})
# Merge fan-in before any merge level is planned and without a configured
# ceiling. The pipeline measures the real fan-in per level from summary sizes.
DEFAULT_ASSUMED_FANOUT = 8
_MAX_CURRENT_ITEMS = 20


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def elapsed_since(started_at: str | None, until: str | None = None) -> float | None:
    if not started_at:
        return None
    try:
        start = datetime.fromisoformat(started_at)
        end = datetime.fromisoformat(until) if until else datetime.now(timezone.utc)
    except ValueError:
        return None
    return round(max(0.0, (end - start).total_seconds()), 1)


# --- Estimates shared with preflight -------------------------------------------

# What a model call was for. Leaf, merge, editorial and claim calls are bound
# to the item whose `active` event came just before them on the same thread.
# Unbound calls are "verifying" during verification (claim decomposition,
# repairs, rechecks) and "other" elsewhere (compression toward the target).
CALL_KINDS: tuple[str, ...] = ("leaf", "merge", "editorial", "claim", "verifying", "other")
# A kind with no measured calls borrows the pace of these kinds first.
_PACE_FALLBACK: dict[str, tuple[str, ...]] = {
    "leaf": ("merge",),
    "merge": ("leaf",),
    "editorial": ("other", "merge", "leaf"),
    # The editorial call reads a summary, as verification calls read the draft,
    # so it is closer to them than a leaf call that reads source text.
    "claim": ("verifying", "editorial", "other"),
    "verifying": ("claim", "editorial", "other"),
    "other": ("editorial",),
}
# Claims one classification call checks before this Attempt or an earlier Run
# has measured it. Batches are packed under the verification request budget,
# which held about five claims per call on local models.
DEFAULT_CLAIMS_PER_CALL = 5.0
# Claims a draft yields per target word before decomposition counts them:
# about 3.5 claims per 20-word sentence.
_CLAIMS_PER_WORD = 0.175
# A repaired draft is decomposed again from scratch. In walkthrough Runs on a
# local model it yielded 1.3 to 1.9 times the claims of the draft before it.
_REPAIR_CLAIM_GROWTH = 1.5
# Finished calls a kind's recent pace covers. Paces drift within an Attempt:
# a resumed Attempt's first calls can hit the server's prompt cache.
_RECENT_CALLS = 5
# Verdicts that send a draft to a repair round.
_REPAIR_VERDICTS = frozenset({"insufficiently_supported", "contradicted"})
# Earlier Runs whose measured pace seeds the estimate.
_PRIOR_RUNS = 5
_CLAIM_ID = re.compile(r"^(?P<pass>.*)C\d+$")


def estimate_merge_calls(leaf_count: int, fanout: int) -> int:
    """Model calls to reduce `leaf_count` nodes to one root; single-child groups pass through."""
    calls = 0
    count = leaf_count
    while count > 1:
        groups = group_children(count, max(2, fanout))
        calls += sum(1 for group in groups if len(group) > 1)
        count = len(groups)
    return calls


def estimate_claims(target_words: int) -> int:
    """Claims a draft of `target_words` words yields, before decomposition counts them."""
    return max(1, math.ceil(_CLAIMS_PER_WORD * max(1, target_words)))


def classification_calls(claims: int, claims_per_call: float = DEFAULT_CLAIMS_PER_CALL) -> int:
    """Classification calls that check `claims` claims in batches."""
    return math.ceil(max(0, claims) / max(1.0, claims_per_call))


def estimate_verification_calls(
    target_words: int,
    *,
    repair_rounds: int = 0,
    claims_per_call: float = DEFAULT_CLAIMS_PER_CALL,
) -> dict[str, int]:
    """Verification calls by kind: one decomposition call and the claim batches of each
    pass, and for each repair round one repair call and another full pass."""
    claims = estimate_claims(target_words)
    rounds = max(0, repair_rounds)
    claim_calls = classification_calls(claims, claims_per_call) + rounds * classification_calls(
        math.ceil(claims * _REPAIR_CLAIM_GROWTH), claims_per_call
    )
    return {"verifying": 1 + 2 * rounds, "claim": claim_calls}


# --- ETA ------------------------------------------------------------------------


@dataclass(frozen=True)
class RemainingWork:
    """What the ETA needs to know about the work an Attempt has left."""

    strategy: str | None
    leaves_total: int | None
    leaves_finished: int = 0
    leaves_active: int = 0
    # Node counts of the planned merge levels, lowest level first.
    merge_level_sizes: tuple[int, ...] = ()
    merges_unfinished: int = 0
    merges_active: int = 0
    max_merge_children: int | None = None
    editorial_finished: bool = False
    editorial_active: bool = False
    verify: bool = False
    verification_finished: bool = False
    target_words: int = 300
    max_repair_passes: int = 0
    # Verification passes begun in this Attempt, and the current pass's claims.
    passes_seen: int = 0
    claims_total: int | None = None
    claims_sent: int = 0
    claims_finished: int = 0
    pass_needs_repair: bool = False
    # Unbound verification calls started since the current pass began or got
    # its last verdict: decomposition before a pass, repair after one.
    verifying_calls_started: int = 0
    claims_per_call: float = DEFAULT_CLAIMS_PER_CALL


@dataclass(frozen=True)
class RemainingCalls:
    """Model calls not started yet, by call kind."""

    by_kind: dict[str, int]
    estimated: bool
    repair_round_expected: bool = False

    @property
    def total(self) -> int:
        return sum(self.by_kind.values())


def remaining_model_calls(work: RemainingWork) -> RemainingCalls | None:
    """Model calls this Attempt has not started; None before planning."""
    by_kind = dict.fromkeys(CALL_KINDS, 0)
    estimated = False
    if work.strategy == "direct":
        by_kind["leaf"] = 0 if work.leaves_finished or work.leaves_active else 1
    elif work.strategy == "hierarchical" and work.leaves_total is not None:
        by_kind["leaf"] = max(0, work.leaves_total - work.leaves_finished - work.leaves_active)
        if work.merge_level_sizes:
            top = work.merge_level_sizes[-1]
            below = work.merge_level_sizes[-2] if len(work.merge_level_sizes) > 1 else work.leaves_total
            fanout = max(2, math.ceil(below / top)) if top else 2
        else:
            top = work.leaves_total
            fanout = work.max_merge_children or DEFAULT_ASSUMED_FANOUT
        unplanned = estimate_merge_calls(top, fanout) if top > 1 else 0
        estimated = unplanned > 0
        by_kind["merge"] = max(0, work.merges_unfinished - work.merges_active) + unplanned
    else:
        return None
    by_kind["editorial"] = 0 if work.editorial_finished or work.editorial_active else 1
    repair_expected = False
    if work.verify and not work.verification_finished:
        verifying, claim, verification_estimated, repair_expected = _remaining_verification(work)
        by_kind["verifying"] = verifying
        by_kind["claim"] = claim
        estimated = estimated or verification_estimated
    return RemainingCalls(by_kind, estimated, repair_expected)


def _remaining_verification(work: RemainingWork) -> tuple[int, int, bool, bool]:
    """(verifying calls, claim calls, estimated, repair round expected) still to start.

    A pass is one decomposition call and the claim batches. A pass that ends
    with an unsupported claim is followed by a repair round while repair
    passes remain: one repair call, then a full pass over the repaired draft,
    with more claims than the pass before it. Until the first pass has its
    verdicts, one repair round is expected, so a repair is not a surprise.
    """
    per_call = work.claims_per_call
    can_repair = work.max_repair_passes > max(0, work.passes_seen - 1)

    def repair_pass(claims: int) -> int:
        return classification_calls(math.ceil(claims * _REPAIR_CLAIM_GROWTH), per_call)

    if work.claims_total is None:
        claims = estimate_claims(work.target_words)
        verifying = max(0, 1 - work.verifying_calls_started)
        claim = classification_calls(claims, per_call)
        expected = work.max_repair_passes >= 1
        if expected:
            verifying += 2
            claim += repair_pass(claims)
        return verifying, claim, True, expected
    if work.claims_finished < work.claims_total:
        unsent = max(0, work.claims_total - work.claims_sent)
        claim = classification_calls(unsent, per_call)
        verifying = 0
        expected = work.passes_seen <= 1 and work.max_repair_passes >= 1
        if expected:
            verifying += 2
            claim += repair_pass(work.claims_total)
        return verifying, claim, unsent > 0 or expected, expected
    if work.pass_needs_repair and can_repair:
        verifying = max(0, 2 - work.verifying_calls_started)
        return verifying, repair_pass(work.claims_total), True, False
    return 0, 0, False, False


@dataclass
class _KindTimer:
    """Measured calls of one kind: count, the busy time at the last completion
    (time with at least one call of the kind running), and summed durations."""

    calls: int = 0
    items: int = 0
    busy_seconds: float = 0.0
    call_seconds: float = 0.0
    in_flight: int = 0
    _busy_running: float = 0.0
    _busy_since: float | None = None
    # Busy time at the start and at each of the latest finished calls.
    _marks: deque[float] = field(default_factory=lambda: deque([0.0], maxlen=_RECENT_CALLS + 1))

    @property
    def recent_seconds(self) -> float | None:
        """Busy time per call over the latest finished calls."""
        if len(self._marks) < 2:
            return None
        return (self._marks[-1] - self._marks[0]) / (len(self._marks) - 1)

    def start(self, now: float) -> None:
        self._advance(now)
        if self.in_flight == 0:
            self._busy_since = now
        self.in_flight += 1

    def finish(self, now: float, duration: float, *, ok: bool, items: int) -> None:
        self._advance(now)
        self.in_flight = max(0, self.in_flight - 1)
        if self.in_flight == 0:
            self._busy_since = None
        if ok:
            self._marks.append(self._busy_running)
            self.calls += 1
            self.items += items
            self.call_seconds += duration
            self.busy_seconds = self._busy_running

    def _advance(self, now: float) -> None:
        if self._busy_since is not None:
            self._busy_running += max(0.0, now - self._busy_since)
            self._busy_since = now


def _pace_of(pace: CallPace | None, *, recent: bool) -> float | None:
    if pace is None or pace.calls <= 0:
        return None
    if recent and pace.recent_seconds:
        return pace.recent_seconds
    return pace.seconds / pace.calls if pace.seconds > 0 else None


class _Paces:
    """Seconds per call by kind: this Attempt's measurements first, then the prior
    paces (the Run's earlier Attempts, then earlier Runs of the model)."""

    def __init__(self, measured: Mapping[str, CallPace], prior: Mapping[str, CallPace]) -> None:
        self._measured = measured
        self._prior = prior
        self.used_prior = False

    def pace(self, kind: str) -> float | None:
        """This Attempt's recent pace of the kind, else the prior average pace of
        it, then the same for related kinds, then for all calls together."""
        for kinds in ((kind,), _PACE_FALLBACK.get(kind, ())):
            for source, is_prior in ((self._measured, False), (self._prior, True)):
                for candidate in kinds:
                    seconds = _pace_of(source.get(candidate), recent=not is_prior)
                    if seconds is not None:
                        self.used_prior = self.used_prior or is_prior
                        return seconds
        for source, is_prior in ((self._measured, False), (self._prior, True)):
            pooled = CallPace(
                kind="all",
                calls=sum(pace.calls for pace in source.values()),
                seconds=sum(pace.seconds for pace in source.values()),
            )
            seconds = _pace_of(pooled, recent=False)
            if seconds is not None:
                self.used_prior = self.used_prior or is_prior
                return seconds
        return None


@dataclass(frozen=True)
class InFlightCall:
    kind: str
    elapsed_seconds: float


def estimate_eta(
    work: RemainingWork,
    *,
    measured: Mapping[str, CallPace],
    prior: Mapping[str, CallPace] | None = None,
    in_flight: tuple[InFlightCall, ...] = (),
    mean_seconds: Mapping[str, float] | None = None,
) -> tuple[float | None, str]:
    """Seconds left: the calls not started at their kind's measured pace, plus
    what the calls in flight are expected to take beyond their elapsed time.

    The pace of a kind is its busy time over its finished calls, so calls run
    in parallel count once. Kinds this Attempt has not measured take the prior
    pace (the Run's earlier Attempts, then earlier Runs of the same provider and
    model), then that of related kinds.
    """
    remaining = remaining_model_calls(work)
    if remaining is None:
        return None, "The estimate starts once the work is planned."
    paces = _Paces(measured, prior or {})
    seconds = 0.0
    for kind, count in remaining.by_kind.items():
        if count == 0:
            continue
        pace = paces.pace(kind)
        if pace is None:
            return None, "The estimate starts when the first model call finishes."
        seconds += count * pace
    by_kind: dict[str, list[float]] = {}
    for call in in_flight:
        by_kind.setdefault(call.kind, []).append(call.elapsed_seconds)
    for kind, elapsed in by_kind.items():
        mean = (mean_seconds or {}).get(kind) or paces.pace(kind)
        if mean is None:
            if remaining.total == 0:
                return None, "The estimate starts when the first model call finishes."
            continue
        # Calls of one kind run side by side, so their remainders overlap.
        seconds += sum(max(0.0, mean - value) for value in elapsed) / len(elapsed)
    if remaining.total == 0 and not in_flight:
        return 0.0, "No model calls left."
    return round(seconds, 1), _eta_basis(remaining, measured, paces.used_prior, len(in_flight))


def _eta_basis(
    remaining: RemainingCalls,
    measured: Mapping[str, CallPace],
    used_prior: bool,
    running: int,
) -> str:
    calls = remaining.total
    finished = sum(pace.calls for pace in measured.values())
    if calls == 0:
        head = "The last model call is running" if running == 1 else "The last model calls are running"
    else:
        noun = "call" if calls == 1 else "calls"
        about = "About " if remaining.estimated and calls > 1 else ""
        head = f"{about}{calls} more model {noun}"
    finished_noun = "call" if finished == 1 else "calls"
    if used_prior and finished:
        source = f"timed from the {finished} {finished_noun} this Attempt made and earlier Runs of this model"
    elif used_prior:
        source = "timed from earlier Runs of this model"
    else:
        source = f"timed from the {finished} {finished_noun} this Attempt made"
    basis = f"{head}, {source}."
    if remaining.repair_round_expected:
        basis += " This includes one repair round, in case verification finds unsupported sentences."
    return basis


def merge_paces(pace_lists: Iterable[Iterable[CallPace]]) -> dict[str, CallPace]:
    """Sum several lists of measured paces by kind."""
    totals: dict[str, CallPace] = {}
    for paces in pace_lists:
        for pace in paces:
            known = totals.get(pace.kind)
            totals[pace.kind] = (
                pace
                if known is None
                else CallPace(
                    kind=pace.kind,
                    calls=known.calls + pace.calls,
                    seconds=known.seconds + pace.seconds,
                    items=known.items + pace.items,
                    call_seconds=known.call_seconds + pace.call_seconds,
                )
            )
    return totals


def measured_paces(connection: sqlite3.Connection, *, provider: str, model: str) -> dict[str, CallPace]:
    """Paces measured by the latest Runs of this provider and model, from their snapshots."""
    rows = connection.execute(
        """
        SELECT progress_json FROM runs
        WHERE progress_json IS NOT NULL
          AND COALESCE(json_extract(config_json, '$.provider'), 'ollama') = ?
          AND json_extract(config_json, '$.model') = ?
          AND progress_json LIKE '%"call_paces":[{%'
        ORDER BY updated_at DESC LIMIT ?
        """,
        (provider, model, _PRIOR_RUNS),
    ).fetchall()
    snapshots = []
    for row in rows:
        try:
            snapshots.append(RunProgress.model_validate_json(row[0]).call_paces)
        except ValidationError:
            continue
    return merge_paces(snapshots)


_PACE_LIST = TypeAdapter(list[CallPace])


def keep_attempt_paces(
    connection: sqlite3.Connection, run_id: str, attempt: sqlite3.Row | None
) -> None:
    """Copy the paces in the Run's snapshot to the Attempt it belongs to, before a
    Resume clears the snapshot, so the next Attempt starts from them."""
    if attempt is None:
        return
    row = connection.execute("SELECT progress_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None or not row[0]:
        return
    try:
        snapshot = RunProgress.model_validate_json(row[0])
    except ValidationError:
        return
    if snapshot.attempt_number != attempt["attempt_number"] or not snapshot.call_paces:
        return
    connection.execute(
        "UPDATE run_attempts SET call_paces_json = ? WHERE attempt_id = ?",
        (_PACE_LIST.dump_json(snapshot.call_paces).decode(), attempt["attempt_id"]),
    )


def earlier_attempt_paces(
    connection: sqlite3.Connection, run_id: str, attempt_number: int
) -> dict[str, CallPace]:
    """Paces the Run's Attempts before `attempt_number` measured, summed by kind."""
    pace_lists = []
    for row in connection.execute(
        "SELECT call_paces_json FROM run_attempts "
        "WHERE run_id = ? AND attempt_number < ? AND call_paces_json IS NOT NULL",
        (run_id, attempt_number),
    ):
        try:
            pace_lists.append(_PACE_LIST.validate_json(row[0]))
        except ValidationError:
            continue
    return merge_paces(pace_lists)


def claims_per_call(paces: Mapping[str, CallPace]) -> float | None:
    pace = paces.get("claim")
    if pace is None or pace.calls == 0 or pace.items == 0:
        return None
    return pace.items / pace.calls


def planned_calls(
    *,
    leaves: int,
    merges: int,
    verify: bool,
    target_words: int,
    max_repair_passes: int,
    claims_per_call: float = DEFAULT_CLAIMS_PER_CALL,
) -> dict[str, int]:
    """Model calls a whole Run makes by kind, with one repair round when repairs are on."""
    by_kind = dict.fromkeys(CALL_KINDS, 0)
    by_kind.update(leaf=leaves, merge=merges, editorial=1)
    if verify:
        by_kind.update(
            estimate_verification_calls(
                target_words,
                repair_rounds=1 if max_repair_passes >= 1 else 0,
                claims_per_call=claims_per_call,
            )
        )
    return by_kind


def estimate_seconds(by_kind: Mapping[str, int], paces: Mapping[str, CallPace]) -> float | None:
    """Seconds for these calls at the measured paces; None when nothing was measured."""
    timing = _Paces({}, paces)
    seconds = 0.0
    for kind, count in by_kind.items():
        if count == 0:
            continue
        pace = timing.pace(kind)
        if pace is None:
            return None
        seconds += count * pace
    return round(seconds, 1)


# --- Live tracker -----------------------------------------------------------------


@dataclass
class _Tracked:
    kind: str
    level: int
    state: str  # pending | active | completed | reused | failed


@dataclass
class _Call:
    kind: str
    started: float
    claims: tuple[str, ...]
    # The "Working on" entry of a call no item stands for.
    current_id: str | None


@dataclass
class _Pass:
    """Claims of one verification pass in this Attempt."""

    prefix: str
    total: int | None = None
    sent: set[str] = field(default_factory=set)
    checked: set[str] = field(default_factory=set)
    verdicts: dict[str, str] = field(default_factory=dict)

    @property
    def finished(self) -> bool:
        return self.total is not None and len(self.verdicts) >= self.total

    @property
    def done(self) -> int:
        return len(self.checked | self.verdicts.keys())


# Labels for "Working on" while a call no item stands for is running.
_CALL_LABELS: dict[str, str] = {
    COMPRESSION_SCHEMA_NAME: "Shortening the summary toward the target length",
    "verification_claim_anchors": "Splitting the draft into claims",
    "verification_claim_findings": "Rechecking claims against the Document",
    "verification_repairs": "Repairing unsupported sentences",
    "verification_rewrites": "Rewriting unsupported sentences",
}
_DEFAULT_CALL_LABEL = "Waiting for the model"
# Kinds of items whose model call follows their `active` event.
_BOUND_KINDS = frozenset({"leaf", "merge", "editorial", "claim"})


class ProgressTracker:
    """Counters for one Attempt, fed by observer callbacks and model call timings.

    Not thread-safe: the worker serializes callbacks before applying them.
    """

    def __init__(
        self,
        *,
        attempt_number: int,
        started_at: str,
        verify: bool,
        target_words: int,
        max_merge_children: int | None,
        max_repair_passes: int = 0,
        prior_paces: Mapping[str, CallPace] | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.attempt_number = attempt_number
        self.started_at = started_at
        self._verify = verify
        self._target_words = target_words
        self._max_merge_children = max_merge_children
        self._max_repair_passes = max_repair_passes
        self._prior = dict(prior_paces or {})
        self._clock = clock
        self._stages: dict[str, StageProgress] = {
            stage: StageProgress(stage=stage, state="pending") for stage in STAGES
        }
        self._stage: str | None = None
        self.strategy: str | None = None
        self._leaf_total: int | None = None
        self._leaves: dict[str, _Tracked] = {}
        self._merges: dict[str, _Tracked] = {}
        self._editorial_finished = False
        self._claims_seen = False
        self._pass: _Pass | None = None
        self._passes_seen = 0
        self._current: dict[str, CurrentItem] = {}
        # Items whose `active` event came on a thread that has not called yet.
        self._unbound: dict[int, dict[str, str]] = {}
        self._calls: dict[int, _Call] = {}
        self._next_call = 0
        self._timers: dict[str, _KindTimer] = {kind: _KindTimer() for kind in CALL_KINDS}
        self._verifying_started = 0
        self._verifying_mark = 0
        # Set for a study summary, whose few long calls give no pace to measure.
        self.expected_seconds: float | None = None

    @property
    def stage(self) -> str | None:
        return self._stage

    def current_label(self) -> str | None:
        """Label of the only item in progress, or None when zero or several are."""
        if len(self._current) != 1:
            return None
        return next(iter(self._current.values())).label

    def on_stage(self, event: StageEvent) -> bool:
        """Apply a stage event; True when the stage or its state changed."""
        name = event.stage.value
        previous = self._stages[name]
        self._stages[name] = StageProgress(
            stage=name,
            state=event.state,
            completed=event.completed,
            total=event.total,
            detail=event.detail,
        )
        if event.state == "active" or self._stage is None:
            changed_stage = self._stage != name
            self._stage = name
        else:
            changed_stage = False
        if event.stage is StageName.PREPARING and event.state == "completed":
            if event.detail in ("direct", "hierarchical"):
                self.strategy = event.detail
        if event.stage is StageName.SUMMARIZING and event.total is not None:
            self._leaf_total = event.total
        if event.state != "active" and event.stage.value == self._stage:
            self._drop_current_of_stage(name)
        return changed_stage or previous.state != event.state

    def on_segments(self, segments: tuple[SegmentInfo, ...]) -> None:
        if segments and self._leaf_total is None:
            self._leaf_total = len(segments)

    def on_item(self, event: ItemEvent, label: str, *, thread: int | None = None) -> None:
        thread = get_ident() if thread is None else thread
        if event.kind == "claim":
            self._on_claim(event)
        elif event.kind == "editorial":
            if event.state in ("completed", "reused"):
                self._editorial_finished = True
        elif event.kind == "leaf":
            if event.total is not None:
                self._leaf_total = event.total
            self._track(self._leaves, event)
        else:
            self._track(self._merges, event)
        self._apply_current(event, label, thread)

    # Model calls, reported by the worker's provider wrapper.

    def on_call_started(self, schema_name: str | None = None, *, thread: int | None = None) -> int:
        """A model call started on `thread`; returns a token for `on_call_finished`."""
        thread = get_ident() if thread is None else thread
        now = self._clock()
        unbound = self._unbound.pop(thread, {})
        claims = tuple(work_id for work_id, kind in unbound.items() if kind == "claim")
        current_id = None
        if claims:
            kind = "claim"
        elif unbound:
            kind = next(reversed(unbound.values()))
        else:
            verifying = self._stages["verifying"].state == "active"
            kind = "verifying" if verifying else "other"
            current_id = f"call-{self._next_call}"
            self._current[current_id] = CurrentItem(
                kind="call",
                work_id=current_id,
                label=_CALL_LABELS.get(schema_name or "", _DEFAULT_CALL_LABEL),
                started_at=now_iso(),
            )
        if kind == "verifying":
            self._verifying_started += 1
        token = self._next_call
        self._next_call += 1
        self._calls[token] = _Call(kind=kind, started=now, claims=claims, current_id=current_id)
        self._timers[kind].start(now)
        return token

    def on_call_finished(self, token: int, *, ok: bool = True) -> None:
        call = self._calls.pop(token, None)
        if call is None:
            return
        now = self._clock()
        self._timers[call.kind].finish(
            now, now - call.started, ok=ok, items=len(call.claims)
        )
        if call.current_id is not None:
            self._current.pop(call.current_id, None)
        if ok and call.claims and self._pass is not None:
            # The model has answered for these claims; their verdicts follow
            # when the pass has every answer.
            for work_id in call.claims:
                if _claim_pass(work_id) == self._pass.prefix:
                    self._pass.checked.add(work_id)
                    self._current.pop(work_id, None)

    def _on_claim(self, event: ItemEvent) -> None:
        prefix = _claim_pass(event.work_id)
        current = self._pass
        if event.state == "active" and (
            current is None
            or current.prefix != prefix
            or (event.order == 0 and event.work_id in current.verdicts)
        ):
            current = self._pass = _Pass(prefix=prefix)
            self._passes_seen += 1
            self._verifying_mark = self._verifying_started
        if current is None:
            return
        self._claims_seen = True
        if event.total is not None:
            current.total = event.total
        if event.state in ("active", "retrying"):
            current.sent.add(event.work_id)
        elif event.state in ("completed", "failed"):
            was_finished = current.finished
            current.verdicts[event.work_id] = (
                event.message or "" if event.state == "completed" else "failed"
            )
            if current.finished and not was_finished:
                self._verifying_mark = self._verifying_started

    def _track(self, items: dict[str, _Tracked], event: ItemEvent) -> None:
        state = "pending" if event.state == "planned" else "active" if event.state == "retrying" else event.state
        known = items.get(event.work_id)
        if known is not None and event.state == "planned" and known.state in ("completed", "reused"):
            return
        level = event.level if event.level is not None else (known.level if known else 0)
        items[event.work_id] = _Tracked(kind=event.kind, level=level, state=state)

    def _apply_current(self, event: ItemEvent, label: str, thread: int) -> None:
        if event.state in ("active", "retrying"):
            existing = self._current.get(event.work_id)
            self._current[event.work_id] = CurrentItem(
                kind=event.kind,
                work_id=event.work_id,
                label=label,
                started_at=existing.started_at if existing else now_iso(),
                attempt=event.attempt if event.state == "retrying" else (existing.attempt if existing else None),
            )
            if event.kind in _BOUND_KINDS:
                self._unbound.setdefault(thread, {})[event.work_id] = event.kind
            return
        if event.state in ("completed", "reused", "failed"):
            self._current.pop(event.work_id, None)
            self._forget_unbound(event.work_id)

    def _forget_unbound(self, work_id: str) -> None:
        for thread in [key for key, items in self._unbound.items() if work_id in items]:
            del self._unbound[thread][work_id]
            if not self._unbound[thread]:
                del self._unbound[thread]

    def _drop_current_of_stage(self, stage: str) -> None:
        kinds = {
            "summarizing": {"leaf"},
            "merging": {"merge", "passthrough"},
            "writing": {"editorial"},
            "verifying": {"claim"},
        }.get(stage, set())
        for work_id in [key for key, item in self._current.items() if item.kind in kinds]:
            self._current.pop(work_id)
            self._forget_unbound(work_id)

    def clear_current(self) -> None:
        """An Attempt ended: nothing is in progress anymore."""
        self._current.clear()
        self._unbound.clear()
        now = self._clock()
        for token in list(self._calls):
            call = self._calls.pop(token)
            self._timers[call.kind].finish(now, now - call.started, ok=False, items=0)

    def call_paces(self) -> list[CallPace]:
        return [
            CallPace(
                kind=kind,
                calls=timer.calls,
                seconds=round(timer.busy_seconds, 3),
                items=timer.items,
                call_seconds=round(timer.call_seconds, 3),
                recent_seconds=(
                    round(timer.recent_seconds, 3) if timer.recent_seconds is not None else None
                ),
            )
            for kind, timer in self._timers.items()
            if timer.calls > 0
        ]

    def remaining_work(self) -> RemainingWork:
        levels: dict[int, int] = {}
        for item in self._merges.values():
            levels[item.level] = levels.get(item.level, 0) + 1
        active_kinds = [item.kind for item in self._current.values()]
        measured = {pace.kind: pace for pace in self.call_paces()}
        per_call = claims_per_call(measured) or claims_per_call(self._prior) or DEFAULT_CLAIMS_PER_CALL
        current = self._pass
        return RemainingWork(
            strategy=self.strategy,
            leaves_total=self._leaf_total,
            leaves_finished=sum(
                1 for item in self._leaves.values() if item.state in ("completed", "reused")
            ),
            leaves_active=active_kinds.count("leaf"),
            merge_level_sizes=tuple(levels[level] for level in sorted(levels)),
            merges_unfinished=sum(
                1
                for item in self._merges.values()
                if item.kind == "merge" and item.state not in ("completed", "reused")
            ),
            merges_active=active_kinds.count("merge"),
            max_merge_children=self._max_merge_children,
            editorial_finished=self._editorial_finished,
            editorial_active="editorial" in active_kinds,
            verify=self._verify,
            verification_finished=self._stages["verifying"].state == "completed",
            target_words=self._target_words,
            max_repair_passes=self._max_repair_passes,
            passes_seen=self._passes_seen,
            claims_total=current.total if current else None,
            claims_sent=len(current.sent) if current else 0,
            claims_finished=len(current.verdicts) if current else 0,
            pass_needs_repair=bool(
                current and any(verdict in _REPAIR_VERDICTS for verdict in current.verdicts.values())
            ),
            verifying_calls_started=self._verifying_started - self._verifying_mark,
            claims_per_call=per_call,
        )

    def snapshot(self, cursor: int) -> RunProgress:
        leaves = _counts(self._leaves.values(), self._leaf_total)
        merges = _counts(self._merges.values(), len(self._merges) if self._merges else None)
        levels: dict[int, list[int]] = {}
        for item in self._merges.values():
            done_total = levels.setdefault(item.level, [0, 0])
            done_total[1] += 1
            if item.state in ("completed", "reused"):
                done_total[0] += 1
        current_pass = self._pass
        claims = CountProgress(
            done=current_pass.done if current_pass else 0,
            total=current_pass.total if current_pass else None,
            failed=(
                sum(1 for verdict in current_pass.verdicts.values() if verdict == "failed")
                if current_pass
                else 0
            ),
        )
        stages = []
        for name in STAGES:
            stage = self._stages[name]
            if name == "summarizing" and self._leaves:
                stage = stage.model_copy(update={"completed": leaves.done, "total": leaves.total})
            elif name == "merging" and self._merges:
                stage = stage.model_copy(update={"completed": merges.done, "total": merges.total})
            elif name == "verifying" and self._claims_seen:
                stage = stage.model_copy(update={"completed": claims.done, "total": claims.total})
            stages.append(stage)
        now = self._clock()
        paces = self.call_paces()
        eta, basis = estimate_eta(
            self.remaining_work(),
            measured={pace.kind: pace for pace in paces},
            prior=self._prior,
            in_flight=tuple(
                InFlightCall(call.kind, max(0.0, now - call.started)) for call in self._calls.values()
            ),
            mean_seconds={
                pace.kind: pace.call_seconds / pace.calls for pace in paces if pace.calls
            },
        )
        elapsed = elapsed_since(self.started_at)
        if self.expected_seconds is not None:
            eta = max(0.0, self.expected_seconds - (elapsed or 0.0))
            basis = "Estimated from the length of the reading."
        current = sorted(self._current.values(), key=lambda item: item.started_at or "")
        return RunProgress(
            cursor=cursor,
            attempt_number=self.attempt_number,
            started_at=self.started_at,
            elapsed_seconds=elapsed,
            stage=self._stage,
            stages=stages,
            leaves=leaves,
            merges=merges,
            merge_levels=[
                LevelProgress(level=level, done=done, total=total)
                for level, (done, total) in sorted(levels.items())
            ],
            claims=claims,
            current_items=current[:_MAX_CURRENT_ITEMS],
            eta_seconds=eta,
            eta_basis=basis,
            call_paces=paces,
        )


def _claim_pass(work_id: str) -> str:
    """The pass part of a claim id: `V02` of `V02C000003`."""
    match = _CLAIM_ID.match(work_id)
    return match.group("pass") if match else ""


def _counts(items, total: int | None) -> CountProgress:
    done = reused = failed = 0
    for item in items:
        if item.state in ("completed", "reused"):
            done += 1
            reused += item.state == "reused"
        elif item.state == "failed":
            failed += 1
    return CountProgress(done=done, total=total, reused=reused, failed=failed)


# --- Reading snapshots ---------------------------------------------------------------


def empty_progress(*, attempt_number: int | None, completed: bool = False) -> RunProgress:
    state = "completed" if completed else "pending"
    return RunProgress(
        cursor=0,
        attempt_number=attempt_number,
        stages=[StageProgress(stage=stage, state=state) for stage in STAGES],
    )


def read_progress(
    run: sqlite3.Row, attempt: sqlite3.Row | None, *, earlier_attempts_seconds: float = 0.0
) -> RunProgress:
    """The stored snapshot, normalized for the Run's current state.

    Active Runs get a fresh `elapsed_seconds`; finished Runs show no items in
    progress and no ETA, and legacy completed Runs without a snapshot show
    every stage completed. `earlier_attempts_seconds` is the time the Run's
    earlier Attempts ran.
    """
    attempt_number = attempt["attempt_number"] if attempt is not None else None
    progress: RunProgress | None = None
    if run["progress_json"]:
        try:
            progress = RunProgress.model_validate_json(run["progress_json"])
        except ValidationError:
            progress = None
    if progress is not None and progress.attempt_number != attempt_number:
        progress = None
    if progress is None:
        progress = empty_progress(
            attempt_number=attempt_number, completed=run["state"] == "completed"
        )
    started_at = attempt["started_at"] if attempt is not None else progress.started_at
    earlier = round(max(0.0, earlier_attempts_seconds), 1)
    if run["state"] in ACTIVE_RUN_STATES:
        return progress.model_copy(
            update={
                "started_at": started_at,
                "elapsed_seconds": elapsed_since(started_at),
                "earlier_attempts_seconds": earlier,
            }
        )
    ended_at = attempt["ended_at"] if attempt is not None else None
    return progress.model_copy(
        update={
            "started_at": started_at,
            "elapsed_seconds": (
                elapsed_since(started_at, ended_at) if ended_at else progress.elapsed_seconds
            ),
            "earlier_attempts_seconds": earlier,
            "current_items": [],
            "eta_seconds": None,
            "eta_basis": None,
        }
    )


def earlier_attempts_seconds(connection: sqlite3.Connection, run_id: str, attempt_number: int) -> float:
    """Time the Attempts before `attempt_number` ran; an Attempt without an end counts nothing."""
    total = 0.0
    for row in connection.execute(
        "SELECT started_at, ended_at FROM run_attempts WHERE run_id = ? AND attempt_number < ?",
        (run_id, attempt_number),
    ):
        if row[0] and row[1]:
            total += elapsed_since(row[0], row[1]) or 0.0
    return total

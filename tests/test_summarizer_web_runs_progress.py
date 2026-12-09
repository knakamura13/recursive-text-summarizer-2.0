"""Run progress: the call estimates, the live tracker and its ETA, and snapshot reads."""

from __future__ import annotations

import json
import sqlite3

import pytest

from summarizer.runtime.observers import ItemEvent, StageEvent, StageName
from summarizer_web.models.api import CallPace, CurrentItem, RunProgress, StageProgress
from summarizer_web.services.progress_service import (
    STAGES,
    ProgressTracker,
    RemainingWork,
    earlier_attempts_seconds,
    estimate_merge_calls,
    estimate_seconds,
    measured_paces,
    planned_calls,
    read_progress,
    remaining_model_calls,
)


@pytest.mark.parametrize(
    ("leaves", "fanout", "calls"),
    [(1, 8, 0), (2, 8, 1), (8, 2, 7), (3, 2, 2), (10, 4, 4), (10, 8, 3)],
)
def test_merge_call_estimate_counts_only_real_merges(leaves: int, fanout: int, calls: int) -> None:
    assert estimate_merge_calls(leaves, fanout) == calls


def _leaf(order: int, state: str, *, total: int = 3, **extra) -> ItemEvent:
    return ItemEvent(
        kind="leaf",
        work_id=f"L0N{order + 1:04d}",
        state=state,
        stage=StageName.SUMMARIZING,
        level=0,
        order=order,
        total=total,
        covered_segment_ids=(f"S{order + 1:06d}",),
        **extra,
    )


def test_planned_calls_count_requests_with_claim_batches_and_one_repair_round() -> None:
    # 300 words: about 53 claims, 11 batches of 5. The repair round adds a
    # repair call, a decomposition call and 16 batches for 80 claims.
    assert planned_calls(
        leaves=1, merges=0, verify=True, target_words=300, max_repair_passes=1
    ) == {"leaf": 1, "merge": 0, "editorial": 1, "claim": 27, "verifying": 3, "other": 0}
    assert sum(
        planned_calls(leaves=1, merges=0, verify=True, target_words=300, max_repair_passes=0).values()
    ) == 14
    assert sum(
        planned_calls(leaves=1, merges=0, verify=False, target_words=300, max_repair_passes=1).values()
    ) == 2


def test_preflight_time_prices_each_call_kind_at_its_measured_pace() -> None:
    paces = {
        "leaf": CallPace(kind="leaf", calls=2, seconds=100.0),
        "editorial": CallPace(kind="editorial", calls=1, seconds=14.0),
        "claim": CallPace(kind="claim", calls=10, seconds=200.0, items=50),
    }
    calls = {"leaf": 1, "merge": 0, "editorial": 1, "claim": 4, "verifying": 1, "other": 0}
    # Verifying calls borrow the claim pace.
    assert estimate_seconds(calls, paces) == 50.0 + 14.0 + 4 * 20.0 + 20.0
    assert estimate_seconds(calls, {}) is None


def test_remaining_calls_before_merges_are_planned_estimate_the_merge_levels() -> None:
    work = RemainingWork(strategy="hierarchical", leaves_total=10, leaves_finished=4, leaves_active=1)
    remaining = remaining_model_calls(work)
    # 5 leaves not started + 3 estimated merges (fan-in 8: 10 -> 2 -> 1) + editorial.
    assert (remaining.by_kind["leaf"], remaining.by_kind["merge"], remaining.by_kind["editorial"]) == (5, 3, 1)
    assert remaining.estimated
    assert remaining_model_calls(RemainingWork(strategy=None, leaves_total=None)) is None


def test_remaining_calls_use_the_observed_fan_in_of_planned_levels() -> None:
    work = RemainingWork(
        strategy="hierarchical",
        leaves_total=10,
        leaves_finished=10,
        merge_level_sizes=(3,),
        merges_unfinished=2,
    )
    # Fan-in ceil(10 / 3) = 4 leaves one more merge above the 3 planned nodes.
    assert remaining_model_calls(work).total == 2 + 1 + 1
    at_root = RemainingWork(
        strategy="hierarchical",
        leaves_total=10,
        leaves_finished=10,
        merge_level_sizes=(3, 1),
        merges_unfinished=1,
        merges_active=1,
    )
    remaining = remaining_model_calls(at_root)
    assert (remaining.total, remaining.estimated) == (1, False)


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _tracker(
    clock: FakeClock,
    *,
    strategy: str = "direct",
    verify: bool = True,
    repairs: int = 1,
    prior: dict[str, CallPace] | None = None,
    max_merge_children: int | None = None,
    attempt: int = 1,
) -> ProgressTracker:
    tracker = ProgressTracker(
        attempt_number=attempt,
        started_at="2026-12-08T00:00:00+00:00",
        verify=verify,
        target_words=300,
        max_merge_children=max_merge_children,
        max_repair_passes=repairs,
        prior_paces=prior,
        clock=clock,
    )
    tracker.on_stage(StageEvent(StageName.PREPARING, "completed", detail=strategy))
    return tracker


def _call(tracker: ProgressTracker, clock: FakeClock, seconds: float, schema: str | None = None) -> None:
    token = tracker.on_call_started(schema, thread=0)
    clock.now += seconds
    tracker.on_call_finished(token)


def _whole(state: str, *, kind: str = "leaf") -> ItemEvent:
    if kind == "editorial":
        return ItemEvent(kind="editorial", work_id="editorial-final", state=state, stage=StageName.WRITING)
    return ItemEvent(
        kind="leaf", work_id="L0N0001", state=state, stage=StageName.SUMMARIZING, level=0, order=0, total=1
    )


def _claim(number: int, state: str, *, total: int, round_: int = 1, message: str | None = None) -> ItemEvent:
    return ItemEvent(
        kind="claim",
        work_id=f"V{round_:02d}C{number:06d}",
        state=state,
        stage=StageName.VERIFYING,
        order=number - 1,
        total=total,
        message=message,
    )


def _check(
    tracker: ProgressTracker,
    clock: FakeClock,
    numbers: range,
    *,
    total: int,
    round_: int = 1,
    seconds: float = 20.0,
) -> None:
    """One classification call that checks a batch of claims."""
    for number in numbers:
        tracker.on_item(_claim(number, "active", total=total, round_=round_), f"Claim {number}", thread=0)
    _call(tracker, clock, seconds, "verification_claim_findings")


def _slow_direct_run(clock: FakeClock, **options) -> ProgressTracker:
    """A local model: a 50 s whole-document call, a 14 s editorial, a 16 s decomposition."""
    tracker = _tracker(clock, **options)
    tracker.on_stage(StageEvent(StageName.SUMMARIZING, "active", total=1))
    tracker.on_item(_whole("planned"), "Whole document", thread=0)
    tracker.on_item(_whole("active"), "Whole document", thread=0)
    _call(tracker, clock, 50.0, "leaf_summary")
    tracker.on_item(_whole("completed"), "Whole document", thread=0)
    tracker.on_stage(StageEvent(StageName.SUMMARIZING, "completed", completed=1, total=1))
    tracker.on_stage(StageEvent(StageName.WRITING, "active"))
    tracker.on_item(_whole("active", kind="editorial"), "Final summary draft", thread=0)
    _call(tracker, clock, 14.0, "final_editorial_draft")
    tracker.on_item(_whole("completed", kind="editorial"), "Final summary draft", thread=0)
    tracker.on_stage(StageEvent(StageName.WRITING, "completed"))
    tracker.on_stage(StageEvent(StageName.VERIFYING, "active", detail="Decomposing claims"))
    _call(tracker, clock, 16.0, "verification_claim_anchors")
    tracker.on_stage(StageEvent(StageName.VERIFYING, "active", detail="Assessing claims"))
    return tracker


def test_eta_on_a_slow_local_model_times_claim_batches_not_one_call_per_claim() -> None:
    clock = FakeClock()
    tracker = _slow_direct_run(clock)
    _check(tracker, clock, range(1, 6), total=29)
    _check(tracker, clock, range(6, 11), total=29)

    progress = tracker.snapshot(cursor=1)
    # Verdicts come only at the end of the pass, but the batches are timed:
    # 19 unsent claims are 4 batches at 20 s, and the expected repair round
    # is a repair and a decomposition call at 16 s and 9 batches for 44 claims.
    assert progress.eta_seconds == 13 * 20.0 + 2 * 16.0
    assert progress.eta_basis == (
        "About 15 more model calls, timed from the 5 calls this Attempt made. "
        "This includes one repair round, in case verification finds unsupported sentences."
    )

    # A batch in flight for 10 s of its 20 s: the estimate keeps falling.
    for number in range(11, 16):
        tracker.on_item(_claim(number, "active", total=29), f"Claim {number}", thread=0)
    tracker.on_call_started("verification_claim_findings", thread=0)
    clock.now += 10.0
    assert tracker.snapshot(cursor=2).eta_seconds == 12 * 20.0 + 2 * 16.0 + 10.0


def test_claims_count_as_checked_when_their_call_finishes() -> None:
    clock = FakeClock()
    tracker = _slow_direct_run(clock)
    _check(tracker, clock, range(1, 6), total=54, round_=2)
    for number in range(6, 11):
        tracker.on_item(_claim(number, "active", total=54, round_=2), f"Claim {number}", thread=0)
    tracker.on_call_started("verification_claim_findings", thread=0)

    progress = tracker.snapshot(cursor=1)
    assert (progress.claims.done, progress.claims.total) == (5, 54)
    verifying = next(stage for stage in progress.stages if stage.stage == "verifying")
    assert (verifying.completed, verifying.total) == (5, 54)
    # Only the batch the model is answering is in progress.
    assert [item.work_id for item in progress.current_items] == [
        f"V02C{number:06d}" for number in range(6, 11)
    ]


def test_a_reask_of_the_first_claim_keeps_the_pass() -> None:
    clock = FakeClock()
    tracker = _slow_direct_run(clock)
    _check(tracker, clock, range(1, 6), total=10)
    _check(tracker, clock, range(6, 11), total=10)
    _check(tracker, clock, range(1, 3), total=10, seconds=5.0)

    progress = tracker.snapshot(cursor=1)
    assert (progress.claims.done, progress.claims.total) == (10, 10)


def _finish_pass(tracker: ProgressTracker, total: int, unsupported: int, *, round_: int = 1) -> None:
    for number in range(1, total + 1):
        verdict = "insufficiently_supported" if number <= unsupported else "supported"
        tracker.on_item(
            _claim(number, "completed", total=total, round_=round_, message=verdict),
            f"Claim {number}",
            thread=0,
        )


def test_a_pass_with_unsupported_claims_counts_its_repair_round() -> None:
    clock = FakeClock()
    tracker = _slow_direct_run(clock)
    for start in range(1, 31, 5):
        _check(tracker, clock, range(start, start + 5), total=30)
    _finish_pass(tracker, 30, unsupported=2)

    progress = tracker.snapshot(cursor=1)
    # A repair call, a decomposition call, and 9 batches for about 45 claims.
    assert progress.eta_seconds == 9 * 20.0 + 2 * 16.0
    assert progress.eta_basis == "About 11 more model calls, timed from the 9 calls this Attempt made."

    tracker.on_stage(StageEvent(StageName.VERIFYING, "active", detail="Repair pass 1"))
    tracker.on_call_started("verification_repairs", thread=0)
    clock.now += 5.0
    # The repair call is 5 s into its expected 16 s.
    assert tracker.snapshot(cursor=2).eta_seconds == 9 * 20.0 + 16.0 + 11.0


def test_a_clean_pass_and_a_last_repair_round_leave_no_calls() -> None:
    clock = FakeClock()
    clean = _slow_direct_run(clock)
    _check(clean, clock, range(1, 6), total=5)
    _finish_pass(clean, 5, unsupported=0)
    assert clean.snapshot(cursor=1).eta_seconds == 0.0

    clock = FakeClock()
    repaired = _slow_direct_run(clock, repairs=1)
    _check(repaired, clock, range(1, 6), total=5)
    _finish_pass(repaired, 5, unsupported=1)
    _call(repaired, clock, 16.0, "verification_repairs")
    _call(repaired, clock, 16.0, "verification_claim_anchors")
    _check(repaired, clock, range(1, 6), total=5, round_=2)
    _finish_pass(repaired, 5, unsupported=1, round_=2)
    # The one repair pass is used, so the second pass's failures end verification.
    assert repaired.snapshot(cursor=2).eta_seconds == 0.0


def test_resume_estimates_from_earlier_paces_before_its_first_call_finishes() -> None:
    clock = FakeClock()
    prior = {
        "leaf": CallPace(kind="leaf", calls=1, seconds=50.0),
        "editorial": CallPace(kind="editorial", calls=1, seconds=14.0),
        "verifying": CallPace(kind="verifying", calls=1, seconds=16.0),
        "claim": CallPace(kind="claim", calls=6, seconds=120.0, items=29),
    }
    tracker = _tracker(clock, prior=prior, attempt=2)
    tracker.on_stage(StageEvent(StageName.SUMMARIZING, "active", total=1))
    tracker.on_item(_whole("reused"), "Whole document", thread=0)
    tracker.on_item(_whole("reused", kind="editorial"), "Final summary draft", thread=0)
    tracker.on_stage(StageEvent(StageName.VERIFYING, "active", detail="Decomposing claims"))
    tracker.on_call_started("verification_claim_anchors", thread=0)
    clock.now += 3.0

    progress = tracker.snapshot(cursor=1)
    # About 53 claims at the earlier 29 claims per 6 calls: 11 batches, then a
    # repair round of 2 calls and 17 batches, at 20 s a batch and 16 s a call.
    # The decomposition call in flight has 13 s of its 16 s left.
    assert progress.eta_seconds == 28 * 20.0 + 2 * 16.0 + 13.0
    assert progress.eta_basis == (
        "About 30 more model calls, timed from earlier Runs of this model. "
        "This includes one repair round, in case verification finds unsupported sentences."
    )
    assert progress.leaves.reused == 1


def test_eta_with_two_concurrent_calls_uses_throughput_not_call_duration() -> None:
    clock = FakeClock()
    tracker = _tracker(clock, strategy="hierarchical", verify=False, max_merge_children=6)
    tracker.on_stage(StageEvent(StageName.SUMMARIZING, "active", total=6))
    for order in range(2):
        tracker.on_item(_leaf(order, "active", total=6), f"Segment {order + 1}", thread=order + 1)
    first = tracker.on_call_started("leaf_summary", thread=1)
    second = tracker.on_call_started("leaf_summary", thread=2)
    clock.now += 10.0
    for order, token in enumerate((first, second)):
        tracker.on_call_finished(token)
        tracker.on_item(_leaf(order, "completed", total=6, summary={}), f"Segment {order + 1}", thread=order + 1)

    progress = tracker.snapshot(cursor=1)
    # Each call took 10 s, but two ran at once: one finished per 5 s. Left:
    # 4 leaves, 1 merge (all 6 leaves fit one group), and the editorial.
    assert progress.eta_seconds == 30.0
    [leaf_pace] = progress.call_paces
    assert (leaf_pace.kind, leaf_pace.calls, leaf_pace.seconds, leaf_pace.call_seconds) == ("leaf", 2, 10.0, 20.0)


def test_a_call_without_an_item_shows_under_working_on() -> None:
    clock = FakeClock()
    tracker = _slow_direct_run(clock, verify=False)
    tracker.on_stage(StageEvent(StageName.VERIFYING, "skipped"))
    token = tracker.on_call_started("compression_draft", thread=0)

    [current] = tracker.snapshot(cursor=1).current_items
    assert (current.kind, current.label) == ("call", "Shortening the summary toward the target length")

    clock.now += 30.0
    tracker.on_call_finished(token)
    progress = tracker.snapshot(cursor=2)
    assert progress.current_items == []
    assert {pace.kind: pace.calls for pace in progress.call_paces}["other"] == 1


def test_the_recent_pace_follows_a_slowdown() -> None:
    clock = FakeClock()
    tracker = _slow_direct_run(clock, repairs=0)
    # The first batches hit the server's prompt cache, later ones do not.
    for start in range(1, 21, 2):
        _check(tracker, clock, range(start, start + 2), total=40, seconds=4.0)
    for start in range(21, 31, 2):
        _check(tracker, clock, range(start, start + 2), total=40, seconds=20.0)

    progress = tracker.snapshot(cursor=1)
    # 10 claims left at 2 a call: 5 calls at the last 5 calls' 20 s.
    assert progress.eta_seconds == 5 * 20.0


def _runs_table(*rows: tuple[str, str | None, str]) -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE runs (config_json TEXT, progress_json TEXT, updated_at TEXT)")
    connection.executemany("INSERT INTO runs VALUES (?, ?, ?)", rows)
    return connection


def _paced(*paces: CallPace) -> str:
    return RunProgress(
        cursor=1, stages=[StageProgress(stage=stage, state="completed") for stage in STAGES], call_paces=list(paces)
    ).model_dump_json()


def test_measured_paces_sum_the_latest_runs_of_the_same_provider_and_model() -> None:
    leaf = CallPace(kind="leaf", calls=1, seconds=50.0)
    claim = CallPace(kind="claim", calls=6, seconds=120.0, items=29)
    connection = _runs_table(
        (json.dumps({"provider": "llamacpp", "model": "m"}), _paced(leaf, claim), "2026-12-08T01:00:00"),
        (json.dumps({"provider": "llamacpp", "model": "m"}), _paced(leaf), "2026-12-08T02:00:00"),
        (json.dumps({"provider": "ollama", "model": "m"}), _paced(leaf), "2026-12-08T03:00:00"),
        (json.dumps({"model": "m"}), _paced(claim), "2026-12-08T04:00:00"),
        (json.dumps({"provider": "llamacpp", "model": "m"}), None, "2026-12-08T05:00:00"),
    )

    paces = measured_paces(connection, provider="llamacpp", model="m")
    assert (paces["leaf"].calls, paces["leaf"].seconds) == (2, 100.0)
    assert (paces["claim"].calls, paces["claim"].items) == (6, 29)
    # A config without a provider is an Ollama Run.
    assert set(measured_paces(connection, provider="ollama", model="m")) == {"leaf", "claim"}



def _row(**values) -> sqlite3.Row:
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    columns = ", ".join(f"? AS {name}" for name in values)
    return connection.execute(f"SELECT {columns}", tuple(values.values())).fetchone()


def _stored(attempt_number: int) -> str:
    return RunProgress(
        cursor=9,
        attempt_number=attempt_number,
        started_at="2026-09-23T00:00:00+00:00",
        elapsed_seconds=5.0,
        stage="summarizing",
        stages=[StageProgress(stage=stage, state="pending") for stage in STAGES],
        current_items=[CurrentItem(kind="leaf", work_id="L0N0001", label="Segment 1")],
        eta_seconds=12.0,
        eta_basis="basis",
    ).model_dump_json()


def test_read_progress_ticks_elapsed_for_active_runs_only() -> None:
    attempt = _row(attempt_number=1, started_at="2026-09-23T00:00:00+00:00", ended_at=None)
    active = read_progress(_row(state="running", progress_json=_stored(1)), attempt)
    assert active.elapsed_seconds > 5.0
    assert active.current_items and active.eta_seconds == 12.0

    ended = _row(
        attempt_number=1,
        started_at="2026-09-23T00:00:00+00:00",
        ended_at="2026-09-23T00:01:30+00:00",
    )
    stopped = read_progress(_row(state="stopped", progress_json=_stored(1)), ended)
    assert stopped.elapsed_seconds == 90.0
    assert (stopped.current_items, stopped.eta_seconds, stopped.eta_basis) == ([], None, None)


def test_read_progress_ignores_a_snapshot_of_an_earlier_attempt() -> None:
    attempt = _row(attempt_number=2, started_at=None, ended_at=None)
    progress = read_progress(_row(state="queued", progress_json=_stored(1)), attempt)
    assert progress.attempt_number == 2
    assert progress.leaves.done == 0
    assert {stage.state for stage in progress.stages} == {"pending"}


def test_read_progress_of_a_legacy_completed_run_shows_stages_completed() -> None:
    attempt = _row(attempt_number=1, started_at=None, ended_at=None)
    progress = read_progress(_row(state="completed", progress_json=None), attempt)
    assert {stage.state for stage in progress.stages} == {"completed"}


def test_read_progress_carries_the_time_of_earlier_attempts() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE run_attempts (run_id TEXT, attempt_number INTEGER, started_at TEXT, ended_at TEXT)"
    )
    connection.executemany(
        "INSERT INTO run_attempts VALUES ('r', ?, ?, ?)",
        [
            (1, "2026-12-08T01:25:00+00:00", "2026-12-08T01:31:00+00:00"),
            (2, "2026-12-08T01:40:00+00:00", "2026-12-08T01:42:30+00:00"),
            (3, "2026-12-08T01:50:00+00:00", None),
        ],
    )
    earlier = earlier_attempts_seconds(connection, "r", 3)
    assert earlier == 360.0 + 150.0

    attempt = _row(attempt_number=3, started_at="2026-12-08T01:50:00+00:00", ended_at=None)
    progress = read_progress(
        _row(state="running", progress_json=_stored(3)), attempt, earlier_attempts_seconds=earlier
    )
    assert progress.earlier_attempts_seconds == 510.0

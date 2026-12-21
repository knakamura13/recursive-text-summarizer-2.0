"""Count, stage by stage, how much of a run's content comes from each source segment.

Usage:
    python experiments/benchmark/position_counts.py --audit AUDIT_JSON --cache-dir DIR --run-id ID

A summary that loses the end of its source loses it at some stage. This prints
one JSON object of counts per source segment, in document order, for the
leaves, the root, the editorial and the published and removed sentences, so
the stage where the later segments thin out can be read off. It prints counts
only, never document text, so it is safe to run on a private document.

A sentence belongs to the segment whose text holds the largest share of its
content words, and to no segment when no segment holds half of them. That is
a lexical estimate, not the pipeline's own evidence. Content units and
verified claims are counted by the segment ids the pipeline recorded.

It reads a hierarchical run with at least one merge: the run's record in the
cache directory (`runs/ID.json`, `objects/`), and its audit. A run that writes
its summary section by section has no single editorial and is refused.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

# A sentence is attributed only when one segment holds at least this share of
# its content words.
MIN_SHARE = 0.5
_WORD = re.compile(r"[^\W_][\w\-]{2,}")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def content_words(text: str) -> frozenset[str]:
    """Lowercased words of three or more characters."""
    return frozenset(_WORD.findall(text.lower()))


def split_sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE_END.split(text.strip()) if part.strip()]


def best_segment(sentence: str, pools: Sequence[frozenset[str]]) -> int | None:
    """Index of the segment holding most of the sentence's words, or None."""
    words = content_words(sentence)
    if not words or not pools:
        return None
    shares = [len(words & pool) / len(words) for pool in pools]
    best = max(shares)
    return shares.index(best) if best >= MIN_SHARE else None


def sentences_by_segment(
    sentences: Sequence[str], pools: Sequence[frozenset[str]]
) -> dict[str, object]:
    """Sentences per segment in document order, and those no segment holds."""
    counts = [0] * len(pools)
    unattributed = 0
    for sentence in sentences:
        index = best_segment(sentence, pools)
        if index is None:
            unattributed += 1
        else:
            counts[index] += 1
    return {"by_segment": counts, "unattributed": unattributed}


def _units_by_segment(units: Sequence[Mapping], order: Mapping[str, int]) -> list[int]:
    counts = [0] * len(order)
    for unit in units:
        for index in {order[item["segment_id"]] for item in unit["evidence"]}:
            counts[index] += 1
    return counts


def stage_counts(
    *,
    segments: Sequence[Mapping],
    leaves: Sequence[Mapping],
    root: Mapping,
    editorial: str,
    publication: Mapping,
    passage_parents: Mapping[str, str],
) -> dict[str, object]:
    """Counts per source segment at each stage of one run.

    `segments` are the run's source segments with their text, `leaves` the
    leaf records in the same order, `root` the root record, `editorial` the
    editorial's text, and `publication` the audit's publication record.
    `passage_parents` names the segment each verification passage lies in: the
    verifier splits a long segment into passages with ids of their own.
    """
    ordered = sorted(segments, key=lambda segment: segment["order"])
    order = {segment["segment_id"]: index for index, segment in enumerate(ordered)}
    pools = [content_words(segment["text"]) for segment in ordered]
    published = [sentence["text"] for sentence in publication["sentences"]]
    removed = publication.get("removed_sentences", [])
    misdirected = [0] * len(ordered)
    insufficient = [0] * len(ordered)
    for sentence in removed:
        index = best_segment(sentence["text"], pools)
        if index is None:
            continue
        for claim in sentence.get("claims", ()):
            if claim["verdict"] != "insufficiently_supported":
                continue
            insufficient[index] += 1
            examined = {
                order.get(passage_parents.get(identifier, identifier))
                for identifier in claim["evidence_ids"]
            }
            if index not in examined:
                misdirected[index] += 1
    return {
        "source_words": [len(segment["text"].split()) for segment in ordered],
        "leaf_content_units": [len(leaf["content_units"]) for leaf in leaves],
        "root_content_units": _units_by_segment(root["content_units"], order),
        "root_summary_sentences": sentences_by_segment(
            split_sentences(root["summary"]), pools
        ),
        "editorial_sentences": sentences_by_segment(split_sentences(editorial), pools),
        "published_sentences": sentences_by_segment(published, pools),
        "removed_sentences": sentences_by_segment(
            [sentence["text"] for sentence in removed], pools
        ),
        "removed_insufficient_claims": insufficient,
        "removed_insufficient_claims_checked_against_other_segments_only": misdirected,
    }


def _payload(cache_dir: Path, key: str) -> object:
    record = json.loads((cache_dir / "objects" / key[:2] / f"{key}.json").read_text())
    return record["payload"]


def run_counts(audit_path: Path, cache_dir: Path, run_id: str) -> dict[str, object]:
    audit = json.loads(audit_path.read_text())
    run = json.loads((cache_dir / "runs" / f"{run_id}.json").read_text())
    keys = {item["work_id"]: item["cache_key"] for item in run["completed"]}
    merges = sorted(
        (work_id for work_id in keys if re.fullmatch(r"L\d+N\d+", work_id)),
        key=lambda work_id: int(work_id[1 : work_id.index("N")]),
    )
    if not merges:
        raise SystemExit(f"run {run_id} has no merge: nothing to compare by position")
    if "editorial-final" not in keys:
        raise SystemExit(
            f"run {run_id} has no whole-document editorial: a run written section "
            "by section is not supported"
        )
    segments = _payload(cache_dir, keys["segmentation"])
    leaf_ids = sorted(work_id for work_id in keys if re.fullmatch(r"S\d+", work_id))
    editorial = _payload(cache_dir, keys["editorial-final"])
    return stage_counts(
        segments=segments,
        leaves=[_payload(cache_dir, keys[work_id]) for work_id in leaf_ids],
        root=_payload(cache_dir, keys[merges[-1]]),
        editorial=editorial["text"],
        publication=audit["publication"],
        passage_parents={
            segment["segment_id"]: segment["parent_segment_id"]
            for segment in audit["source_segments"]
            if segment.get("parent_segment_id") is not None
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(run_counts(args.audit, args.cache_dir, args.run_id), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

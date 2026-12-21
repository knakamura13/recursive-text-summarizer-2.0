"""Build blind grounding packets from removed sentences, with published controls.

    python experiments/benchmark/removed_packets.py --root ROOT [--root ROOT2] \
        --traces TRACE_DIR --rubric PACKET.json --out OUT_DIR [--runs 'qwen4-*'] [--max 60] [--seed N]

For every run under ROOT/runs/<label>/<document>/audit.json whose label matches
--runs and that has a trace at TRACE_DIR/<label>-<document>.jsonl, the draft
that entered verification is rebuilt from the trace (see draft_from_trace.py).
Each removed sentence becomes one grounding task, with the draft sentence
before it as context. An equal number of published sentences from the same
document are mixed in as controls, and the judge sees one shuffled list, so it
cannot tell the two kinds apart. Labels ending in `-draft` are skipped.

--rubric is any packet written by `score.py packets`; its coverage and
grounding rubrics are reused. Writes OUT_DIR/J###.json and OUT_DIR/map.json
(task id -> part, document, kind, occurrences). A judge writes
J###.labels.jsonl beside each part; removed_report.py tabulates them.
Prints counts only.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from draft_from_trace import draft_sentences, flat  # noqa: E402


def cause_of(record: dict) -> str:
    """Name why verification removed a sentence, from its removed_sentences record."""
    verdict = record.get("verdict")
    if verdict in ("orphaned_reference", "unfinished", "unverified"):
        return verdict
    claims = record.get("claims") or []
    downgrades = {d for claim in claims for d in claim.get("downgrades") or []}
    if verdict == "contradicted":
        return "contradicted"
    if "evidence_overlap_below_floor" in downgrades:
        return "overlap_floor"
    if "invalid_evidence_quotes" in downgrades:
        return "invalid_quotes"
    if downgrades:
        return "other_downgrade"
    return "verifier_insufficient" if claims else "insufficient_no_claim_record"


def collect(roots: list[Path], traces: Path, pattern: str):
    removed: dict[str, dict] = collections.defaultdict(dict)
    published: dict[str, dict] = collections.defaultdict(dict)
    source_root: dict[str, Path] = {}
    stats: collections.Counter = collections.Counter()
    for root in roots:
        for audit_path in sorted((root / "runs").glob(f"{pattern}/*/audit.json")):
            label, doc = audit_path.parent.parent.name, audit_path.parent.name
            trace = traces / f"{label}-{doc}.jsonl"
            if label.endswith("-draft") or not trace.exists():
                stats["runs without a trace"] += 1
                continue
            try:
                audit = json.loads(audit_path.read_text(encoding="utf-8"))
            except ValueError:
                stats["unreadable audits"] += 1
                continue
            publication = audit.get("publication") or {}
            gone = {flat(r["text"]): r for r in publication.get("removed_sentences") or []}
            kept = {flat(s["text"]) for s in publication.get("sentences") or []}
            draft = draft_sentences(trace)
            if not draft or not gone:
                stats["runs with no removed sentence or no draft in the trace"] += 1
                continue
            stats["runs used"] += 1
            source_root.setdefault(doc, root)
            for index, sentence in enumerate(draft):
                before = draft[index - 1] if index else ""
                if sentence in gone:
                    entry = removed[doc].setdefault(sentence, {"preceding": before, "occurrences": []})
                    entry["occurrences"].append({"label": label, "cause": cause_of(gone[sentence])})
                    stats["removed sentence occurrences"] += 1
                elif sentence in kept:
                    published[doc].setdefault(sentence, {"preceding": before, "occurrences": [{"label": label}]})
            stats["removed sentences not located in the draft"] += sum(1 for s in gone if s not in draft)
    return removed, published, source_root, stats


def write_packets(removed, published, source_root, rubric: dict, out: Path, max_tasks: int, seed: int, stats):
    rng = random.Random(seed)
    mapping: dict[str, dict] = {}
    part = 0
    out.mkdir(parents=True, exist_ok=True)
    for doc in sorted(removed):
        controls = [s for s in sorted(published[doc]) if s not in removed[doc]]
        rng.shuffle(controls)
        controls = controls[: len(removed[doc])]
        tasks = [("removed", s, removed[doc][s]) for s in sorted(removed[doc])]
        tasks += [("published", s, published[doc][s]) for s in controls]
        rng.shuffle(tasks)
        stats["unique removed sentences"] += len(removed[doc])
        stats["control sentences"] += len(controls)
        for start in range(0, len(tasks), max_tasks):
            part += 1
            name = f"J{part:03d}"
            grounding = []
            for offset, (kind, sentence, entry) in enumerate(tasks[start : start + max_tasks]):
                task_id = f"rm:{doc}:{start + offset:04d}"
                grounding.append({"task_id": task_id, "preceding": entry["preceding"], "sentence": sentence})
                mapping[task_id] = {"part": name, "document": doc, "kind": kind, "occurrences": entry["occurrences"]}
            packet = {
                "source_path": str(source_root[doc] / "corpus" / f"{doc}.txt"),
                "coverage_rubric": rubric["coverage_rubric"],
                "grounding_rubric": rubric["grounding_rubric"],
                "summary": "",
                "coverage_tasks": [],
                "grounding_tasks": grounding,
            }
            (out / f"{name}.json").write_text(json.dumps(packet, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "map.json").write_text(json.dumps(mapping, indent=1) + "\n", encoding="utf-8")
    return part


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--rubric", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", default="qwen4-*", help="glob for run labels")
    parser.add_argument("--max", type=int, default=60, help="tasks per part")
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args(argv)
    roots = [root.expanduser().resolve() for root in args.root]
    rubric = json.loads(args.rubric.read_text(encoding="utf-8"))
    removed, published, source_root, stats = collect(roots, args.traces.expanduser(), args.runs)
    parts = write_packets(removed, published, source_root, rubric, args.out, args.max, args.seed, stats)
    for key, value in sorted(stats.items()):
        print(value, key)
    print(parts, "parts in", args.out)
    print("unique removed sentences per document:", {doc: len(removed[doc]) for doc in sorted(removed)})


if __name__ == "__main__":
    main()

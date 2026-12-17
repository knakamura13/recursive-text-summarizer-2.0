"""Check each leaf content unit of a run against its published summary (E1 diagnostic).

Usage:
    python experiments/benchmark/coverage_check.py run RUN_DIR
    python experiments/benchmark/coverage_check.py compare RUNS_DIR [RUNS_DIR ...]

`run` reads `RUN_DIR/audit.json` and `RUN_DIR/summary.txt` and prints, per leaf
and in total, how many leaf content units the published summary reaches. It
makes no model call.

The audit stores no content-unit text (see `AuditSummary` in
`summarizer/audit.py`): each unit keeps only its kind, flags and the segments
its evidence comes from. So this check works at segment level. A leaf unit
counts as reached when a published sentence cites evidence from one of the
unit's segments. A unit with no evidence segment counts as missing. This is far
coarser than classifying the unit's claim against the summary, which needs the
unit text the audit leaves out.

`compare` finds every `<label>/judging/report.json` under each RUNS_DIR, runs
the check on every document of that label that has an audit, and prints the
Spearman rank correlation between the reached share and the judged coverage,
with the count of documents.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def leaf_units(audit: dict) -> list[tuple[str, dict]]:
    """(leaf node id, unit) for every content unit of every leaf node."""
    return [
        (node["node_id"], unit)
        for node in audit["tree_nodes"]
        if not node["children"]
        for unit in node["summary"]["content_units"]
    ]


def published_segments(audit: dict) -> set[str]:
    return {
        evidence["segment_id"]
        for sentence in audit["publication"]["sentences"]
        for evidence in sentence.get("evidence", ())
    }


def check(audit: dict, summary: str) -> dict:
    """Count leaf units the published summary reaches, per leaf and in total."""
    cited = published_segments(audit) if summary.strip() else set()
    per_leaf: dict[str, list[int]] = {}
    for node_id, unit in leaf_units(audit):
        reached = any(evidence["segment_id"] in cited for evidence in unit["evidence"])
        counts = per_leaf.setdefault(node_id, [0, 0])
        counts[0] += reached
        counts[1] += 1
    reached = sum(counts[0] for counts in per_leaf.values())
    total = sum(counts[1] for counts in per_leaf.values())
    return {
        "reached": reached,
        "units": total,
        "share": reached / total if total else None,
        "leaves": {node_id: {"reached": r, "units": n} for node_id, (r, n) in per_leaf.items()},
    }


def check_run(run_dir: Path) -> dict:
    audit = json.loads((run_dir / "audit.json").read_text(encoding="utf-8"))
    summary = (run_dir / "summary.txt").read_text(encoding="utf-8")
    return check(audit, summary)


def ranks(values: list[float]) -> list[float]:
    """Average ranks, starting at 1, with ties sharing their mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            result[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return result


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if not vx or not vy:
        return None
    return cov / (vx * vy) ** 0.5


def judged_coverage(row: dict) -> float | None:
    """Claude judge first, then any other judge with a full document score."""
    if row.get("coverage[claude]") is not None:
        return row["coverage[claude]"]
    for key, value in sorted(row.items()):
        if key.startswith("coverage[") and value is not None:
            return value
    return None


def compare(roots: list[Path]) -> dict:
    pairs = []
    for root in roots:
        for report_path in sorted(root.glob("*/judging/report.json")):
            label_dir = report_path.parents[1]
            report = json.loads(report_path.read_text(encoding="utf-8"))
            for document, row in sorted(report.get("documents", {}).items()):
                run_dir = label_dir / document
                judged = judged_coverage(row)
                if judged is None or not (run_dir / "audit.json").exists() or not (run_dir / "summary.txt").exists():
                    continue
                result = check_run(run_dir)
                if result["share"] is None:
                    continue
                pairs.append({"label": label_dir.name, "document": document,
                              "reached": result["share"], "judged": judged})
    return {
        "documents": len(pairs),
        "labels": len({p["label"] for p in pairs}),
        "spearman": spearman([p["reached"] for p in pairs], [p["judged"] for p in pairs]),
        "pairs": pairs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run").add_argument("run_dir", type=Path)
    sub.add_parser("compare").add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "run":
        result = check_run(args.run_dir)
    else:
        result = compare(args.roots)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

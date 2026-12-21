"""Print selected columns of a run's report.json (written by `score.py report`).

    python experiments/benchmark/report_cols.py columns --root ROOT LABEL ...
    python experiments/benchmark/report_cols.py thirds  --root ROOT [--stem claude] LABEL ...

`columns` prints each document's coverage, must_full, grounding, length_ratio
and removed_share columns, then the agreement and against_hand sections.
`thirds` prints the coverage-by-source-third row of one judge stem.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

COLUMN_PREFIXES = ("coverage", "must_full", "grounding", "length_ratio", "removed_share")


def load_report(root: Path, label: str) -> dict:
    return json.loads((root / "runs" / label / "judging" / "report.json").read_text(encoding="utf-8"))


def columns_lines(label: str, report: dict) -> list[str]:
    lines = [f"== {label}"]
    for document, row in report["documents"].items():
        keep = {k: v for k, v in row.items() if k.startswith(COLUMN_PREFIXES)}
        lines.append(f"  {document} {keep}")
    for section in ("agreement", "against_hand"):
        for key, value in (report.get(section) or {}).items():
            lines.append(f"  {section} {key} {value}")
    return lines


def thirds_lines(label: str, report: dict, stem: str) -> list[str]:
    lines = []
    for key, row in (report.get("coverage_by_source_third") or {}).items():
        if key.endswith(f"[{stem}]"):
            cells = [f"{third} {row[third]} ({row[third + '_points']})" for third in ("start", "middle", "end")]
            lines.append(f"  {label:28} {key:34} {', '.join(cells)} unplaced {row.get('unplaced_points', 0)}")
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("columns", "thirds"):
        command = sub.add_parser(name)
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("labels", nargs="+")
        if name == "thirds":
            command.add_argument("--stem", default="claude")
    args = parser.parse_args(argv)
    root = args.root.expanduser()
    for label in args.labels:
        report = load_report(root, label)
        lines = columns_lines(label, report) if args.command == "columns" else thirds_lines(label, report, args.stem)
        print("\n".join(lines))


if __name__ == "__main__":
    main()

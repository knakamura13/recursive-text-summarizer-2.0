"""Blind judge packets: hide which run a packet came from, and split large ones.

    python experiments/benchmark/blind_packets.py prepare --out DIR [--seed N] [--max-grounding 60] [--stem claude] ROOT:LABEL ...
    python experiments/benchmark/blind_packets.py collect --dir DIR [--judge claude-sonnet-5-5] [--stem claude]

`prepare` reads ROOT/runs/LABEL/judging/packets/*.json (written by
`score.py packets`) and writes DIR/J001.json, J002.json, ... in a seeded random
order, with DIR/map.json recording where each came from. A packet becomes one
coverage part (the summary and the key points) and one or more grounding parts
of at most --max-grounding sentences, so no judge handles a long list. Nothing
in a part names the run's label or model. Tasks a judge already labelled in
ROOT/runs/LABEL/judging/labels/<stem>.jsonl are left out, so a later wave only
covers new work. The stem is the judge's column name in `score.py report`:
`claude` for the Sonnet judge, and another stem (such as `haiku`) for any
other judge model, so two judges' scores never share a column.

A judge reads DIR/Jnnn.json and writes DIR/Jnnn.labels.jsonl, one
{"task_id", "label", "reason"} object per line.

`collect` checks each part's labels (every task answered once, with a label of
its kind) and appends them to that run's labels/<stem>.jsonl. It prints every
part that is missing or invalid and exits 1 if any is, without writing that
part's labels.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

LABELS = {"cov": ("absent", "partial", "full"), "gnd": ("unsupported", "partial", "supported")}


def jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def labels_path(root: Path, label: str, stem: str) -> Path:
    return root / "runs" / label / "judging" / "labels" / f"{stem}.jsonl"


def cmd_prepare(args: argparse.Namespace) -> None:
    parts: list[dict] = []
    for entry in args.runs:
        root_text, label = entry.rsplit(":", 1)
        root = Path(root_text).expanduser().resolve()
        done = {row["task_id"] for row in jsonl(labels_path(root, label, args.stem))}
        packets = sorted((root / "runs" / label / "judging" / "packets").glob("*.json"))
        if not packets:
            sys.exit(f"{entry}: no packets; run score.py tasks and score.py packets first")
        for path in packets:
            packet = json.loads(path.read_text(encoding="utf-8"))
            origin = {"root": str(root), "label": label, "document": packet["document_id"]}
            shared = {key: packet[key] for key in ("source_path", "coverage_rubric", "grounding_rubric")}
            coverage = [t for t in packet["coverage_tasks"] if t["task_id"] not in done]
            grounding = [t for t in packet["grounding_tasks"] if t["task_id"] not in done]
            if coverage:
                parts.append({
                    "origin": {**origin, "part": "coverage"},
                    "packet": {**shared, "summary": packet["summary"], "coverage_tasks": coverage, "grounding_tasks": []},
                })
            for start in range(0, len(grounding), args.max_grounding):
                parts.append({
                    "origin": {**origin, "part": f"grounding-{start // args.max_grounding + 1}"},
                    "packet": {
                        **shared, "summary": "", "coverage_tasks": [],
                        "grounding_tasks": grounding[start : start + args.max_grounding],
                    },
                })
    random.Random(args.seed).shuffle(parts)
    if args.out.exists() and any(args.out.iterdir()):
        # Task ids repeat across runs, so labels left from an earlier wave
        # would be collected as judgments of this run's sentences.
        sys.exit(f"{args.out} is not empty; prepare each wave into a new folder")
    args.out.mkdir(parents=True, exist_ok=True)
    mapping = {}
    for index, part in enumerate(parts, 1):
        name = f"J{index:03d}"
        (args.out / f"{name}.json").write_text(
            json.dumps(part["packet"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        mapping[name] = part["origin"]
    (args.out / "map.json").write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    print(f"{len(parts)} parts in {args.out}")


def cmd_collect(args: argparse.Namespace) -> None:
    mapping = json.loads((args.dir / "map.json").read_text(encoding="utf-8"))
    problems: list[str] = []
    accepted: dict[tuple[str, str], list[dict]] = {}
    for name, origin in sorted(mapping.items()):
        packet = json.loads((args.dir / f"{name}.json").read_text(encoding="utf-8"))
        expected = {t["task_id"] for t in packet["coverage_tasks"] + packet["grounding_tasks"]}
        try:
            rows = jsonl(args.dir / f"{name}.labels.jsonl")
        except json.JSONDecodeError as error:
            problems.append(f"{name}: unreadable labels ({error})")
            continue
        seen = [row.get("task_id") for row in rows]
        bad = [
            row.get("task_id") for row in rows
            if row.get("task_id") in expected and row.get("label") not in LABELS[row["task_id"][:3]]
        ]
        if set(seen) != expected or len(seen) != len(expected) or bad:
            problems.append(
                f"{name}: {len(expected - set(seen))} missing, {len(set(seen) - expected)} unknown, "
                f"{len(seen) - len(set(seen))} repeated, {len(bad)} bad labels"
            )
            continue
        accepted.setdefault((origin["root"], origin["label"]), []).extend(
            {"task_id": row["task_id"], "label": row["label"], "judge": args.judge, "reason": row.get("reason", "")}
            for row in rows
        )
    for root, label in accepted:
        if not (Path(root) / "runs" / label).is_dir():
            sys.exit(f"map.json root {root} has no runs/{label} folder; refusing to write labels")
    for (root, label), rows in accepted.items():
        path = labels_path(Path(root), label, args.stem)
        have = {row["task_id"] for row in jsonl(path)}
        new = [row for row in rows if row["task_id"] not in have]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as out:
            for row in new:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{label}: {len(new)} labels added")
    for problem in problems:
        print("PROBLEM", problem)
    if problems:
        sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=20261216)
    prepare.add_argument("--max-grounding", type=int, default=60)
    prepare.add_argument("runs", nargs="+")
    collect = sub.add_parser("collect")
    collect.add_argument("--dir", type=Path, required=True)
    collect.add_argument("--judge", default="claude-sonnet-5-5")
    for command in (prepare, collect):
        command.add_argument("--stem", default="claude")
    args = parser.parse_args(argv)
    {"prepare": cmd_prepare, "collect": cmd_collect}[args.command](args)


if __name__ == "__main__":
    main()

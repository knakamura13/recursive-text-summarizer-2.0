"""Tabulate a judge's labels on removed sentences and their published controls.

    python experiments/benchmark/removed_report.py DIR [--quant iq2m]

DIR is a removed_packets.py output with J###.labels.jsonl files beside the
parts. The quant of a run is the second dash-separated field of its label
(`qwen4-iq2m-v1` -> `iq2m`); --quant adds a by-cause table for that quant only.
Prints counts only.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

KINDS = ("supported", "partial", "unsupported")


def quant_of(label: str) -> str:
    fields = label.split("-")
    return fields[1] if len(fields) > 1 else label


def load_labels(directory: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    for path in sorted(directory.glob("J*.labels.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                labels[row["task_id"]] = row["label"]
    return labels


def tabulate(mapping: dict, labels: dict[str, str], quant: str | None = None) -> dict[str, dict]:
    tables: dict[str, dict] = {
        "By kind": collections.defaultdict(collections.Counter),
        "Removed sentences by cause": collections.defaultdict(collections.Counter),
        "Removed sentences by quant": collections.defaultdict(collections.Counter),
    }
    if quant:
        tables[f"Removed sentences by cause, {quant} runs only"] = collections.defaultdict(collections.Counter)
    tables["By document and kind"] = collections.defaultdict(collections.Counter)
    for task, info in mapping.items():
        label = labels.get(task)
        if label is None:
            continue
        tables["By kind"][info["kind"]][label] += 1
        tables["By document and kind"][f"{info['document']} | {info['kind']}"][label] += 1
        if info["kind"] != "removed":
            continue
        occurrences = info["occurrences"]
        for cause in sorted({o["cause"] for o in occurrences}):
            tables["Removed sentences by cause"][cause][label] += 1
        for q in sorted({quant_of(o["label"]) for o in occurrences}):
            tables["Removed sentences by quant"][q][label] += 1
        if quant:
            for cause in sorted({o["cause"] for o in occurrences if quant_of(o["label"]) == quant}):
                tables[f"Removed sentences by cause, {quant} runs only"][cause][label] += 1
    return tables


def format_table(title: str, groups: dict) -> str:
    lines = ["", title]
    for key in sorted(groups):
        counts = groups[key]
        n = sum(counts.values())
        cells = "  ".join(f"{kind} {counts[kind]:4d} ({counts[kind] / n:.2f})" for kind in KINDS)
        lines.append(f"  {key:44s} n {n:4d}  {cells}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dir", type=Path)
    parser.add_argument("--quant", help="add a by-cause table for runs of this quant")
    args = parser.parse_args(argv)
    mapping = json.loads((args.dir / "map.json").read_text(encoding="utf-8"))
    labels = load_labels(args.dir)
    missing = [task for task in mapping if task not in labels]
    print("tasks", len(mapping), "labelled", len(labels), "missing", len(missing))
    for title, groups in tabulate(mapping, labels, args.quant).items():
        print(format_table(title, groups))


if __name__ == "__main__":
    main()

"""Score benchmark runs for coverage and grounding, and check the judges.

Usage:
    python experiments/benchmark/score.py tasks  --root ROOT --label LABEL
    python experiments/benchmark/score.py local  --root ROOT --label LABEL --host URL --model NAME
    python experiments/benchmark/score.py packets --root ROOT --label LABEL
    python experiments/benchmark/score.py report --root ROOT --label LABEL
    python experiments/benchmark/score.py references --root ROOT
    python experiments/benchmark/score.py sample --root ROOT --label LABEL [--coverage 40 --grounding 30]

`sample` picks a seeded sample of tasks, spread evenly over documents, into
`judging/hand-sample.json`; `packets --sample` then writes packets with only
those tasks to `judging/packets-hand/`, for whoever writes the hand labels.

`references` turns `ROOT/references/<id>.md` (human-written summaries, such as
GAO's highlights) into a run labelled `reference`, scored like any other.

`tasks` writes `runs/LABEL/judging/tasks.jsonl`: one coverage task per frozen
key point (is the point in the published summary?) and one grounding task per
published sentence (does the source support it?). `local` answers every task
with a llama-server judge into `labels/local.jsonl`. `packets` writes one file
per document for an outside judge, whose answers go to
`labels/<judge>.jsonl`. Hand labels go to `labels/hand.jsonl` in the same
format. `report` writes `report.json` and `report.md` with per-document scores
from every judge, agreement between judges (exact agreement and Cohen's kappa),
and each judge's accuracy and leniency against the hand labels. Each document
row also gives `length_ratio` (published words over target words) and, when the
run's audit recorded them, `draft_words`, `removed_words`, `removed_share`
(the share of the editorial draft's words that verification removed) and
`rewritten_sentences` (sentences published in rewritten wording), so a
short summary cannot look well grounded without showing what it lost. The report
also gives coverage by third of the source: each key point is placed by where its
first source quote starts, so a summary that loses the middle or the end of a
document shows it. A judge gets
a document score only when it answered every task of that kind for the document.
Otherwise the report shows how many it answered, such as `coverage_labeled[hand]`
`12/40`. Every command refuses a corpus file that differs from the frozen copy.

A label row is {"task_id", "label", "judge", "reason"}. Coverage labels are
full, partial or absent; grounding labels are supported, partial or unsupported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from summarizer.text import default_sentence_tokenizer  # noqa: E402

COVERAGE_LABELS = ("absent", "partial", "full")
GROUNDING_LABELS = ("unsupported", "partial", "supported")
LABELS = {"coverage": COVERAGE_LABELS, "grounding": GROUNDING_LABELS}
VALUE = {"absent": 0.0, "partial": 0.5, "full": 1.0, "unsupported": 0.0, "supported": 1.0}
TIER_WEIGHT = {"must": 2, "should": 1}

COVERAGE_RUBRIC = """You check whether a summary conveys one key point of a source document.
Answer "full" when a reader of the summary alone would learn the key point's claim, in any wording.
Answer "partial" when the summary conveys only part of the claim, or states it so vaguely that a
reader could not recover the specific claim.
Answer "absent" when the summary does not convey it, or contradicts it.
Judge meaning, not shared words. A summary that names the topic without the claim is "absent".
Give a one-sentence reason first, then the label."""

GROUNDING_RUBRIC = """You check whether one sentence of a summary is supported by its source document.
Answer "supported" when every claim in the sentence is stated in or directly implied by the source.
Answer "partial" when its main claim is supported but some detail (a number, a name, a scope word such
as "always" or "most", a cause) is missing from the source or goes beyond it.
Answer "unsupported" when its main claim is not in the source or contradicts it.
The preceding summary sentence is given only to resolve words such as "this" or "they".
Give a one-sentence reason first, then the label."""


def jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def run_dirs(root: Path, label: str) -> list[Path]:
    base = root / "runs" / label
    return sorted(path.parent for path in base.glob("*/run.json"))


def frozen_record(root: Path) -> dict:
    return json.loads((root / "keypoints" / "final" / "FROZEN.json").read_text(encoding="utf-8"))


def checked_source(root: Path, document: str, frozen: dict, run: dict | None = None) -> Path:
    """The document's corpus file, refused if it differs from the frozen copy or the run's.

    A changed source would score a summary against a document it was not written
    from, and grounding would be judged against the wrong text.
    """
    path = root / "corpus" / f"{document}.txt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != frozen[document]["corpus_sha256"]:
        sys.exit(f"{path} changed after its key points were frozen")
    recorded = (run or {}).get("corpus_sha256")
    if recorded is not None and digest != recorded:
        sys.exit(f"{path} differs from the source the run recorded")
    return path


def build_tasks(root: Path, label: str) -> list[dict]:
    frozen = frozen_record(root)
    tasks: list[dict] = []
    for directory in run_dirs(root, label):
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        document = run["document_id"]
        keypoints_path = root / "keypoints" / "final" / f"{document}.json"
        digest = hashlib.sha256(keypoints_path.read_bytes()).hexdigest()
        if digest != frozen[document]["keypoints_sha256"]:
            sys.exit(f"{keypoints_path} changed after it was frozen")
        checked_source(root, document, frozen, run)
        summary_path = directory / "summary.txt"
        if run["exit_code"] != 0 or not summary_path.exists():
            continue
        summary = summary_path.read_text(encoding="utf-8")
        # A CLI run's published sentences come from its audit. An agent's
        # summary is split with the pipeline's tokenizer. A human reference
        # summary is scored for coverage only.
        audit_path = directory / "audit.json"
        if audit_path.exists():
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            sentences = [sentence["text"] for sentence in (audit.get("publication") or {}).get("sentences", ())]
        elif run.get("producer") == "agent":
            sentences = [s.strip() for s in default_sentence_tokenizer(summary) if s.strip()]
        else:
            sentences = []
        for point in json.loads(keypoints_path.read_text(encoding="utf-8"))["key_points"]:
            tasks.append({
                "task_id": f"cov:{document}:{point['id']}",
                "kind": "coverage",
                "document_id": document,
                "tier": point["tier"],
                "key_point": point["statement"],
                "summary": summary,
            })
        for index, sentence in enumerate(sentences):
            tasks.append({
                "task_id": f"gnd:{document}:{index:03d}",
                "kind": "grounding",
                "document_id": document,
                "sentence": sentence,
                "preceding": sentences[index - 1] if index else "",
            })
    return tasks


def judging_dir(root: Path, label: str) -> Path:
    return root / "runs" / label / "judging"


def cmd_tasks(args: argparse.Namespace) -> None:
    tasks = build_tasks(args.root, args.label)
    write_jsonl(judging_dir(args.root, args.label) / "tasks.jsonl", tasks)
    counts = Counter(task["kind"] for task in tasks)
    print(f"{len(tasks)} tasks: {dict(counts)}")


def local_prompt(task: dict, source: str) -> tuple[str, str]:
    """System and user text, with the long shared part first so the server can reuse it."""
    if task["kind"] == "coverage":
        return COVERAGE_RUBRIC, f"SUMMARY:\n{task['summary']}\n\nKEY POINT:\n{task['key_point']}"
    preceding = task["preceding"] or "(none; this is the first sentence)"
    return GROUNDING_RUBRIC, (
        f"SOURCE DOCUMENT:\n{source}\n\nPRECEDING SUMMARY SENTENCE:\n{preceding}"
        f"\n\nSENTENCE TO CHECK:\n{task['sentence']}"
    )


def cmd_local(args: argparse.Namespace) -> None:
    import httpx

    directory = judging_dir(args.root, args.label)
    tasks = jsonl(directory / "tasks.jsonl")
    out_path = directory / "labels" / f"{args.judge}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {row["task_id"] for row in jsonl(out_path)}
    sources: dict[str, str] = {}
    frozen = frozen_record(args.root)
    client = httpx.Client(base_url=args.host, timeout=args.timeout)
    # Grounding tasks share one long source per document, so they run grouped.
    ordered = sorted(tasks, key=lambda task: (task["document_id"], task["kind"], task["task_id"]))
    started = time.monotonic()
    with out_path.open("a", encoding="utf-8") as out:
        for task in ordered:
            if task["task_id"] in done:
                continue
            document = task["document_id"]
            if document not in sources:
                sources[document] = checked_source(args.root, document, frozen).read_text(encoding="utf-8")
            system, user = local_prompt(task, sources[document])
            schema = {
                "type": "object",
                "properties": {
                    "reason": {"type": "string"},
                    "label": {"type": "string", "enum": list(LABELS[task["kind"]])},
                },
                "required": ["reason", "label"],
                "additionalProperties": False,
            }
            response = client.post("/v1/chat/completions", json={
                "model": args.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": 0,
                "seed": 7,
                "max_tokens": 300,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_schema", "json_schema": {"name": "verdict", "schema": schema}},
            })
            response.raise_for_status()
            answer = json.loads(response.json()["choices"][0]["message"]["content"])
            row = {"task_id": task["task_id"], "label": answer["label"], "judge": args.judge, "reason": answer["reason"]}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
    print(f"local judge done in {time.monotonic() - started:.0f}s -> {out_path}")


def cmd_sample(args: argparse.Namespace) -> None:
    import random

    directory = judging_dir(args.root, args.label)
    tasks = jsonl(directory / "tasks.jsonl")
    rng = random.Random(args.seed)
    chosen: list[str] = []
    for kind, wanted in (("coverage", args.coverage), ("grounding", args.grounding)):
        by_document: dict[str, list[str]] = defaultdict(list)
        for task in tasks:
            if task["kind"] == kind:
                by_document[task["document_id"]].append(task["task_id"])
        pools = {document: rng.sample(ids, len(ids)) for document, ids in sorted(by_document.items())}
        picked = 0
        while picked < wanted and any(pools.values()):
            for pool in pools.values():
                if pool and picked < wanted:
                    chosen.append(pool.pop())
                    picked += 1
    (directory / "hand-sample.json").write_text(json.dumps(sorted(chosen), indent=2) + "\n", encoding="utf-8")
    print(f"{len(chosen)} tasks sampled: {dict(Counter(t.split(':')[0] for t in chosen))}")


def cmd_packets(args: argparse.Namespace) -> None:
    directory = judging_dir(args.root, args.label)
    sample = (
        set(json.loads((directory / "hand-sample.json").read_text(encoding="utf-8")))
        if args.sample
        else None
    )
    by_document: dict[str, list[dict]] = defaultdict(list)
    for task in jsonl(directory / "tasks.jsonl"):
        if sample is None or task["task_id"] in sample:
            by_document[task["document_id"]].append(task)
    packets = directory / ("packets-hand" if args.sample else "packets")
    packets.mkdir(parents=True, exist_ok=True)
    frozen = frozen_record(args.root)
    for document, tasks in by_document.items():
        coverage = [t for t in tasks if t["kind"] == "coverage"]
        grounding = [t for t in tasks if t["kind"] == "grounding"]
        summary_path = args.root / "runs" / args.label / document / "summary.txt"
        packet = {
            "document_id": document,
            "source_path": str(checked_source(args.root, document, frozen).resolve()),
            "coverage_rubric": COVERAGE_RUBRIC,
            "grounding_rubric": GROUNDING_RUBRIC,
            "summary": summary_path.read_text(encoding="utf-8"),
            "coverage_tasks": [{"task_id": t["task_id"], "key_point": t["key_point"]} for t in coverage],
            "grounding_tasks": [
                {"task_id": t["task_id"], "preceding": t["preceding"], "sentence": t["sentence"]} for t in grounding
            ],
        }
        (packets / f"{document}.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(by_document)} packets in {packets}")


def cmd_references(args: argparse.Namespace) -> None:
    manifest = json.loads((args.root / "manifest.json").read_text(encoding="utf-8"))
    for document in manifest["documents"]:
        reference = args.root / "references" / f"{document['id']}.md"
        if not reference.exists():
            continue
        text = "\n\n".join(
            block for block in reference.read_text(encoding="utf-8").split("\n\n")
            if block.strip() and not block.startswith("#")
        )
        out = args.root / "runs" / "reference" / document["id"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
        record = {
            "schema": "benchmark-run/1",
            "document_id": document["id"],
            "label": "reference",
            "source_words": document["words"],
            "corpus_sha256": document["text_sha256"],
            "published_words": len(text.split()),
            "exit_code": 0,
        }
        (out / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"{document['id']}: {record['published_words']} words")


def length_and_removal(run: dict, audit: dict | None) -> dict[str, object]:
    """Published length against the target, and what verification removed.

    `removed_share` is removed words over the words of the editorial draft as it
    entered verification. A sentence published in rewritten wording is not
    removed: it counts in `rewritten_sentences` instead. Audits written before
    rewrites were recorded count such a sentence as removed. An audit without a
    preservation record (verification off, or a run from before the record
    existed) adds only `length_ratio`.
    """
    row: dict[str, object] = {}
    target, published = run.get("target_words"), run.get("published_words")
    if target and published is not None:
        row["length_ratio"] = round(published / target, 2)
    preservation = ((audit or {}).get("publication") or {}).get("preservation")
    if preservation:
        draft, removed = preservation["draft_words"], preservation["removed_words"]
        row["draft_words"] = draft
        row["removed_words"] = removed
        row["removed_share"] = round(removed / draft, 3) if draft else None
        row["rewritten_sentences"] = preservation.get("rewritten_sentences", 0)
    return row


THIRDS = ("start", "middle", "end")


def source_third(source: str, quotes: list[str]) -> str | None:
    """The third of the source in which a key point's first located quote starts.

    Whitespace is collapsed on both sides, so a quote that spans a line break
    still matches. A key point with no quote in the source has no position,
    and a blank quote locates nothing.
    """
    flat = " ".join(source.split())
    for quote in quotes:
        wanted = " ".join(quote.split())
        at = flat.find(wanted) if wanted else -1
        if at >= 0:
            return THIRDS[min(2, at * 3 // len(flat))]
    return None


def key_point_thirds(root: Path, document: str) -> dict[str, str | None]:
    """Each coverage task id of a document, mapped to its key point's source third."""
    source_path = root / "corpus" / f"{document}.txt"
    keypoints_path = root / "keypoints" / "final" / f"{document}.json"
    if not source_path.exists() or not keypoints_path.exists():
        return {}
    source = source_path.read_text(encoding="utf-8")
    points = json.loads(keypoints_path.read_text(encoding="utf-8"))["key_points"]
    return {
        f"cov:{document}:{point['id']}": source_third(source, point.get("source_quotes") or [])
        for point in points
    }


def coverage_by_third(scored: list[tuple[str | None, str, str]]) -> dict[str, object]:
    """Tier-weighted coverage of the key points in each third of the source.

    `scored` holds one (third, tier, label) per key point. A third with no key
    point scores None. Key points without a position are counted, not scored.
    """
    row: dict[str, object] = {}
    for third in THIRDS:
        group = [(tier, label) for where, tier, label in scored if where == third]
        weight = sum(TIER_WEIGHT[tier] for tier, _ in group)
        row[third] = round(sum(TIER_WEIGHT[tier] * VALUE[label] for tier, label in group) / weight, 3) if group else None
        row[f"{third}_points"] = len(group)
    unplaced = sum(where is None for where, _, _ in scored)
    if unplaced:
        row["unplaced_points"] = unplaced
    return row


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    observed = sum(a == b for a, b in pairs) / len(pairs)
    left = Counter(a for a, _ in pairs)
    right = Counter(b for _, b in pairs)
    expected = sum(left[k] * right[k] for k in set(left) | set(right)) / len(pairs) ** 2
    return None if expected == 1 else round((observed - expected) / (1 - expected), 3)


def cmd_report(args: argparse.Namespace) -> None:
    directory = judging_dir(args.root, args.label)
    tasks = {task["task_id"]: task for task in jsonl(directory / "tasks.jsonl")}
    judges: dict[str, dict[str, str]] = {}
    for path in sorted((directory / "labels").glob("*.jsonl")):
        rows = jsonl(path)
        judges[path.stem] = {row["task_id"]: row["label"] for row in rows if row["task_id"] in tasks}
        for row in rows:
            if row["task_id"] in tasks and row["label"] not in LABELS[tasks[row["task_id"]]["kind"]]:
                sys.exit(f"{path.name}: {row['task_id']} has label {row['label']!r}")

    runs = {}
    audits: dict[str, dict | None] = {}
    for run_dir in run_dirs(args.root, args.label):
        run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        runs[run["document_id"]] = run
        audit_path = run_dir / "audit.json"
        audits[run["document_id"]] = (
            json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None
        )

    documents: dict[str, dict] = {}
    by_third: dict[str, dict] = {}
    for document, run in runs.items():
        thirds = key_point_thirds(args.root, document)
        row: dict[str, object] = {
            key: run.get(key)
            for key in (
                "exit_code", "source_words", "target_words", "published_words", "wall_seconds",
                "requests", "input_tokens", "output_tokens", "published_sentences", "removed_sentences",
            )
        }
        row.update(length_and_removal(run, audits[document]))
        for judge, labels in judges.items():
            # A score counts only a judge that answered every task of its kind
            # for this document. Otherwise the row says how many it answered, so
            # an interrupted pass or a sampled judge cannot look like a result.
            coverage_ids = [i for i, t in tasks.items() if t["document_id"] == document and t["kind"] == "coverage"]
            grounding_ids = [i for i, t in tasks.items() if t["document_id"] == document and t["kind"] == "grounding"]
            covered = [(tasks[i], labels[i]) for i in coverage_ids if i in labels]
            grounded = [labels[i] for i in grounding_ids if i in labels]
            for kind, done, total in (("coverage", covered, coverage_ids), ("grounding", grounded, grounding_ids)):
                if done and len(done) < len(total):
                    row[f"{kind}_labeled[{judge}]"] = f"{len(done)}/{len(total)}"
            if covered and len(covered) == len(coverage_ids):
                weight = sum(TIER_WEIGHT[t["tier"]] for t, _ in covered)
                row[f"coverage[{judge}]"] = round(sum(TIER_WEIGHT[t["tier"]] * VALUE[l] for t, l in covered) / weight, 3)
                must = [l for t, l in covered if t["tier"] == "must"]
                row[f"must_full[{judge}]"] = round(sum(l == "full" for l in must) / len(must), 3) if must else None
                if thirds:
                    by_third[f"{document} [{judge}]"] = coverage_by_third(
                        [(thirds.get(i), tasks[i]["tier"], labels[i]) for i in coverage_ids]
                    )
            if grounded and len(grounded) == len(grounding_ids):
                row[f"grounding[{judge}]"] = round(sum(VALUE[l] for l in grounded) / len(grounded), 3)
                row[f"unsupported[{judge}]"] = sum(l == "unsupported" for l in grounded)
        documents[document] = row

    agreement: dict[str, dict] = {}
    names = sorted(judges)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            for kind in ("coverage", "grounding"):
                pairs = [
                    (judges[first][t], judges[second][t])
                    for t in judges[first].keys() & judges[second].keys()
                    if tasks[t]["kind"] == kind
                ]
                if pairs:
                    agreement[f"{first} vs {second} ({kind})"] = {
                        "n": len(pairs),
                        "exact": round(sum(a == b for a, b in pairs) / len(pairs), 3),
                        "kappa": kappa(pairs),
                    }

    against_hand: dict[str, dict] = {}
    hand = judges.get("hand", {})
    for judge in names:
        if judge == "hand":
            continue
        for kind in ("coverage", "grounding"):
            order = LABELS[kind]
            pairs = [(judges[judge][t], hand[t]) for t in judges[judge].keys() & hand.keys() if tasks[t]["kind"] == kind]
            if pairs:
                against_hand[f"{judge} ({kind})"] = {
                    "n": len(pairs),
                    "accuracy": round(sum(a == b for a, b in pairs) / len(pairs), 3),
                    "kappa": kappa(pairs),
                    "lenient": round(sum(order.index(a) > order.index(b) for a, b in pairs) / len(pairs), 3),
                    "strict": round(sum(order.index(a) < order.index(b) for a, b in pairs) / len(pairs), 3),
                }

    report = {
        "label": args.label,
        "documents": documents,
        "coverage_by_source_third": by_third,
        "agreement": agreement,
        "against_hand": against_hand,
    }
    (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [f"# Benchmark report: {args.label}", ""]
    columns = sorted({key for row in documents.values() for key in row})
    lines.append("| document | " + " | ".join(columns) + " |")
    lines.append("|---" * (len(columns) + 1) + "|")
    for document, row in documents.items():
        lines.append(f"| {document} | " + " | ".join(str(row.get(c, "")) for c in columns) + " |")
    for title, table in (
        ("Coverage by third of the source", by_third),
        ("Judge agreement", agreement),
        ("Judges against hand labels", against_hand),
    ):
        if table:
            lines += ["", f"## {title}", ""]
            keys = sorted({k for v in table.values() for k in v})
            lines.append("| pair | " + " | ".join(keys) + " |")
            lines.append("|---" * (len(keys) + 1) + "|")
            for name, values in table.items():
                lines.append(f"| {name} | " + " | ".join(str(values.get(k, "")) for k in keys) + " |")
    (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("references").add_argument("--root", type=Path, required=True)
    for name in ("tasks", "local", "packets", "report", "sample"):
        command = sub.add_parser(name)
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--label", required=True)
        if name == "packets":
            command.add_argument("--sample", action="store_true")
        if name == "sample":
            command.add_argument("--coverage", type=int, default=40)
            command.add_argument("--grounding", type=int, default=30)
            command.add_argument("--seed", type=int, default=20261206)
        if name == "local":
            command.add_argument("--host", default="http://127.0.0.1:8090")
            command.add_argument("--model", required=True)
            command.add_argument("--judge", default="local")
            command.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    commands = {
        "tasks": cmd_tasks, "local": cmd_local, "packets": cmd_packets,
        "report": cmd_report, "references": cmd_references, "sample": cmd_sample,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()

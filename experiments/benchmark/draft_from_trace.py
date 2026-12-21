"""Rebuild the draft that entered verification from a run's request trace.

The first verification pass asks the model to decompose every draft sentence,
so its `verification_claim_anchors` requests list the whole draft in order
(span ids `V01S...`). The run's audit says which of those sentences were
published and which were removed.

    python experiments/benchmark/draft_from_trace.py TRACE RUN_DIR OUT_FILE

TRACE is the tracing proxy's JSONL for one run; RUN_DIR holds its audit.json.
Prints counts only.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

SCHEMA = "verification_claim_anchors"


def flat(text: str) -> str:
    return " ".join(text.split())


def span_order(span_id: str) -> tuple[int, ...]:
    """Order span ids by their numeric parts, so V01S2 sorts before V01S10."""
    return tuple(int(n) for n in re.findall(r"\d+", span_id))


def draft_spans(trace: Path) -> list[str]:
    """Return the draft sentences, in order and unflattened, found in a trace."""
    spans: dict[str, str] = {}
    with trace.open(encoding="utf-8") as lines:
        for line in lines:
            if SCHEMA not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("event") != "end" or row.get("path") != "/v1/chat/completions":
                continue
            request = row.get("request")
            if not isinstance(request, dict):
                try:
                    request = ast.literal_eval(request)
                except (ValueError, SyntaxError):
                    continue
            schema = ((request.get("response_format") or {}).get("json_schema") or {}).get("name")
            if schema != SCHEMA:
                continue
            try:
                items = json.loads(request["messages"][1]["content"].splitlines()[1])
            except (ValueError, IndexError, KeyError, TypeError):
                continue
            for item in items:
                if isinstance(item, dict) and str(item.get("span_id", "")).startswith("V01S"):
                    spans.setdefault(item["span_id"], item["text"])
    return [spans[key] for key in sorted(spans, key=span_order)]


def draft_sentences(trace: Path) -> list[str]:
    return [flat(text) for text in draft_spans(trace)]


def join_draft(spans: list[str]) -> str:
    if any(text != text.strip() for text in spans):
        return "".join(spans).strip()
    return " ".join(spans)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("trace", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    ordered = draft_spans(args.trace)
    publication = json.loads((args.run_dir / "audit.json").read_text(encoding="utf-8"))["publication"]
    published = {flat(s["text"]) for s in publication["sentences"]}
    removed = {flat(s["text"]) for s in publication["removed_sentences"]}
    sentences = [flat(text) for text in ordered]
    unknown = [text for text in sentences if text not in published and text not in removed]
    draft = join_draft(ordered)
    args.out.write_text(draft + "\n", encoding="utf-8")
    print(
        f"{len(ordered)} draft sentences, {len(draft.split())} words; "
        f"{sum(t in published for t in sentences)} published, {sum(t in removed for t in sentences)} removed, "
        f"{len(unknown)} in neither list -> {args.out}"
    )


if __name__ == "__main__":
    main()

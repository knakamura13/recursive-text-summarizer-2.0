"""Measure what the second verification pass costs and what it changes.

Reads request traces written by the benchmark's tracing proxy (one JSON
object per line, `event` = `end`, with `request`, `response` and `seconds`).
Verification requests carry pass-prefixed ids (`V01S...`, `V02C...`), so each
chat request is assigned to a pass and a phase (decomposition, assessment,
rewrite). For sentences whose text is identical in both passes it compares the
sentence verdict (worst claim verdict, using each claim's last assessment) and
counts the changes.

Prints counts only, never span text, so it is safe on private documents.

Usage: python experiments/benchmark/second_pass_cost.py TRACE.jsonl [...]
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

PHASES = {
    "Identify independently checkable": "decompose",
    "Assess every claim": "assess",
    "Each supplied draft span says": "rewrite",
}
_PASS = re.compile(r"\bV(\d\d)[SC]\d")
_RANK = {"supported": 0, "not_meaningfully_verifiable": 0, "insufficiently_supported": 1, "contradicted": 2}


def _json_body(text: str):
    """Parse the first JSON object or array in `text` (fenced data blocks included)."""
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    value, _ = json.JSONDecoder().raw_decode(text[min(starts) :])
    return value


def _spans(body) -> list:
    return body if isinstance(body, list) else body.get("spans", [])


def _phase(system: str) -> str | None:
    for prefix, name in PHASES.items():
        if system.startswith(prefix):
            return name
    return None


def sentence_verdict(verdicts: list[str]) -> str:
    if not verdicts:
        return "unassessed"
    worst = max(verdicts, key=lambda v: _RANK.get(v, 1))
    return {0: "supported", 1: "insufficient", 2: "contradicted"}[_RANK.get(worst, 1)]


def analyse(records: list[dict]) -> dict:
    cost: dict[tuple[int, str], Counter] = {}
    spans: dict[int, dict[str, str]] = {}  # pass -> span_id -> text
    anchors: dict[int, dict[str, str]] = {}  # pass -> anchor -> span_id
    claim_anchor: dict[str, str] = {}
    claim_span: dict[str, str] = {}
    claim_verdict: dict[str, str] = {}
    for record in records:
        if record.get("event") != "end" or "completions" not in record.get("path", ""):
            continue
        messages = record["request"]["messages"]
        phase = _phase(messages[0]["content"])
        user = messages[-1]["content"]
        found = _PASS.search(user) if phase else None
        if not found:
            continue
        index = int(found.group(1))
        usage = record.get("response", {}).get("usage", {})
        bucket = cost.setdefault((index, phase), Counter())
        bucket["requests"] += 1
        bucket["input_tokens"] += usage.get("prompt_tokens", 0)
        bucket["cached_tokens"] += record.get("response", {}).get("timings", {}).get("cache_n", 0)
        bucket["output_tokens"] += usage.get("completion_tokens", 0)
        bucket["seconds"] += record.get("seconds", 0.0)
        try:
            body = _json_body(user)
            answer = _json_body(record["response"]["choices"][0]["message"]["content"])
        except (ValueError, KeyError, IndexError):
            continue
        if phase == "decompose":
            for span in _spans(body):
                spans.setdefault(index, {})[span["span_id"]] = span["text"]
            for span in answer.get("spans", []):
                for anchor in span.get("anchors", []):
                    anchors.setdefault(index, {}).setdefault(anchor, span["span_id"])
        elif phase == "assess":
            for claim in body.get("claims", []):
                claim_anchor[claim["claim_id"]] = claim.get("anchor", "")
                if claim.get("span_id"):
                    claim_span[claim["claim_id"]] = claim["span_id"]
            for finding in answer.get("findings", []):
                claim_verdict[finding["claim_id"]] = finding.get("verdict", "")
    per_span: dict[str, list[str]] = {}
    for claim_id, verdict in claim_verdict.items():
        index = int(claim_id[1:3])
        anchor = claim_anchor.get(claim_id, "")
        span_id = claim_span.get(claim_id) or anchors.get(index, {}).get(anchor) or next(
            (sid for sid, text in spans.get(index, {}).items() if anchor and anchor in text),
            None,
        )
        if span_id:
            per_span.setdefault(span_id, []).append(verdict)
    changes: Counter = Counter()
    if 1 in spans and 2 in spans:
        first = {text.strip(): sid for sid, text in spans[1].items()}
        for sid, text in spans[2].items():
            earlier = first.get(text.strip())
            if earlier is None:
                changes["changed_sentences"] += 1
                continue
            before = sentence_verdict(per_span.get(earlier, []))
            after = sentence_verdict(per_span.get(sid, []))
            changes["unchanged_sentences"] += 1
            if before != after:
                changes[f"{before}->{after}"] += 1
    return {
        "cost": {f"V{i:02d}/{p}": dict(c) for (i, p), c in sorted(cost.items())},
        "changes": dict(changes),
    }


def main(paths: list[str]) -> None:
    for path in paths:
        records = []
        for line in Path(path).read_text().splitlines():
            try:
                records.append(json.loads(line))
            except ValueError:
                continue
        print(json.dumps({"trace": Path(path).name, **analyse(records)}))


if __name__ == "__main__":
    main(sys.argv[1:])

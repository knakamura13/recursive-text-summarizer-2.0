"""Record a summary that an agent wrote outside the CLI as a benchmark run.

Usage:
    python experiments/benchmark/record_agent.py --root ROOT --label LABEL \
        --document ID --summary FILE --model MODEL --tokens N --seconds S

Writes `ROOT/runs/LABEL/<id>/summary.txt` and `run.json`. The run has no
audit, so `score.py tasks` splits the summary into sentences for grounding.
`--tokens` and `--seconds` are what the agent harness reported for the agent
(input and output tokens together, and wall time). A recorded run is never
overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from run import target_words


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--document", required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--target-ratio", type=float, default=0.1)
    args = parser.parse_args()

    manifest = json.loads((args.root / "manifest.json").read_text(encoding="utf-8"))
    document = next((d for d in manifest["documents"] if d["id"] == args.document), None)
    if document is None:
        sys.exit(f"{args.document} is not in {args.root / 'manifest.json'}")
    corpus = args.root / "corpus" / f"{args.document}.txt"
    if hashlib.sha256(corpus.read_bytes()).hexdigest() != document["text_sha256"]:
        sys.exit(f"{corpus} does not match the manifest hash")
    out = args.root / "runs" / args.label / args.document
    if (out / "run.json").exists():
        sys.exit(f"{out} already holds a recorded run")
    summary = args.summary.read_text(encoding="utf-8").strip() + "\n"
    words = len(corpus.read_text(encoding="utf-8").split())
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.txt").write_text(summary, encoding="utf-8")
    record = {
        "schema": "benchmark-run/1",
        "producer": "agent",
        "document_id": args.document,
        "label": args.label,
        "corpus_sha256": document["text_sha256"],
        "source_words": words,
        "target_words": target_words(words, args.target_ratio),
        "target_ratio": args.target_ratio,
        "model": args.model,
        "exit_code": 0,
        "wall_seconds": args.seconds,
        "published_words": len(summary.split()),
        "total_tokens": args.tokens,
    }
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{args.document}: {record['published_words']} of {record['target_words']} words")
    return 0


if __name__ == "__main__":
    sys.exit(main())

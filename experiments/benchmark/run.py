"""Run the summarizer CLI over a benchmark corpus and record what each run cost.

Usage:
    python experiments/benchmark/run.py --root ROOT --label LABEL [--target-ratio 0.1]
        [--only DOC_ID ...] -- <summarizer CLI arguments>

ROOT holds `manifest.json` (schema `benchmark-corpus/1`) and `corpus/<id>.txt`.
Everything after `--` goes to `main.py` unchanged, for example
`--provider llamacpp --llamacpp-host http://127.0.0.1:8090 --model NAME --verify`.
The runner adds `--input`, `--output`, `--audit` and `--target-words`.

Each document gets `ROOT/runs/LABEL/<id>/` with `summary.txt`, `audit.json`,
`log.txt` and `run.json`. A label that already has a document's `run.json` is
refused, so a recorded run is never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


def target_words(words: int, ratio: float) -> int:
    return max(50, round(words * ratio / 10) * 10)


def server_facts(cli_args: list[str]) -> dict[str, object] | None:
    """What a llama-server reports about itself, when the run uses one."""
    if "--provider" not in cli_args or cli_args[cli_args.index("--provider") + 1] != "llamacpp":
        return None
    host = "http://127.0.0.1:8080"
    if "--llamacpp-host" in cli_args:
        host = cli_args[cli_args.index("--llamacpp-host") + 1]
    import httpx

    props = httpx.get(f"{host}/props", timeout=10).json()
    settings = props.get("default_generation_settings", {})
    params = settings.get("params", {})
    return {
        "model_alias": props.get("model_alias"),
        "model_file": Path(str(props.get("model_path", ""))).name,
        "model_ftype": props.get("model_ftype"),
        "n_ctx": settings.get("n_ctx"),
        "build_info": props.get("build_info"),
        "sampling": {key: params.get(key) for key in ("temperature", "top_k", "top_p", "min_p", "seed")},
    }


def audit_costs(audit: dict) -> dict[str, object]:
    usage = list(audit.get("usage", ()))
    verification = list(audit.get("verification", {}).get("usage", ()))
    rows = usage + verification

    def total(key: str) -> int | None:
        values = [row.get(key) for row in rows]
        return None if any(value is None for value in values) else sum(values)

    publication = audit.get("publication") or {}
    sentences = publication.get("sentences", ())
    return {
        "requests": len(rows),
        "generation_requests": len(usage),
        "verification_requests": len(verification),
        "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"),
        "strategy": audit.get("strategy"),
        "published_sentences": len(sentences),
        "removed_sentences": len(publication.get("removed_sentences", ())),
        "sentence_verdicts": {
            verdict: sum(sentence.get("verdict") == verdict for sentence in sentences)
            for verdict in ("supported", "not_meaningfully_verifiable", "unchecked")
        },
    }


def main() -> int:
    if "--" not in sys.argv:
        sys.exit("pass the summarizer CLI arguments after --")
    split = sys.argv.index("--")
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--target-ratio", type=float, default=0.1)
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args(sys.argv[1:split])
    cli_args = sys.argv[split + 1 :]
    for reserved in ("--input", "--output", "--audit", "--target-words"):
        if reserved in cli_args:
            sys.exit(f"{reserved} is set by the runner")

    manifest = json.loads((args.root / "manifest.json").read_text(encoding="utf-8"))
    documents = [
        document
        for document in manifest["documents"]
        if args.only is None or document["id"] in args.only
    ]
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--", "summarizer", "main.py"))
    server = server_facts(cli_args)
    for document in documents:
        corpus = args.root / "corpus" / f"{document['id']}.txt"
        if sha256(corpus) != document["text_sha256"]:
            sys.exit(f"{corpus} does not match the manifest hash")
        out = args.root / "runs" / args.label / document["id"]
        if (out / "run.json").exists():
            sys.exit(f"{out} already holds a recorded run")
        out.mkdir(parents=True, exist_ok=True)
        words = len(corpus.read_text(encoding="utf-8").split())
        target = target_words(words, args.target_ratio)
        command = [
            sys.executable, str(REPO / "main.py"), *cli_args,
            "--input", str(corpus),
            "--output", str(out / "summary.txt"),
            "--audit", str(out / "audit.json"),
            "--target-words", str(target),
        ]
        started = time.monotonic()
        with (out / "log.txt").open("w", encoding="utf-8") as log:
            exit_code = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
        seconds = round(time.monotonic() - started, 1)
        record: dict[str, object] = {
            "schema": "benchmark-run/1",
            "document_id": document["id"],
            "label": args.label,
            "corpus_sha256": document["text_sha256"],
            "source_words": words,
            "target_words": target,
            "target_ratio": args.target_ratio,
            "cli_args": cli_args,
            "commit": commit,
            "summarizer_dirty": dirty,
            "server": server,
            "exit_code": exit_code,
            "wall_seconds": seconds,
        }
        summary = out / "summary.txt"
        if summary.exists():
            record["published_words"] = len(summary.read_text(encoding="utf-8").split())
        audit_path = out / "audit.json"
        if audit_path.exists():
            record.update(audit_costs(json.loads(audit_path.read_text(encoding="utf-8"))))
        (out / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(
            f"{document['id']}: exit {exit_code}, {seconds}s, "
            f"{record.get('published_words')} of {target} words, {record.get('requests')} requests",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

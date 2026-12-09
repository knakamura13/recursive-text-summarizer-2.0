"""Apply a reviewer's edits to drafted checklists and freeze them.

Usage:
    python experiments/benchmark/freeze_keypoints.py --root ROOT --edits EDITS.json

Reads `ROOT/keypoints/draft/<id>.json` for every document named in EDITS.json,
applies its edits, and writes `ROOT/keypoints/final/<id>.json` plus
`ROOT/keypoints/final/FROZEN.json` (the SHA-256 of each final checklist and of
its corpus text). Run `check_keypoints.py` on each final file afterwards.

EDITS.json:
    {"reviewer": "...", "documents": {"<id>": {"KP07": <edit>, ...}, ...}}
An edit is {"drop": true}, or {"statement": "..."} with optional
"keep_quotes": [indexes] and "split": {"id", "statement", "tier", "category",
"quotes": [indexes of the original's quotes]}. A document with no edits is
frozen as drafted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply_edits(document: str, draft: dict, edits: dict) -> list[dict]:
    known = {point["id"].rsplit("-", 1)[1] for point in draft["key_points"]}
    unknown = set(edits) - known
    if unknown:
        raise SystemExit(f"{document}: edits name unknown points {sorted(unknown)}")
    points: list[dict] = []
    for point in draft["key_points"]:
        edit = edits.get(point["id"].rsplit("-", 1)[1])
        if edit is None:
            points.append(point)
            continue
        if edit.get("drop"):
            continue
        quotes = point["source_quotes"]
        changed = dict(point, statement=edit["statement"])
        if "keep_quotes" in edit:
            changed["source_quotes"] = [quotes[i] for i in edit["keep_quotes"]]
        points.append(changed)
        split = edit.get("split")
        if split:
            points.append({
                "id": f"{document}-{split['id']}",
                "statement": split["statement"],
                "category": split["category"],
                "tier": split["tier"],
                "source_quotes": [quotes[i] for i in split["quotes"]],
            })
    return points


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--edits", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.edits.read_text(encoding="utf-8"))
    out_dir = args.root / "keypoints" / "final"
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen = {}
    for document, edits in spec["documents"].items():
        draft = json.loads((args.root / "keypoints" / "draft" / f"{document}.json").read_text(encoding="utf-8"))
        points = apply_edits(document, draft, edits)
        final = dict(draft, key_points=points, reviewed_by=spec["reviewer"], schema="benchmark-keypoints/1")
        path = out_dir / f"{document}.json"
        path.write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        frozen[document] = {
            "keypoints_sha256": sha256(path),
            "corpus_sha256": sha256(args.root / "corpus" / f"{document}.txt"),
            "key_points": len(points),
            "must": sum(point["tier"] == "must" for point in points),
        }
    (out_dir / "FROZEN.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    for document, facts in frozen.items():
        print(f"{document}: {facts['key_points']} key points ({facts['must']} must)")


if __name__ == "__main__":
    main()

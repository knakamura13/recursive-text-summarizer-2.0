"""Check a key-point checklist against its corpus text.

Usage: python3 check_keypoints.py --root ROOT CHECKLIST.json
Exit 0 when every key point is valid and every quote is an exact substring
of ROOT/corpus/<id>.txt; exit 1 with one line per problem otherwise.
"""
import argparse
import json
import sys
from pathlib import Path

CATEGORIES = {
    "definition", "explanation", "distinction", "relationship",
    "procedure", "guidance", "example", "finding", "caveat",
}
TIERS = {"must", "should"}
def main(root: Path, path: Path) -> int:
    data = json.loads(path.read_text(encoding="utf-8"))
    text = (root / "corpus" / f"{data['document_id']}.txt").read_text(encoding="utf-8")
    problems = []
    seen = set()
    points = data.get("key_points", [])
    if not points:
        problems.append("no key points")
    for point in points:
        pid = point.get("id", "?")
        if pid in seen:
            problems.append(f"{pid}: duplicate id")
        seen.add(pid)
        if point.get("category") not in CATEGORIES:
            problems.append(f"{pid}: category {point.get('category')!r} not in {sorted(CATEGORIES)}")
        if point.get("tier") not in TIERS:
            problems.append(f"{pid}: tier must be 'must' or 'should'")
        statement = point.get("statement", "")
        if not statement or len(statement.split()) > 40:
            problems.append(f"{pid}: statement missing or over 40 words")
        quotes = point.get("source_quotes") or []
        if not quotes:
            problems.append(f"{pid}: no source quote")
        for quote in quotes:
            if len(quote.split()) < 4:
                problems.append(f"{pid}: quote under 4 words: {quote!r}")
            elif quote not in text:
                problems.append(f"{pid}: quote not found verbatim: {quote[:80]!r}")
    for line in problems:
        print(line)
    must = sum(1 for p in points if p.get("tier") == "must")
    print(f"{len(points)} key points ({must} must), {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("checklist", type=Path)
    args = parser.parse_args()
    sys.exit(main(args.root, args.checklist))

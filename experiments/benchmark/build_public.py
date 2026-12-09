"""Build the public calibration corpus from GovReport's GAO test split.

Usage: python experiments/benchmark/build_public.py PATH/TO/gao_test.jsonl

Source: https://huggingface.co/datasets/launch/gov_report, file
`data/gao_test.jsonl` (CC BY 4.0; Huang et al., 2021, "Efficient Attentions for
Long Document Summarization"). The reports themselves are U.S. Government
Accountability Office publications. The script refuses a file whose SHA-256 is
not the one recorded below, then writes `public/corpus/<id>.txt` (section
titles as markdown headings), `public/references/<id>.md` (GAO's own
highlights, the human-written reference summary) and `public/manifest.json`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

SOURCE_SHA256 = "5285ee273ae430003c1e8fdb45ed7c6757349c114d2cae45160845ef60a49a94"
REPORTS = ("GAO-20-248", "GAO-20-378", "GAO-20-470")
KIND = {
    "GAO-20-248": "government report, health trends and findings",
    "GAO-20-378": "government report, short and procedural",
    "GAO-20-470": "government report, cost figures",
}
OUT = Path(__file__).resolve().parent / "public"


def flatten(sections: list[dict], depth: int = 2) -> list[str]:
    blocks: list[str] = []
    for section in sections:
        title = (section.get("section_title") or "").strip()
        if title:
            blocks.append("#" * min(depth, 4) + " " + title)
        blocks += [" ".join(p.split()) for p in section.get("paragraphs", []) if p.strip()]
        blocks += flatten(section.get("subsections", []), depth + 1)
    return blocks


def main(path: Path) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        sys.exit(f"{path} has SHA-256 {digest}, expected {SOURCE_SHA256}")
    rows = {row["id"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    (OUT / "corpus").mkdir(parents=True, exist_ok=True)
    (OUT / "references").mkdir(parents=True, exist_ok=True)
    documents = []
    for report_id in REPORTS:
        row = rows[report_id]
        document_id = report_id.lower()
        text = f"# {row['title']}\n\n" + "\n\n".join(flatten(row["report"])) + "\n"
        corpus = OUT / "corpus" / f"{document_id}.txt"
        corpus.write_text(text, encoding="utf-8")
        reference = "\n\n".join(
            f"## {section['section_title']}\n\n" + "\n\n".join(" ".join(p.split()) for p in section["paragraphs"])
            for section in row["highlight"]
        )
        (OUT / "references" / f"{document_id}.md").write_text(reference + "\n", encoding="utf-8")
        documents.append({
            "id": document_id,
            "kind": KIND[report_id],
            "title": row["title"],
            "source_url": row["url"],
            "published_date": row["published_date"][:10],
            "words": len(text.split()),
            "characters": len(text),
            "headings": sum(line.startswith("#") for line in text.splitlines()),
            "reference_words": len(reference.split()),
            "text_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        })
    manifest = {
        "schema": "benchmark-corpus/1",
        "source": "launch/gov_report data/gao_test.jsonl (CC BY 4.0)",
        "source_sha256": digest,
        "documents": documents,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

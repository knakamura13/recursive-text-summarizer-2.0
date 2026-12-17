"""Issue #240: an abbreviation's period does not end a sentence, in draft spans."""

from summarizer.verification import split_draft_spans

# Invented text, not taken from any benchmark document.
DRAFT = (
    "The atlas is edited by Dr. Vell Oran, and Prof. Pim Saro. "
    "Tasker et al. (1972) found a rise in tides, e.g. near the north pier. "
    "Mr. Quill compared rain vs. snow in 1990, i.e. winter data."
)
EXPECTED = [
    "The atlas is edited by Dr. Vell Oran, and Prof. Pim Saro.",
    "Tasker et al. (1972) found a rise in tides, e.g. near the north pier.",
    "Mr. Quill compared rain vs. snow in 1990, i.e. winter data.",
]


def test_draft_spans_do_not_split_after_abbreviations():
    spans = split_draft_spans(DRAFT, pass_index=1)
    assert [span.text.strip() for span in spans] == EXPECTED
    assert "".join(span.text for span in spans) == DRAFT

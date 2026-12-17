"""Issue #240: an abbreviation's period does not end a sentence, in every splitter."""

import pytest

from summarizer.segmentation import SENTENCE_TOKENIZER
from summarizer.text import default_sentence_tokenizer
from summarizer.verification import split_draft_spans

# Invented text, not taken from any benchmark document.
DRAFT = (
    "The atlas is edited by Dr. Vell Oran, and Prof. Pim Saro. "
    "Tasker et al. (1972) found a rise in tides, e.g. near No. 4 pier. "
    "Mr. Quill compared rain vs. snow in Fig. 2, i.e. winter data."
)
EXPECTED = [
    "The atlas is edited by Dr. Vell Oran, and Prof. Pim Saro.",
    "Tasker et al. (1972) found a rise in tides, e.g. near No. 4 pier.",
    "Mr. Quill compared rain vs. snow in Fig. 2, i.e. winter data.",
]


def test_draft_spans_do_not_split_after_abbreviations():
    spans = split_draft_spans(DRAFT, pass_index=1)
    assert [span.text.strip() for span in spans] == EXPECTED
    assert "".join(span.text for span in spans) == DRAFT


@pytest.mark.parametrize(
    "split",
    [
        lambda text: [text[s:e] for s, e in SENTENCE_TOKENIZER.span_tokenize(text)],
        default_sentence_tokenizer,
    ],
    ids=["segmentation", "legacy-chunker"],
)
def test_other_splitters_agree(split):
    assert [part.strip() for part in split(DRAFT)] == EXPECTED

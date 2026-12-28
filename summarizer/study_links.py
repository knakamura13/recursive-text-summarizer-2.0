"""Find the passages of the reading that a summary sentence rests on.

No model is asked. A sentence is compared with every run of one to three
source sentences by the rare words they share. The summary follows the
reading's order, so a second pass prefers passages near those of the
neighbouring sentences. That settles ties between places that use the same
words.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from nltk.stem.porter import PorterStemmer

from summarizer.study_text import Block, Item

_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
_BREAK = re.compile(r"\n\s*\n|\n(?=\s*(?:[#|>*•-]|\d{1,3}[.)]\s))|(?<=[.!?])[\"'”’)\]]*\s+(?=[A-Z\"'“‘(\[])")
# A sentence longer than this is cut at a line break or a space.
_MAX_SENTENCE_CHARS = 500
_WINDOW = 3
_MAX_PASSAGES = 3
_MAX_TABLE_PASSAGES = 5
# Shares of a sentence's word weight: what the first passage and each further one must cover.
_MIN_FIRST = 0.22
_MIN_FURTHER = 0.2
_CONTEXT_SHARE = 0.4
_NEAR_BONUS = 0.18
_LENGTH_COST = 0.012

_STOPWORDS = frozenset(
    "a an and are as at be been but by can do does each for from had has have he her his how i if "
    "in into is it its may more most not of on or other our she so some such than that the their "
    "them then there these they this those to was we were what when where which while who will "
    "with would you your also about any both one only same stated reading".split()
)


@dataclass(frozen=True, slots=True)
class Passage:
    """`text[start:end]` of the reading, in code points."""

    start: int
    end: int


_stemmer = PorterStemmer()


@lru_cache(maxsize=50_000)
def _stem(word: str) -> str:
    return word if word.isdigit() else _stemmer.stem(word)


def _terms(text: str) -> list[str]:
    words = (word.lower().replace("’", "'") for word in _WORD.findall(text))
    return [_stem(word.removesuffix("'s")) for word in words if word not in _STOPWORDS]


def _sentences(text: str) -> list[Passage]:
    cuts = [0, *(match.end() for match in _BREAK.finditer(text)), len(text)]
    spans: list[Passage] = []
    for start, end in zip(cuts, cuts[1:]):
        while end - start > _MAX_SENTENCE_CHARS:
            limit = start + _MAX_SENTENCE_CHARS
            cut = max(text.rfind("\n", start + 1, limit), text.rfind(" ", start + 1, limit))
            cut = limit if cut <= start else cut + 1
            spans.append(Passage(start, cut))
            start = cut
        spans.append(Passage(start, end))
    trimmed = []
    for span in spans:
        body = text[span.start : span.end]
        if re.search(r"\w", body):
            start = span.start + len(body) - len(body.lstrip())
            trimmed.append(Passage(start, start + len(body.strip())))
    return trimmed


class PassageFinder:
    def __init__(self, reading: str) -> None:
        self._spans = _sentences(reading)
        self._terms = [frozenset(_terms(reading[span.start : span.end])) for span in self._spans]
        counts = Counter(term for terms in self._terms for term in terms)
        total = max(1, len(self._spans))
        self._weight = {term: math.log(1 + total / count) for term, count in counts.items()}
        self._places: dict[str, list[int]] = {}
        for index, terms in enumerate(self._terms):
            for term in terms:
                self._places.setdefault(term, []).append(index)

    def link(self, blocks: list[Block]) -> dict[int, list[Passage]]:
        """The passages of every item by its number, best passage first."""
        queries = _queries(blocks)
        first = {item.n: self._search(item, context, None) for item, context in queries}
        # Where in the reading the summary is at each item, from the confident first matches.
        anchors = [
            (item.n, windows[0][1])
            for item, _ in queries
            if (windows := first[item.n]) and windows[0][0] >= 0.5
        ]
        numbers = [number for number, _ in anchors]
        found = {}
        for item, context in queries:
            position = bisect_left(numbers, item.n)
            near = [
                place
                for number, place in anchors[max(0, position - 4) : position + 5]
                if number != item.n
            ]
            expected = sorted(near)[len(near) // 2] if near else None
            windows = self._search(item, context, expected)
            found[item.n] = self._merge([(low, high) for _, low, high in windows])
        return found

    def _search(
        self, item: Item, context: frozenset[str], expected: int | None
    ) -> list[tuple[float, int, int]]:
        wanted = {term: self._weight[term] for term in set(_terms(item.text)) if term in self._weight}
        total = sum(wanted.values())
        if not total:
            return []
        own = frozenset(wanted)
        around = {term: self._weight[term] for term in context - own if term in self._weight}
        # All context words together weigh this share of the item, so they never outvote it.
        scale = _CONTEXT_SHARE * total / (sum(around.values()) or 1)
        wanted |= {term: weight * scale for term, weight in around.items()}
        candidates = sorted({place for term in own for place in self._places[term]})
        spread = max(12.0, len(self._spans) * 0.04)
        left = dict(wanted)
        chosen: list[tuple[float, int, int]] = []
        for _ in range(_MAX_TABLE_PASSAGES if item.cells else _MAX_PASSAGES):
            best: tuple[float, float, int, int] | None = None
            for low in candidates:
                terms: set[str] = set()
                for high in range(low, min(low + _WINDOW, len(self._spans))):
                    gained = (self._terms[high] & left.keys()) - terms
                    # A passage starts and ends with a sentence that adds a word of the
                    # item itself. The context only decides between passages.
                    if not gained & own:
                        if high == low:
                            break
                        continue
                    terms |= gained
                    covered = sum(left[term] for term in terms) / total
                    score = covered - _LENGTH_COST * (high - low)
                    if expected is not None:
                        score += _NEAR_BONUS * math.exp(-abs(low - expected) / spread)
                    if best is None or score > best[0]:
                        best = (score, covered, low, high)
            if best is None or best[1] < (_MIN_FURTHER if chosen else _MIN_FIRST):
                break
            _, covered, low, high = best
            chosen.append((covered, low, high))
            for index in range(low, high + 1):
                for term in self._terms[index]:
                    left.pop(term, None)
        return chosen

    def _merge(self, windows: list[tuple[int, int]]) -> list[Passage]:
        merged: list[tuple[int, int]] = []
        for low, high in windows:
            touching = next(
                (i for i, (a, b) in enumerate(merged) if low <= b + 1 and high >= a - 1), None
            )
            if touching is None:
                merged.append((low, high))
            else:
                a, b = merged[touching]
                merged[touching] = (min(a, low), max(b, high))
        return [Passage(self._spans[low].start, self._spans[high].end) for low, high in merged]


def _queries(blocks: list[Block]) -> list[tuple[Item, frozenset[str]]]:
    """Each item with the words of its heading and, in a list, the line above the list."""
    queries: list[tuple[Item, frozenset[str]]] = []
    heading: frozenset[str] = frozenset()
    lead: frozenset[str] = frozenset()
    for block in blocks:
        if block.kind == "heading":
            queries.append((block.items[0], frozenset()))
            heading = lead = frozenset(_terms(block.items[0].text))
        elif block.kind == "list":
            for entry in block.entries:
                around = frozenset(term for item in entry.items for term in _terms(item.text))
                queries.extend((item, lead | around) for item in entry.items)
        else:
            context = heading | frozenset(_terms(" ".join(block.header)))
            queries.extend((item, context) for item in block.items)
            if block.kind == "paragraph":
                lead = heading | frozenset(_terms(block.items[-1].text))
    return queries

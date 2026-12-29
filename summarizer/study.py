"""Write a study summary of one reading, then mark the sentences to look up.

One request reads the whole text and writes the summary. A second request
compares every numbered sentence with the reading and labels the doubtful
ones. A sentence labelled `wrong` is checked once more. When both checks call
it wrong, the correction from the second check takes its place, because the
sentences after it may depend on it. Code removes it only when that check gives
no usable correction. Everything else stays, with its mark.

The prompts are the ones measured in the audit of December 2026. Changing a
word of them needs a new measurement.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from summarizer.providers.base import (
    GenerationRequest,
    GenerationResult,
    ProviderResponseError,
    RequestImage,
)
from summarizer.study_text import Block, corrected_items, parse_blocks, without_items

StudyLevel = Literal["speed", "balanced", "quality"]
MarkLabel = Literal["wrong", "lost_condition", "not_in_reading"]
MARK_LABELS: tuple[MarkLabel, ...] = ("wrong", "lost_condition", "not_in_reading")

SONNET = "claude-sonnet-5-6"
HAIKU = "claude-haiku-5-5"
# List price in dollars per million tokens (input, output), read on 2026-12-28.
PRICES: dict[str, tuple[float, float]] = {SONNET: (2.0, 10.0), HAIKU: (0.10, 0.50)}
# Haiku 5.5 costs five times as much for a prompt above this many tokens.
_HAIKU_LONG_PROMPT_TOKENS = 100_000


@dataclass(frozen=True, slots=True)
class StudyPreset:
    """`share` is the length asked for, as a share of the reading. None sets no limit.

    `written_share`, `output_tokens_per_word` and `words_per_second` are means
    measured on two chapters. They serve the estimates only.
    """

    writer: str
    checker: str | None
    share: float | None
    written_share: float
    output_tokens_per_word: float
    words_per_second: float


PRESETS: dict[StudyLevel, StudyPreset] = {
    "speed": StudyPreset(HAIKU, None, 0.25, 0.51, 1.9, 130.0),
    "balanced": StudyPreset(SONNET, SONNET, 0.25, 0.40, 1.03, 175.0),
    "quality": StudyPreset(SONNET, SONNET, None, 0.55, 1.37, 135.0),
}

# Longest reading for one request. The writer's answer has to fit MAX_OUTPUT_TOKENS.
MAX_READING_WORDS = 60_000
# Above this, no reading was measured.
MEASURED_READING_WORDS = 16_000
MAX_OUTPUT_TOKENS = 128_000
# What one picture of a page may cost to read. Pictures are drawn to fit it.
PICTURE_TOKENS = 1_568

WRITER_SYSTEM = (
    "You write study material from a reading. Reply with the requested text and nothing else."
)
CHECKER_SYSTEM = (
    "You check study material against its reading. "
    "Reply with the requested JSON object and nothing else."
)

_NO_LIMIT = (
    "Length: there is no word target. Write as much as the content needs. Do not leave out a "
    "point to be brief, because the student will not see the original. Do not pad."
)
_QUARTER = (
    "Length: about {words} words, a quarter of the reading. Within that limit keep first what an "
    "exam would ask: definitions, claims with their reasons and holders, complete lists, "
    "contrasts, conditions and limits. Shorten the wording and drop side details before you drop "
    "a point."
)

_WRITE = """<reading title="{title}">
{source}
</reading>

Write a study summary of this reading for a graduate student. The student will be examined on the reading and has no time for the original. Your summary is the only thing they will study, so it must be able to stand in for the reading.

What to keep:
- every definition and key term, with one or two of the reading's own examples, and what sets it apart from the terms it can be confused with
- every main claim with its reason or evidence, and who holds, proposed or found it (names, and years when the reading gives them)
- complete lists: criteria, stages, steps, components, techniques. Say how many there are and leave none out
- numbers, thresholds, durations and formulas, with what each one refers to
- conditions, limits, exceptions, criticisms and degrees of certainty. Never state a claim more firmly or more widely than the reading does
- worked cases, dialogues and examples that teach something: the facts, what was done, why, and the principle behind it
- what figures, tables and exhibits show
- disagreements: who disagrees with whom, on what, and which side the reading finds stronger

What to leave out: repetition, previews and recaps, side stories that teach nothing, and the reference list.

{length}
{pictures}
Only the reading: use no outside facts. If the reading contradicts itself, say so and give both versions.

Form:
- Markdown. Start with an overview of 100 to 200 words: the question the reading answers, its main claims, and how its parts connect.
- Then follow the reading's own order and headings.
- Put each key term in bold where it is defined.
- Use a table to compare two or more theories, methods, groups or conditions on the same features. Write "not stated in the reading" in a cell that the reading leaves open.
- Use numbered lists for criteria, stages and steps.
- Write full, plain sentences that can be understood one at a time. Name the person or thing instead of "this" or "they" when the sentence before does not make it clear.
- Do not talk about the summary itself.

Reply with the summary and nothing else.
"""

# Added to the prompts when pictures of pages come with the reading, and only then.
_WRITE_PICTURES = """
Pictures: before the reading stand pictures of some of its pages ({names}). The text of these pages has lost something: a formula is missing or garbled, a figure is absent, or the page is a scan. Read each picture and use it like the text.
- Take formulas, symbols, exponents and signs from the pictures, not from the text. Give every formula that is defined, named, numbered or used again, with what each symbol stands for and when it holds.
- Write a formula on one line in plain characters, for example v² = v₀² + 2a(x − x₀) or z = (x̄ − μ) / (σ / √n). Do not use LaTeX.
- Write a subscript that has no small character of its own with an underscore, and a space after it, for example k_g ΔT or r_max − r. Never run it into the letter, because kg reads as kilogram.
- Say what each figure, chart or diagram shows: what is drawn or plotted, the values or trend to remember, and the point it makes.
- A picture shows its whole page. Leave out what belongs to another section than the reading.
"""

_CHECK_PICTURES = """
Pictures: before the reading stand pictures of some of its pages ({names}). They are part of the reading. The text of these pages has lost formulas, figures or words that the pictures show. Compare every formula, symbol, exponent, sign and statement on a figure with the pictures, and do not mark an item that a picture supports.
"""

_CHECK = """<reading title="{title}">
{source}
</reading>

<summary>
{summary}
</summary>

A student will study this summary in place of the reading. Every sentence, heading and table row has a number. You did not write the summary. Your marks tell the student which items to look up in the reading before trusting them.

Check {range}. Take them in order. For each item, find the passage of the reading that it rests on and compare the two. Mark the item when one of these is true:
- "wrong": the reading contradicts a claim in it. Look at who did what, numbers and counts, names, order, and which group or term is meant.
- "lost_condition": it drops or widens a condition, limit, group, date or degree of certainty, so a reader would believe more than the reading says. Look for may, might, often, usually, most, some and about. Do not mark it when a neighbouring item restores the condition.
- "not_in_reading": it makes a claim that the reading neither states nor clearly implies.
{pictures}
Do not mark an item because it is short, reworded or leaves out detail. Most items are right. A mark on a right item costs the student time, and a missing mark lets an error through.

Reply with one JSON object and nothing else. Leave out every item that is right:
{{"marks": [{{"n": 12, "label": "wrong", "reading_says": "words copied from the reading, or what is missing from it"}}]}}
"""

# Added to the second check only, so the first one stays the prompt that was measured.
_CORRECT = """
Add a "correction" to the entry of every item that you mark "wrong": the item written again with the contradicted claim put right from the reading. Change nothing else. Keep the names, the bold and the other claims, and write a table row as its cells with | between them. The items before and after it stay as they are, so the correction must still fit between them. If the whole item is wrong, write what the reading says on that point.
{"marks": [{"n": 12, "label": "wrong", "reading_says": "words copied from the reading", "correction": "the whole item, corrected"}]}
"""


@dataclass(frozen=True, slots=True)
class Mark:
    n: int
    label: MarkLabel
    reading_says: str
    correction: str = ""


@dataclass(frozen=True, slots=True)
class RemovedItem:
    """The draft's text, its first mark, and the text now in its place, if any."""

    text: str
    mark: Mark
    correction: str | None = None


@dataclass(frozen=True, slots=True)
class CheckedSummary:
    """`removed` holds what two checks called wrong."""

    blocks: list[Block]
    marks: dict[int, Mark]
    removed: list[RemovedItem]


def _inside_reading(text: str) -> str:
    """The source text, unable to close the `<reading>` element it stands in."""
    return re.sub(r"<(?=/?(?:reading|summary)\b)", "‹", text, flags=re.IGNORECASE)


def _attribute(title: str) -> str:
    return " ".join(title.replace('"', "'").replace("<", "‹").split())


def _about(pictures: Sequence[RequestImage], text: str) -> str:
    return text.format(names=", ".join(picture.name for picture in pictures)) if pictures else ""


def writer_prompt(
    title: str, source: str, share: float | None, pictures: Sequence[RequestImage] = ()
) -> str:
    if share is None:
        length = _NO_LIMIT
    elif share == 0.25:
        length = _QUARTER.format(words=max(50, round(len(source.split()) * share / 10) * 10))
    else:
        raise ValueError("the prompt was measured for a quarter of the reading only")
    return _WRITE.format(
        title=_attribute(title),
        source=_inside_reading(source),
        length=length,
        pictures=_about(pictures, _WRITE_PICTURES),
    )


def check_prompt(
    title: str,
    source: str,
    blocks: list[Block],
    only: list[int] | None = None,
    pictures: Sequence[RequestImage] = (),
) -> str:
    lines = []
    for block in blocks:
        if block.kind == "table":
            lines.append("| " + " | ".join(block.header) + " |")
        lines.extend(f"{item.n}. {item.text}" for item in block.all_items())
    prompt = _CHECK.format(
        title=_attribute(title),
        source=_inside_reading(source),
        summary=_inside_reading("\n".join(lines)),
        range="every item" if only is None else f"items {', '.join(map(str, only))} only",
        pictures=_about(pictures, _CHECK_PICTURES),
    )
    return prompt if only is None else prompt + _CORRECT


class UnreadableCheckError(ProviderResponseError):
    """The checker's answer was not the JSON object that was asked for."""


def parse_marks(text: str, known: set[int]) -> dict[int, Mark]:
    """The marks of one check by item number. Marks on unknown items are dropped."""
    try:
        entries = json.loads(text[text.index("{") : text.rindex("}") + 1])["marks"]
        if not isinstance(entries, list):
            raise TypeError("marks is not a list")
        marks = {}
        for entry in entries:
            number, label = int(entry["n"]), entry["label"]
            if number in known and label in MARK_LABELS:
                says, correction = (
                    str(entry.get(key) or "").strip() for key in ("reading_says", "correction")
                )
                marks.setdefault(number, Mark(number, label, says, correction))
        return marks
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise UnreadableCheckError("the check did not return a readable list of marks") from error


Ask = Callable[[GenerationRequest], GenerationResult]


def write_summary(
    ask: Ask,
    *,
    title: str,
    source: str,
    preset: StudyPreset,
    timeout: float,
    pictures: Sequence[RequestImage] = (),
) -> str:
    return ask(
        GenerationRequest(
            model=preset.writer,
            instructions=WRITER_SYSTEM,
            input_text=writer_prompt(title, source, preset.share, pictures),
            images=tuple(pictures),
            timeout_seconds=timeout,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            operation_id="study_write",
        )
    ).text


def check_summary(
    ask: Ask,
    *,
    title: str,
    source: str,
    draft: str,
    checker: str,
    timeout: float,
    pictures: Sequence[RequestImage] = (),
) -> CheckedSummary:
    """Mark the draft's doubtful items and correct those that two checks call wrong."""
    blocks = parse_blocks(draft)
    items = {item.n: item for block in blocks for item in block.all_items()}
    headings = {item.n for block in blocks if block.kind == "heading" for item in block.items}

    def check(only: list[int] | None) -> dict[int, Mark]:
        request = GenerationRequest(
            model=checker,
            instructions=CHECKER_SYSTEM,
            input_text=check_prompt(title, source, blocks, only, pictures),
            images=tuple(pictures),
            timeout_seconds=timeout,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            operation_id="study_check",
        )
        known = set(items) if only is None else set(only)
        try:
            return parse_marks(ask(request).text, known)
        except UnreadableCheckError:
            return parse_marks(ask(request).text, known)

    marks = check(None)
    # A heading carries the text below it, so it can be marked but never replaced.
    wrong = sorted(n for n, mark in marks.items() if mark.label == "wrong" and n not in headings)
    removed: list[RemovedItem] = []
    if wrong:
        second = check(wrong)
        gone = [n for n in wrong if n in second and second[n].label == "wrong"]
        corrected = corrected_items(items, {n: second[n].correction for n in gone})
        removed = [
            RemovedItem(
                items[n].text, marks.pop(n), corrected[n].text if n in corrected else None
            )
            for n in gone
        ]
        blocks = without_items(blocks, set(gone), corrected)
    return CheckedSummary(blocks, marks, removed)


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """The list price of one request, or None for a model without a known price."""
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    if model == HAIKU and input_tokens > _HAIKU_LONG_PROMPT_TOKENS:
        price_in, price_out = price_in * 5, price_out * 5
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


@dataclass(frozen=True, slots=True)
class StudyEstimate:
    """`cost_high_usd` is the cost with a second check. It equals `cost_usd` without checks."""

    cost_usd: float
    cost_high_usd: float
    seconds: float
    summary_words: int
    pictures: int


def estimate(level: StudyLevel, characters: int, words: int, pictures: int = 0) -> StudyEstimate:
    """What a Run would cost and take, from the means measured on two chapters."""
    preset = PRESETS[level]
    # About 3 characters per token for these models on English prose.
    reading_tokens = characters / 3 + 700 + pictures * PICTURE_TOKENS
    summary_words = round(words * preset.written_share)
    dollars = cost_usd(preset.writer, int(reading_tokens), int(words * preset.output_tokens_per_word))
    high = dollars
    seconds = 10 + words / preset.words_per_second
    if preset.checker is not None:
        check_tokens = int(reading_tokens + summary_words * 2.4)
        dollars = (dollars or 0) + (cost_usd(preset.checker, check_tokens, 2_900) or 0)
        # One Balanced Run in nine needed the second check. The most that a Run
        # cost was 10% above the estimate, the second check aside (44 Runs).
        high = 1.1 * (dollars + (cost_usd(preset.checker, check_tokens, 1_000) or 0))
        seconds += 25
    return StudyEstimate(
        round(dollars or 0, 4), round(high or 0, 4), round(seconds), summary_words, pictures
    )

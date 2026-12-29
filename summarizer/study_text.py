"""The Markdown of a study summary as numbered blocks.

`parse_blocks` reads the forms the writer is asked for: headings, paragraphs,
lists and tables. Every heading, sentence and table row is one `Item` with a
number, in reading order. The check names items by these numbers, and a reader
selects them to see their passages.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal

_HEADING = re.compile(r"\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_LIST_ENTRY = re.compile(r"(\s*)([-*+]|\d{1,3}[.)])\s+(.*)$")
_TABLE_RULE = re.compile(r"\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")
_THEMATIC_BREAK = re.compile(r"\s{0,3}([-*_])(\s*\1){2,}\s*$")
_SENTENCE_BREAK = re.compile(
    r"(?<=[.!?])(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bal\.)(?<!\bvs\.)\s+(?=[A-Z\"'(*“‘])"
)
_CELL_BREAK = re.compile(r"(?<!\\)\|")

BlockKind = Literal["heading", "paragraph", "list", "table"]


@dataclass(frozen=True, slots=True)
class Item:
    """One heading, sentence or table row. `cells` is set for a table row only."""

    n: int
    text: str
    cells: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ListEntry:
    depth: int
    marker: str
    items: tuple[Item, ...]


@dataclass(frozen=True, slots=True)
class Block:
    """`items` holds a heading, the sentences of a paragraph, or table rows."""

    kind: BlockKind
    items: tuple[Item, ...] = ()
    level: int = 0
    header: tuple[str, ...] = ()
    entries: tuple[ListEntry, ...] = ()

    def all_items(self) -> Iterator[Item]:
        yield from self.items
        for entry in self.entries:
            yield from entry.items


@dataclass(slots=True)
class _Builder:
    count: int = 0
    blocks: list[Block] = field(default_factory=list)

    def item(self, text: str, cells: tuple[str, ...] = ()) -> Item:
        self.count += 1
        return Item(self.count, text, cells)

    def sentences(self, text: str) -> tuple[Item, ...]:
        return tuple(
            self.item(part.strip())
            for part in _SENTENCE_BREAK.split(text)
            if re.search(r"\w", part)
        )


def _cells(line: str) -> tuple[str, ...]:
    body = line.strip().removeprefix("|")
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    return tuple(cell.strip().replace("\\|", "|") for cell in _CELL_BREAK.split(body))


def _is_table_start(lines: list[str], index: int) -> bool:
    return (
        "|" in lines[index]
        and index + 1 < len(lines)
        and "|" in lines[index + 1]
        and _TABLE_RULE.match(lines[index + 1]) is not None
    )


def parse_blocks(markdown: str) -> list[Block]:
    lines = markdown.splitlines()
    out = _Builder()
    index = 0
    while index < len(lines):
        line = lines[index]
        heading = _HEADING.match(line)
        if not line.strip() or _THEMATIC_BREAK.match(line):
            index += 1
        elif heading:
            if re.search(r"\w", heading[2]):
                out.blocks.append(
                    Block("heading", (out.item(heading[2]),), level=len(heading[1]))
                )
            index += 1
        elif _is_table_start(lines, index):
            header = _cells(line)
            index += 2
            rows = []
            while index < len(lines) and "|" in lines[index]:
                cells = _cells(lines[index])
                # A row is as wide as the header, so the page never shows a ragged table.
                cells = (*cells, *[""] * (len(header) - len(cells)))[: len(header)]
                if any(re.search(r"\w", cell) for cell in cells):
                    rows.append(out.item(" | ".join(cells), cells))
                index += 1
            out.blocks.append(Block("table", tuple(rows), header=header))
        elif _LIST_ENTRY.match(line):
            index = _read_list(lines, index, out)
        else:
            text = [line.strip()]
            index += 1
            while index < len(lines) and not _starts_block(lines, index):
                text.append(lines[index].strip())
                index += 1
            items = out.sentences(" ".join(text))
            if items:
                out.blocks.append(Block("paragraph", items))
    return out.blocks


def _starts_block(lines: list[str], index: int) -> bool:
    line = lines[index]
    return (
        not line.strip()
        or _HEADING.match(line) is not None
        or _LIST_ENTRY.match(line) is not None
        or _is_table_start(lines, index)
    )


def _read_list(lines: list[str], index: int, out: _Builder) -> int:
    entries: list[ListEntry] = []
    indents: list[int] = []
    while index < len(lines):
        match = _LIST_ENTRY.match(lines[index])
        if match is None:
            following = index + 1
            # One blank line between entries does not end a list.
            if lines[index].strip() or following >= len(lines):
                break
            if _LIST_ENTRY.match(lines[following]) is None:
                break
            index = following
            continue
        indent = len(match[1].expandtabs(4))
        while indents and indent < indents[-1]:
            indents.pop()
        if not indents or indent > indents[-1]:
            indents.append(indent)
        text = [match[3]]
        index += 1
        while (
            index < len(lines)
            and lines[index][:1].isspace()
            and not _starts_block(lines, index)
        ):
            text.append(lines[index].strip())
            index += 1
        items = out.sentences(" ".join(text))
        if items:
            entries.append(ListEntry(len(indents) - 1, match[2], items))
    if entries:
        out.blocks.append(Block("list", entries=tuple(entries)))
    return index


def corrected_items(items: dict[int, Item], corrections: dict[int, str]) -> dict[int, Item]:
    """The items with their new text. A correction that cannot take the place is left out."""
    corrected: dict[int, Item] = {}
    for n, correction in corrections.items():
        # An item is one line. An answer may add the line after it, which is still there,
        # and may repeat the number that the check shows before the item.
        first = next(iter(correction.strip().splitlines()), "")
        text = " ".join(first.split()).removeprefix(f"{n}. ")
        cells: tuple[str, ...] = ()
        if items[n].cells:
            cells = _cells(text)
            if len(cells) != len(items[n].cells):
                continue
            text = " | ".join(cells)
        if re.search(r"\w", text) and text != items[n].text:
            corrected[n] = Item(n, text, cells)
    return corrected


def without_items(
    blocks: list[Block], removed: set[int], corrected: dict[int, Item] | None = None
) -> list[Block]:
    """The blocks with the named items corrected or taken out. Numbers of the others stay."""
    instead = corrected or {}

    def rest_of(items: tuple[Item, ...]) -> tuple[Item, ...]:
        return tuple(
            instead.get(item.n, item)
            for item in items
            if item.n in instead or item.n not in removed
        )

    kept: list[Block] = []
    for block in blocks:
        items = rest_of(block.items)
        entries = tuple(
            ListEntry(entry.depth, entry.marker, rest)
            for entry in block.entries
            if (rest := rest_of(entry.items))
        )
        if items or entries:
            kept.append(Block(block.kind, items, block.level, block.header, entries))
    return kept


def to_markdown(blocks: list[Block], suffix: dict[int, str] | None = None) -> str:
    """The blocks as Markdown, with `suffix[n]` appended to item n."""
    notes = suffix or {}

    def words(items: tuple[Item, ...]) -> str:
        return " ".join(item.text + notes.get(item.n, "") for item in items)

    def row(cells: tuple[str, ...]) -> str:
        return "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"

    parts: list[str] = []
    for block in blocks:
        if block.kind == "heading":
            parts.append("#" * block.level + " " + words(block.items))
        elif block.kind == "paragraph":
            parts.append(words(block.items))
        elif block.kind == "list":
            parts.append(
                "\n".join(
                    "   " * entry.depth + entry.marker + " " + words(entry.items)
                    for entry in block.entries
                )
            )
        else:
            lines = [row(block.header), "|" + " --- |" * len(block.header)]
            for item in block.items:
                last = item.cells[-1] + notes.get(item.n, "")
                lines.append(row((*item.cells[:-1], last)))
            parts.append("\n".join(lines))
    return "\n\n".join(parts) + "\n"

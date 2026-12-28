"""Puts columns that a PDF text layer reads across back into reading order.

Some PDFs draw two columns line by line: the first line of the left column, the first line of
the right one, then the second line of each. The text layer then joins lines of two sentences.
`in_column_order` finds such a block and writes each of its columns out whole.

A table must keep its rows. A block ends where the space between two lines is wider than within
a cell, and a new row starts where the first column goes on after empty lines and no sentence
runs on. The cells of a row are read one after the other, but only where a sentence runs on in
the first column and in another one at the same line break: reading across then breaks both.
Rows of one line each, columns of numbers, and text with a wide gap in it stay as they are.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import median

# Each constant is a tunable. An "em" is the usual height of a character box on the line.
_COLUMN_GAP_EM = 0.9  # A gap this wide inside a line may separate two columns...
_GUTTER_EM = 0.5  # ...where no line of the block crosses a strip this wide.
_ROW_GAP_EM = 0.3  # More space than this between two lines ends the block: the next table row, a new paragraph.
_MIN_BLOCK_LINES = 3  # A shorter block may be a sentence with a gap at the same place on two lines.
_MIN_JOINED_LINES = 2  # A block needs this many lines that hold text of two columns.
_MIN_CELL_LETTERS = 8  # Fewer letters per line than this in a column is a column of numbers or labels.
_ALIGN_TOLERANCE = 2.0  # Points: the lines of a column start at one place, give or take this much...
_MIN_ALIGNED_SHARE = 0.5  # ...at least this share of them, as list items and first lines may be indented...
_MIN_ALIGNED_LINES = 2  # ...and at least this many. The gap that a formula leaves in a sentence is elsewhere on each line.
_MIN_LINE_WORDS = 4  # Where every line holds all columns, shorter lines in the first one are labels of table rows.
_CLOSING = ",.;:)"  # A line that starts with one goes on from the text before the gap.
_OPEN_ENDS = ",-\u2019"  # Like a letter, what a line may end with in the middle of a sentence.
_WORD_START = re.compile(r"[^\W\d_A-Z]\w*(?:[,.;:)\u2019'-]|\s|$)")  # A lowercase word that is not a name in code.


@dataclass(slots=True)
class PageChar:
    text: str
    unmapped: bool  # The font gives the glyph no Unicode value; pdfium wrote its code.
    box: tuple[float, float, float, float] | None  # left, bottom, right, top; None for whitespace.


@dataclass(slots=True)
class _Piece:
    """The characters of one line between two wide gaps."""

    chars: list[PageChar]
    left: float
    right: float

    @property
    def text(self) -> str:
        return "".join(char.text for char in self.chars).strip()


@dataclass(slots=True)
class _Line:
    chars: list[PageChar]  # With the line break that ends it.
    pieces: list[_Piece]
    bottom: float
    top: float
    height: float  # The usual height of its characters. Bullets are often set larger.


def _lines(chars: list[PageChar]) -> list[_Line]:
    """The page's lines. pdfium may end a line with the start of a lower one: that is a line of its own."""
    groups: list[list[PageChar]] = [[]]
    last = None  # The box of the last visible character on the line.
    for char in chars:
        if char.box is not None:
            if last is not None and char.box[0] < last[0] and char.box[3] < (last[1] + last[3]) / 2:
                groups.append([])
            last = char.box
        groups[-1].append(char)
        if char.text.endswith("\n"):
            groups.append([])
            last = None
    return [_line(group) for group in groups if group]


def _line(chars: list[PageChar]) -> _Line:
    boxes = [char.box for char in chars if char.box is not None]
    if not boxes:
        return _Line(chars, [], 0.0, 0.0, 0.0)
    height = median(top - bottom for _, bottom, _, top in boxes)
    pieces: list[_Piece] = []
    for char in chars:
        if char.box is None:
            if pieces:
                pieces[-1].chars.append(char)
            continue
        left, _, right, _ = char.box
        if pieces and left - pieces[-1].right <= _COLUMN_GAP_EM * height:
            pieces[-1].chars.append(char)
            pieces[-1].right = max(pieces[-1].right, right)
        else:
            pieces.append(_Piece([char], left, right))
    return _Line(chars, pieces, min(box[1] for box in boxes), max(box[3] for box in boxes), height)


def _columns(lines: Iterable[_Line], gutter: float) -> list[tuple[float, float]]:
    """The horizontal extents of the columns: what no piece of any line crosses separates two."""
    extents: list[list[float]] = []
    for left, right in sorted((piece.left, piece.right) for line in lines for piece in line.pieces):
        if extents and left - extents[-1][1] < gutter:
            extents[-1][1] = max(extents[-1][1], right)
        else:
            extents.append([left, right])
    return [(left, right) for left, right in extents]


def _adjoins(line: _Line, other: _Line) -> bool:
    """Whether no more than the usual line spacing separates the two lines.

    Either may be the lower one: the lines of two columns need not sit at one height.
    """
    space = max(line.bottom, other.bottom) - min(line.top, other.top)
    return bool(line.pieces and other.pieces) and space <= _ROW_GAP_EM * min(line.height, other.height)


def _is_column(cells: list[str], lefts: list[float]) -> bool:
    """Whether the lines of one column are lines of text that start at one place."""
    letters = sum(char.isalpha() for cell in cells for char in cell)
    aligned = max(sum(0 <= other - left <= _ALIGN_TOLERANCE for other in lefts) for left in lefts)
    return (
        not any(cell[0] in _CLOSING for cell in cells)
        and letters >= _MIN_CELL_LETTERS * len(cells)
        and aligned >= max(_MIN_ALIGNED_LINES, _MIN_ALIGNED_SHARE * len(lefts))
    )


def _run_ons(cells: list[str], lines: list[_Line]) -> list[tuple[int, int]]:
    """The pairs of lines between which a sentence of the column runs on (lines of code do not count).

    `cells` holds the column's text on every line, empty where it has none. The two lines must
    adjoin, as the labels of two table rows with an empty line between them are no sentence.
    """
    filled = [index for index, cell in enumerate(cells) if cell]
    return [
        (above, below)
        for above, below in zip(filled, filled[1:])
        if (cells[above][-1].isalpha() or cells[above][-1] in _OPEN_ENDS)
        and _WORD_START.match(cells[below])
        and _adjoins(lines[above], lines[below])
    ]


def _row_starts(first: list[str], run_ons: list[list[tuple[int, int]]]) -> list[int]:
    """The lines where a table row starts, given the first column's text on every line."""
    return [0] + [
        index
        for index in range(1, len(first))
        if first[index]
        and not first[index - 1]
        and any(first[:index])
        and not any(above < index <= below for pairs in run_ons for above, below in pairs)
    ]


def _reads_by_column(cells: list[list[str]], run_ons: list[list[tuple[int, int]]], start: int, end: int) -> bool:
    """Whether reading the lines from `start` to `end` across would break sentences of two columns."""
    if all(cell for column in cells for cell in column[start:end]):
        if sum(len(cell.split()) for cell in cells[0][start:end]) < _MIN_LINE_WORDS * (end - start):
            return False
    return any(
        start <= above and below < end and other_above < below and other_below > above
        for above, below in run_ons[0]
        for pairs in run_ons[1:]
        for other_above, other_below in pairs
    )


def _by_column(lines: list[_Line], gutter: float) -> list[PageChar] | None:
    """The block's characters column by column, or None where it is not set in columns of text."""
    columns = _columns(lines, gutter)
    if len(columns) < 2 or len(lines) < _MIN_BLOCK_LINES:
        return None
    pieces = [
        [[piece for piece in line.pieces if left <= piece.left and piece.right <= right] for line in lines]
        for left, right in columns
    ]
    if sum(sum(map(bool, row)) > 1 for row in zip(*pieces)) < _MIN_JOINED_LINES:
        return None
    cells = [[" ".join(piece.text for piece in row) for row in column] for column in pieces]
    for texts, column in zip(cells, pieces):
        if not _is_column([text for text in texts if text], [row[0].left for row in column if row]):
            return None
    run_ons = [_run_ons(texts, lines) for texts in cells]
    ordered: list[PageChar] = []
    starts = _row_starts(cells[0], run_ons)
    for start, end in zip(starts, [*starts[1:], len(lines)]):
        if not _reads_by_column(cells, run_ons, start, end):
            ordered.extend(char for line in lines[start:end] for char in line.chars)
            continue
        for column in pieces:
            for row in filter(None, column[start:end]):
                ordered.extend(char for piece in row for char in piece.chars)
                if not ordered[-1].text.endswith("\n"):
                    ordered.append(PageChar("\n", False, None))
    return ordered


def in_column_order(chars: list[PageChar]) -> list[PageChar]:
    """`chars` with each block of side-by-side columns read one column at a time."""
    lines = _lines(chars)
    ordered: list[PageChar] = []
    done = 0
    index = 0
    while index < len(lines):
        if len(lines[index].pieces) < 2:
            index += 1
            continue
        gutter = _GUTTER_EM * lines[index].height
        first = last = index
        while last + 1 < len(lines) and _adjoins(lines[last], lines[last + 1]):
            if len(_columns(lines[first : last + 2], gutter)) < 2:
                break
            last += 1
        while first > done and _adjoins(lines[first - 1], lines[first]):
            if len(_columns(lines[first - 1 : last + 1], gutter)) < 2:
                break
            first -= 1
        block = _by_column(lines[first : last + 1], gutter)
        if block is not None:
            ordered.extend(char for line in lines[done:first] for char in line.chars)
            ordered.extend(block)
            done = last + 1
        index = last + 1
    ordered.extend(char for line in lines[done:] for char in line.chars)
    return ordered

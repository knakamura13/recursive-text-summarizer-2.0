"""Puts columns that a PDF text layer reads across back into reading order.

Some PDFs draw two columns line by line: the first line of the left column, the first line of
the right one, then the second line of each. The text layer then joins lines of two sentences.
`in_column_order` finds such a block and writes each of its columns out whole.

A table must keep its rows. A block ends where the space between two lines is wider than within
a cell, and a new row starts where the first column goes on after empty lines and no sentence
runs across. The cells of a row are read one after the other. A row already in that order, columns
of numbers, and text with a wide gap in it stay as they are.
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
_CLOSING = ",.;:)"  # A line that starts with one goes on from the text before the gap.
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


def _wraps(above: str, below: str) -> bool:
    """Whether a sentence runs from one line of a column to the next (lines of code do not count)."""
    return (above[-1].isalpha() or above[-1] in ",-") and _WORD_START.match(below) is not None


def _row_starts(cells: list[list[str]]) -> list[int]:
    """The lines where a table row starts, given each column's text on every line, empty where it has none."""
    starts = [0]
    for index in range(1, len(cells[0])):
        if not cells[0][index] or cells[0][index - 1] or not any(cells[0][starts[-1] : index]):
            continue
        runs_on = False
        for column in cells:
            above = next((cell for cell in reversed(column[starts[-1] : index]) if cell), "")
            below = next((cell for cell in column[index:] if cell), "")
            runs_on = runs_on or bool(above and below and _wraps(above, below))
        if not runs_on:
            starts.append(index)
    return starts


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
    wraps = False
    for texts, column in zip(cells, pieces):
        texts = [text for text in texts if text]
        if not _is_column(texts, [row[0].left for row in column if row]):
            return None
        wraps = wraps or any(map(_wraps, texts, texts[1:]))
    if not wraps:
        return None
    ordered: list[PageChar] = []
    starts = _row_starts(cells)
    for start, end in zip(starts, [*starts[1:], len(lines)]):
        by_line = [id(piece) for line in lines[start:end] for piece in line.pieces]
        if by_line == [id(piece) for column in pieces for row in column[start:end] for piece in row]:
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

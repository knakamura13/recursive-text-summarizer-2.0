"""Pictures of the pages whose text has lost something: a formula, a figure or a scan.

An import keeps the text of a page. A formula drawn as outlines is not in it, a formula set in
letters loses its fractions and exponents, and a figure is only named. A study summary therefore
sends Claude a picture of each such page along with the text. Pages of plain text and simple
tables are not sent, because every picture costs about as much as the text of its page.
"""

from __future__ import annotations

import ctypes
import json
import math
import re
import struct
import threading
import unicodedata
import zlib
from pathlib import Path
from typing import Literal

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from summarizer.providers.base import RequestImage
from summarizer.study import PICTURE_TOKENS

# Claude cuts an image into squares of 28 pixels and bills one token for each. A letter page of
# PICTURE_TOKENS is about 970 by 1,250 pixels, on which the subscripts of a textbook can be read.
_PATCH = 28
# A photo is sent as it was uploaded, unless Claude would refuse it for its size.
_MAX_PHOTO_BYTES = 7_000_000
_MAX_PHOTO_PIXELS = 8_000
# All pictures of a request together. Claude takes 128 MB, and base64 adds a third.
_MAX_BYTES = 80_000_000
# With 300 pictures and the longest reading, a request takes about two thirds of what Claude can read.
MAX_PICTURES = 300
_PHOTO_TYPES = {".png": "image/png", ".jpg": "image/jpeg"}

# What a page must hold to be sent. Each constant is a tunable.
# A placed image this wide and high is a figure. A smaller one is a logo or an icon.
_MIN_FIGURE_POINTS = 72.0
# Shapes with curves: letters of a formula, or a drawing. Table lines have none.
_MIN_OUTLINES = 3
_MIN_CURVES = 4
_MIN_STRAIGHT_SHAPES = 100  # So many lines and boxes draw a chart, not a table.
_MIN_MATH_SIGNS = 3
# Fonts for formulas: those of TeX (letters, signs, large signs) and any with "Math" in its name.
_MATH_FONT = re.compile(rb"^(?:[A-Z]{6}\+)?(?:CM(?:MI|SY|EX)|MS[AB]M|EUFM|MT(?:MI|SY|EX)|.*Math)")
_MIN_MATH_TEXTS = 3  # Pieces of text in such a font. One or two may be a bullet or a dash.
_PROSE_SIGNS = frozenset("+<=>|~¬±×÷")  # Signs that sentences and test results use as well.
_FORMULA_LINE = re.compile(r"^(?=.{3,60}$)(?!.*[^\W\d_]{4,}.*[^\W\d_]{4,}).*=.*$", re.MULTILINE)
_MIN_FORMULA_LINES = 2


def _is_math_sign(char: str) -> bool:
    if char in _PROSE_SIGNS or "\u2190" <= char <= "\u21ff":  # The second are arrows.
        return False
    return unicodedata.category(char) == "Sm" or 0x1D400 <= ord(char) <= 0x1D7FF


def _holds_formulas(text: str) -> bool:
    return (
        sum(map(_is_math_sign, text)) >= _MIN_MATH_SIGNS
        or len(_FORMULA_LINE.findall(text)) >= _MIN_FORMULA_LINES
    )


def _is_curved(shape: pdfium.PdfObject) -> bool:
    curves = 0
    for index in range(pdfium_c.FPDFPath_CountSegments(shape)):
        segment = pdfium_c.FPDFPath_GetPathSegment(shape, index)
        curves += pdfium_c.FPDFPathSegment_GetType(segment) == pdfium_c.FPDF_SEGMENT_BEZIERTO
        if curves >= _MIN_CURVES:
            return True
    return False


def _is_in_math_font(text: pdfium.PdfObject) -> bool:
    font = pdfium_c.FPDFTextObj_GetFont(text)
    name = ctypes.create_string_buffer(128)
    pdfium_c.FPDFFont_GetBaseFontName(font, name, len(name))
    return _MATH_FONT.match(name.value) is not None


def _holds_drawings(page: pdfium.PdfPage) -> bool:
    """Whether the page has a figure or a formula, by what is drawn on it."""
    width, height = page.get_size()
    curved = straight = math_texts = 0
    for shape in page.get_objects(max_depth=4):
        if shape.type == pdfium_c.FPDF_PAGEOBJ_IMAGE:
            left, bottom, right, top = shape.get_bounds()
            seen_width = min(right, width) - max(left, 0)
            seen_height = min(top, height) - max(bottom, 0)
            if min(seen_width, seen_height) >= _MIN_FIGURE_POINTS:
                return True
        elif shape.type == pdfium_c.FPDF_PAGEOBJ_PATH:
            if _is_curved(shape):
                curved += 1
            else:
                straight += 1
            if curved >= _MIN_OUTLINES or straight >= _MIN_STRAIGHT_SHAPES:
                return True
        elif shape.type == pdfium_c.FPDF_PAGEOBJ_TEXT:
            math_texts += _is_in_math_font(shape)
            if math_texts >= _MIN_MATH_TEXTS:
                return True
    return False


# What a page shows beside its text, by file and page. An imported file never changes.
_shown: dict[tuple[str, int], Literal["nothing", "something", "drawings"]] = {}
# PDFium fails when two threads use it, and the web server answers requests on several.
_pdfium_lock = threading.Lock()


def _look_at(original: str, numbers: list[int]) -> bool:
    """Fill `_shown` for these pages. False when the file cannot be opened."""
    with _pdfium_lock:
        unknown = [number for number in numbers if (original, number) not in _shown]
        if not unknown:
            return True
        try:
            document = pdfium.PdfDocument(original)
        except pdfium.PdfiumError:
            return False
        try:
            for number in unknown:
                try:
                    page = document[number - 1]
                except pdfium.PdfiumError:  # A damaged page is left to its text.
                    _shown[original, number] = "nothing"
                    continue
                if _holds_drawings(page):
                    _shown[original, number] = "drawings"
                else:
                    holds_any = next(iter(page.get_objects()), None) is not None
                    _shown[original, number] = "something" if holds_any else "nothing"
        finally:
            document.close()
    return True


def _photo_fits(photo: Path) -> bool:
    if not photo.is_file() or photo.stat().st_size > _MAX_PHOTO_BYTES:
        return False
    if photo.suffix == ".png":
        with photo.open("rb") as handle:
            size = struct.unpack(">II", handle.read(24)[16:])
    else:
        with _pdfium_lock:
            document = pdfium.PdfDocument.new()
            try:
                image = pdfium.PdfImage.new(document)
                image.load_jpeg(str(photo))
                size = image.get_px_size()
            except pdfium.PdfiumError:
                return False
            finally:
                document.close()
    return max(size) <= _MAX_PHOTO_PIXELS


def pages_to_show(revision, text: str, start: int, end: int) -> list[int]:
    """The pages of the reading, from `start` to `end` of `text`, that need a picture."""
    original = Path(revision["original_path"] or "")
    if original.suffix in _PHOTO_TYPES:
        return [1] if _photo_fits(original) else []
    if original.suffix != ".pdf" or not original.is_file():
        return []
    scanned = set(json.loads(revision["ocr_pages_json"] or "[]"))
    lost: list[int] = []  # Pages whose text is missing or not to be trusted.
    others: list[int] = []
    for entry in json.loads(revision["page_map_json"] or "[]"):
        number, first, last = entry["page"], entry["start"], entry["end"]
        if first == last:
            if start <= first and last <= end:
                lost.append(number)
        elif first < end and start < last:
            if number in scanned or _holds_formulas(text[first:last]):
                lost.append(number)
            else:
                others.append(number)
    if not _look_at(str(original), lost + others):
        return []
    return sorted(
        [number for number in lost if _shown[str(original), number] != "nothing"]
        + [number for number in others if _shown[str(original), number] == "drawings"]
    )


def _png(width: int, height: int, rows: list[bytes]) -> bytes:
    """An RGB image as PNG, the one format that the standard library can write."""

    def chunk(name: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    pixels = zlib.compress(b"".join(b"\x00" + row for row in rows), 6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")


def _scale(width: float, height: float) -> float:
    """The largest scale at which a page of this size takes no more than PICTURE_TOKENS."""
    scale = _PATCH * math.sqrt(PICTURE_TOKENS / (width * height))
    while math.ceil(width * scale / _PATCH) * math.ceil(height * scale / _PATCH) > PICTURE_TOKENS:
        scale *= 0.99
    return scale


def _draw(page: pdfium.PdfPage, scale: float) -> bytes:
    bitmap = page.render(scale=scale, rev_byteorder=True, maybe_alpha=False)
    try:
        width, height, stride, channels = bitmap.width, bitmap.height, bitmap.stride, bitmap.n_channels
        pixels = bytes(bitmap.buffer)
    finally:
        bitmap.close()
    rows = []
    for top in range(0, height * stride, stride):
        row = pixels[top : top + width * channels]
        if channels == 4:
            colors = bytearray(width * 3)
            for index in range(3):
                colors[index::3] = row[index::4]
            row = bytes(colors)
        rows.append(row)
    return _png(width, height, rows)


def _draw_within(page: pdfium.PdfPage, max_bytes: int) -> bytes:
    """The picture at full size, or smaller when a noisy scan would take too much of the request."""
    scale = _scale(*page.get_size())
    picture = _draw(page, scale)
    while len(picture) > max_bytes:
        scale *= 0.8
        picture = _draw(page, scale)
    return picture


def draw_pages(original_path: str, numbers: list[int]) -> dict[int, RequestImage]:
    """The picture of each page that can be drawn."""
    if not numbers:
        return {}
    original = Path(original_path)
    if media_type := _PHOTO_TYPES.get(original.suffix):
        return {1: RequestImage("Page 1", media_type, original.read_bytes())}
    pictures = {}
    share = _MAX_BYTES // len(numbers)
    with _pdfium_lock:
        document = pdfium.PdfDocument(original_path)
        try:
            for number in numbers:
                try:
                    picture = _draw_within(document[number - 1], share)
                except pdfium.PdfiumError:  # The text of the page is still there.
                    continue
                pictures[number] = RequestImage(f"Page {number}", "image/png", picture)
        finally:
            document.close()
    return pictures

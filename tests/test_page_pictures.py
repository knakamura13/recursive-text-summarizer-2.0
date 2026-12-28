"""Which pages of a reading are shown to Claude as pictures, and how they are drawn."""

from __future__ import annotations

import json
import math
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from summarizer.study import PICTURE_TOKENS
from summarizer_web.worker import page_pictures
from summarizer_web.worker.page_pictures import draw_pages, pages_to_show
from tests.support.page_pdf import LETTERS
from tests.support.page_pdf import page_pdf as pdf

PROSE = "The harbor opened in 1901 and the ships pay a toll."
TABLE = "".join(f"72 {y} 400 1 re f " for y in range(100, 700, 12))
CHART = "".join(f"{x} 100 2 {x} re f " for x in range(100, 210))


def picture_of(width: int, height: int) -> str:
    return f"q {width} 0 0 {height} 100 300 cm BI /W 1 /H 1 /CS /G /BPC 8 ID \x7f EI Q "


def math_text(font: str) -> str:
    return " ".join(f"BT /{font} 12 Tf 72 {y} Td (a) Tj ET" for y in (400, 420, 440))


def shown(original: Path, *texts: str, scanned: tuple[int, ...] = (), span=None) -> list[int]:
    text, pages = "", []
    for number, page in enumerate(texts, start=1):
        pages.append({"page": number, "start": len(text), "end": len(text) + len(page)})
        text += page + "\n\n" if page else ""
    revision = {
        "original_path": str(original),
        "page_map_json": json.dumps(pages),
        "ocr_pages_json": json.dumps(scanned),
    }
    start, end = span or (0, len(text))
    return pages_to_show(revision, text, start, end)


@pytest.mark.parametrize(
    ("drawn", "needed"),
    [
        ("", False),
        (TABLE, False),
        (picture_of(60, 60), False),
        (math_text("S"), False),
        (LETTERS, True),
        (CHART, True),
        (picture_of(200, 150), True),
        (math_text("M"), True),
    ],
    ids=["text", "table", "logo", "plain font", "formula", "chart", "figure", "math font"],
)
def test_a_page_is_shown_for_what_is_drawn_on_it(tmp_path, drawn, needed) -> None:
    page = "BT /T 12 Tf 72 720 Td (Prose) Tj ET " + drawn

    assert shown(pdf(tmp_path, page), PROSE) == ([1] if needed else [])


@pytest.mark.parametrize(
    ("text", "needed"),
    [
        ("Ages 18 to 25 (n = 40) did better, p < 0.05.", False),
        ("The score is\nx = a + b\nand then\ny = 2x\n", True),
        ("So ∑ is a sum, ∫ an integral and √ a root.", True),
    ],
)
def test_a_page_is_shown_for_formulas_in_its_text(tmp_path, text, needed) -> None:
    page = "BT /T 12 Tf 72 720 Td (Prose) Tj ET"

    assert shown(pdf(tmp_path, page), text) == ([1] if needed else [])


def test_scans_are_shown_and_blank_pages_are_not(tmp_path) -> None:
    prose = "BT /T 12 Tf 72 720 Td (Prose) Tj ET"
    original = pdf(tmp_path, prose, prose, "")

    assert shown(original, PROSE, "", "", scanned=(1,)) == [1, 2]


def test_only_pages_of_the_reading_are_shown(tmp_path) -> None:
    original = pdf(tmp_path, LETTERS, LETTERS, LETTERS)
    second = len(PROSE) + 2

    assert shown(original, PROSE, PROSE, PROSE, span=(second, second + len(PROSE))) == [2]


def test_a_document_without_a_pdf_or_a_photo_has_no_pictures(tmp_path) -> None:
    assert shown(tmp_path / "gone.pdf", PROSE) == []
    (tmp_path / "original.docx").write_bytes(b"PK")
    assert shown(tmp_path / "original.docx", PROSE) == []
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.4 nothing")
    assert shown(tmp_path / "broken.pdf", PROSE) == []


def test_two_threads_never_use_pdfium_at_once(tmp_path, monkeypatch) -> None:
    """PDFium then fails, and the pages would count as pages without drawings."""
    inside, most = 0, 0

    def watched(function):
        def slow(*args):
            nonlocal inside, most
            inside += 1
            most = max(most, inside)
            time.sleep(0.01)
            try:
                return function(*args)
            finally:
                inside -= 1

        return slow

    for name in ("_holds_drawings", "_draw_within"):
        monkeypatch.setattr(page_pictures, name, watched(getattr(page_pictures, name)))
    originals = []
    for folder in "abcd":
        (tmp_path / folder).mkdir()
        originals.append(pdf(tmp_path / folder, LETTERS, LETTERS))

    def look_and_draw(original: Path) -> list[int]:
        return list(draw_pages(str(original), shown(original, PROSE, PROSE)))

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(look_and_draw, originals)) == [[1, 2]] * 4
    assert most == 1


def read_png(data: bytes) -> tuple[int, int, bytes]:
    width, height = struct.unpack(">II", data[16:24])
    size = struct.unpack(">I", data[33:37])[0]
    return width, height, zlib.decompress(data[41 : 41 + size])


@pytest.mark.parametrize("size", [(612, 792), (960, 540), (300, 2000)])
def test_a_page_is_drawn_in_color_within_its_tokens(tmp_path, size) -> None:
    red = f"1 0 0 rg 0 0 {size[0]} {size[1]} re f"
    picture = draw_pages(str(pdf(tmp_path, "", red, size=size)), [2])[2]

    width, height, pixels = read_png(picture.data)
    assert (picture.name, picture.media_type) == ("Page 2", "image/png")
    assert 0.9 * PICTURE_TOKENS < math.ceil(width / 28) * math.ceil(height / 28) <= PICTURE_TOKENS
    assert len(pixels) == height * (1 + 3 * width)
    assert pixels[:4] == b"\x00\xff\x00\x00"


def test_pictures_get_smaller_when_together_they_are_too_large(tmp_path, monkeypatch) -> None:
    original = str(pdf(tmp_path, LETTERS + CHART))
    full = draw_pages(original, [1])[1].data
    monkeypatch.setattr(page_pictures, "_MAX_BYTES", len(full) - 1)

    smaller = draw_pages(original, [1])[1].data
    assert len(smaller) < len(full)
    assert read_png(smaller)[0] < read_png(full)[0]


def test_a_photo_is_sent_as_it_is_unless_it_is_too_large(tmp_path, monkeypatch) -> None:
    photo = tmp_path / "original.png"
    photo.write_bytes(page_pictures._png(40, 20, [b"\x80" * 120] * 20))

    assert shown(photo, PROSE) == [1]
    assert draw_pages(str(photo), [1])[1].data == photo.read_bytes()
    monkeypatch.setattr(page_pictures, "_MAX_PHOTO_PIXELS", 39)
    assert shown(photo, PROSE) == []
    monkeypatch.undo()
    monkeypatch.setattr(page_pictures, "_MAX_PHOTO_BYTES", 10)
    assert shown(photo, PROSE) == []

"""PDF pages drawn from raw content streams."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

# Three letters drawn as curved outlines, the way a formula is in many textbooks.
CURVED = "{x} 500 m {x} 510 {x} 520 {x} 530 {x} 540 c {x} 550 {x} 560 {x} 570 {x} 580 c "
SYMBOL = CURVED + "{x} 590 {x} 600 {x} 610 {x} 620 c {x} 610 {x} 600 {x} 590 {x} 500 c f "
LETTERS = "".join(SYMBOL.replace("{x}", str(x)) for x in (100, 120, 140))


def page_pdf(tmp_path: Path, *drawn: str, size: tuple[int, int] = (612, 792)) -> Path:
    writer = PdfWriter()
    fonts = DictionaryObject()
    for key, name in {"T": "Helvetica", "M": "ABCDEF+CMMI10", "S": "CMR10"}.items():
        font = {"/Type": "/Font", "/Subtype": "/Type1", "/BaseFont": f"/{name}"}
        fonts[NameObject(f"/{key}")] = DictionaryObject(
            {NameObject(k): NameObject(v) for k, v in font.items()}
        )
    for content in drawn:
        page = writer.add_blank_page(width=size[0], height=size[1])
        stream = DecodedStreamObject()
        stream.set_data(content.encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
    path = tmp_path / "original.pdf"
    writer.write(path)
    return path

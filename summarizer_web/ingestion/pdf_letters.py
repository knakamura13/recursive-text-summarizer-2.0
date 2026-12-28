"""Restores the letters a PDF font drops from its joined glyphs ("fi", "fl", "ffi").

A font tells a reader which text each glyph stands for in its /ToUnicode map. Some PDF writers
send a joined glyph to its first letter only, so "reflective" reads as "refective". The font's
/Encoding still names the glyph ("/fl", "/f_f_i"), so the letters come from the name.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from pypdf import PdfReader
from pypdf.generic import DictionaryObject, IndirectObject, StreamObject

# "/fi" and its kind, or single letters joined by underscores ("/f_t"), with an optional variant suffix.
_JOINED_NAME = re.compile(r"/(ff[il]?|f[il]|[A-Za-z](?:_[A-Za-z])+)(?:\.\w+)?")
_CMAP_BLOCK = re.compile(r"beginbf(char|range)(.*?)endbf", re.DOTALL)
_CMAP_TOKEN = re.compile(r"<([0-9A-Fa-f\s]*)>|(\[)|(\])")
_LAST_XREF = re.compile(rb"startxref\s+(\d+)\s+%%EOF\s*$")
_CMAP_BLOCK_LIMIT = 100  # The CMap format allows this many entries per block.


def _fonts(reader: PdfReader) -> Iterator[DictionaryObject]:
    """Each font the pages use, once, those of nested form objects included."""
    seen: set[int] = set()

    def walk(holder: DictionaryObject) -> Iterator[DictionaryObject]:
        resources = holder.get("/Resources")
        resources = resources.get_object() if resources is not None else None
        if not isinstance(resources, DictionaryObject) or id(resources) in seen:
            return
        seen.add(id(resources))
        for kind in ("/Font", "/XObject"):
            entries = resources.get(kind)
            entries = entries.get_object() if entries is not None else None
            for entry in entries.values() if isinstance(entries, DictionaryObject) else ():
                entry = entry.get_object()
                if not isinstance(entry, DictionaryObject) or id(entry) in seen:
                    continue
                if kind == "/Font":
                    seen.add(id(entry))
                    yield entry
                elif entry.get("/Subtype") == "/Form":
                    yield from walk(entry)

    for page in reader.pages:
        yield from walk(page)


def _joined_letters(font: DictionaryObject) -> dict[int, str]:
    """The letters of each joined glyph the font's encoding names, by character code."""
    encoding = font.get("/Encoding")
    encoding = encoding.get_object() if encoding is not None else None
    if not isinstance(encoding, DictionaryObject):
        return {}
    letters: dict[int, str] = {}
    code = 0
    for item in encoding.get("/Differences") or ():
        item = item.get_object()
        if isinstance(item, int):
            code = int(item)
            continue
        if match := _JOINED_NAME.fullmatch(str(item)):
            letters[code] = match.group(1).replace("_", "")
        code += 1
    return letters


def _parse_map(cmap: str) -> dict[int, str]:
    """The text of each one-byte character code in a /ToUnicode map."""

    def text(digits: str) -> str:
        return bytes.fromhex(digits).decode("utf-16-be")

    mapping: dict[int, str] = {}
    for kind, body in _CMAP_BLOCK.findall(cmap):
        tokens = [
            opening or closing or "".join(digits.split())
            for digits, opening, closing in _CMAP_TOKEN.findall(body)
        ]
        at = 0
        while at < len(tokens):
            first = int(tokens[at], 16)
            if kind == "char":
                mapping[first] = text(tokens[at + 1])
                at += 2
                continue
            last = int(tokens[at + 1], 16)
            if tokens[at + 2] == "[":
                end = tokens.index("]", at)
                mapping.update(zip(range(first, last + 1), map(text, tokens[at + 3 : end])))
                at = end + 1
            else:
                start = text(tokens[at + 2])
                for code in range(first, min(last, 0xFF) + 1):
                    mapping[code] = start[:-1] + chr(ord(start[-1]) + code - first)
                at += 3
    return mapping


def _write_map(mapping: dict[int, str]) -> bytes:
    entries = [
        f"<{code:02X}> <{text.encode('utf-16-be').hex().upper()}>" for code, text in sorted(mapping.items())
    ]
    blocks = [entries[at : at + _CMAP_BLOCK_LIMIT] for at in range(0, len(entries), _CMAP_BLOCK_LIMIT)]
    return "\n".join(
        [
            "/CIDInit /ProcSet findresource begin",
            "12 dict begin",
            "begincmap",
            "/CMapName /Adobe-Identity-UCS def",
            "/CMapType 2 def",
            "1 begincodespacerange\n<00> <FF>\nendcodespacerange",
            *(f"{len(block)} beginbfchar\n" + "\n".join(block) + "\nendbfchar" for block in blocks),
            "endcmap",
            "CMapName currentdict /CMap defineresource pop",
            "end\nend",
        ]
    ).encode("ascii")


def _restore_font(font: DictionaryObject) -> tuple[IndirectObject, bytes] | None:
    """Correct the font's map in place where it dropped letters: the map's reference and new content."""
    if font.get("/Subtype") == "/Type0":  # Its codes are not the encoding's codes.
        return None
    letters = _joined_letters(font)
    reference = font.raw_get("/ToUnicode") if letters and "/ToUnicode" in font else None
    stream = reference.get_object() if isinstance(reference, IndirectObject) else None
    if not isinstance(stream, StreamObject):
        return None
    mapping = _parse_map(stream.get_data().decode("latin-1"))
    dropped = {
        code: whole
        for code, whole in letters.items()
        if (mapped := mapping.get(code)) and mapped != whole and whole.startswith(mapped)
    }
    if not dropped:
        return None
    content = _write_map(mapping | dropped)
    stream.set_data(content)
    return reference, content


def _with_streams(reader: PdfReader, original: bytes, streams: list[tuple[IndirectObject, bytes]]) -> bytes:
    """`original` with each stream replaced, as a PDF update section: the file's own bytes stay as they are."""
    previous = _LAST_XREF.search(original)
    if previous is None:
        raise ValueError("no cross-reference table")
    output = bytearray(original)
    table = bytearray(b"xref\n")
    for reference, content in {reference.idnum: (reference, content) for reference, content in streams}.values():
        output += b"\n"
        table += b"%d 1\n%010d %05d n \n" % (reference.idnum, len(output), reference.generation)
        output += b"%d %d obj\n<< /Length %d >>\nstream\n" % (
            reference.idnum,
            reference.generation,
            len(content),
        )
        output += content + b"\nendstream\nendobj\n"
    root = reader.trailer.raw_get("/Root")
    start = len(output)
    output += table + b"trailer\n<< /Size %d /Root %d %d R /Prev %d >>\nstartxref\n%d\n%%%%EOF\n" % (
        reader.trailer["/Size"],
        root.idnum,
        root.generation,
        int(previous.group(1)),
        start,
    )
    return bytes(output)


def restore_letters(reader: PdfReader, path: Path) -> bytes | None:
    """Correct every font of `reader` that drops letters, and return the file at `path` so corrected.

    None when no font needed it, or the file is encrypted: the original is then the one to read.
    Never raises.
    """
    streams: list[tuple[IndirectObject, bytes]] = []
    try:
        if reader.is_encrypted:
            return None
        for font in _fonts(reader):
            try:
                restored = _restore_font(font)
            except Exception:  # A damaged font keeps the text it has.
                continue
            if restored is not None:
                streams.append(restored)
        return _with_streams(reader, path.read_bytes(), streams) if streams else None
    except Exception:
        return None

from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
)

from summarizer_web.ingestion.common import ImportFailure, clean_text, ignore_progress
from summarizer_web.ingestion.extract import assemble
from summarizer_web.ingestion.ocr import TESSERACT_INSTALL_HINT
from summarizer_web.ingestion.pdf import detect_layout_headings, extract_pdf, without_glyph_names
from summarizer_web.ingestion.pdf_columns import PageChar, in_column_order
from summarizer_web.ingestion.pdf_letters import restore_letters

FIXTURES = Path(__file__).parent / "fixtures" / "import"


def test_pdf_without_text_fails_without_tesseract():
    with pytest.raises(ImportFailure, match="Tesseract") as raised:
        extract_pdf(FIXTURES / "blank.pdf", ignore_progress, None)
    assert TESSERACT_INSTALL_HINT in raised.value.message


def test_sparse_caption_page_is_retained_with_ocr_unavailable_notice():
    extraction = extract_pdf(FIXTURES / "layered.pdf", ignore_progress, None)
    assert any(page.text for page in extraction.pages)
    assert any(notice.code == "ocr_unavailable" for notice in extraction.notices)


def _pdf_with_text(tmp_path: Path, pages: list[str]) -> tuple[Path, PdfWriter]:
    writer = PdfWriter()
    font = writer._add_object(
        DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
    )
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
    return tmp_path / "book.pdf", writer


def _save(path: Path, writer: PdfWriter) -> Path:
    with path.open("wb") as handle:
        writer.write(handle)
    return path


def test_text_layer_drops_figure_glyph_name_runs_and_keeps_the_body(tmp_path: Path):
    path = _save(*_pdf_with_text(tmp_path, ["Body before /g3/g1/g4/g1 body after; /g7 alone stays."]))

    extraction = extract_pdf(path, ignore_progress, None)

    assert extraction.pages[0].text == "Body before  body after; /g7 alone stays."


def test_lines_made_only_of_glyph_names_go_without_leaving_blank_lines():
    raw = "5.1 Cross-Validation 199\n/g3/g1/g4/g1\n  /g6 /g1/g1  \nThe text resumes /g2/g2 here."

    assert without_glyph_names(raw) == "5.1 Cross-Validation 199\nThe text resumes  here."


_BODIES = [
    "Overview of the book. Words on the first page go here.",
    "Chapter Alpha. Alpha content sits on the second page.",
    "Section Beta. Beta content sits on the third page.",
    "Chapter Gamma. Gamma content sits on the fourth page.",
]


def test_bookmarks_become_nested_hints_with_pages_and_anchor(tmp_path: Path):
    path, writer = _pdf_with_text(tmp_path, _BODIES)
    writer.add_outline_item("Overview", 0)
    alpha = writer.add_outline_item("Chapter Alpha", 1)
    writer.add_outline_item("Section Beta", 2, parent=alpha)
    writer.add_outline_item("Chapter Gamma", 3)
    extraction = extract_pdf(_save(path, writer), ignore_progress, None)

    assert [(h.title, h.level, h.page) for h in extraction.outline_hints] == [
        ("Overview", 1, 1),
        ("Chapter Alpha", 1, 2),
        ("Section Beta", 2, 3),
        ("Chapter Gamma", 1, 4),
    ]
    imported = assemble(extraction)
    assert [
        (e.title, e.level, imported.text[e.start : e.end].split(".")[0], e.page_start, e.page_end)
        for e in imported.outline
    ] == [
        ("Overview", 1, "Overview of the book", 1, 1),
        ("Chapter Alpha", 1, "Chapter Alpha", 2, 3),
        ("Section Beta", 2, "Section Beta", 3, 3),
        ("Chapter Gamma", 1, "Chapter Gamma", 4, 4),
    ]


def _map_ligature_glyphs(writer: PdfWriter) -> None:
    """Make codes 174 and 175 draw the "fi" and "ff" glyphs, so the text layer holds U+FB01 and U+FB00."""
    font = writer.pages[0]["/Resources"]["/Font"]["/F1"].get_object()
    font[NameObject("/Encoding")] = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Encoding"),
            NameObject("/BaseEncoding"): NameObject("/WinAnsiEncoding"),
            NameObject("/Differences"): ArrayObject(
                [NumberObject(174), NameObject("/fi"), NameObject("/ff")]
            ),
        }
    )


def test_a_text_layer_spelled_with_ligatures_is_imported_as_letters_and_its_bookmarks_placed(tmp_path: Path):
    path, writer = _pdf_with_text(
        tmp_path,
        [
            "Overview of the book. Words on the first page.",
            r"Re\256ning the Estimate. Body on page two.",
            r"E\257ort and E\257ect. Body on page three.",
        ],
    )
    _map_ligature_glyphs(writer)
    writer.add_outline_item("Overview", 0)
    writer.add_outline_item("Refining the Estimate", 1)
    writer.add_outline_item("Effort and Effect", 2)
    extraction = extract_pdf(_save(path, writer), ignore_progress, None)

    imported = assemble(extraction)

    # The text layer spells the words with ligature characters. Import writes the letters,
    # so every model reads and quotes "fi" and "ff" (#211).
    assert "Refining the Estimate" in imported.text
    assert "Effort and Effect" in imported.text
    assert not any("\ufb00" <= char <= "\ufb06" for char in imported.text)
    assert imported.unplaced_headings == 0
    assert [
        (e.title, e.level, imported.text[e.start : e.end].split(".")[0], e.page_start, e.page_end)
        for e in imported.outline
    ] == [
        ("Overview", 1, "Overview of the book", 1, 1),
        ("Refining the Estimate", 1, "Refining the Estimate", 2, 2),
        ("Effort and Effect", 1, "Effort and Effect", 3, 3),
    ]


def test_bookmark_is_placed_on_a_heading_line_with_a_ligature_and_merged_words(tmp_path: Path):
    path, writer = _pdf_with_text(
        tmp_path,
        [
            "Overview of the book. Words on the first page.",
            r"Sta\257 Ratesfor p> 1",
        ],
    )
    _map_ligature_glyphs(writer)
    writer.add_outline_item("Overview", 0)
    writer.add_outline_item("Staff Rates for p >1", 1)
    extraction = extract_pdf(_save(path, writer), ignore_progress, None)

    imported = assemble(extraction)

    # The text layer spells the heading with a ligature and no space after "Rates".
    assert "Staff Ratesfor p> 1" in imported.text
    assert imported.unplaced_headings == 0
    assert [(e.title, e.page_start, e.page_end) for e in imported.outline] == [
        ("Overview", 1, 1),
        ("Staff Ratesfor p> 1", 2, 2),
    ]


def test_pdf_without_bookmarks_has_no_hints(tmp_path: Path):
    path, writer = _pdf_with_text(tmp_path, _BODIES)
    extraction = extract_pdf(_save(path, writer), ignore_progress, None)
    assert extraction.outline_hints == []
    assert assemble(extraction).outline == ()


def test_unresolvable_bookmark_destination_keeps_title_and_level(tmp_path: Path):
    path, writer = _pdf_with_text(tmp_path, _BODIES)
    writer.add_outline_item("Chapter Alpha", 1)
    broken = writer.add_outline_item("Chapter Gamma", 3)
    broken = broken.get_object()
    del broken["/A"]
    broken[NameObject("/Dest")] = NameObject("/no-such-destination")
    extraction = extract_pdf(_save(path, writer), ignore_progress, None)

    assert [(h.title, h.level, h.page) for h in extraction.outline_hints] == [
        ("Chapter Alpha", 1, 2),
        ("Chapter Gamma", 1, None),
    ]
    assert [e.title for e in assemble(extraction).outline] == ["Chapter Alpha", "Chapter Gamma"]


def _layout_pdf(tmp_path: Path, pages: list[list[tuple[str, int, float]]]) -> tuple[Path, PdfWriter]:
    """Pages of (text, size, y) lines; Helvetica-Bold when the text starts with '*', a Medi face with '~'."""
    writer = PdfWriter()
    fonts = {}
    for name, base in (("F1", "Helvetica"), ("F2", "Helvetica-Bold"), ("F3", "NimbusRomNo9L-Medi")):
        fonts[NameObject(f"/{name}")] = writer._add_object(
            DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject(f"/{base}"),
                }
            )
        )
    for lines in pages:
        page = writer.add_blank_page(width=612, height=792)
        ops = []
        for text, size, y in lines:
            font = {"*": "F2", "~": "F3"}.get(text[:1], "F1")
            ops.append(f"BT /{font} {size} Tf 72 {y} Td ({text.lstrip('*~')}) Tj ET")
        stream = DecodedStreamObject()
        stream.set_data("\n".join(ops).encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject(fonts)})
    return tmp_path / "layout.pdf", writer


def _body(y: float) -> list[tuple[str, int, float]]:
    return [
        (f"This is an ordinary sentence of body text number {i} that runs on for a while.", 11, y - 14 * i)
        for i in range(6)
    ]


def _hints(path: Path) -> list[tuple[str, int, int | None]]:
    extraction = extract_pdf(path, ignore_progress, None)
    return [(h.title, h.level, h.page) for h in extraction.outline_hints]


def test_layout_headings_get_levels_from_size_and_bold(tmp_path: Path):
    pages = [
        [("Big Title", 24, 740), ("Introduction", 16, 700), *_body(670)],
        [("*Bold Subsection", 11, 740), *_body(720), ("Results", 16, 600), *_body(570)],
    ]
    path, writer = _layout_pdf(tmp_path, pages)
    assert _hints(_save(path, writer)) == [
        ("Big Title", 1, 1),
        ("Introduction", 2, 1),
        ("Bold Subsection", 3, 2),
        ("Results", 2, 2),
    ]


def test_body_text_alone_has_no_layout_headings(tmp_path: Path):
    path, writer = _layout_pdf(tmp_path, [_body(700), _body(700)])
    assert _hints(_save(path, writer)) == []


def test_running_header_and_page_numbers_are_not_headings(tmp_path: Path):
    pages = [
        [("Annual Report", 16, 760), ("*" + str(n), 11, 40), *_body(700)] for n in range(1, 5)
    ]
    pages[1].insert(0, ("Findings", 16, 740))
    path, writer = _layout_pdf(tmp_path, pages)
    assert _hints(_save(path, writer)) == [("Findings", 1, 2)]


def test_bold_sentence_and_continuation_fragment_are_not_headings(tmp_path: Path):
    long_bold = "*This bold sentence is emphasized text that goes on well beyond any plausible title length."
    pages = [[(long_bold, 11, 740), ("and so on, continuing a sentence", 16, 720), *_body(690)]]
    path, writer = _layout_pdf(tmp_path, pages)
    assert _hints(_save(path, writer)) == []


def test_bookmarks_take_precedence_over_layout_headings(tmp_path: Path):
    pages = [[("Introduction", 16, 740), *_body(700)], [("Methods", 16, 740), *_body(700)]]
    path, writer = _layout_pdf(tmp_path, pages)
    writer.add_outline_item("Methods", 1)
    assert _hints(_save(path, writer)) == [("Methods", 1, 2)]


def test_layout_heading_detection_can_be_forced_and_does_not_change_text(tmp_path: Path):
    pages = [[("Introduction", 16, 740), *_body(700)], [("Methods", 16, 740), *_body(700)]]
    path, writer = _layout_pdf(tmp_path, pages)
    writer.add_outline_item("Only Bookmark", 1)
    _save(path, writer)
    assert [(h.title, h.level) for h in detect_layout_headings(PdfReader(path))] == [
        ("Introduction", 1),
        ("Methods", 1),
    ]
    extraction = extract_pdf(path, ignore_progress, None)
    reader = PdfReader(path)
    assert [page.text for page in extraction.pages] == [
        clean_text(p.extract_text() or "") for p in reader.pages
    ]


def test_medi_font_counts_as_bold(tmp_path: Path):
    path, writer = _layout_pdf(tmp_path, [[("~2.1 Sampling", 11, 740), *_body(710)]])
    assert _hints(_save(path, writer)) == [("2.1 Sampling", 1, 1)]


def test_larger_line_inside_a_paragraph_is_not_a_heading(tmp_path: Path):
    lines = _body(700)
    lines[3] = (lines[3][0], 14, lines[3][2])  # OCR-style size noise, normal line spacing
    path, writer = _layout_pdf(tmp_path, [lines])
    assert _hints(_save(path, writer)) == []


def test_heading_needs_more_space_above_than_body_lines(tmp_path: Path):
    body = _body(700)
    lines = [*body[:3], ("Spaced Heading", 14, 642), *[(t, s, y - 36) for t, s, y in body[3:]]]
    path, writer = _layout_pdf(tmp_path, [lines])
    assert _hints(_save(path, writer)) == [("Spaced Heading", 1, 1)]


def test_text_repeated_on_one_page_is_not_a_heading(tmp_path: Path):
    lines = [("Panel A", 14, 740), ("Panel A", 14, 500), *_body(700)]
    path, writer = _layout_pdf(tmp_path, [lines])
    assert _hints(_save(path, writer)) == []


def test_text_at_the_same_place_on_a_few_pages_is_a_running_header(tmp_path: Path):
    pages = [[*_body(700)] for _ in range(20)]
    for number in (2, 9, 15):
        pages[number].insert(0, ("Figure Panel Title", 14, 740))
    pages[5].insert(0, ("Real Section", 14, 740))
    path, writer = _layout_pdf(tmp_path, pages)
    assert _hints(_save(path, writer)) == [("Real Section", 1, 6)]


def test_levels_rank_style_keys_and_are_consecutive(tmp_path: Path):
    pages = [
        [("PART ONE", 20, 740), *_body(700)],
        [("Section Title", 20.4, 740), *_body(700)],  # within 5% of 20: same size bucket
        [("*Bold Sub", 11, 740), *_body(700)],
        [("Another Part", 15, 740), ("LOUD PART", 15, 640), *_body(600)],
    ]
    path, writer = _layout_pdf(tmp_path, pages)
    assert _hints(_save(path, writer)) == [
        ("PART ONE", 1, 1),
        ("Section Title", 2, 2),
        ("Bold Sub", 5, 3),
        ("Another Part", 4, 4),
        ("LOUD PART", 3, 4),
    ]


def test_heading_is_kept_beside_a_running_header_with_the_page_number(tmp_path: Path):
    pages = []
    for number in range(1, 9):
        lines = [(f"Chapter Notes {number}", 10, 770), *_body(700)]
        pages.append(lines)
    pages[3] += [("Chapter Notes", 14, 600)]
    pages[3] = [pages[3][0], ("Chapter Notes", 14, 740), *pages[3][1:-1]]
    path, writer = _layout_pdf(tmp_path, pages)
    assert _hints(_save(path, writer)) == [("Chapter Notes", 1, 4)]


def test_heading_repeating_a_header_text_on_its_page_is_kept(tmp_path: Path):
    pages = [[("Notes", 10, 770), *_body(700)] for _ in range(8)]
    pages[2].insert(1, ("Notes", 14, 740))
    path, writer = _layout_pdf(tmp_path, pages)
    assert _hints(_save(path, writer)) == [("Notes", 1, 3)]


def test_run_of_same_style_lines_without_body_text_is_dropped(tmp_path: Path):
    title_page = [("Paper Title", 24, 740), ("Ada Lovelace", 14, 690), ("Alan Turing", 14, 660),
                  ("Grace Hopper", 14, 630), *_body(560)]
    path, writer = _layout_pdf(tmp_path, [title_page, [("Methods", 14, 740), *_body(700)]])
    assert _hints(_save(path, writer)) == [("Paper Title", 1, 1), ("Methods", 2, 2)]


def test_same_style_headings_with_body_between_are_kept(tmp_path: Path):
    body = _body(700)
    lines = [("First", 14, 740), *body[:3], ("Second", 14, 640), *[(t, s, y - 36) for t, s, y in body[3:]]]
    lines += [("Third", 14, 500)]
    path, writer = _layout_pdf(tmp_path, [lines])
    assert [h.title for h in extract_pdf(_save(path, writer), ignore_progress, None).outline_hints] == [
        "First", "Second", "Third"
    ]


def test_text_slightly_off_body_size_still_separates_headings(tmp_path: Path):
    # Scanned books set body text a little larger or smaller on some pages; it still counts as body.
    lines = []
    for index, title in enumerate(("First", "Second", "Third")):
        top = 740 - 120 * index
        lines += [(title, 14, top), (f"A short paragraph line under the heading number {index}.", 11.5, top - 40)]
    path, writer = _layout_pdf(tmp_path, [[*_body(700)], lines])
    assert [h.title for h in extract_pdf(_save(path, writer), ignore_progress, None).outline_hints] == [
        "First", "Second", "Third"
    ]


def test_small_print_between_same_style_lines_does_not_break_a_run(tmp_path: Path):
    # A list of titles with small print under each (a series list, a byline with affiliations) is not sections.
    lines = []
    for index, title in enumerate(("Book One", "Book Two", "Book Three")):
        top = 740 - 60 * index
        lines += [(title, 14, top), ("Small print about this item", 8, top - 16)]
    path, writer = _layout_pdf(tmp_path, [[*_body(700)], lines])
    assert extract_pdf(_save(path, writer), ignore_progress, None).outline_hints == []


def test_slightly_larger_formula_or_long_line_is_not_a_heading(tmp_path: Path):
    formula = ("x = y + z and more", 13, 740)
    prose = ("one two three four five six seven eight nine ten eleven twelve thirteen", 13, 700)
    path, writer = _layout_pdf(tmp_path, [[formula, prose, ("Short Title", 13, 660), *_body(620)]])
    assert _hints(_save(path, writer)) == [("Short Title", 1, 1)]


def test_layout_title_is_respelled_from_the_page_text_and_placed(tmp_path: Path):
    writer = PdfWriter()
    font = writer._add_object(
        DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
    )
    page = writer.add_blank_page(width=612, height=792)
    # Separate text objects reach the visitor as separate fragments, so its line reads "Alpha -Beta"
    # while the page text layer reads "Alpha-Beta".
    heading = "BT /F1 18 Tf 72 740 Td (Alpha) Tj ET\nBT /F1 18 Tf 118.03 740 Td (-Beta) Tj ET"
    body = "\n".join(
        f"BT /F1 11 Tf 72 {700 - 14 * i} Td (Ordinary body sentence number {i} goes here.) Tj ET"
        for i in range(6)
    )
    stream = DecodedStreamObject()
    stream.set_data(f"{heading}\n{body}".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    path = _save(tmp_path / "spaced.pdf", writer)

    extraction = extract_pdf(path, ignore_progress, None)
    assert [h.title for h in extraction.outline_hints] == ["Alpha-Beta"]
    assert [(e.title, e.level) for e in assemble(extraction).outline] == [("Alpha-Beta", 1)]
    assert [h.title for h in detect_layout_headings(PdfReader(path))] == ["Alpha-Beta"]


def test_numbered_headings_at_one_height_are_not_a_running_header(tmp_path: Path):
    # Chapters start on pages 1, 4 and 7: their printed numbers do not move in step with the page.
    pages = [[*_body(700)] for _ in range(8)]
    for n, index in ((1, 0), (2, 3), (3, 6)):
        pages[index].insert(0, (f"Chapter {n}", 16, 740))
    path, writer = _layout_pdf(tmp_path, pages)
    assert _hints(_save(path, writer)) == [("Chapter 1", 1, 1), ("Chapter 2", 1, 4), ("Chapter 3", 1, 7)]


def test_running_header_with_a_moving_page_number_is_excluded(tmp_path: Path):
    pages = [[(f"Some Title {n}", 16, 740), *_body(700)] for n in (12, 13, 14)]
    path, writer = _layout_pdf(tmp_path, pages)
    assert _hints(_save(path, writer)) == []


def _pdf_with_streams(
    tmp_path: Path, streams: list[str], encodings: dict[str, DictionaryObject] | None = None
) -> Path:
    """One page per content stream, with Times-Roman as F1, Times-Italic as F2 and Helvetica as F3."""
    writer = PdfWriter()
    fonts = {}
    for name, base in (("F1", "Times-Roman"), ("F2", "Times-Italic"), ("F3", "Helvetica")):
        font = {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject(f"/{base}"),
            NameObject("/Encoding"): (encodings or {}).get(name, NameObject("/WinAnsiEncoding")),
        }
        fonts[NameObject(f"/{name}")] = writer._add_object(DictionaryObject(font))
    for content in streams:
        page = writer.add_blank_page(width=612, height=792)
        stream = DecodedStreamObject()
        stream.set_data(content.encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject(fonts)})
    return _save(tmp_path / "streams.pdf", writer)


def test_a_term_set_in_another_font_keeps_a_space_on_each_side(tmp_path: Path):
    # The space between words is a gap in position, not a space character, as TeX writes it.
    by_kerning = (
        "BT /F1 11 Tf 72 700 Td [(We estimate the)] TJ /F2 11 Tf [-333 (spread)] TJ "
        "/F1 11 Tf [-333 (of the sample for)] TJ /F2 11 Tf [-333 (k)] TJ /F1 11 Tf [(.)] TJ ET"
    )
    by_position = (
        "BT /F1 11 Tf 1 0 0 1 72 680 Tm (Then the) Tj /F2 11 Tf 1 0 0 1 116 680 Tm (median) Tj "
        "/F1 11 Tf 1 0 0 1 152 680 Tm (follows.) Tj ET"
    )
    path = _pdf_with_streams(tmp_path, [f"{by_kerning}\n{by_position}"])

    text = extract_pdf(path, ignore_progress, None).pages[0].text

    assert text == "We estimate the spread of the sample for k.\nThen the median follows."


_NOTE_BODY = [
    "We estimate the spread of the data using a sample of size",
    "n drawn from the population, and then compute the",
    "average squared deviation of each value from the mean,",
    "which gives an unbiased estimate when we divide by n - 1.",
]


def _body_with_side_text(side: str) -> str:
    """Four body lines (x 72 to about 330) with `side` drawn between the second and the third."""
    lines = [f"BT /F1 11 Tf 72 {700 - 14 * i} Td ({line}) Tj ET" for i, line in enumerate(_NOTE_BODY)]
    return "\n".join([*lines[:2], side, *lines[2:]])


def test_a_margin_note_is_moved_after_the_body_it_sits_beside(tmp_path: Path):
    # The note's first line shares a baseline with the body line it is drawn after.
    note = "BT /F3 8 Tf 10 TL 342 686 Td (A margin note) Tj T* (sits here.) Tj ET"
    path = _pdf_with_streams(tmp_path, [_body_with_side_text(note)])

    text = extract_pdf(path, ignore_progress, None).pages[0].text

    body, _, moved = text.partition("\n\n")
    assert " ".join(body.split()) == " ".join(_NOTE_BODY)
    assert moved == "A margin note\nsits here."


def test_a_section_number_hanging_in_the_margin_stays_on_its_line(tmp_path: Path):
    number = "BT /F1 11 Tf 40 686 Td (4.2) Tj ET"
    path = _pdf_with_streams(tmp_path, [_body_with_side_text(number)])

    text = extract_pdf(path, ignore_progress, None).pages[0].text

    assert "\n\n" not in text
    assert "4.2" in text.split("\n")[1]


def test_a_second_column_as_long_as_the_first_stays_in_place(tmp_path: Path):
    column = "\n".join(
        f"BT /F1 11 Tf 342 {700 - 14 * i} Td (Right column line {i} has words.) Tj ET" for i in range(4)
    )
    path = _pdf_with_streams(tmp_path, [_body_with_side_text(column)])

    text = extract_pdf(path, ignore_progress, None).pages[0].text

    assert "\n\n" not in text


def test_line_end_hyphens_accents_and_ligatures_come_out_as_letters(tmp_path: Path):
    ligatures = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Encoding"),
            NameObject("/BaseEncoding"): NameObject("/WinAnsiEncoding"),
            NameObject("/Differences"): ArrayObject([NumberObject(174), NameObject("/fi"), NameObject("/ff")]),
        }
    )
    content = (
        r"BT /F1 11 Tf 14 TL 72 700 Td (A caf\351 and a na\357ve esti-) Tj T* (mate of the) Tj ET"
        "\n"
        r"BT /F3 11 Tf 72 672 Td (re\256ned e\257ort.) Tj ET"
    )
    path = _pdf_with_streams(tmp_path, [content], {"F3": ligatures})

    text = extract_pdf(path, ignore_progress, None).pages[0].text

    # The line-end hyphen and its line break stay, so quote matching can join the word (#209).
    assert text == "A café and a naïve esti-\nmate of the\nrefined effort."


def test_runs_of_glyphs_without_unicode_values_are_dropped(tmp_path: Path):
    # A figure font names its glyphs g1, g2 and g3; no Unicode value exists for those names.
    figure = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Encoding"),
            NameObject("/Differences"): ArrayObject(
                [NumberObject(65), NameObject("/g1"), NameObject("/g2"), NameObject("/g3")]
            ),
        }
    )
    content = "BT /F1 11 Tf 72 700 Td (Body before ) Tj /F3 11 Tf (ABCAB) Tj /F1 11 Tf ( body after.) Tj ET"
    path = _pdf_with_streams(tmp_path, [content], {"F3": figure})

    assert extract_pdf(path, ignore_progress, None).pages[0].text == "Body before  body after."


def test_the_text_layer_falls_back_to_pypdf_when_pdfium_cannot_read_the_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from summarizer_web.ingestion import pdf

    def unreadable(_document, _index):
        raise RuntimeError("damaged page")

    monkeypatch.setattr(pdf, "_pdfium_page_text", unreadable)
    path = _save(*_pdf_with_text(tmp_path, ["Text read by pypdf."]))

    extraction = extract_pdf(path, ignore_progress, None)

    assert extraction.pages[0].text == "Text read by pypdf."
    assert not any(notice.code == "text_layer_unreadable" for notice in extraction.notices)


def test_a_page_of_two_lines_is_not_split_at_a_wide_gap(tmp_path: Path):
    rows = [
        ("Bias", "is the gap between the expected estimate and the truth."),
        ("Spread", "is how far the estimates scatter around their mean."),
    ]
    content = "\n".join(
        f"BT /F1 11 Tf 72 {700 - 14 * i} Td ({term}) Tj ET\nBT /F1 11 Tf 160 {700 - 14 * i} Td ({gloss}) Tj ET"
        for i, (term, gloss) in enumerate(rows)
    )
    path = _pdf_with_streams(tmp_path, [content])

    text = extract_pdf(path, ignore_progress, None).pages[0].text

    assert text.split("\n") == [f"{term} {gloss}" for term, gloss in rows]


def test_text_in_the_margin_above_the_body_stays_in_place(tmp_path: Path):
    label = "BT /F3 8 Tf 342 740 Td (Key idea) Tj ET"
    lines = _body_with_side_text("").split("\n")
    path = _pdf_with_streams(tmp_path, ["\n".join([label, *lines])])

    text = extract_pdf(path, ignore_progress, None).pages[0].text

    assert text.startswith("Key idea\n")
    assert "\n\n" not in text


def test_a_math_letter_outside_ucs2_keeps_its_place_in_the_text(tmp_path: Path):
    # TeX math fonts map italic letters to Mathematical Alphanumeric Symbols, beyond U+FFFF.
    path = _pdf_with_streams(
        tmp_path, ["BT /F1 11 Tf 72 700 Td [(Let)] TJ /F3 11 Tf [-333 (A)] TJ /F1 11 Tf [-333 (be large.)] TJ ET"]
    )
    writer = PdfWriter(clone_from=path)
    cmap = DecodedStreamObject()
    cmap.set_data(
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /Math def "
        b"1 begincodespacerange <00> <FF> endcodespacerange "
        b"1 beginbfchar <41> <D835DC65> endbfchar endcmap CMapName currentdict /CMap defineresource pop end end"
    )
    font = writer.pages[0]["/Resources"]["/Font"]["/F3"].get_object()
    font[NameObject("/ToUnicode")] = writer._add_object(cmap)

    text = extract_pdf(_save(tmp_path / "math.pdf", writer), ignore_progress, None).pages[0].text

    assert text == "Let \U0001d465 be large."


def _set_lines(lines: list[tuple[float, float, str]]) -> str:
    return "\n".join(f"BT /F1 11 Tf {x} {y} Td ({text}) Tj ET" for x, y, text in lines)


_FULL_WIDTH = "This line of the page runs across both of the columns that are set below it, as a heading may."


def _page_text(tmp_path: Path, lines: list[tuple[float, float, str]]) -> str:
    """The text that the Import reads for `lines`, which stand below a line of full width."""
    path = _pdf_with_streams(tmp_path, [_set_lines([(72, 740, _FULL_WIDTH), *lines])])
    first, _, rest = extract_pdf(path, ignore_progress, None).pages[0].text.partition("\n")
    assert first == _FULL_WIDTH
    return rest


def test_columns_drawn_line_by_line_are_read_one_after_the_other(tmp_path: Path):
    text = _page_text(
        tmp_path,
        [
            (72, 700, "The harbor opened in spring and"),
            (320, 700, "of the river, which carries silt"),
            (72, 687, "the first ships came from the"),
            (320, 687, "down to the bay every winter."),
            (72, 674, "northern towns at the mouth"),
        ],
    )

    assert text == (
        "The harbor opened in spring and\nthe first ships came from the\nnorthern towns at the mouth\n"
        "of the river, which carries silt\ndown to the bay every winter."
    )


def test_table_rows_with_wrapped_cells_stay_apart(tmp_path: Path):
    rows = [
        (72, 700, "Harbor fees"),
        (200, 700, "Every ship pays a fee that depends on"),
        (72, 687, "for ships"),
        (200, 687, "its length and on the season,"),
        (200, 674, "paid on arrival."),
        # More space than between the lines of a cell: the next row.
        (72, 651, "Repairs of"),
        (200, 651, "The town pays for the wall, and the"),
        (72, 638, "the sea wall"),
        (200, 638, "guild pays for the piers and"),
        (200, 625, "for the lamps."),
        (72, 602, "Lamps"),
        (200, 602, "The keeper lights them at dusk."),
    ]

    assert _page_text(tmp_path, rows) == (
        "Harbor fees\nfor ships\nEvery ship pays a fee that depends on\nits length and on the season,\n"
        "paid on arrival.\n"
        "Repairs of\nthe sea wall\nThe town pays for the wall, and the\nguild pays for the piers and\n"
        "for the lamps.\nLamps The keeper lights them at dusk."
    )


def test_a_row_starts_where_the_first_column_goes_on_and_no_sentence_runs_across(tmp_path: Path):
    rows = [
        (72, 700, "Fishing boats"),
        (200, 700, "Herring, cod and, in some years,"),
        (200, 687, "mackerel from the deep water"),
        (200, 674, "Lobster"),
        (72, 661, "Trading ships"),
        (200, 661, "Wool and salted fish"),
        (200, 648, "Timber"),
    ]

    assert _page_text(tmp_path, rows) == (
        "Fishing boats Herring, cod and, in some years,\nmackerel from the deep water\nLobster\n"
        "Trading ships Wool and salted fish\nTimber"
    )


@pytest.mark.parametrize(
    "lines",
    [
        # Numbers beside labels that wrap.
        [
            (72, 700, "Ships that arrived in"),
            (320, 700, "1,204"),
            (72, 687, "the first year of the"),
            (320, 687, "1,377"),
            (72, 674, "new harbor"),
            (320, 674, "1,512"),
        ],
        # A sentence with a gap where a formula was drawn as a picture, at another place on each line.
        [
            (72, 700, "The speed of the ship is given as"),
            (290, 700, "and the current runs against it at"),
            (72, 687, "the same time, so that the sum of"),
            (302, 687, "both speeds is what the harbor sees"),
            (72, 674, "when the ship comes in from the"),
            (278, 674, "open sea on a calm day in summer."),
        ],
        # The same gap at one place, with a comma after the formula.
        [
            (72, 700, "The speed of the ship is given as"),
            (300, 700, ", and the current runs against it"),
            (72, 687, "the same time, so that the sum of"),
            (300, 687, ", which the harbor sees as well"),
            (72, 674, "when the ship comes in from the"),
        ],
        # A formula at one place on two lines, which are too few to tell a column by.
        [
            (72, 700, "The mast makes an angle of"),
            (300, 700, "with the deck in a calm, and"),
            (72, 687, "the sail makes an angle of"),
            (300, 687, "with the mast in a storm."),
        ],
        # Table rows of one line each, whose labels and texts start in lowercase.
        [
            (72, 700, "offline editing"),
            (200, 700, "works on a boat without a network"),
            (72, 687, "version history"),
            (200, 687, "keeps every draft of the log book"),
            (72, 674, "shared workspaces"),
            (200, 674, "let the whole crew write together"),
        ],
        # Such rows below one whose text wraps.
        [
            (72, 700, "offline editing"),
            (200, 700, "Works on a boat without a network and"),
            (200, 687, "sends the text later."),
            (72, 674, "version history"),
            (200, 674, "Keeps every draft of the log book."),
            (72, 661, "shared workspaces"),
            (200, 661, "Let the whole crew write together."),
        ],
        # Such rows above one whose text wraps: no line break splits a sentence of both columns.
        [
            (72, 700, "offline editing"),
            (200, 700, "Works on a boat without a network."),
            (72, 687, "version history"),
            (200, 687, "Keeps every draft of the log book and"),
            (200, 674, "sends it later."),
        ],
        # Code with a comment on each line.
        [
            (72, 700, "self.first = triple()"),
            (320, 700, "# the input of the gate"),
            (72, 687, "self.second = triple()"),
            (320, 687, "# the output of the gate"),
            (72, 674, "self.third = triple()"),
            (320, 674, "# the state of the gate"),
        ],
    ],
    ids=["numbers", "formula gaps", "gap before a comma", "two lines", "lowercase labels", "a wrapped row", "a wrapped last row", "code comments"],
)
def test_lines_that_only_look_like_columns_stay_as_they_are(tmp_path: Path, lines):
    joined: dict[float, list[str]] = {}
    for _, y, words in lines:
        joined.setdefault(y, []).append(words)

    assert _page_text(tmp_path, lines) == "\n".join(" ".join(words) for words in joined.values())


def test_a_lower_line_at_the_end_of_a_joined_line_goes_to_its_own_column():
    def words(x: float, y: float, text: str) -> list[PageChar]:
        return [
            PageChar(char, False, None if char == " " else (x + 6 * i, y, x + 6 * i + 6, y + 12))
            for i, char in enumerate(text)
        ]

    chars = [
        *words(72, 700, "The harbor opened"),
        *words(320, 700, "of the river that"),
        PageChar("\n", False, None),
        *words(72, 687, "in spring and the"),
        *words(320, 687, "flows to the bay."),
        # No line break before this one, although it stands below.
        *words(72, 674, "first ships came."),
        PageChar("\n", False, None),
    ]

    assert "".join(char.text for char in in_column_order(chars)) == (
        "The harbor opened\nin spring and the\nfirst ships came.\nof the river that\nflows to the bay.\n"
    )


def _with_letter_dropping_map(path: Path, cmap: bytes) -> Path:
    """The PDF at `path` with `cmap` as the /ToUnicode map of its F3 font."""
    writer = PdfWriter(clone_from=str(path))
    stream = DecodedStreamObject()
    stream.set_data(cmap)
    font = writer.pages[0]["/Resources"]["/Font"]["/F3"].get_object()
    font[NameObject("/ToUnicode")] = writer._add_object(stream)
    return _save(path.with_name("dropped.pdf"), writer)


@pytest.mark.parametrize(
    "entries",
    [
        "4 beginbfchar\n<65> <0065>\n<72> <0072>\n<AE> <0066>\n<AF> <0066>\nendbfchar",
        "2 beginbfrange\n<65> <72> <0065>\n<AE> <AF> [<0066> <0066>]\nendbfrange",
    ],
    ids=["single codes", "ranges"],
)
def test_letters_a_font_map_drops_come_back_from_the_glyph_names(tmp_path: Path, entries: str):
    names = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Encoding"),
            NameObject("/BaseEncoding"): NameObject("/WinAnsiEncoding"),
            NameObject("/Differences"): ArrayObject([NumberObject(174), NameObject("/fl"), NameObject("/f_f_i")]),
        }
    )
    # "re(fl)er" and "e(ffi)er": the map sends both joined glyphs to a lone "f".
    content = r"BT /F1 11 Tf 72 700 Td (A word: ) Tj /F3 11 Tf (re\256er) Tj /F1 11 Tf ( and ) Tj /F3 11 Tf (e\257er) Tj ET"
    path = _with_letter_dropping_map(
        _pdf_with_streams(tmp_path, [content], {"F3": names}),
        f"begincmap\n1 begincodespacerange\n<00> <FF>\nendcodespacerange\n{entries}\nendcmap".encode(),
    )
    before = path.read_bytes()

    assert extract_pdf(path, ignore_progress, None).pages[0].text == "A word: refler and effier"
    assert path.read_bytes() == before
    # The heading finder reads through pypdf, with the same letters.
    reader = PdfReader(path)
    assert restore_letters(reader, path) is not None
    assert "refler and effier" in reader.pages[0].extract_text()


def test_a_file_whose_fonts_keep_their_letters_is_not_rewritten(tmp_path: Path):
    path = _pdf_with_streams(tmp_path, ["BT /F1 11 Tf 72 700 Td (A plain line.) Tj ET"])

    assert restore_letters(PdfReader(path), path) is None


def test_bookmarks_that_name_nothing_in_the_text_give_way_to_layout_headings(tmp_path: Path):
    pages = [[("Introduction", 16, 740), *_body(700)], [("Methods", 16, 740), *_body(700)]]
    path, writer = _layout_pdf(tmp_path, pages)
    # "Ordinary" is on the page, "Art" only inside other words, and "Figure" nowhere.
    for title in ("Art", "Figure", "Structure"):
        writer.add_outline_item(title, 0)
    writer.add_outline_item("Ordinary", 1)

    assert _hints(_save(path, writer)) == [("Introduction", 1, 1), ("Methods", 1, 2)]


def test_bookmarks_stay_when_the_layout_has_no_more_to_offer(tmp_path: Path):
    path, writer = _layout_pdf(tmp_path, [_body(700)])
    writer.add_outline_item("Cover", 0)

    assert _hints(_save(path, writer)) == [("Cover", 1, 1)]


def test_a_banner_that_ends_in_a_number_is_a_running_header(tmp_path: Path):
    titles = ["First Subject", "Second Subject", "Third Subject"]
    pages = [[(title, 16, 700), *_body(660), ("REPORT 35", 24, 760)] for title in titles]
    path, writer = _layout_pdf(tmp_path, pages)

    assert [title for title, _, _ in _hints(_save(path, writer))] == titles

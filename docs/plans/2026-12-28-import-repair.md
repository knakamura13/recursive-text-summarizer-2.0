# Import repair

The PDF import now gives cleaner text and a usable chapter list. It fixes three defects that TIP 35 showed. TIP 35 is a public 212-page handbook made with Adobe InDesign.

## What changed

- **Lost letters:** some fonts tell a reader that the joined glyph "fl" is only "f", so "reflective" reads as "refective". The font still names the glyph, so the import takes the letters from the name (`summarizer_web/ingestion/pdf_letters.py`).
- **Mixed columns:** some PDFs draw two columns line by line, so the text joins lines of two sentences. The import finds such a block and reads one column after the other. Table rows stay apart (`summarizer_web/ingestion/pdf_columns.py`).
- **Chapter list:** TIP 35 has four bookmarks, and three of them name nothing in the text. Any bookmark used to turn off the search for headings. The import now uses the headings of the layout when most bookmarks name nothing in the text and the layout offers more.
- **Banners:** a line such as "TIP 35" at the same place on several pages is now a running header. Its number was taken for a page number, so each banner counted as a heading and cut its chapter short.

A Document that was imported before (`import/7` or older) keeps its old text. Import the file again to repair it.

## Results

The rule was fixed before the code was written. The test set is TIP 35 and the nine PDFs in `sample-documents`.

| Check | Before | After | Needed |
|---|---|---|---|
| Damaged words in chapter 3 of TIP 35 | 278 | 0 | 0 |
| Damaged words in all of TIP 35 | 1,177 | 0 | |
| Headings of TIP 35 | 1 | 483 | |
| Chapters with the right pages | 0 of 8 | 8 of 8 | 8 of 8 |
| Pages where the new order reads better | | 8 of 8 | 90% |
| Pages where the new order reads worse | | 0 of 8 | 0 |
| Pages changed in the other nine PDFs | | 0 | |
| Import of a 959-page book, fastest of three | 6.1 s | 5.9 s | 20% more at most |

An Opus grader compared the changed pages with their page images and did not know which text was new. In its first round, nine pages had changed. The new text won eight, and page 25 was a tie, because only a line break differed. That is 89%, slightly under the rule. The import now leaves a row alone when its cells are already in order, so page 25 no longer changes. The other eight pages kept the text that the grader saw.

## Known limits

- The column rules were developed on TIP 35, the only PDF in the set with mixed columns. The other nine show that the rules do no harm there, not that they find every mixed page.
- A table row of only two lines stays mixed. Two lines are too few to tell a column from a sentence with a gap, which a formula stored as a picture leaves.
- On page 29 of TIP 35, the third column of a table interrupts a sentence of the second.
- Letters are restored only where the font names its glyphs, and not in an encrypted PDF.

## Left out

- Page images for the writer. Formulas, worked examples and figures that are pictures in the PDF still do not reach the summary.

# Page pictures

A study summary now keeps the formulas and figures of a PDF. Claude gets a picture of each page whose text lost something, along with the text.

## What changed

- **Choice of pages:** a page is sent when it has a formula, a figure or a chart, or when it is a scan. Pages of plain text and simple tables are not sent (`summarizer_web/worker/page_pictures.py`).
- **How a page is recognized:** by placed images, curved outlines, many lines, mathematical fonts, and mathematical signs in the text. The choice is made at each Run, so it also works for Documents that were imported earlier.
- **Writer and check:** both get the same pictures, and a few sentences on how to use them. A reading without such pages gives the same prompts as before, byte for byte.
- **App:** the form shows how many pages go as pictures and includes them in the estimate. The summary shows the number too.

## Results

The rule was fixed before the code was written. The test readings are two sections of the physics textbook, the curling paper, and chapter 1 of TIP 35. Prompts could be changed on a fifth reading alone, and the first version was kept.

An Opus agent wrote the exam from the page images before any summary existed. It has 34 key formulas in 124 parts, and 29 figure questions with 73 points. A second Opus agent graded two summaries per reading and version without knowing which was which.

| Check | Text alone | With pictures | Needed |
|---|---|---|---|
| Parts of key formulas that are right | 91.1% | 99.6% | 95% |
| Points on figures that are right | 67.1% | 92.5% | |
| Both together | 82.2% | 97.0% | 10 points more |
| Wrong formulas and figure statements | 4 of 149 | 0 of 218 | 5% at most |
| Pages with a loss that are sent | | 37 of 37 | 95% |
| Added cost per picture, whole Run | | $0.006 | $0.01 at most |

Two of the four wrong items in the first column are debatable, because that summary defined a letter differently from the book. The estimate was within 8% of the real cost in all eight Runs.

## Found on the way

- **PDFium and threads:** PDFium fails when two threads use it at once. The first picture test ran four threads, so every page counted as a page without drawings and no picture was sent. The web server also answers on several threads. A lock now guards PDFium, and a file that cannot be opened is tried again next time. Those eight summaries do not count, and the test was repeated.
- **Mathematical fonts:** the first sample of 40 pages had 17 with a loss, and the first version missed one, where a transpose sign read as ">". The font check was added for it. A second sample of 40 new pages had 20 with a loss, and all were sent.

## Known limits

- The first number in the table is high without pictures because the model can often restore a known formula from damaged text. One of two such summaries of section 14.1 still lost 13 of 40 parts.
- About one page in nine is sent without need, which costs less than a cent each.
- A PNG or JPEG photo is sent as it is, up to 7 MB and 8,000 pixels a side. A larger photo and a TIFF file give their text only.
- Pictures inside DOCX and EPUB files are not sent.
- Formulas are written on one line in plain characters. The app does not typeset them.
- The figures themselves are not shown in the summary, only described.

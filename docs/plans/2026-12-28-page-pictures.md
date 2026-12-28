# Page pictures

A study summary now keeps the formulas and figures of a PDF. Claude gets a picture of each page whose text lost something, along with the text.

## What changed

- **Choice of pages:** a page is sent when it has a formula, a figure or a chart, or when it is a scan. Pages of plain text and simple tables are not sent (`summarizer_web/worker/page_pictures.py`).
- **How a page is recognized:** by placed images, curved outlines, many lines, mathematical fonts, and mathematical signs in the text. The choice is made at each Run, so it also works for Documents that were imported earlier.
- **Writer and check:** both get the same pictures, and a few sentences on how to use them. A reading without such pages gives the same prompts as before, byte for byte.
- **App:** the form shows how many pages go as pictures and includes them in the estimate. The summary shows the number too.
- **Subscripts:** the writer gives a subscript as `k_g`, and the app shows it lowered. Exports keep the underscore.

## Results

The rule was fixed before the code was written. The test readings are two sections of the physics textbook, the curling paper, and chapter 1 of TIP 35. Prompts could be changed on a fifth reading alone.

An Opus agent wrote the exam from the page images before any summary existed. It has 34 key formulas in 124 parts, and 29 figure questions with 73 points. A second Opus agent graded two summaries per reading and version without knowing which was which.

| Check | Text alone | With pictures | Needed |
|---|---|---|---|
| Parts of key formulas that are right | 91.5% | 100% | 95% |
| Points on figures that are right | 65.8% | 91.1% | |
| Both together | 82.0% | 96.7% | 10 points more |
| Wrong formulas and figure statements | 2 of 189 | 0 of 295 | 5% at most |
| Pages with a loss that are sent | | 37 of 37 | 95% |
| Added cost per picture, whole Run | | $0.006 | $0.01 at most |

These are the numbers of a second round. In the first round, the browser test showed `kg` for k_g in the summary of the curling paper, which reads as kilogram. One line on subscripts was added to the prompt, and all eight summaries with pictures were written and graded again. The first round gave 97.0% against 82.2%, with 0 wrong of 218. The eight summaries from text alone were the same in both rounds, and two graders gave them 82.2% and 82.0%.

The estimate was within 9% of the real cost in all eight Runs.

## Found on the way

- **PDFium and threads:** PDFium fails when two threads use it at once. The first picture test ran four threads, so every page counted as a page without drawings and no picture was sent. The web server also answers on several threads. A lock now guards PDFium, and a file that cannot be opened is tried again next time. Those eight summaries do not count, and the test was repeated.
- **Mathematical fonts:** the first sample of 40 pages had 17 with a loss, and the first version missed one, where a transpose sign read as ">". The font check was added for it. A second sample of 40 new pages had 20 with a loss, and all were sent.

## Known limits

- The first number in the table is high without pictures because the model can often restore a known formula from damaged text. One of two such summaries of section 14.1 still lost 13 of 40 parts.
- The line on subscripts came from a test reading, so round two is not a fully unseen test of it.
- About one page in nine is sent without need, which costs less than a cent each.
- A PNG or JPEG photo is sent as it is, up to 7 MB and 8,000 pixels a side. A larger photo and a TIFF file give their text only.
- Pictures inside DOCX and EPUB files are not sent.
- Formulas are written on one line in plain characters. The app does not typeset them.
- The figures themselves are not shown in the summary, only described.

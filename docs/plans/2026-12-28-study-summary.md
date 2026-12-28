# Study summary: the cloud version

A study summary is written by one Claude request over a whole reading. A second request marks the sentences that a student should look up. This plan builds it as a new kind of Run beside the present pipeline.

An audit in December 2026 compared both on the same readings. One request to Sonnet 5.6 scored 97 of 100 on an exam at 40% of the reading's length. The present pipeline scored 33 on its one document.

## Pass rule, set before any test

Two chapters, three Runs each, through the web app:

- The exam score is 95 or more, and 95 or more on the questions marked "must".
- A click on a sentence opens the right passage for 57 of 60 sampled sentences.

## Decisions

| Topic | Decision |
|---|---|
| Models | Sonnet 5.6 writes and marks. Haiku 5.5 writes without marks as the cheap setting |
| Length | The prompt asks for a quarter of the reading. Sonnet then writes about 40% |
| Payment | `ANTHROPIC_API_KEY` in the server's environment. The monthly limit is set in the Claude Console |
| Old pipeline | It stays for local models until local study summaries exist |

## Settings

| Setting | Writer | Length asked | Marks |
|---|---|---|---|
| Speed | Haiku 5.5 | a quarter | none |
| Balanced | Sonnet 5.6 | a quarter | Sonnet 5.6 |
| Quality | Sonnet 5.6 | no limit | Sonnet 5.6 |

## Parts

- **Reading picker:** the whole Document, one section of its outline, or a range of pages. The Run stores the text range.
- **Writer:** one request with the audit's prompt. The worker saves the draft at once, so Resume does not pay for it again.
- **Check:** one request over all numbered sentences. It labels a sentence `wrong`, `lost_condition` or `not_in_reading`.
- **Removal:** a second request repeats the check for the sentences labelled `wrong`. Code removes a sentence only when both checks call it wrong.
- **Links:** code matches each sentence to passages of the reading. No model is asked.
- **Page:** headings, lists and tables, a quiet mark on doubtful sentences, and the names of pages without readable text.

## Left out

- Local study summaries. They need thinking turned on and carry no marks.
- Repair of damaged letters, formulas and mixed columns in the import.
- Hosting and sign-in.

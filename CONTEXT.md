# Recursive Text Summarizer

A local tool that produces source-grounded, claim-verified summaries of documents of any length.

## Language

### Documents

**Document**:
A file or pasted text in the library, held as the text extracted from it.
_Avoid_: File, source

**Import**:
The process that turns an uploaded file or pasted text into a Document, including OCR of scanned pages and images.
_Avoid_: Upload, ingestion

**Import report**:
The result of an Import shown on its Document: page count, OCR'd pages, blank pages, and a text preview.
_Avoid_: Extraction review, confirmation

### Runs

**Run**:
One summarization of one Document with one configuration.
_Avoid_: Task, job, summary

**Attempt**:
One execution of a Run. Resuming a Run starts a new Attempt of the same Run.
_Avoid_: Retry, rerun

**Stop**:
Halting an active Run while keeping its finished work.
_Avoid_: Cancel, abort, pause

**Resume**:
Continuing a stopped, failed, or interrupted Run as a new Attempt that reuses its finished work.
_Avoid_: Retry, restart

### Study summaries

**Study summary**:
The result of a Run in which Claude writes headings, lists and tables that can stand in for a reading.
_Avoid_: Study guide, notes

**Prose summary**:
The result of a Run that condenses a Document in steps to a target length.
_Avoid_: Classic summary, normal summary

**Reading**:
The part of a Document that a study summary covers: all of it, one section, or a range of pages.
_Avoid_: Chapter, selection

**Page picture**:
A picture of a whole page that Claude gets with the reading, because the text of the page lost a formula or a figure, or the page is a scan.
_Avoid_: Screenshot, page image

**Mark**:
A sign on a sentence of a study summary that the check found doubtful, with the reason.
_Avoid_: Flag, warning

**Passage**:
A place in the Reading where a sentence of a study summary has its source.
_Avoid_: Citation, evidence

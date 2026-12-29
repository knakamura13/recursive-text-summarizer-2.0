# Corrections in study summaries

When two checks find that the reading contradicts a sentence, the app now corrects the sentence in place. Before, it removed the sentence.

## Why

The first full Run in the app (TIP 35, chapter 2, Balanced) lost a sentence that introduced a doctor by name. Both checks had rejected one detail in it. The two sentences after it stayed, so their "he" pointed to nobody. A blind grader counted this as the only wrong passage in the summary, which scored 104 of 105 exam points.

The same Run cost $0.32 at list price, and the app had estimated $0.23. The estimate left out the second check.

## What changed

- **Correction:** the second check also returns the item with the contradicted claim put right. It needs no extra request. The first check's prompt is the same as before, byte for byte.
- **Fallback:** the app removes the sentence, as before, when the correction is empty, unchanged, or a table row of the wrong width.
- **Page:** the list below the summary shows the old text, the new text and the reason.
- **Estimate:** the form shows a range, such as "$0.23 to $0.33". The upper figure adds the second check and 10%.

## Results

All 6 items that two checks had called wrong in earlier Runs were sent to the new second check. An Opus agent compared the answers with the readings, without knowing who wrote them.

| Question | Result |
|---|---|
| Wrong or unsupported claims in the corrections | 0 of 6 |
| Correct content lost | 0 of 6 |
| Correction better than the old text or removal | 6 of 6 |
| Next lines still read correctly | 5 of 6 |

The one failure repeated the table header that follows the item. The app now uses only the first line of a correction, and a test covers this.

In the same chapter, with the same draft and first check, the doctor's name now stays and "he" is clear.

The cost range was compared with 44 earlier Balanced summaries. Without a second check, the real cost was 0.76 to 1.10 times the lower figure. Five needed a second check, and all five fell below the upper figure.

## Known limits

- Six corrections are a small sample.
- A correction is not checked again. The page lists it, so a reader can compare it with the reason.
- A removal without a usable correction can still leave the next sentence without its subject.
- The Runs used a stand-in for the Claude API. The real API is still untested.

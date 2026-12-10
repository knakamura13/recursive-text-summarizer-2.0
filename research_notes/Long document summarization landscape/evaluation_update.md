# Evaluation of long-document summaries: faithfulness and coverage, 2024 to December 2026 (update to 2026-10-19-human-summary-baselines.md)

Research date 2026-12-10. **Access limits that shape this note:** in this session only github.com (raw and web) could be fetched. arxiv.org, aclanthology.org, deepmind.google and huggingface.co failed to resolve (ENOTFOUND). Apart from the Vectara README and the UniSumEval GitHub README, which were read directly, everything below comes from web-search result summaries that cite the URLs given, not from reading the papers. Treat numbers marked "(search snippet)" as unverified against the paper. Items not covered by the earlier note only; FABLES, BooookScore, LCFO, FineSurE (named only), RoSE/ACU, LongEval are already in that note and are not repeated. Licenses: nothing here is confirmed CC BY except where stated, so nothing should be committed to the public repo without a license check. Several arXiv IDs returned by search (2611.37292, 2609.33343, 2605.08462, 2604.23178) have implausible month/number combinations for the stated dates, so I list them as **UNCONFIRMED** and do not rely on them.

## Grounding and hallucination benchmarks with long inputs

### Takeaway
Vectara's leaderboard now uses a private 7,700+ article set with inputs up to 24K words (leaderboard last updated 2026-11-30, vendor-reported), and FACTS Grounding became "Grounding v2" inside a larger FACTS suite in Dec 2025. SummHay (EMNLP 2024) is the main published long-input summarization benchmark with automatic coverage scoring, but it is multi-document and query-focused, so it only partly fits chapter summaries. None of these tests 25-50% length outputs.

### Cited Findings
- Vectara hallucination leaderboard, **last updated 2026-11-30 (vendor-reported)**: dataset "over 7700 articles" across news, technology, science, medicine, legal, sports, business, education; lengths "from as short as 50 words to as long as 24K words"; dataset not public "to avoid overfitting"; no license stated; scored by HHEM-2.3 (commercial), open variant HHEM-2.1-Open. — [Vectara README](https://raw.githubusercontent.com/vectara/hallucination-leaderboard/main/README.md)
- Same leaderboard, selected rows (hallucination rate / answer rate / avg summary words): antgroup/finix_s1_32b 1.8% / 99.5% / 172.4 (rank 1); gpt-5.4-nano-2026-03-17 3.1% / 100% / 144.4; gemini-2.5-flash-lite 3.3% / 99.5% / 95.7; Phi-4 3.7% / 80.7% / 120.9; gemini-2.5-pro 7.0% / 99.1% / 106.4; gpt-5.5 9.3% / 100% / 129.6; claude-sonnet-4-6 10.6% / 99.9% / 114.7; claude-opus-4-7 12.0% / 98.0% / 149.1; ministral-3-3b-2512 24.2% / 74.3% / 119.4. Average summaries are about 65-170 words, far shorter than 25-50% of a long source, and low-answer-rate models (Phi-4 80.7%, Snowflake Arctic 62.7%) look good on hallucination rate partly by declining. — [Vectara README](https://raw.githubusercontent.com/vectara/hallucination-leaderboard/main/README.md)
- Vectara's "next generation" leaderboard blog describes the larger, harder, non-public dataset and the pipeline: model summarizes each article, HHEM scores it, hallucination rate is computed. (search snippet) — [Vectara blog](https://www.vectara.com/blog/introducing-the-next-generation-of-vectaras-hallucination-leaderboard)
- The old dataset was 955 news-style articles, median about 217 words; FaithJudge (LLM judge with human-annotated few-shot examples) adds a leaderboard over summarization, QA and data-to-text RAG; EMNLP 2025 Industry Track (search snippet). — [arXiv 2505.04847](https://arxiv.org/abs/2505.04847v2)
- FACTS Grounding original: 1,719 examples (860 public, 859 private), launched 2024-12-17, scored by three LLM judges (Gemini 1.5 Pro, GPT-4o, Claude 3.5 Sonnet); Gemini 2.0 Flash led at 83.6% (vendor-reported, search snippet). — [DeepMind blog](https://deepmind.google/blog/facts-grounding-a-new-benchmark-for-evaluating-the-factuality-of-large-language-models/); [paper](https://arxiv.org/pdf/2501.03200)
- FACTS Benchmark Suite, announced 2025-12-09: adds Parametric, Search and Multimodal; grounding updated to "Grounding v2" with improved judges; Kaggle manages the leaderboard. Gemini 3 Pro overall FACTS Score 68.8%; Grounding v2 scores reported as Gemini 3 Pro 69.0 and Gemini 2.5 Pro 74.2 (search snippet; vendor-reported). The paper is "The FACTS Leaderboard" (also listed as a NeurIPS 2026 poster). I did not obtain the v2 judge lineup, document lengths, license, or current (Dec 2026) grounding rankings. — [DeepMind blog](https://deepmind.google/blog/facts-benchmark-suite-systematically-evaluating-the-factuality-of-large-language-models/); [arXiv 2512.10791](https://arxiv.org/html/2512.10791v1); [VentureBeat](https://venturebeat.com/ai/the-70-factuality-ceiling-why-googles-new-facts-benchmark-is-a-wake-up-call); [Kaggle](https://www.kaggle.com/benchmarks/google/facts)
- SummHay (Laban, Fabbri, Xiong, Wu; Salesforce; EMNLP 2024): query-focused summarization over a "haystack" of documents with known insights; scores Coverage and Citation, combined into a Joint Score; 10 haystacks (5 conversation, 5 news) on HF under Apache-2.0; GPT-4o is the default judge; human performance estimate 56% Joint Score; RAG with oracle relevance trails by 10+ points; long-context models without retrieval score below 20%; confirms lost-in-the-middle. (search snippet) — [ACL Anthology](https://aclanthology.org/2024.emnlp-main.552); [GitHub](https://github.com/salesforce/summary-of-a-haystack)
- FaithBench: human-annotated hallucination benchmark of summaries from 10 modern LLMs; best detectors near 50% accuracy on it (search snippet). — [arXiv 2410.13210](https://arxiv.org/html/2410.13210v1)

### Inferences
- Vectara numbers are useful for relative model ordering of grounding on short outputs, not as a target for chapter-length summaries; its dataset is private so it cannot be reproduced or committed.
- SummHay's insight-coverage plus citation-precision design is a close analogue of the project's key-point recall plus support-rate split, and its Apache-2.0 data can be committed.

### Gaps
- Current FACTS Grounding v2 leaderboard figures as of Dec 2026, judge list, input lengths and license: could not fetch Kaggle, DeepMind or arXiv.
- No 2025-26 long-input (book/chapter) grounding benchmark was confirmed beyond those above.
- SummHay insight counts, document lengths (about 100k tokens per haystack, **UNCONFIRMED**) and judge-human agreement not verified.

## Fine-grained summary evaluation datasets, 2024-26

### Takeaway
UniSumEval and MSumBench (both KAIST DISL with AWS AI Labs) provide key-fact completeness labels plus sentence-level faithfulness labels, but inputs are mostly short to medium. StorySumm is tiny but hard. The long-form positional papers show faithfulness degrades with input length and later in the output.

### Cited Findings
- UniSumEval (Lee, Yun, Cai, Su, Song; Findings of EMNLP 2024): nine domains; 2,025 text-summary pairs with 2,509 human key-facts (search snippet); dimensions faithfulness, completeness, conciseness, abstractiveness, domain stability; inputs tagged Short/Long, Dialogue/Non-Dialogue, redacted/unredacted; fields include per-sentence binary hallucination label with error type, key-fact alignment label per key fact, human completeness and conciseness scores; annotation collected via MTurk (README); finds PII redaction worsens hallucination and non-LLM evaluators are poor on LLM hallucinations. The README states no license and no counts. — [GitHub](https://github.com/DISL-Lab/UniSumEval-v1.0); [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.227)
- MSumBench, "Towards Multi-dimensional Evaluation of LLM Summarization across Domains and Languages" (ACL 2025, pp. 14417-14450): English and Chinese; domain-specific criteria; sentence-level and key-fact-level human annotation using a multi-agent debate aid for faithfulness; eight summarizers; finds systematic bias of LLM evaluators on their own summaries. Data at the repo below; license not checked. (search snippet) — [ACL Anthology](https://aclanthology.org/2025.acl-long.702); [arXiv 2506.00549](https://arxiv.org/html/2506.00549v1); [GitHub](https://github.com/DISL-Lab/MSumBench)
- StorySumm (EMNLP 2024): 96 story/LLM-summary pairs with localized faithfulness errors; no metric above 70% balanced accuracy; best metric misses almost half of hard inconsistencies. (search snippet) — [arXiv 2407.06501](https://arxiv.org/html/2407.06501v3); [ACL](https://aclanthology.org/2024.emnlp-main.557/)
- DiverseSumm (2023 preprint, EMNLP 2024 per search; foundational/borderline): multi-document news, 245 clusters of 10 articles, sentence-level faithfulness and coverage. (search snippet) — [arXiv 2309.09369](https://arxiv.org/html/2309.09369v2)
- LongFormFact / "On Positional Bias of Faithfulness for Long-form Summarization" (NAACL 2025): pools eight human-annotated long-form datasets for meta-evaluating faithfulness metrics; LLM-based metrics sensitive to document order; more hallucination as input grows. (search snippet) — [arXiv 2410.23609](https://arxiv.org/html/2410.23609v2)
- "Hallucinate at the Last in Long Response Generation: A Case Study on Long Document Summarization" (arXiv 2505.15291, v3 Jan 2026; AACL 2026): hallucinations cluster toward the end of long outputs; evaluated on Wikipedia, arXiv, PubMed, GovReport; compares roughly 50, 200 and 800-word summaries from a 6K-token context with GPT-4o mini (search snippet). — [AACL 2026](https://aclanthology.org/2026.aacl-long.173.pdf); [arXiv](https://arxiv.org/html/2505.15291)
- FABLES (already in prior note) notes annotators frequently flag omission of critical information. — [arXiv 2404.01261](https://arxiv.org/pdf/2404.01261)
- EMNLP 2026 paper comparing human vs LLM summaries with controlled human assessment and bias-mitigated LLM judges; reports human summaries keep advantages in informativeness and faithfulness (search snippet; title and authors not retrieved). — [ACL 2026 EMNLP main.402](https://aclanthology.org/2026.emnlp-main.402.pdf)

### Inferences
- The "late-output hallucination" finding is directly relevant: a 25-50% output means thousands of words, so grounding should be reported by position bucket in the harness.
- Error-type taxonomies (omission, misattribution, causal, over-generalization) specifically for long inputs were not found in a primary source; UniSumEval has an error-type field but I could not read its categories.

### Gaps
- Sizes, lengths, licenses and annotator agreement for MSumBench and UniSumEval were not confirmed in primary text.
- No dedicated legal or scientific long-document faithfulness set from 2024-26 was verified (CaseSumm and LongStoryEval remain unconfirmed from the earlier note).

## Coverage and completeness metrics

### Takeaway
FineSurE's key-fact alignment (ACL 2024) is still the reference design, and UniSumEval/MSumBench supply human key-fact labels to validate it. I found no confirmed successor and no metric designed for outputs much longer than the reference.

### Cited Findings
- FineSurE (ACL 2024): LLM sentence-level fact checking for faithfulness, keyfact alignment for completeness, keyfacts being single-claim sentences with at most 2-3 entities; keyfacts can be machine or human generated. — [ACL Anthology](https://aclanthology.org/2024.acl-long.51); [arXiv 2407.00908](https://arxiv.org/pdf/2407.00908)
- EVA-Score (arXiv 2407.04969, v4 Jan 2026): coverage-and-correctness informativeness metric for long/book-scale summaries, evaluated on CNN/DM, PubMed, arXiv, GovReport, BookSum (search snippet; details unread). — [arXiv](https://arxiv.org/pdf/2407.04969v4)
- SummHay Coverage: fraction of reference insights covered, judged per insight (see above).

### Inferences
- Because key points are drawn from the source (frozen GAO checklists), the project avoids the reference-length mismatch these metrics inherit.

### Gaps
- Agreement of key-fact recall with humans on long documents; EVA-Score details; any omission-detection method that does not need a checklist.

## LLM-as-judge for summaries

### Takeaway
Judges show length, position and self/overlap biases. Fixing output length or comparing at equal length removes most verbosity effects; judges are also unreliable on hard faithfulness cases. Direct long-document evidence was not found.

### Cited Findings
- Study of news summary judging (200 Guardian Science articles, four open-weight LLMs): longer summary wins most decided comparisons; constraining to 10% of article length removed most verbosity effect, leaving position bias dominant. arXiv ID given by search (2611.37292) is implausible: **UNCONFIRMED**. — [search result](https://arxiv.org/pdf/2611.37292)
- "Blind to the Human Touch: Overlap Bias in LLM-Based Summary Evaluation" (Feb 2026): judges favor summaries with less n-gram overlap with human references, including own-model summaries. (search snippet) — [arXiv 2602.07673](https://arxiv.org/pdf/2602.07673)
- MSumBench: LLM evaluators systematically biased on self-generated summaries (above).
- FaithBench: best detectors near 50% accuracy on hard cases; benchmark hallucination rates vary widely by dataset (SummEval 18.4% vs QAGS-C 51.9%, per search summary) so compare only within a dataset. — [arXiv 2410.13210](https://arxiv.org/html/2410.13210v1)
- Positional bias paper: LLM-based faithfulness metrics sensitive to document order. — [arXiv 2410.23609](https://arxiv.org/html/2410.23609v2)

### Inferences
- Protocol suggestions grounded in these findings: judge claim-by-claim (not whole summary); use a judge from a different family than the summarizer; shuffle source/claim order and report position-bucketed results; hold length fixed when comparing systems. Pairwise-vs-pointwise and rubric-granularity recommendations were not confirmed in a primary source.

### Gaps
- Judge-human agreement on long documents; recommended checklists vs rubric granularity from 2024-26 papers.

## Length-controlled and long-output summaries (25-50% of source)

### Takeaway
No benchmark with a fixed output-to-input ratio of 25-50% was found. The nearest evidence is that hallucination rises late in long outputs.

### Cited Findings
- Hallucinate at the Last (above) varies output length (about 50/200/800 words) and finds late-position errors. — [arXiv 2505.15291](https://arxiv.org/html/2505.15291)
- arXiv 2512.20628 evaluates length adherence separately and judges content with a judge not told the length constraint, scoring faithfulness and coverage as separate criteria (search snippet). — [arXiv](https://arxiv.org/pdf/2512.20628)
- UniSumEval reports summarizer ranking varies with input domain, type and length. — [ACL](https://aclanthology.org/2024.findings-emnlp.227)

### Gaps
- Primary-source confirmation of 2512.20628 details; any ratio-controlled benchmark.

## Production evaluation harness designs

### Takeaway
Published practice is claim-level unsupported rate, validated against a human-labeled set before trusting the judge. No vendor engineering blog on production summary harnesses was found.

### Cited Findings
- HalluMeasure (EMNLP 2024): splits response into claims, classifies each, hallucination score is share of claims not supported, plus error-type distribution. (search snippet) — [ACL Anthology](https://aclanthology.org/2024.emnlp-main.837.pdf)
- Vectara: HHEM score per summary aggregated to hallucination rate, private dataset against overfitting, answer rate and mean length reported next to it (vendor-reported). — [Vectara README](https://raw.githubusercontent.com/vectara/hallucination-leaderboard/main/README.md)
- Expedia Group paper on production faithfulness scoring with a 1-5 LLM rubric (search snippet; not opened). — via [search](https://arxiv.org/pdf/2410.12222) **UNCONFIRMED** mapping of that URL to the Expedia paper.

### Inferences
- Reporting answer rate and mean output length beside the hallucination rate (Vectara's practice) is worth copying in experiments/benchmark/, since it exposes refusal and short-output gaming.

### Gaps
- Salesforce, Google or other vendor technical reports on in-production summary harnesses were not found.

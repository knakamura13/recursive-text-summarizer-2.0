# Reliable long-document summarization: the 2026 landscape and this pipeline

Researched 2026-12-10. This document asks what the academic and open-source communities have built, as of December 2026, for summarizing large documents with faithful and complete summaries, and how this repository's pipeline compares. It covers pipeline architectures, long-context versus chunked processing, faithfulness detection and claim verification, generation-time grounding, open-source tools, and 2025–26 evaluation work. It builds on [the October note on human-written summaries](2026-10-19-human-summary-baselines.md) and does not repeat it. Every claim links to the primary source it came from: an arXiv or ACL Anthology page, an official repo, a model card, or a vendor's documentation. **UNCONFIRMED** marks anything that could not be checked in a primary source. Figures a vendor measured on its own model, and leaderboard entries submitted by their makers, are labelled vendor-reported; community measurements are labelled as community. Code references point to the repository at commit `e737a1e`.

Most published results come from inputs far shorter than this project's 10k–100k+ word sources, or from summaries under 1% of source length, while this project targets 25–50%. Each number below gives its setting, and the text says where a result may not transfer.

## Recommendation

Keep the pipeline's grounding design. It already matches the best-supported choices in the literature, and no open-source project found combines them. Spend the next work on completeness and on the long-output regime, in this order:

1. **Measure first (adopt now).** Record how much text verification removes, score by position in the summary and the source, and run the benchmark at 25% and 50% targets with at least two public documents over 10,000 words. None of this adds model calls to the pipeline.
2. **Add a coverage check (test first).** Check each leaf content unit against the published summary, so omissions show up in the audit.
3. **Make verification the default, with an independent reader before deletions (test first).** Confirm on the benchmark that verification raises grounding without an unacceptable coverage loss, then turn it on by default. Use a different-family model or a permissively licensed checker as a second reader before a sentence is dropped.
4. **Widen evidence before deleting (test first).** An "insufficiently supported" sentence should get wider evidence and a rewrite before it is removed.
5. **Give long targets their own route (ratio option now, route test first).** Accept a target ratio. At 25–50%, write per section or per part with budgets passed down the tree, instead of compressing the whole source chunk by chunk.
6. **Give the editorial pass source highlights (test first).**
7. **Guard Ollama requests against silent truncation (adopt now).**

Lower priority: larger leaves or direct mode for long-context local models, and JSON field order. The [gap analysis](#gap-analysis) gives the evidence, cost and confidence for each item.

Four things drive this.

1. **Omission is the larger measured failure.** Across 12 frontier models on legal cases over 100K tokens, models omitted key information more often than they hallucinated ([Gavel, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.676), abstract). In book summaries, 33.3–65.4% of summaries, depending on the model, missed key events ([FABLES](https://arxiv.org/abs/2404.01261)). Repair driven only by precision says less: Chain-of-Verification raised FActScore from 55.9 to 71.4 while average facts fell from 16.6 to 12.3 ([CoVe](https://aclanthology.org/2024.findings-acl.212)). The pipeline measures precision only.
2. **The grounding design is already where the evidence points.** It keeps abstractive child summaries and attaches source passages at each merge, the variant that scored best in [Context-Aware Hierarchical Merging](https://aclanthology.org/2025.findings-acl.289). It checks clause anchors with the whole sentence as context and requires every part to hold, as [MiniCheck](https://arxiv.org/abs/2404.10774) and [HalluTree](https://aclanthology.org/2025.newsum-main.9) recommend. Quotes are checked in code, and repair is limited to one bounded rewrite.
3. **The weakest link is the verifier.** Verification is off by default in the CLI and library (the web app turns it on), runs on the generator's own model, and retrieves evidence lexically into a 4,096-token budget. Harmful self-preference concentrates exactly where the generator erred ([Do LLM Evaluators Prefer Themselves…](https://arxiv.org/abs/2504.03846)), and narrow evidence fails on claims that need inference: LLM raters judging book-summary claims reached an unfaithful-claim F1 of 0.25–0.26 with BM25 or human-selected evidence, against 0.58 with about 125k tokens of the book ([FABLES](https://arxiv.org/abs/2404.01261), Table 5).
4. **No published work tests this project's regime.** The nearest is [Hallucinate at the Last](https://arxiv.org/abs/2505.15291), with outputs up to 30% of the input: errors concentrate late in long outputs, and chunk-then-merge reduced them. The current code sends long targets into whole-source compression, or into a budget error above about 10,000 words at a 32,768-token window.

## Where the evidence comes from

The table compares the settings of the most-cited studies with this project's. It is the reason most numbers below carry a transfer caveat.

| Work | Input | Output vs input | Models | Transfers to this project |
|---|---|---|---|---|
| This project | 10k–100k+ words: textbook and self-help chapters, reports, transcripts | 25–50% | Local ~31B model at 32,768 tokens | — |
| [CAHM](https://arxiv.org/abs/2502.00977) | Means of 133k–156k tokens (books, legal cases) | References of ~1,150–1,180 tokens, under 1% | Llama-3.1-8B, Llama-3.1-70B (INT4); 8K chunks | Input length yes; output length no |
| [FABLES](https://arxiv.org/abs/2404.01261) | 26 books published 2023–24 | Book summaries | Claude-3-Opus, GPT-4, GPT-4-Turbo, GPT-3.5-Turbo, Mixtral | Input length yes; fiction only |
| [BooookScore](https://arxiv.org/abs/2310.00785) | 100 recent books | At most 900 tokens | GPT-4, Claude 2, Mixtral, LLaMA2-7B | Coherence only, no faithfulness |
| [Hallucinate at the Last](https://arxiv.org/abs/2505.15291) | 4K–8K tokens (Llama also 12K, 16K) | "Long" class up to 30% | Llama-3.1-8B/70B, Gemma-3-12B, Qwen2.5-7B, GPT-4o mini | Output ratio closest; inputs short |
| [Wan et al.](https://aclanthology.org/2025.naacl-long.442) | 5–10 documents or sections | Short summaries (benchmark means of 69–452 words) | GPT-4o for the restructuring test | Partly |
| [HiGen](https://arxiv.org/abs/2512.17179) | GovReport and QMSum, about 9k words | About 400–700 tokens | Llama3.1-8B, Qwen3-8B, Qwen3-32B | Model size yes; lengths no |
| [LLM-AggreFact](https://llm-aggrefact.github.io/) | Mostly short sources | Claims and sentences | Many checkers | Checker ranking only |
| [FACTS Grounding](https://arxiv.org/abs/2501.03200) | Mean 2.5k tokens, max 32k | Long-form responses | Frontier models | No |

## Pipeline architectures

### Hierarchical merging remains the book-length baseline

- **Hierarchical versus incremental.** [BooookScore](https://arxiv.org/abs/2310.00785) (ICLR 2024) compared hierarchical merging (summarize chunks, then merge) with incremental updating (one running summary). With 2,048-token chunks and 900-token summaries, hierarchical merging scored higher coherence for every model: GPT-4 89.1 vs 82.5, Mixtral-8x7B 81.5 vs 64.5. LLaMA2-7B could not do incremental updating at all. On 100 GPT-4 pairs, humans preferred incremental summaries for detail (83% vs 11%) and hierarchical ones for structure (59% vs 35%). The paper does not measure faithfulness. Code is [MIT](https://github.com/lilakk/BooookScore).
- **FABLES** generated its book summaries with the same hierarchical method, so the main claim-level faithfulness data for books describes this architecture ([FABLES](https://arxiv.org/abs/2404.01261)).

### Attaching source at merges helps coverage; big faithfulness gains require dropping the summaries

[Context-Aware Hierarchical Merging (CAHM)](https://aclanthology.org/2025.findings-acl.289) (Ou and Lapata, Findings of ACL 2025) adds source passages to each merge. In "Support" mode the passages sit beside the child summaries; in "Replace" mode the summaries are dropped and only passages are summarized. Passages are chosen by an extractive model (Extract), by BM25 with the child summary as query (Retrieve), or by citations the model writes (Cite).

| Llama-3.1, dataset | Method | AlignScore (faithfulness) | PRISMA (coverage of reference facts) |
|---|---|---|---|
| 8B, Multi-LexSum | Plain merging | 72.9 | 45.5 |
| 8B, Multi-LexSum | Extract-Support | 79.4 | 47.5 |
| 8B, Multi-LexSum | Retrieve-Replace | 84.6 | 41.8 |
| 8B, SuperSummary (books) | Plain merging | 55.8 | 37.8 |
| 8B, SuperSummary | Extract-Support | 57.2 | 39.2 |
| 8B, SuperSummary | Retrieve-Replace | 70.2 | 23.3 |
| 70B INT4, SuperSummary | Plain merging | 57.8 | 42.2 |
| 70B INT4, SuperSummary | Extract-Support | 58.5 | 45.6 |
| 70B INT4, SuperSummary | Retrieve-Replace | 66.7 | 25.4 |

- **Reading.** Support gives the best reference-based scores with small input-based faithfulness gains, about +1 AlignScore on books. Replace raised AlignScore on books by up to about 20 points, depending on model and selection method, but cost 14–20 PRISMA points. The authors conclude that abstractive intermediate summaries are needed for comprehensiveness and that source context should support them, not replace them.
- **Selection method.** Extract- and Retrieve-Support beat Cite-Support; the authors report that models found accurate citation hard.
- **Human check.** On one book with the 70B model, 72.7% of Extract-Support claims were correct against 59.1% for plain merging. One book is a small sample, as the authors note.
- **Transfer.** All runs use 8K-token chunks and merge windows, and outputs under 1% of the input. No CAHM-style result exists at 25–50%. Code is [MIT](https://github.com/Leonard907/CAHM).

### Agentic, multi-agent and graph systems mostly answer questions

- **[Chain of Agents](https://arxiv.org/abs/2406.02818)** (NeurIPS 2024) passes notes from chunk to chunk, then a manager writes the answer. Summarization was scored only with ROUGE and only on API models. On BookSum with Claude 3 Opus, average ROUGE rose from 14.00 (200k-token single pass) to 17.47. A reimplementation on Llama3-70B scored an InfiniteBench average of 15.97, against 68.66 for the authors' own method, in [LLM×MapReduce](https://arxiv.org/abs/2410.09342), which suggests the approach is fragile on local models. No official code was found.
- **[SUMMQ](https://arxiv.org/abs/2509.20900)** (2025–26 preprint) pairs summary writers and reviewers with quiz writers and an examinee. It reports ROUGE, BERTScore, LLM-judge and human preference, but no faithfulness metric. With GPT-4o agents it wins 88% of human comparisons against plain GPT-4o. With Qwen3-32B agents, MENSA BERTScore-F1 rises only from 55.76 to 58.02. No licence file was found in its repo.
- **[NexusSum](https://aclanthology.org/2025.acl-long.500)** (ACL 2025) is a hierarchical pipeline for narratives on Mistral-Large (123B). It reaches BookSum BERTScore-F1 70.70 against 46.42 zero-shot, with no faithfulness metric.
- **[Entity Blackboard](https://aclanthology.org/2026.findings-emnlp.384)** (Findings of EMNLP 2026) adds a structured entity memory to chunk-by-chunk summarization and runs Qwen3-4B on one RTX 3090 with 10,000-token chunks. Against plain hierarchical merging on the same model, atomic-fact support (NarrativeFactScore, judged by DeepSeek-V4-Pro) rose from 87.98 to 95.75 on average over MovieSum, MENSA and BookSum chapters. The full system also adds a word limit that scales with the number of chunks (150 words per chunk), and the evaluation is narrative only.
- **Tree and graph indexes.** [RAPTOR](https://arxiv.org/abs/2401.18059), [GraphRAG](https://arxiv.org/abs/2404.16130) and [LightRAG](https://arxiv.org/abs/2410.05779) are evaluated on questions, not on query-free summarization of one document. In [GraphRAG-Bench](https://arxiv.org/abs/2506.05690) (ICLR 2026; novels; GPT-4o-mini), "contextual summarize" accuracy was 51.30 for RAG with reranking, 64.40 for Microsoft GraphRAG and 64.10 for HippoRAG2, but only 47.10 for RAPTOR and 48.85 for LightRAG. Average prompt tokens were 879 for plain RAG against 38,707 (local) and 331,375 (global) for Microsoft GraphRAG.

### Planning first helps small models on reports, not on narrative

- **Plan-guided narrative summaries** with Phi-3.5-mini fine-tuned on SQuALITY and SummScreen (about 7,600 tokens per document) did not improve quality or faithfulness over a no-plan baseline, and plans hallucinated as often as summaries ([Grenander et al. 2025](https://arxiv.org/abs/2504.09071)).
- **Highlight-then-write (HiGen)** ([arXiv 2512.17179](https://arxiv.org/abs/2512.17179), IJCNLP-AACL 2025 short) has the model select salient sentences, then write from them in a second call. On 300 GovReport validation reports, zero-shot with greedy decoding:

| Model | SummaC, direct → two-step | FactScore, direct → two-step |
|---|---|---|
| Llama3.1-8B | 53.48 → 65.68 | 78.80 → 83.38 |
| Qwen3-8B | 47.97 → 65.73 | 89.99 → 91.07 |
| Qwen3-32B | 48.14 → 60.82 | 90.33 → 89.98 |

  Summaries also grew (Qwen3-8B from 491 to 709 tokens). The one-call variant was worse on GovReport, and QMSum gains were small. The 32B model gained on SummaC but not on FactScore.

### Long outputs need decomposition and explicit budgets

- **Length ceilings.** Long-context models tested in [LongWriter](https://arxiv.org/abs/2408.07055) (ICLR 2025) could not write more than about 2,000 words on request. Planning paragraphs with word targets and writing them in sequence took off-the-shelf models past 20,000 words. In [LongProc](https://arxiv.org/abs/2501.05414) (COLM 2025), open-weight models faltered at 2K-token outputs and GPT-4o degraded at 8K. Most models in [WritingBench](https://arxiv.org/abs/2503.05244) capped their responses around 3,000 tokens. These test generation from instructions, not summarization.
- **Length adherence.** In [Plan-and-Write](https://arxiv.org/abs/2511.01807) (one shareholder letter, targets of 20–5,000 words), Llama 3.1 70B already missed targets by only 2.7% on average with plain prompts, and planning gave Qwen2.5-7B nothing (0.280 vs 0.281 mean absolute percentage deviation). [LIFEBench](https://arxiv.org/abs/2505.16234) (26 models, 16–8,192 words) finds most models deteriorate sharply past a length threshold.
- **Late errors.** In [Hallucinate at the Last](https://arxiv.org/abs/2505.15291) (AACL 2026), faithfulness in the last fifth of long summaries was about 4–5 points below the earlier fifths for four of five models (atomic facts checked by MiniCheck-Flan-T5-Large). With Llama-3.1-8B, a chunk-then-merge method raised last-fifth faithfulness from 0.64 to 0.77 and overall faithfulness from 90.33 to 94.33. Qwen2.5-7B showed no late drop.

For 25–50% targets, this evidence points to per-part budgets enforced in code, not one long generation. No paper tests summarization at 25–50% of a long source.

## Long context versus chunking

### Measured reliable context is far below the advertised window

| Model | Advertised | Measurement | Source |
|---|---|---|---|
| Gemma 3 27B | 128K | NoLiMa 9.5 at 32K (base 88.6); effective length under 1K | Independent ([NoLiMa](https://github.com/adobe-research/NoLiMa)) |
| Gemma 3 27B | 128K | RULER 91.1 at 32K, 66.0 at 128K | Vendor ([Gemma 3 report](https://arxiv.org/abs/2503.19786), Table 15) |
| Gemma 4 31B | 256K | RULER 96.8 at 32K, 96.4 at 128K; MRCR v2 8-needle 66.4 at 128K | Vendor ([Gemma 4 report](https://arxiv.org/abs/2607.02770), Table 9) |
| Llama 3.3 70B | 128K | NoLiMa 42.7 at 32K; effective 2K | Independent ([NoLiMa](https://github.com/adobe-research/NoLiMa)) |
| GPT-4o | 128K | NoLiMa 69.7 at 32K; effective 8K | Independent ([NoLiMa](https://arxiv.org/abs/2502.05167)) |
| Qwen3-32B | 128K with YaRN | RULER 94.4 / 91.8 / 85.6 at 32K / 64K / 128K | Vendor ([Qwen3 report](https://arxiv.org/abs/2505.09388), Table 23) |
| Magistral-Small-2509 | 128K | Card says performance "might degrade past 40k" | Vendor ([model card](https://huggingface.co/mistralai/Magistral-Small-2509)) |

- **Retrieval benchmarks flatter.** The same Gemma 3 27B scores 91.1 on RULER and 9.5 on NoLiMa at 32K. NoLiMa removes literal overlap between question and answer. No independent NoLiMa-style figure exists for Gemma 4, Qwen3.5 or later, or gpt-oss (**UNCONFIRMED** beyond vendor numbers).
- **Summarization benchmarks.** In [HELMET](https://arxiv.org/abs/2410.02694) (ICLR 2025), open models peak on summarization at 32K–64K and decline at 128K (Llama-3.1-70B 34.2 at 32K, 31.6 at 128K).
- **Degradation on simple tasks.** Chroma's "Context Rot" technical report (not peer-reviewed; 18 models) finds performance falls with input length even on simple tasks, and that focused prompts of about 300 tokens beat full prompts of about 113K tokens on the same questions ([Chroma](https://research.trychroma.com/context-rot)).

Fitting in the window is necessary, not sufficient. For a 31B Gemma-family model at 32K, the vendor's RULER numbers and the older independent NoLiMa numbers point in opposite directions, and summarization is less retrieval-like than either.

### Position bias persists, and restructuring is not a general cure

- **Faithfulness by position.** [Wan et al.](https://aclanthology.org/2025.naacl-long.442) (NAACL 2025) find a U-shape: content from the middle of the input is summarized least faithfully. Prompts that point the model at a position help moderately.
- **Model direction differs.** In [SummHay](https://aclanthology.org/2024.emnlp-main.552), joint score with relevant documents at the top vs the bottom was 13.8 vs 24.1 for GPT-4o but 47.1 vs 38.9 for Gemini-1.5-pro.
- **End-of-book emphasis.** FABLES annotators found summaries over-emphasize events near the end of the book, even for the strongest models ([FABLES](https://arxiv.org/abs/2404.01261)).
- **Domain matters.** [Ravaut et al.](https://aclanthology.org/2024.acl-long.153) (ACL 2024; 6 models, 10 datasets) found hierarchical and incremental processing in 1,500-word blocks "very effective" on scientific papers and helpful for Mistral-7B, but harmful in other domains.

### The head-to-head evidence conflicts; the long-output side is closer to this project

| Study | Setting | Finding |
|---|---|---|
| [Wan et al.](https://aclanthology.org/2025.naacl-long.442), NAACL 2025 | GPT-4o; 5–10 documents or sections; MiniCheck | Hierarchical merging and incremental updating were less faithful than direct prompting on every dataset; incremental updating replaced lost-in-the-middle with recency bias |
| [Hallucinate at the Last](https://arxiv.org/abs/2505.15291), AACL 2026 | Llama-3.1-8B; 4K–16K-token inputs; outputs up to 30% | Chunk-then-merge raised last-fifth faithfulness from 0.64 to 0.77 |
| [Pratapa and Mitamura](https://aclanthology.org/2025.naacl-short.44), NAACL 2025 short | About 76–186 documents per summary; Llama-3.1-8B/70B, Command-R, Jamba-1.5-Mini; A3CU | Full context and retrieval did best; hierarchical and incremental "underperform", though their intermediate outputs held higher recall than full-context summaries |
| [FABLES](https://arxiv.org/abs/2404.01261), COLM 2024 | 26 books | Claude-3-Opus with 180,000-token chunks had 90.89% faithful claims; GPT-4 with 2,048-token chunks (78.15%) and GPT-4-Turbo with 100,000-token chunks (77.62%) tied, so model and chunk size cannot be separated |
| [Ravaut et al.](https://aclanthology.org/2024.acl-long.153), ACL 2024 | 6 models, 10 datasets | Hierarchical helps sectioned scientific text, hurts elsewhere |
| [CoDaR](https://aclanthology.org/2026.findings-acl.2097), Findings of ACL 2026 | Mostly QA; GPT-4o-mini and small open models | Decomposition helps only when chunks depend little on each other; a router using an LLM-scored dependency measure beat fixed choices (summarization only in an appendix: GovReport ROUGE-1 33.25 → 34.84 for RAG) |

**Which applies here.** Wan et al. measured restructuring with a frontier model, short inputs and short outputs; their warning is about how merges handle position. Hallucinate at the Last is the only study whose outputs approach this project's ratio, and it favours chunk-then-merge for long outputs, though with an 8B model and inputs under 16K tokens. Pratapa and Mitamura concern diffuse multi-document input, unlike a single chapter. For 25–50% outputs from 10k–100k-word sources at 32K, output length and window size bind first, so hierarchical or per-section writing remains the default. Neither side tested a ~31B local model at this ratio.

### Quantization and runtime context handling

- **Weight quantization.** With inputs of 64K tokens or more, 8-bit weights cost about 0.8% on average, while 4-bit methods lost up to 16% on RULER and OneRuler and up to 59% in one case (Llama-3.1 70B, BNB-nf4, OneRuler). Qwen-2.5 72B was robust under the same method ([Mekala et al., EMNLP 2025](https://arxiv.org/abs/2505.20276)). These are vLLM-style methods, not GGUF k-quants, and the study has no summarization task.
- **KV-cache quantization.** Most models in an ICML 2024 study were more sensitive to KV-cache quantization than to weight quantization at 4K tokens and above, and the study recommends 8-bit KV for such inputs. Its models are from 2023 and its long-input tasks are retrieval-like ([Li et al.](https://arxiv.org/abs/2402.18158)).
- **Ollama.** The [context-length page](https://docs.ollama.com/context-length) sets the default context by VRAM: 4K under 24 GiB, 32K for 24–48 GiB, 256K at 48 GiB or more. The [FAQ](https://docs.ollama.com/faq) still says 4,096; the two pages disagree. KV cache quantization needs Flash Attention. The docs call q8_0 "usually no noticeable impact" and say q4_0's loss "may be more noticeable at higher context sizes". Parallel requests multiply allocated context. When a chat exceeds the window, Ollama's server drops whole messages from the front, keeping the system message and the last message, and logs this only at debug level ([server/prompt.go](https://github.com/ollama/ollama/blob/main/server/prompt.go)). Truncation inside a single oversized message is community-reported and version-dependent (**UNCONFIRMED** for current versions).
- **llama.cpp.** The server rejects a prompt that exceeds the context with an error, and context shift is off by default ([server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)).

## Faithfulness detection and claim verification

### Atomic decomposition rarely helps a strong verifier; selecting what to verify does

- **Decomposition.** In [MiniCheck](https://arxiv.org/abs/2404.10774) (EMNLP 2024), splitting claims into atomic facts changed LLM-AggreFact accuracy by −3.3 to +1.2 points across checkers (GPT-4 +0.3) and roughly doubled GPT-4's cost ($212 vs $107 on the 13K-claim test set). [Decomposition Dilemmas](https://aclanthology.org/2025.naacl-long.320) (NAACL 2025) found it raised ChatGPT's accuracy and lowered GPT-4's.
- **Context.** [DnDScore](https://aclanthology.org/2025.emnlp-main.1205) (EMNLP 2025) verifies each subclaim together with its decontextualized sentence; that configuration scored best.
- **Selection.** In [Claimify](https://aclanthology.org/2025.acl-long.348) (ACL 2025), removing the stage that sets aside non-verifiable content cut element-level coverage F1 from 83.7 to 54.4. 2.4–5.4% of sentences could not be disambiguated and were excluded.
- **Where errors concentrate.** Factual errors in long-document summaries are more common in complex sentences ([StructScore](https://aclanthology.org/2025.naacl-long.103), NAACL 2025).
- **Aggregation.** HalluTree counts a summary as supported only if every verifiable subclaim is ([HalluTree](https://aclanthology.org/2025.newsum-main.9)).

The decomposition results conflict by verifier strength: splitting helped weaker verifiers and not stronger ones. A ~31B verifier is on the stronger side, so the evidence favours clause-level anchors checked with their sentence as context over full atomic decomposition. None of these studies uses LLM summaries of 10k–100k-word sources; the evidence comes from biographies, news, QA and RAG.

### Specialised checkers: 2026 leaders cluster near 79 on short-source benchmarks

The live [LLM-AggreFact board](https://llm-aggrefact.github.io/) had 51 entries on 2026-12-10, with nine between 78.5 and 79.6 mean balanced accuracy (BAcc). Entries for the 2026 models are submissions by their makers (vendor-reported), not independent replications. AggreFact-CNN, full news articles against multi-sentence summaries, is the subset closest to this project. The table lists checkers that can run locally, plus two general models for scale.

| Checker | Size | Licence | Mean BAcc | CNN | Notes |
|---|---|---|---|---|---|
| [Clef](https://huggingface.co/Cloudflare/clef) | 27B | Apache-2.0 | 79.05 | 67.3 | Typed-question classifier; default max input 16,384 tokens |
| [Decider v1.2](https://huggingface.co/perplexity-ai/pplx-decider-v1.2) | 27B | Apache-2.0, gated repo | 78.73 | 65.5 | About 52 GiB BF16; trained on sequences up to about 32k tokens |
| [Decido-1](https://huggingface.co/decido-ai/decido-1-26b-a4b) | 26B, 4B active (Gemma 4 base) | Apache-2.0 | 78.53 | 69.7 | GGUF on CPU; about 4.1 s per 1k-token document with 5 questions (vendor-reported); card warns its calibration is "not on your data" |
| [Bespoke-MiniCheck-7B](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B) | 7B | CC BY-NC 4.0 | 77.41 | 65.5 | Chunks only above 32K tokens; on Ollama as `bespoke-minicheck` |
| [Clef-Flash](https://huggingface.co/Cloudflare/clef-flash) | 9B | Apache-2.0 | 76.55 | 61.0 | |
| [Granite Guardian 3.3](https://huggingface.co/ibm-granite/granite-guardian-3.3-8b) | 8B | Apache-2.0 | 76.49 | 67.0 | Built-in groundedness criterion |
| [Drex v1.5](https://huggingface.co/nace-ai/drex-v1.5) | 9B | Open RAIL-M variant | 76.48 | 65.8 | 16k default, up to 131k; 93.4% at 32k–128k tokens (vendor-reported, task mix unstated) |
| FactCG-DeBERTa-L | 0.4B | **UNCONFIRMED** | 75.63 | 70.1 | |
| Qwen2.5-72B-Instruct (general model) | 72B | — | 75.57 | 63.6 | For scale |
| [MiniCheck-Flan-T5-L](https://huggingface.co/lytang/MiniCheck-Flan-T5-Large) | 0.8B | MIT (weights) | 75.0 | 69.9 | About $0.24 of GPU time for the 13K-claim test set, against $107 for GPT-4 ([MiniCheck](https://arxiv.org/abs/2404.10774)) |
| [HHEM-2.1-open](https://huggingface.co/vectara/hallucination_evaluation_model) | 0.1B | Apache-2.0 | 71.76 | 62.8 | Under 600 MB RAM, about 1.5 s per 2k-token input on CPU, "unlimited context length" (vendor-reported) |
| [LettuceDetect-large](https://huggingface.co/KRLabsOrg/lettucedect-large-modernbert-en-v1) | ModernBERT, 8k | MIT | 68.1 (5 subsets) | 58.3 | RAGTruth summarization F1 only 59.7 ([paper](https://arxiv.org/abs/2502.17125)); average from [HalluTree](https://aclanthology.org/2025.newsum-main.9) |
| [Lynx-8B v1.1](https://huggingface.co/PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct-v1.1) | 8B | CC BY-NC 4.0 | — | — | 82.9 on the authors' own HaluBench ([Lynx](https://arxiv.org/abs/2407.08488)) |
| [HallOumi-8B](https://huggingface.co/oumi-ai/HallOumi-8B) | 8B | CC BY-NC 4.0 | — | — | Per-sentence verdicts with cited sentences; vendor benchmark only |

- **Size buys little.** A 0.8B checker (MiniCheck-FT5) matches a 72B general model on the mean and beats it on CNN. Board leaders gained about 2 points over 2024, and most leaders sit below MiniCheck-FT5 on CNN.
- **Hard summaries remain hard.** On [FaithBench](https://aclanthology.org/2025.naacl-short.38) (NAACL 2025), human-annotated hallucinations in summaries from 10 modern models, the best detector reached 62% balanced accuracy. Its sources are short (5-quantiles 87–593 words).
- **Long sources.** A chunk-and-aggregate encoder on BookSum with synthetic hallucinations reached BAcc 67.22 against 57.42 for zero-shot GPT-4o-mini, but with precision of only 54.5 ([Towards Long Context Hallucination Detection](https://arxiv.org/abs/2504.19457), Findings of NAACL 2025).
- **Multi-reader engines.** [GauntletScore](https://arxiv.org/abs/2611.22027) (preprint, Nov 2026) reached 79.51 BAcc and 76.45 on CNN. Independent readers answer typed questions, and a contradiction counts only when two readers agree. Its readers are undisclosed, as are the base models of its open-weight variant ([Sovereign](https://arxiv.org/abs/2612.01008)), so neither result can be reproduced.

### Self-verification is the weakest documented configuration

- **Blind spots.** Fourteen open non-reasoning models failed, on average, to fix 64.5% of errors in their own outputs that they fixed when the same errors came from elsewhere ([Self-Correction Bench](https://arxiv.org/abs/2507.02778)). Appending "Wait" cut that blind spot by 89.3%.
- **Self-preference.** Stronger evaluators' self-preference is mostly legitimate, but harmful self-preference concentrates on items where the evaluator erred as a generator, and long chain-of-thought before the verdict reduces it ([Do LLM Evaluators Prefer Themselves…](https://arxiv.org/abs/2504.03846)). [MSumBench](https://aclanthology.org/2025.acl-long.702) (ACL 2025) measured statistically significant self-evaluation bias for some summarizers.
- **Conflicting result.** In a news study with 10%-length summaries, a single self-judge stayed within about 1.5 points of panel consensus ([arXiv 2611.37292](https://arxiv.org/abs/2611.37292)).
- **Fresh context.** Chain-of-Verification's factored variant answers verification questions without seeing the original response and so does not copy its errors ([CoVe](https://aclanthology.org/2024.findings-acl.212)). In a single-author study (30 artifacts, 150 injected errors), a fresh-session review (F1 28.6%) beat a second review in the same session (21.7%, p < 0.001), but not a single same-session review (27.1%, p = 0.26) ([Cross-Context Review](https://arxiv.org/abs/2603.12123)). A follow-up found extra review rounds add noise ([arXiv 2603.16244](https://arxiv.org/abs/2603.16244)).
- **Panels.** Three small judges from different families beat a single GPT-4 judge at over 7× lower cost, on QA and chat ([PoLL](https://arxiv.org/abs/2404.18796)).

No study measures a ~30B open model verifying its own summaries against long sources.

### Long sources defeat narrow evidence

[FABLES](https://arxiv.org/abs/2404.01261) annotated 3,158 claims from 130 summaries of 26 books. Of 205 unfaithful claims, 31.5% concern events, 38.6% concern the state of a character or relationship, and 50.2% need indirect reasoning to refute. LLM raters on a 7-book subset scored:

| Evidence given to the rater | Unfaithful-claim F1 |
|---|---|
| None | 0.167 |
| BM25 passages | 0.249 |
| Human-selected evidence | 0.259 |
| About 125k tokens of the book, GPT-4-Turbo | 0.386 |
| About 125k tokens of the book, Claude-3-Opus | 0.582 |

The authors say the best rater "performs too poorly to be a reliable auto-rater". Human-selected evidence did no better than BM25, which suggests the rater needs more context than the passages a person would point to. Faithful-class F1 was high throughout. In [NoCha](https://arxiv.org/abs/2406.16264) (claims about novels), pairs that needed global reasoning were answered correctly far less often than pairs answerable from sentence-level retrieval (41.6% vs 59.8%). Six short-form consistency metrics gave "inconsistent scores for semantically equivalent summaries" of long documents, and most improved with broader retrieval windows ([Stress Testing, ACL 2026](https://aclanthology.org/2026.acl-long.1472)). A 2026 cascade retrieves with bge-m3 and a reranker, accepts only NLI entailment above 0.99, and sends everything else to an LLM ([arXiv 2601.22984](https://arxiv.org/abs/2601.22984)).

### Quotes make verdicts auditable, not more accurate

The most auditable checkers point at evidence spans: HallOumi, [HallDetect](https://aclanthology.org/2026.inlg-long.26), GauntletScore and LettuceDetect. No controlled study shows that requiring a quote raises verifier precision, and FABLES found narrow evidence worse than wide context. Published matching practice is layered: exact, then normalized, then fuzzy, with fuzzy matches flagged as weaker. The only concrete published parameters found are a difflib similarity above 0.6 and a 20-character minimum anchor ([OpenNovelty](https://arxiv.org/abs/2601.01576)). Nothing published addresses PDF ligatures or line-end hyphens in quote matching.

### Repair: preservation is the missing axis

- **Preservation.** [RARR](https://arxiv.org/abs/2210.08726) scored repairs on attribution and on preservation of the original intent. On Natural Questions, a supervised editor raised attribution from 45.6 to 64.3 but preserved intent in only 16.0% of cases. RARR's minimal edits raised it to 54.9 with 90.0% preservation. The authors note that an editor could reach 100% attribution by replacing everything.
- **Minimal edits.** On SummEdits news summaries, RARR ended much closer to the human-corrected gold than CoVe (normalized edit distance 0.21 vs 0.49) ([FEVER 2025](https://aclanthology.org/2025.fever-1.9)).
- **Conservative thresholds.** [MECV](https://arxiv.org/abs/2608.05302) (2026) changes a summary only when a two-model jury's contradiction score exceeds 0.5, then edits only the flagged claims; at that threshold no faithful summary was touched.
- **Rounds.** A critic-and-editor loop improved faithfulness by about 50% from first to last round on news ([arXiv 2501.11273](https://arxiv.org/abs/2501.11273)).

No study compares rewrite and delete for long summaries, or measures how often self-verification deletes true content.

### Non-checkable content is a category, not an exemption

[VeriScore](https://aclanthology.org/2024.findings-emnlp.552) extracts only verifiable claims, and Claimify sets non-verifiable sentences aside. [The Gray Zone of Faithfulness](https://arxiv.org/abs/2510.21118) adds an "Out-Dependent" label for claims that need outside knowledge; about 9% of LLM summary sentences fell into it, and even GPT-5 hallucinated in about 6% of summary sentences. Thresholds in the literature are asymmetric: auto-accept only very high entailment, rewrite only above a contradiction threshold, and send the middle band to a stronger judge.

## Generation-time grounding

### Prompted citations do not raise faithfulness; supplied passages and training do

- **Prompting versus training.** In [LongCite](https://arxiv.org/abs/2409.02897) (Findings of ACL 2025), asking a model to cite in the same pass lowered answer correctness for most models: GPT-4o reached 88% of its non-citing correctness overall and 75% on GovReport, and Llama-3.1-8B 86%. After citation-format fine-tuning, LongCite-8B and -9B exceeded their non-citing correctness (107% and 109%). Repository code is Apache-2.0; weights follow their base-model terms (**UNCONFIRMED**).
- **Granularity.** Forcing sentence-level citations forfeited 2–97% (median 40%) of attribution quality relative to the best granularity, which was usually the paragraph, across Llama-3.1-8B/70B and GPT-OSS-20B/120B on tasks including GovReport ([arXiv 2604.01432](https://arxiv.org/abs/2604.01432)).
- **Strategies.** With GPT-4.1, zero-shot, over 8 datasets including BookSum and arXiv, AlignScore averaged 72.18 for a plain prompt, 62.24 for citing, 61.72 for extract-then-abstract, and 60.13 for iterative refinement ([Yuan and Zhang, Findings of ACL 2026](https://arxiv.org/abs/2512.03503)). With two examples in the prompt the gap mostly closed.
- **A citation-trained summarizer.** [sui-1](https://arxiv.org/abs/2601.08472) is a 24B model fine-tuned from Mistral-Small-3.2 to write long summaries with inline citations to source-sentence IDs, up to 100k tokens per pass. Its weights are [Apache-2.0](https://huggingface.co/ellamind/sui-1-24b). It scored 0.842 against 0.427–0.556 for baselines, as judged by an LLM on 225 test examples (self-reported). This shows citation-format skill, not a faithfulness gain.
- **Provider APIs.** Anthropic's Citations API chunks documents into sentences, and enabling it together with structured outputs returns HTTP 400 ([docs](https://platform.claude.com/docs/en/build-with-claude/citations)).

### Self-refinement lowers faithfulness unless the feedback is external or trained in

- **Prompted refinement.** In the same strategy study, iterative refinement and self-consistency raised ROUGE and BERTScore but cut zero-shot AlignScore by about 12 points. G-Eval gave every system 4.96–4.99 for faithfulness, while human annotators gave 3.98–4.42 ([arXiv 2512.03503](https://arxiv.org/abs/2512.03503)). Raising a reasoning model's thinking budget did not reliably help and could reduce factual consistency (Gemini 2.5 Flash).
- **Trained refinement.** [SCRPO](https://arxiv.org/abs/2512.05387) (ICML 2026) trains Qwen2.5-7B on its own critique-and-refine pairs. CNN/DM MiniCheck faithfulness rose from 0.715 to 0.806; critique-and-refine at inference time reached only 0.746. Short news and dialogue only.
- **Over-correction.** [SummIt](https://arxiv.org/abs/2305.14835) documents an evaluator that keeps demanding changes. Chain of Density's coherence fell from 4.96 to 4.61 as density rose ([CoD](https://arxiv.org/abs/2309.04269)).

### Coverage-first generation: highlights, claim lists, omission detection

- **Claim list to prose.** [PIC](https://arxiv.org/abs/2506.06589) (NeurIPS 2025) gives a model a list of verifiable claims and asks for prose that uses exactly those claims. Frontier models hallucinated against the supplied claims in over 70% of generations. The 8B PIC-LM raised full-coverage F1 from 69.1 (Llama 3.1 8B Instruct) to 91.0, on six tasks none of which is summarization; on XSum, scored for precision only, it rose from 77.2 to 96.8. Weights are under the [Llama 3.1 licence](https://huggingface.co/jacquelinehe/Llama-3.1-PIC-LM-8B).
- **Finding omissions needs a list.** Claude-3.7-Sonnet reached only 69.6% F1 at finding omitted content in about 5K tokens, and marking where content was missing improved results by 35.7% ([AbsenceBench](https://arxiv.org/abs/2506.11440)).
- **Omission detectors** compare the summary against a source-side salience list after generation: [OmitEHR](https://arxiv.org/abs/2611.19343) ($0.03–0.13 per clinical summary), [CARE](https://arxiv.org/abs/2606.08969) (clinician omission coverage rose from 50.4% to 79.0% with assistance) and [COVERAGE-TRACE](https://arxiv.org/abs/2611.25539). All are clinical or meeting-domain and were read as abstracts only.
- **Precision-only metrics reward saying less.** [Precision Is Not Faithfulness](https://arxiv.org/abs/2606.09376) argues for a recall term. [VERI-DPO](https://arxiv.org/abs/2603.10494) warns that verifier-only rewards favour shorter, vaguer summaries and pairs its training data so a model cannot win by omitting.

### Decoding methods are impractical for local runtimes

Context-aware decoding contrasts output distributions with and without the source. On CNN-DM with base LLaMA-30B it raised ROUGE-L from 25.8 to 31.8 and factKB from 76.8 to 87.8 ([CAD](https://arxiv.org/abs/2305.14739)). A reproducibility study with models up to 7B measured 0.077 s per token against 0.042 for plain decoding on an RTX 3090 ([arXiv 2312.14335](https://arxiv.org/abs/2312.14335)). No implementation exists in llama.cpp, Ollama or vLLM, and llama.cpp's earlier negative-prompt guidance option is gone from text generation ([arg.cpp](https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp)). No test on modern instruction-tuned models at long context was found.

### Structured output costs come mainly from the format request

- **Format requests.** On GSM8K, gpt-4o-mini scored 94.57 in natural language and 86.95 in JSON mode; LLaMA-3-8B fell from 75.13 to 48.90 with a JSON schema. In JSON mode, GPT-3.5-Turbo put the "answer" key before "reason" in every Last Letter response, which turned chain-of-thought into direct answering ([Tam et al., EMNLP 2024 Industry](https://arxiv.org/abs/2408.02442)).
- **Writing quality.** Requesting a format lowered WritingBench quality for local open models (qwen3-32b −6.8 points with LaTeX); writing freely and then reformatting in a second turn recovered most of it (−0.5) ([The Format Tax](https://arxiv.org/abs/2604.03616), preprint). Most of the loss came from the format instruction, not from grammar-constrained sampling.
- **Constrained decoding.** With a proper prompt, constrained decoding raised Llama-3.1-8B GSM8K accuracy from 80.1% to 82.4% with llama.cpp's grammar engine ([JSONSchemaBench](https://arxiv.org/abs/2501.10868)). Instruction-tuned models often degrade on generation tasks under constraints, while base models can benefit ([Schall and de Melo, RANLP 2025](https://aclanthology.org/2025.ranlp-1.124)).
- **JSON as summary memory.** JSON memory improved LLM-judged incremental summaries by 40% and 14% on two datasets with Gemini models, while small models often produced malformed structure ([arXiv 2407.15021](https://arxiv.org/abs/2407.15021)).

The structured-output results conflict on the decoder but agree on the prompt. This project uses grammar-constrained decoding for local models and asks for JSON in every prompt, so the evidence points at the format request, not the grammar, as the larger cost. None of these studies tests summarization coverage or faithfulness with JSON intermediate records in a hierarchy.

### Training-side methods (background only)

Released faithfulness-trained models include [CANOE](https://arxiv.org/abs/2505.16483) (7B–14B), PIC-LM, sui-1 and LongCite. [DetailDPO](https://arxiv.org/abs/2604.23113) cut detail errors (thresholds, units, scope, conditions) by 42–61% at 8K–64K-token contexts, with no release found. This project uses off-the-shelf models, so these matter only as candidate generators.

## Open-source tools

| Project | What it offers for long documents | Faithfulness | Licence | Latest activity seen |
|---|---|---|---|---|
| [LlamaIndex](https://docs.llamaindex.ai/en/stable/module_guides/querying/response_synthesizers/) | `tree_summarize`: pack chunks to fill the window, summarize, recurse | None in the guidance | MIT | PyPI 0.14.26, 2026-11-13 |
| [LangChain / LangGraph](https://docs.langchain.com/oss/python/langgraph/graph-api-send-command) | Map-reduce with `Send` fan-out | None | MIT | PyPI 1.5.3, 2026-12-09 |
| [Haystack](https://github.com/deepset-ai/haystack) | No current document-summarization guide | — | Apache-2.0 | PyPI 3.5.0, 2026-12-10 |
| [GraphRAG](https://github.com/microsoft/graphrag) | Community summaries for global questions | — | MIT | PyPI 3.3.0, 2026-10-20 |
| [LightRAG](https://github.com/HKUDS/LightRAG) | Graph retrieval | — | MIT | PyPI 1.5.8, 2026-12-09 |
| [RAPTOR](https://github.com/parthsarthi03/raptor) | Cluster-and-summarize tree | — | MIT (LICENSE.txt) | **UNCONFIRMED** |
| [LLM×MapReduce](https://github.com/thunlp/LLMxMapReduce) | Map-reduce with a structured merge protocol | — | Apache-2.0 | **UNCONFIRMED** |
| [CAHM](https://github.com/Leonard907/CAHM) | Hierarchical merging with source contexts | AlignScore and SummaC as evaluation only | MIT | Research code |
| [LongCite](https://github.com/THUDM/LongCite) | Citation-trained 8B/9B long-context QA models | Sentence citations | Code Apache-2.0 | **UNCONFIRMED** |
| [MiniCheck](https://github.com/Liyan06/MiniCheck) | Claim-against-document checker | Yes | Repo Apache-2.0 (PyPI says MIT) | PyPI 0.4.0, 2026-07-30 |
| [LettuceDetect](https://github.com/KRLabsOrg/LettuceDetect) | Span-level hallucination marks | Yes | MIT | PyPI 0.2.3, 2026-08-13 |
| [AlignScore](https://github.com/yuh-zha/AlignScore) | Consistency metric | Yes | MIT | No PyPI package |
| [SummaC](https://github.com/tingofurro/summac) | Sentence-level NLI aggregation | Yes | Apache-2.0 | PyPI 0.0.4, 2023-10-06 |
| [Ragas](https://github.com/explodinggradients/ragas) | Extract claims, check against context | Metric | Apache-2.0 | PyPI 0.4.4, 2026-11-14 |
| [promptfoo](https://github.com/promptfoo/promptfoo) | Regression test harness with judge assertions | Via judges | MIT | npm 0.127.0, 2026-12-02 |
| [Open Notebook](https://github.com/lfnovo/open-notebook) | Local notebook-style source chat (Ollama, vLLM) | Not read | MIT | **UNCONFIRMED** |

- **No combined project.** None of the frameworks' summarization guidance includes a faithfulness check. No open project was found that combines long-document summarization with per-claim verification against quoted evidence. The nearest are CAHM (merging plus evaluation metrics), [attribute-first-then-generate](https://github.com/lovodkin93/attribute-first-then-generate) (span-attributed multi-document summaries, Apache-2.0) and sui-1 (citations, no verification). The search was limited, so this is a finding, not a proof.
- **Closest shape.** LlamaIndex's `tree_summarize` is the published recipe closest to this pipeline's hierarchical merge.

## Evaluation work in 2025–26

The [October note](2026-10-19-human-summary-baselines.md) recommended scoring coverage (key-point recall) and grounding (verifier precision) separately, with source-derived checklists. That design now exists as `experiments/benchmark/`. This section adds only what is new.

| Benchmark | Inputs | What it scores | Licence | Fit here |
|---|---|---|---|---|
| [FACTS Grounding](https://arxiv.org/abs/2501.03200) v1, and v2 in the [FACTS suite](https://arxiv.org/abs/2512.10791) | Mean 2.5k tokens, max 32k | All claims grounded, plus an eligibility filter for evasive answers; v2 judges are Gemini 2.5 Flash and GPT-5 | Public split [CC BY 4.0](https://huggingface.co/datasets/google/FACTS-grounding-public) | Protocol yes; lengths no |
| [Vectara leaderboard](https://github.com/vectara/hallucination-leaderboard) | 7,700+ private articles, 50 to 24K words | HHEM-2.3 hallucination rate, answer rate, summary length; updated 2026-11-30 (vendor-reported) | Code Apache-2.0; data private | Model ordering on short outputs only |
| [SummHay](https://aclanthology.org/2024.emnlp-main.552) | About 93k-token synthetic haystacks | Insight coverage plus citation; GPT-4o coverage judge correlates 0.716 with humans | Apache-2.0 | Closest automatic coverage-plus-grounding design; query-focused |
| [UniSumEval](https://aclanthology.org/2024.findings-emnlp.227) | Mean 2,092 words, max 10,462 | Key-fact completeness and sentence faithfulness; Krippendorff α 0.60 | None stated | Validation of judges |
| [MSumBench](https://aclanthology.org/2025.acl-long.702) | Mean 1,360 words | Same, plus self-evaluation bias; α 0.58 | None stated | Validation of judges |
| [HAMLET](https://aclanthology.org/2025.emnlp-main.1241) | 16 novels, about 101K tokens | Key-fact recall at root, branch and leaf levels; automatic labels agree with experts over 90% at up to 25× lower cost; human agreement only 0.47–0.53 | Not stated | Book-length recall method |
| [Semantic Scaffold](https://arxiv.org/abs/2609.22603) | Includes GovReport and arXiv | Fact, question and entity preservation against a fixed source-derived reference | — | Same idea as frozen checklists; no human agreement figure found |
| [LongNovel](https://arxiv.org/abs/2608.18082) | 16K–100K-token novels | Hallucination detection, 8 types | — | Results not read |

- **Length and position bias in judges.** With uncontrolled length, the longer summary won 74% of decided pairs; at a fixed 10% length, 57%. Position then took over: forced-choice verdicts flipped on up to 53% of order-swapped pairs, and an "Equal" option with reflection cut order disagreement by 44–65% ([arXiv 2611.37292](https://arxiv.org/abs/2611.37292); news, 10% summaries).
- **Few-shot examples help most.** Giving the judge human-annotated summaries of the same source raised o3-mini-high from 68.8 to 84.0 balanced accuracy on FaithBench ([FaithJudge, EMNLP 2025 Industry](https://aclanthology.org/2025.emnlp-industry.54)).
- **Agreement ceilings.** Judge-human Pearson correlation was 0.46 for faithfulness and 0.59 for completeness on GovReport-length reports, and 0.38 for faithfulness on long fiction ([UniSumEval](https://aclanthology.org/2024.findings-emnlp.227)). Human α on long professional domains was 0.42–0.65. Judge-human agreement of about 0.6–0.7 is therefore close to the ceiling to expect on long inputs.
- **Expert disagreement with LLM evaluation.** On Supreme Court opinions, LLM-based evaluation was no more correlated with experts than ROUGE-type metrics ([CaseSumm](https://arxiv.org/abs/2501.00097)). Human references still beat LLM summaries on informativeness and faithfulness ([Summarization Is Not Dead Yet, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.402), abstract).
- **Report length and refusals beside grounding.** Vectara reports answer rate and mean length beside hallucination rate, and FACTS scores evasive answers as inaccurate. A short or partial summary can otherwise look well grounded.

No benchmark with a 25–50% output ratio was found.

## This pipeline against the landscape

### What it already does well

| Practice | Evidence | Code |
|---|---|---|
| Keeps abstractive child summaries and attaches source passages at every merge; children are marked provisional, the source authoritative | CAHM's Support mode beat Replace on coverage and plain merging on faithfulness | `summarizer/grounding.py:183`, `summarizer/merge.py:36` |
| Attaches contradiction and qualification evidence first | Conditions, scope and thresholds are a documented error class ([DetailDPO](https://arxiv.org/abs/2604.23113)) | `summarizer/grounding.py:66` |
| Starts segments at headings; section mode keeps merges inside sections; groups are balanced so the end is not compressed less than the start | Hierarchical processing helps sectioned text (Ravaut et al.); discourse-aware chunking helps verification (StructScore); end-of-book bias (FABLES) | `summarizer/segmentation.py:640`, `summarizer/sections.py:182`, `summarizer/hierarchy.py:264` |
| Verifies clause anchors plus the whole sentence; a sentence publishes only if every claim is supported; conflicting evidence becomes "insufficient"; "contradicted" requires complete retrieval | MiniCheck and Decomposition Dilemmas on decomposition; DnDScore on context; HalluTree on aggregation | `summarizer/verification.py:1551`, `:2145`, `:2653` |
| Keeps segment ids out of prose and renders citations from validated provenance, not from the writer | Prompted in-text citing lowered correctness (LongCite); model-written citations were CAHM's weakest selection method | `summarizer/audit.py` (`render_citations`) |
| The verifier sees only the claim and its evidence, in fresh requests | CoVe's factored variant; Cross-Context Review | `summarizer/verification.py:1595` |
| Checks every quote in code, with normalization for whitespace, quote marks, dashes, PDF ligatures and line-end hyphens | Models fabricate quotes; no published normalization handles PDF artefacts | `summarizer/verification.py:2293` |
| One bounded rewrite, then the whole draft is verified again; contradictions never inherit earlier support | Extra rounds add noise ([arXiv 2603.16244](https://arxiv.org/abs/2603.16244)); re-verify rewrites from scratch | `summarizer/verification.py:3694`, `:3477` |
| Has a `not_meaningfully_verifiable` verdict | Claimify selection; VeriScore; Gray Zone | `summarizer/finalization.py:170` |
| Guards numbers and names; gives rounded numbers one reassessment | Detail errors (DetailDPO) | `summarizer/verification.py:1252` |
| Grammar-constrained local decoding with enumerated segment ids and quote candidates | The grammar is not the main cost of structured output (JSONSchemaBench, Format Tax) | `summarizer/providers/local_schema.py:18`, `summarizer/summaries.py:265` |
| Per-claim audit with source offsets | Traceable verdicts (GauntletScore); free-text judge rationales are unreliable ([arXiv 2602.07996](https://arxiv.org/abs/2602.07996)) | `summarizer/audit.py` |
| Sets `num_ctx` on every Ollama request and counts tokens exactly or with an upper bound | Ollama's default context can be 4K and its truncation is quiet | `summarizer/providers/ollama.py:120`, `summarizer/tokenization.py:236` |
| Benchmark scores coverage and grounding separately against frozen, source-derived key points, with two judges and hand labels | SummHay, FineSurE, HAMLET and Semantic Scaffold make the same choices; MSumBench measured self-evaluation bias | `experiments/benchmark/` |

### Gap analysis

Each gap gives the external evidence, what the code does now, the proposed change, the expected effect and cost, and a confidence level. Changes are marked **adopt now** (low risk, no change to published text or no extra model calls) or **test first** (run on `experiments/benchmark/` before adopting; experiments are in the next section). Cost estimates for a local ~31B model assume a 32,768-token window.

#### G1. Nothing checks coverage or omission

- **Evidence.** Omission outweighed hallucination for 12 frontier models on legal cases over 100K tokens ([Gavel](https://aclanthology.org/2026.emnlp-main.676), abstract). 33.3–65.4% of book summaries missed key events ([FABLES](https://arxiv.org/abs/2404.01261)). Finding omissions without a list is unreliable ([AbsenceBench](https://arxiv.org/abs/2506.11440)). Clinical omission detectors work from a source-side list ([OmitEHR](https://arxiv.org/abs/2611.19343)). PIC's claim-list-to-prose design is the closest published recipe for full coverage ([PIC](https://arxiv.org/abs/2506.06589)).
- **Now.** The pipeline has no recall check; verification measures precision only. Coverage is measured only offline in `experiments/benchmark/score.py`. Leaf records already hold typed content units (`fact`, `claim`, `definition`, `procedure`, `example`, `other`) with validated evidence (`summarizer/summaries.py:109`). A verified content-unit fallback exists but nothing in the pipeline calls it (`summarizer/finalization.py:845`). A verified subset that ends below the length band is accepted with no refill.
- **Change.** *Test first (E1):* treat leaf content units as the source-side checklist and classify each against the published text, reusing the existing classification machinery with roles reversed: the content unit is the claim, and published sentences retrieved for it are the evidence. Record covered, partly covered and missing units per section in the audit. Once its signal tracks the judged key-point coverage, use missing `definition`, `procedure`, `example` and qualified units to drive one bounded insertion pass per section, with inserted sentences verified like any others.
- **Effect and cost.** Omissions become visible. The diagnostic adds about one classification pass, batched like verification; both scale with source length, so expect a comparable number of requests. Each request carries a few short units plus retrieved summary sentences and fits the existing 8,192-token request cap (`summarizer/verification.py:80`). Insertion adds one request per affected section plus verification of new sentences.
- **Confidence.** High that the gap matters. Medium that leaf units make a good checklist, since they are model-extracted. Low that automatic insertion helps without costing grounding.

#### G2. Verification is off by default in the CLI

- **Evidence.** Rewrite steps lower faithfulness unless checked: iterative refinement cut zero-shot AlignScore from 72.18 to 60.13 with GPT-4.1 ([arXiv 2512.03503](https://arxiv.org/abs/2512.03503)). FACTS and Vectara treat any ungrounded claim as a failure.
- **Now.** `VerificationConfig.enabled = False` (`summarizer/verification.py:78`), and the CLI keeps that default. The web app already verifies by default (`RunConfig.verify = True`, `summarizer_web/models/api.py:105`). Without `--verify`, the published text is the editorial rewrite, which never sees the source (see G8). Leaf and merge quotes are still validated in code, so the intermediate records carry checked quotes, but nothing checks the final prose.
- **Change.** *Test first (E2):* compare runs with and without `--verify` at 25% and 50% targets. If grounding rises and must-point coverage falls by no more than the seed-to-seed spread, make verification the default in the CLI and library, as the web app already does, and keep an opt-out. Pair it with the preservation telemetry in G6 so the coverage cost stays visible.
- **Effect and cost.** Every published sentence becomes verifier-supported. Verification adds decomposition, classification, escalation and up to one repair pass with re-verification. The audit's usage block gives the exact request and token counts per run, and the benchmark reports them.
- **Confidence.** Medium-high. The direction is clear, but the history of false removals (issues #148, #185, #219) and of short outputs from small models (#211) shows the coverage cost is real.

#### G3. The generator checks itself

- **Evidence.** Self-correction blind spots ([Self-Correction Bench](https://arxiv.org/abs/2507.02778)); harmful self-preference concentrated where the generator erred, reduced by reasoning before the verdict ([arXiv 2504.03846](https://arxiv.org/abs/2504.03846)); one null result for self-judging of 10% news summaries ([arXiv 2611.37292](https://arxiv.org/abs/2611.37292)). The null result used short news summaries scored against a panel. The self-preference risk sits on items the generator got wrong, and long sources produce more of the inferential claims that models get wrong (FABLES), so the risk is the one that applies here; this is an inference, not a measurement. Two-reader agreement before a contradiction counts ([GauntletScore](https://arxiv.org/abs/2611.22027)). Answer-before-reason key order disables reasoning ([Tam et al.](https://arxiv.org/abs/2408.02442)).
- **Now.** The verifier uses the generator's provider, model and token counter (`summarizer/pipeline.py:733`). A separate runtime can be injected through `PipelineConfig.verification_runtime` (`summarizer/pipeline.py:90`), but the CLI and web app expose no option. The verifier already works in fresh requests that see only claims and evidence (`summarizer/verification.py:1595`). Its answer schema puts `verdict` before `evidence` and has no reasoning field (`summarizer/verification.py:1496`), and thinking is disabled for local providers (`summarizer/providers/ollama.py:114`).
- **Change.** *Adopt now:* expose the verifier runtime as CLI and web options (provider, model, host), recorded in the audit as it already is per assessment. *Test first (E2):* a different-family verifier; evidence-before-verdict field order; and, for the verifier only, a short reasoning field or thinking enabled.
- **Effect and cost.** The CLI option costs nothing. A second ~30B local model cannot sit beside a ~31B generator on one consumer GPU, so it means model swaps between phases (reload latency per swap) or a second machine. Field order and a reasoning field add output tokens per claim, not requests.
- **Confidence.** Medium. The evidence of self-bias is general, not measured for summary verification against long sources, and one study found none.

#### G4. No specialised checker, and licences limit the choice

- **Evidence.** See [the checker table](#specialised-checkers-2026-leaders-cluster-near-79-on-short-source-benchmarks). A 0.8B checker matches a 72B general model on LLM-AggreFact. All leaderboard sources are short, the best detector reaches only 62% on hard summaries ([FaithBench](https://aclanthology.org/2025.naacl-short.38)), and no checker has been validated on 10k+ word sources.
- **Now.** None. The second check after a "supported" verdict is deterministic lexical overlap (`summarizer/verification.py:894`).
- **Change.** *Test first (E3):* use a permissive checker as a second reader only at decision points: before deleting an "insufficient" sentence, and when a "supported" verdict fails the lexical floor. Candidates by licence: MiniCheck-Flan-T5-L (MIT weights, 0.8B), HHEM-2.1-open (Apache-2.0, 0.1B, CPU), Granite Guardian 3.3 (Apache-2.0, 8B), Decido-1 (Apache-2.0, CPU-capable, Gemma 4 base), Clef-Flash (Apache-2.0, 9B). Bespoke-MiniCheck-7B, Lynx and HallOumi are CC BY-NC and unsuitable for unrestricted use. FactCG's licence is **UNCONFIRMED**.
- **Effect and cost.** Fewer false deletions and a cross-family check on contradictions. The 0.1–0.8B checkers run on CPU with no extra LLM calls (HHEM: about 1.5 s per 2k-token input, vendor-reported), but they add a PyTorch and transformers dependency. Their calibration on this project's text is unknown.
- **Confidence.** Medium-low.

#### G5. Evidence retrieval is lexical and narrow

- **Evidence.** Narrow evidence fails on inferential claims ([FABLES](https://arxiv.org/abs/2404.01261), table above). Wider retrieval windows helped most long-document metrics ([Stress Testing](https://aclanthology.org/2026.acl-long.1472)). Paragraph-level evidence gave better attribution than sentence-level ([arXiv 2604.01432](https://arxiv.org/abs/2604.01432)).
- **Now.** `select_claim_evidence` (`summarizer/verification.py:1301`, method `lexical-overlap-required/3`) ranks the root's provenance passages by required literals (names, numbers), then by shared lowercase words without stemming, and packs whole passages up to `evidence_tokens = 4096` (`summarizer/verification.py:79`). Escalation to omitted passages happens only when a required passage was left out or a contradiction was found with passages omitted. A supported sentence is downgraded when its quotes and cited source sentences share too few content words (`summarizer/verification.py:894`, `:1054`). Several false-removal fixes trace to this narrowness (#148, #185, #219).
- **Change.** *Test first (E3):* (a) stem terms when ranking, as the overlap floor already does; (b) escalate "insufficient" verdicts over omitted passages too, not only required or contradicted ones; (c) rank first the passages behind the root content units that the sentence restates; (d) raise `evidence_tokens` toward the request cap. Embedding retrieval is a later option because it adds a dependency.
- **In progress.** Open pull request #242 (issue #239) implements (b) as one bounded second look over omitted passages, and ranks passages by overlap with the whole sentence, a form of (c). Its own measurement supports this gap: on four private benchmark chapters, 24 of 27 sentences removed as insufficiently supported lacked their best-matching segment in evidence. A live rerun is still needed to measure the effect on verdicts.
- **Effect and cost.** Fewer false "insufficient" verdicts. (a) and (c) are free; (b) adds escalation requests only for flagged sentences; (d) makes each request longer and slower.
- **Confidence.** Medium.

#### G6. Deletion is the last repair, and nothing measures what it removes

- **Evidence.** Repairs need a preservation measure as well as attribution ([RARR](https://arxiv.org/abs/2210.08726)). Verification-driven revision cut facts by 26% ([CoVe](https://aclanthology.org/2024.findings-acl.212)). Conservative designs touch a summary only on a high contradiction score agreed by two models ([MECV](https://arxiv.org/abs/2608.05302)). Verifier-only rewards favour shorter, vaguer summaries ([VERI-DPO](https://arxiv.org/abs/2603.10494)).
- **Now.** `_verify_and_repair` (`summarizer/verification.py:3694`) repairs contradicted spans and rewrites insufficient ones once from their own evidence (`summarizer/verification.py:1748`), then verifies again. Whatever still fails is removed when the verified subset is published (`summarizer/finalization.py:1622`). A following sentence that opens with a referring word is removed as an orphan (`summarizer/verification.py:1011`). The audit lists removed sentences, but not the share of the draft they represent.
- **Change.** *Adopt now:* add preservation telemetry to the audit (draft words, published words, and removed sentences and words by reason) and report coverage of the pre-verification draft beside the published text in the benchmark. Decide whether to wire up or remove the unreachable content-unit fallback (`summarizer/finalization.py:845`). *Test first (E3):* before removing an "insufficient" sentence, rewrite it once more with widened evidence (G5), and delete only when a second reader (G4) agrees; rewrite orphans to name their antecedent instead of removing them. Every published sentence still needs a supported verdict.
- **Effect and cost.** Telemetry is free. The test arms add requests only for flagged sentences.
- **Confidence.** High for telemetry. Medium for the repair changes.

#### G7. Length is a word count, and long targets have no route of their own

- **Evidence.** Models fail to write much beyond 2,000 words in one request unless the output is planned in parts with word budgets ([LongWriter](https://arxiv.org/abs/2408.07055); [LongProc](https://arxiv.org/abs/2501.05414)). Errors concentrate late in long outputs ([Hallucinate at the Last](https://arxiv.org/abs/2505.15291)). Entity Blackboard scales its word limit with the number of chunks ([Entity Blackboard](https://aclanthology.org/2026.findings-emnlp.384)). LCFO grades summaries by ratio ([October note](2026-10-19-human-summary-baselines.md)).
- **Now.**
  - **Target.** The target is `--target-words` (default 300, `summarizer/cli.py:115`; web 25–5,000, `summarizer_web/models/api.py:103`). No ratio parameter exists; the benchmark converts its ratio to words.
  - **Merges.** Merges are capped at 0.25 words per output token (`summarizer/merge.py:51`), so at the default 4,096-token allowance a merge is asked for at most 1,024 words. Leaves and merges never see the target.
  - **Under-floor path.** When the root falls below 90% of the target, the pipeline compresses the concatenated source cores toward the target (`summarizer/finalization.py:770`) in passes. Each pass shortens one 1,000-character chunk per request to 70% of its words (`summarizer/compression.py:43-44`). A default run with a 25% target on a 20,000-word source (5,000 words) therefore takes this path, unless `--max-output-tokens` is raised far enough for merges to approach the target.
  - **Editorial budget.** The editorial needs 3 × target + 1,024 output tokens (`summarizer/budget.py:451`), so at 32,768 tokens one editorial cannot serve targets much above 10,000 words even with no input. The chapter-comparison study recorded a budget error before any call for a 13,286-word target.
  - **Section mode.** `--preserve-sections` writes per-section editorials with per-section targets (`summarizer/finalization.py:2251`), but needs an outline, and the private chapters have none.
- **Change.** *Adopt now:* accept `--target-ratio` in the CLI and web app, resolved against the canonical source's word count, with both values recorded. *Test first (E4):* a long-target route that writes per part: per section when an outline exists, otherwise per top-level merge group. Each part gets a word budget from the ratio and its share of the source, as section mode already computes, and merge word limits come from the ratio, capped by the output allowance. Compare it with the current whole-source compression.
- **Effect and cost.** Within-band length at 25–50% and no budget errors at 32K. The current under-floor path makes about 120 one-chunk requests per pass for a 20,000-word source (assuming about six characters per word); a 50% target takes two passes and a 25% target four. A per-part route needs one editorial request per part plus verification, which is likely fewer requests (estimate).
- **Confidence.** High for the ratio option. Medium for the route.

#### G8. The editorial pass sees no source text

- **Evidence.** Prompted rewriting lowered AlignScore by about 12 points zero-shot, while with two examples in the prompt the gap mostly closed ([arXiv 2512.03503](https://arxiv.org/abs/2512.03503)). The editorial prompt is zero-shot, so the zero-shot result is the one that applies. Attached source passages helped merges ([CAHM](https://aclanthology.org/2025.findings-acl.289)). Writing from selected highlights raised SummaC for 8B models on GovReport but not FactScore for Qwen3-32B ([HiGen](https://arxiv.org/abs/2512.17179)).
- **Now.** The editorial gets the root record (summary and content units, identifiers removed), not source text (`summarizer/editorial.py:69`, `:360`). Its prompt forbids new facts. Verification, when on, checks the result.
- **Change.** *Test first (E5):* four arms. (a) Current. (b) No editorial: publish the length-prepared root summary. (c) Editorial plus highlights: content-unit quotes expanded to whole source sentences (the code can already find cited source sentences, `summarizer/verification.py:1054`), packed into the input budget. This is HiGen's design using the leaf's own extraction. (d) In section mode, the section's source passages attached (CAHM Support).
- **Effect and cost.** Fewer removals after verification if (c) or (d) works. (c) adds input tokens, not calls. At 32K, input room shrinks as the target grows (G7), so (c) and (d) suit per-section editorials, not a single long one.
- **Confidence.** Medium that (b) or (c) reduces removals. Low on the readability trade-off.

#### G9. Routing is tuned for short windows, not for long-context local models

- **Evidence.** The 31B Gemma 4 has a 256K window and vendor-reported RULER 96.4 at 128K ([Gemma 4 report](https://arxiv.org/abs/2607.02770)). Qwen3.6-27B has 262,144 native context ([model card](https://huggingface.co/Qwen/Qwen3.6-27B)). The only independent semantic test for the Gemma family is Gemma 3 27B at 9.5 on NoLiMa at 32K ([NoLiMa](https://github.com/adobe-research/NoLiMa)). The head-to-head studies conflict ([table above](#the-head-to-head-evidence-conflicts-the-long-output-side-is-closer-to-this-project)); FABLES' most faithful system used very large chunks, confounded with the model. CoDaR routes on context dependency ([CoDaR](https://aclanthology.org/2026.findings-acl.2097)).
- **Now.** `_decide` (`summarizer/budget.py:637`) chooses direct only when the document fits within both the input capacity and 0.8 × the output allowance. At the default 4,096 tokens that is about 3,276 tokens, so every 10k+ word source goes hierarchical with leaves of about the same size (`summarizer/pipeline.py:236`, `summarizer/budget.py:470`). Ollama runs at min(model maximum, 32,768) unless told otherwise (`summarizer/providers/ollama.py:91`). A comment in `config.py` calls the window-only rule "a quality question this project has not answered".
- **Change.** *Test first (E6):* a leaf-size sweep. At 32,768 tokens, the code's own budget rules allow leaves of only about 5,000–5,500 tokens (an estimate from the quarter-of-capacity and 0.8-of-output rules), so compare the default with that maximum. On hardware that allows 64K–128K, add larger leaves and direct mode for documents that fit. Score coverage and grounding by source position, especially the middle.
- **Effect and cost.** Larger leaves mean fewer merge levels and fewer requests, but extraction answers grow with the source (measured at up to 0.88 output tokens per source token), and long contexts cost KV memory. Use q8_0 or f16 KV, not q4_0.
- **Confidence.** Low. The evidence conflicts and nothing tests this regime.

#### G10. Ollama truncation would be silent

- **Evidence.** Ollama's default context can be 4K, and on overflow its server drops whole messages from the front and logs at debug level ([server/prompt.go](https://github.com/ollama/ollama/blob/main/server/prompt.go)). Truncation inside one message is community-reported. llama.cpp's server errors instead ([README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)). The docs warn of q4_0 KV loss at long contexts ([Ollama context length](https://docs.ollama.com/context-length)).
- **Now.** The adapter sets `num_ctx` on every request (`summarizer/providers/ollama.py:120`) and budgets with exact or upper-bound counts, so overflow should not happen. With only a system message and one user message, front-dropping would remove nothing. The adapter records `prompt_eval_count` (`summarizer/providers/ollama.py:197`) but never compares it with the counted input.
- **Change.** *Adopt now:* when the counter is exact, fail the request with a classified error if `prompt_eval_count` falls short of the counted input by more than a small tolerance. First check on the installed Ollama version whether prompt caching lowers the reported count (**UNCONFIRMED**). Document the KV settings (f16 or q8_0 with Flash Attention; avoid q4_0 for long inputs) and that `OLLAMA_NUM_PARALLEL` multiplies context memory under `--max-concurrency`.
- **Effect and cost.** A silent failure becomes a visible one, at no extra calls.
- **Confidence.** High as insurance. Medium on the caching detail.

#### G11. JSON intermediates and field order are untested for summaries

- **Evidence.** Format requests cost quality on reasoning and writing, and a free-then-reformat second turn recovers most of it ([Tam et al.](https://arxiv.org/abs/2408.02442); [The Format Tax](https://arxiv.org/abs/2604.03616)). Grammar-constrained decoding itself can help ([JSONSchemaBench](https://arxiv.org/abs/2501.10868)). JSON memory helped incremental summaries with Gemini ([arXiv 2407.15021](https://arxiv.org/abs/2407.15021)). Nothing tests hierarchical summary records.
- **Now.** Leaves and merges answer in strict JSON with `summary` before `content_units` (`summarizer/summaries.py:155`). Local providers add a grammar with enumerated segment ids and a small set of legal quotes per segment (`summarizer/providers/local_schema.py:18`, `summarizer/summaries.py:265`).
- **Change.** *Test first (E7, low priority):* (a) `content_units` before `summary`, so the model extracts before it writes, as HiGen's ordering does; (b) quote enumeration off, with quotes validated after decoding, as hosted providers already work; (c) a two-turn leaf (free notes, then JSON), which doubles leaf calls.
- **Effect and cost.** (a) and (b) are free; (c) doubles leaf requests.
- **Confidence.** Low. The evidence comes from reasoning and writing tasks, not summarization.

### Low-risk changes to adopt now

In priority order:

1. **Preservation telemetry** (G6): draft and published words, and removed sentences and words by reason, in the audit.
2. **Benchmark additions** (G1, G6, G7):
   - scores by position in fifths of the summary, and key points by position in the source;
   - coverage of the pre-verification draft beside the published text;
   - published/target word ratio beside grounding, as Vectara and FACTS do;
   - runs at `--target-ratio 0.25` and `0.5`;
   - at least two CC BY 4.0 GovReport reports over 10,000 words, with frozen checklists. The public set now runs 3,669–6,579 words.
3. **`--target-ratio`** in the CLI and web app (G7).
4. **Verifier runtime options** in the CLI and web app (G3).
5. **Ollama `prompt_eval_count` guard** and KV-cache documentation (G10).
6. **Track the `not_meaningfully_verifiable` share** per summary and warn when it is high, so claims cannot drift into the exemption (G2, G3). Gray Zone found about 9% of summary sentences need outside knowledge.

### Changes to test first: experiments on the benchmark harness

**Common protocol.**
- **Corpus.** The benchmark root with the three public GAO reports, the private chapters, and the added long GovReport documents.
- **Targets.** 25% and 50%.
- **Generator.** The project's local model at 32,768 tokens with a fixed server seed, over three seeds (the chapter study used 101, 202 and 303).
- **Judges.** The benchmark's two judges, with the local judge from a different family than the generator, plus the hand-label sample.
- **Reported.** Weighted coverage and `must_full`; grounding and unsupported count, both by position fifth; published/target words; share of the draft removed by verification; requests, tokens and wall time.
- **Decision rule.** Adopt an arm when its gain on the target metric exceeds the spread across seeds and the other axis does not fall by more than that spread.

With a handful of documents, treat results as directional.

| ID | Question | Arms | Adopt if |
|---|---|---|---|
| E1 | Does a content-unit coverage check find real omissions? | Diagnostic only, compared against judged key-point coverage; then diagnostic plus one insertion pass per section | The diagnostic ranks summaries as the judges do, and insertion raises must-point coverage without lowering grounding |
| E2 | Should verification be on by default, and by whom? | No `--verify`; `--verify` with the same model; with a different-family local verifier; with evidence-before-verdict order and a reasoning field | Grounding rises with coverage held; the independent verifier removes fewer sentences that both judges mark supported |
| E3 | Can deletions be made safer? | Current; stemmed ranking plus escalation for "insufficient"; plus a second rewrite with widened evidence; plus a permissive checker that must agree before deletion; orphan rewrite instead of removal | Fewer judged-supported sentences removed, with grounding held |
| E4 | What route should long targets take? | Current (whole-source compression under the floor); section or per-part editorials with ratio budgets; ratio-derived merge word limits | Length within the ±10% band, coverage even across source fifths, fewer requests, no budget errors |
| E5 | Should the editor see the source? | Editorial as now; no editorial; editorial plus highlighted source sentences; section editorial plus section passages | Fewer sentences removed in verification and coverage held, with readability judged no worse |
| E6 | Do larger leaves or direct mode help long-context local models? | Default leaves; about 5,000-token leaves at 32K; 16K-token leaves and direct mode at 64K–128K where hardware allows | Better coverage of middle fifths with grounding held, at acceptable cost |
| E7 | Does JSON field order matter? | `summary` first (now); `content_units` first; quote enumeration off | More leaf units and higher coverage with no loss of grounding or rise in re-asks |

Run E1–E3 first: they decide whether verification becomes the default and what it may delete. E4 and E5 interact, since per-section editorials make source highlights affordable, so run them together.

## Staying current

- **Leaderboards.**
  - [LLM-AggreFact](https://llm-aggrefact.github.io/): it shows no update date; watch the CNN column, not the mean.
  - The [Vectara leaderboard](https://github.com/vectara/hallucination-leaderboard), which is dated.
  - The FaithJudge leaderboard in its [repo](https://github.com/vectara/FaithJudge).
  - [NoLiMa](https://github.com/adobe-research/NoLiMa) and [RULER](https://github.com/NVIDIA/RULER) READMEs: watch for Gemma 4 and Qwen3.6 rows.
  - FACTS and LongBench v2 render with JavaScript, so track new versions of the [FACTS paper](https://arxiv.org/abs/2512.10791) instead.
- **Benchmarks.** HAMLET, LongNovel, Gavel, SummHay, UniSumEval, MSumBench and Semantic Scaffold, for any that add long non-fiction inputs or ratio-controlled outputs.
- **Citing-paper queries.**
  - Use OpenAlex, e.g. `https://api.openalex.org/works?filter=cites:W4412888631&sort=publication_date:desc`, for CAHM (W4412888631), BooookScore (W4387323904) and FineSurE (W4402667059).
  - Look up the work IDs of FABLES, Hallucinate at the Last, Wan et al. and MiniCheck, and add them.
  - On arXiv, search titles and abstracts for "long document" with "summarization", and for "faithfulness" with "omission" or "coverage".
- **Repos and cards.**
  - Checkers: MiniCheck and LettuceDetect on PyPI; the HHEM, Decido-1 and Clef model cards.
  - Methods: CAHM, Entity Blackboard, LongCite, sui-1, PIC-LM.
  - Runtimes: Ollama's [context-length page](https://docs.ollama.com/context-length) and `server/prompt.go`; llama.cpp's server README.
  - Local models: the Gemma and Qwen model cards.
- **Cadence.**
  - A light pass each quarter: leaderboards, citing-paper lists, model cards.
  - A full re-survey every six months, next around June 2027.
  - Re-run E2 and E6 whenever the project adopts a new local model family.

## What this survey could not check

- **GitHub.** Repository pages and the GitHub API were blocked by access policy for most third-party repositories. Commit dates, release lists and some licence files could not be read. Licences come from raw LICENSE files, model cards and package registries, and are marked **UNCONFIRMED** where no file was found.
- **JavaScript-rendered pages.** The Kaggle FACTS leaderboard and the LongBench v2 leaderboard could not be read, so their current figures are missing. Aggregator pages for Fiction.LiveBench give no snapshot date.
- **Gated pages.** Llama 4 model cards (HTTP 401), the HHEM-2.1-Open gated page, and the gated Decider repository.
- **Abstract-only sources.** Gavel, LongNovel, the omission detectors (OmitEHR, CARE, COVERAGE-TRACE) and "Summarization Is Not Dead Yet".
- **Discovery.** Searches were keyword-based and citation lists were not reviewed exhaustively.
- **No experiments.** None were run for this note, and no model requests were made.

## Unconfirmed

- Current FACTS Grounding v2 and LongBench v2 leaderboard figures; only the December 2025 FACTS paper table was read.
- Independent (non-vendor) long-context or summarization-faithfulness measurements for Gemma 4, Qwen3.5 and later, and gpt-oss.
- Ollama truncation inside a single oversized message in current versions, and whether prompt caching lowers `prompt_eval_count`.
- Quantized long-context results for Gemma 4; a community blog claiming q4_0 KV matched bf16 for Qwen3.6-27B returned HTTP 404.
- Licences:
  - FactCG-DeBERTa-L;
  - Chain of Agents code (no official repo found);
  - SUMMQ (no LICENSE file);
  - the Entity Blackboard repo;
  - LongCite and CANOE weights (no licence field; presumably base-model terms);
  - context-aware decoding reference code;
  - Kotaemon;
  - DeepEval's repo file;
  - UniSumEval, MSumBench, HAMLET and EVA-Score data.
- Technical reports for the Nimble, Jev, d1-ultra and Decido-1 Grounding leaderboard entries; GauntletScore's readers and Sovereign's base models.
- Vendor claims not independently checked:
  - IBM's "top 3 on LLM-AggreFact" claim for Granite Guardian;
  - Patronus' Lynx v2.0 claims;
  - HallOumi's 77.2 macro-F1;
  - Drex's long-document accuracy;
  - Decido-1's latency;
  - HHEM's CPU speed;
  - sui-1's judge scores.
- Gavel's figures beyond its abstract; LongNovel's scores; the datasets and numbers of "Summarization Is Not Dead Yet".
- The full HM-SR ("Agent-as-Judge for Factual Summarization of Long Narratives") paper; AdaCAD; the QA-blueprint factuality claim.
- Released weights or code for SCRPO, TrueBrief, DetailDPO and VERI-DPO.
- Commit dates for RAPTOR, LLM×MapReduce, LongCite, CAHM, Open Notebook and most small repos.
- Whether CAHM's Support gains replicate on textbook or self-help text, at 25–50% compression, or with a ~30B model at 32K.
- Any study of summarization at 25–50% of a 10k–100k-word source, of rewrite versus delete in long summaries, or of PDF artefacts as a cause of false "unsupported" verdicts. None was found.

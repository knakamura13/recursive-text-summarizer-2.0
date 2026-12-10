# Generation-time techniques for faithful and complete long-document summaries (2024 to Dec 2026)

Method caveat: arxiv.org and aclanthology.org were not resolvable from the research sandbox (fetch failed with ENOTFOUND), so only github.com (LongCite) and platform.claude.com (Citations docs) were read in full. Every other claim below is from search-result excerpts of the cited URLs, not full-text reads. Numbers are therefore sparse and anything not seen in an excerpt is marked **UNCONFIRMED**. A follow-up pass with arxiv.org and aclanthology.org allowed should read the primary papers named here.

## 1. Attribution and citation-constrained generation

### Takeaway
Citation-trained models and provider citation APIs deliver sentence-level, span-grounded output cheaply, and the Anthropic API makes this a flag; but evidence that citing improves summary faithfulness (as opposed to citation auditability) is thin. LongCite is the main open-weight option, and it is 8-9B, not a 31B-class model.

### Cited Findings
- ALCE (foundational, EMNLP 2023, Gao, Yen, Yu, Chen): prompting-only benchmark for generating text with citations; on ELI5 even the best models lack full citation support about half the time. Code at princeton-nlp/ALCE (license not checked, **UNCONFIRMED**). — [arXiv 2305.14627](https://arxiv.org/abs/2305.14627v2); [GitHub mirror](https://github.com/fallcat/ALCE)
- LongCite (Tsinghua/Zhipu; arXiv 2409.02897; ACL Findings 2025): CoF ("Coarse to Fine") pipeline builds LongCite-45k (about 44.6k instances, contexts to 128k tokens) with sentence-level citations; fine-tuned GLM-4-9B and Llama-3.1-8B (LongCite-9B/8B, 128k context). Authors report citation quality surpassing GPT-4o on their LongBench-Cite and that citation-format training improved answer correctness over standard long-context SFT (authors' own claims; exact numbers not retrieved, **UNCONFIRMED**). Single-pass, so no extra calls. — [arXiv 2409.02897](https://arxiv.org/html/2409.02897v3); [ACL Findings 2025](https://aclanthology.org/2025.findings-acl.264)
- LongCite code/models: Apache-2.0 license; run via transformers>=4.43 (`query_longcite`, max_input_length 128000, max_new_tokens 1024) or vLLM; output includes `statements_with_citations`. It is a QA model, not a summarizer, so use for summaries is by prompting a summary-style query. No GGUF/Ollama build verified (**UNCONFIRMED**). — [GitHub THUDM/LongCite](https://github.com/THUDM/LongCite)
- Anthropic Citations API (stable): plain text is chunked into sentences, the minimum citation granularity; Claude may cite one sentence or chain several. PDFs return page locations; custom-content documents are not further chunked (you control granularity). — [Anthropic docs](https://platform.claude.com/docs/en/build-with-claude/citations)
- Citations cost: slight extra input tokens (system-prompt additions plus chunking); `cited_text` is not counted as output tokens (nor as input when passed back); works with prompt caching and batch. Anthropic states its own evals show it more reliably cites the most relevant quotes than prompt-based approaches (vendor claim, no numbers). — [Anthropic docs](https://platform.claude.com/docs/en/build-with-claude/citations)
- Important constraint: Citations and structured outputs (`output_config.format`) are incompatible; enabling both on a document block returns HTTP 400. Directly relevant to a JSON leaf-summary design. — [Anthropic docs](https://platform.claude.com/docs/en/build-with-claude/citations)
- Google: Gemini API Google Search grounding returns `groundingChunks` (web sources) and `groundingSupports` mapping text segments (startIndex/endIndex) to chunk indices. It grounds on web search, not on a user-supplied long document, so it is of limited relevance to summarizing a supplied text. Gemini 3 bills per search query. — [Gemini API docs](https://ai.google.dev/gemini-api/docs/generate-content/google-search); [Vertex GroundingMetadata](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/rest/v1/GroundingMetadata)
- Planning plus citations: "Learning to Plan and Generate Text with Citations" (arXiv 2404.03381, 2024) reports planning (QA blueprints) improves attribution on long-form QA and blueprint-model citations are more accurate than LLM pipelines without planning. Numbers not retrieved. — [arXiv 2404.03381](https://arxiv.org/html/2404.03381v3)
- Context-Aware Hierarchical Merging (Ou and Lapata, arXiv 2502.00977, 2025) compares extractive selection, retrieval and generation-with-citations as context augmentation for Llama-3.1 models; contextual augmentation beat zero-shot and plain hierarchical merging, and the authors note accurate citation generation is hard because it requires following complex instructions. Directly analogous to "attach original passages when merging". — [arXiv 2502.00977](https://arxiv.org/html/2502.00977v1)
- Extractive-abstractive spectrum (arXiv 2411.17375, late 2024) studies the verifiability trade-off between extractive and abstractive generations. Details **UNCONFIRMED**. — [arXiv 2411.17375](https://arxiv.org/pdf/2411.17375)
- "Understanding LLM Reasoning for Abstractive Summarization" (Yuan and Zhang, arXiv 2512.03503; ACL 2026 Findings) tests extract-then-abstract and cited-summarization among reasoning strategies across 8 datasets; reasoning strategies tend to raise fluency/reference scores while increasing hallucination, and LLM-judge faithfulness overstates versus human evaluation. Per-strategy numbers not retrieved. — [arXiv 2512.03503v2](https://arxiv.org/html/2512.03503v2); [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.859.pdf)

### Inferences
- For the consumer tool, the cheap equivalent of "citations" is already in the design (source passages attached, quote evidence). The Anthropic API route would conflict with JSON schema output; a provider-neutral approach is to ask for sentence IDs in the output and map to source spans yourself.
- Citation granularity: sentence is the common unit (LongCite, Anthropic). I found no controlled study showing sentence versus paragraph granularity changes summary faithfulness (gap).

### Gaps
- No primary-source evidence that forcing citations raises summary faithfulness (versus citation precision/recall). Not found.
- LongCite numerics, ALCE license, and 2512.03503 per-strategy results unread (sandbox blocked).
- No evidence on quote-first-then-paraphrase specifically for 25-50% length summaries; closest are 2512.17179 and 2512.03503 below.

## 2. Critique and refinement loops

### Takeaway
Evidence leans against unaided self-refinement for faithfulness: it often fails or over-corrects, and iterative refinement trades hallucination for fluency. Gains appear when feedback is external (retrieved evidence, verifier) or when critiques are distilled into training.

### Cited Findings
- Foundational: Self-Refine (2023), Chain of Density (arXiv 2309.04269, 2023; entropy-density densification at fixed length, tuned to human preference rather than faithfulness) and SummIt (arXiv 2305.14835, 2023). SummIt reports an over-correction issue: the model refines toward its own evaluation criteria. — [SummIt](https://ar5iv.labs.arxiv.org/html/2305.14835); [CoD described in](https://arxiv.org/pdf/2511.15719)
- 2512.03503: iterative refinement (IR) and self-consistency tend to improve fluency and reference-based metrics at the cost of more hallucination; found general quality-faithfulness trade-off. — [arXiv 2512.03503v2](https://arxiv.org/html/2512.03503v2)
- A 2025 multi-round chain-of-thought post-editing paper (arXiv 2501.11273) notes prior LLM post-editing relied on external modules (evidence retrieval) and that Self-Refine-style loops often produce erroneous self-feedback and fail to improve the original; a separate evaluation cited there reports a two-stage self-correction lowered faithfulness (0.64) and informativeness (0.69). Setting details **UNCONFIRMED** (from search excerpt). Note this overlaps with post-hoc correction, which is out of scope. — [arXiv 2501.11273](https://arxiv.org/html/2501.11273v1)
- SCRPO (ICML 2026, arXiv 2512.05387): model critiques and refines its own summaries to build preference pairs, then trains; reported to beat other self-supervised methods on faithfulness metrics on XSum, CNN/DM, SAMSum. Training-time, not inference. — [ICML 2026 page](https://icml.cc/virtual/2026/76986); [arXiv 2512.05387](https://arxiv.org/abs/2512.05387v2)
- Chain of Summaries (arXiv 2511.15719, Nov 2025): iterative questioning to condense documents, evaluated by downstream QA rather than faithfulness. — [arXiv 2511.15719](https://arxiv.org/html/2511.15719v2)
- Summarization is Not Dead Yet (arXiv 2606.08000, 2026) surfaced in search; content not read. **UNCONFIRMED**. — [arXiv 2606.08000](https://arxiv.org/pdf/2606.08000)

### Inferences
- A final editorial pass with the same model and no source access risks the failure modes cited (drift, invented connectives, compression). Keep it constrained: provide source evidence and forbid new claims, or run it before the sentence-level verification already in the pipeline. This is inference, not a measured result.
- A Chain-of-Density-style loop optimizes entity density, which conflicts with a 25-50% length target (lengths are far longer than CoD's regime). No evidence found that CoD helps at those lengths.

### Gaps
- No controlled study found of critique-then-revise on 25-50%-length summaries of 10k+ word documents.
- No direct measurement of Chain of Density faithfulness found.

## 3. Coverage and salience

### Takeaway
Plan-then-write helps faithfulness and attribution in several reports, and highlight/sentence-plan methods improve traceability, but a 2025 study finds planning has limits on long narrative text. I found no work targeting coverage of explanations, examples and practical guidance at 25-50% length.

### Cited Findings
- QA blueprints (Narayan et al., 2022/TACL 2023, foundational): blueprint models are more factual than non-planning models. — [TACL 2023.tacl-1.55](https://preview.aclanthology.org/fix_video/2023.tacl-1.55.pdf)
- Highlight-guided/Self-Planning for long-document long-form summarization (arXiv 2512.17179; IJCNLP-AACL 2025 short): the model first extracts salient sentences as a plan, then writes the summary in one inference call, to improve faithfulness and relevance. Quantitative results not retrieved. — [arXiv 2512.17179](https://arxiv.org/html/2512.17179v1); [ACL Anthology](https://aclanthology.org/2025.ijcnlp-short.27)
- Plan-guided summarization for narrative text (arXiv 2504.09071, 2025) reports limitations of planning-based approaches for complex long documents. — [arXiv 2504.09071](https://arxiv.org/html/2504.09071v2)
- An ACL 2026 long paper (2026.acl-long.189) builds discourse-structure planning blueprints, evaluated on QA and long-document summarization. Details **UNCONFIRMED**. — [ACL 2026](https://aclanthology.org/2026.acl-long.189.pdf)
- PIC (NeurIPS 2025, arXiv 2506.06589): grounds long-form generation (including summarization) in a given set of verifiable claims; full-PIC requires all claims be used, scored with F1; frontier LMs hallucinate in over 70% of outputs on PIC-Bench; 8B PIC-LM raises full-PIC F1 from 69.1% to 91.0%. This is effectively "claim list in, prose out" with coverage plus faithfulness, closest to a leaf-JSON to prose step. Weights/license **UNCONFIRMED**. — [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/115099); [arXiv 2506.06589](https://arxiv.org/pdf/2506.06589)

### Inferences
- The consumer's structured leaf summaries are already a content plan; PIC suggests instructing section prose to realize every claim in the list (full-coverage mode) and checking claim-by-claim coverage, rather than selecting a subset.
- To cover explanations/examples/practical guidance, plan units should be typed (concept, distinction, example, procedure). I found no paper validating typed plans; this is a design inference.

### Gaps
- No evidence found on omission detection during writing, or on coverage metrics for explanations/examples at long summary lengths.

## 4. Decoding-level methods

### Takeaway
CAD and successors are research-code-only, need a second no-context forward pass (roughly doubling compute, and the "context" here is 10k+ tokens), and I found no llama.cpp, Ollama or vLLM implementation. Effectively impractical for this tool; hosted APIs do not expose the needed full distributions.

### Cited Findings
- CAD (Shi et al., NAACL 2024; arXiv 2305.14739; foundational preprint 2023): contrasts output distributions with and without context; reported improvement of 21% ROUGE-L and 14.3% factuality metrics on summarization, no training needed. Reference code github.com/xhan77/context-aware-decoding (license not checked, **UNCONFIRMED**). — [arXiv 2305.14739](https://arxiv.org/pdf/2305.14739); [NAACL 2024 short.69](https://aclanthology.org/2024.naacl-short.69.pdf)
- Reproducibility study (Xu et al., revised Jan 2026, arXiv 2312.14335): CAD adds inference FLOPs; per step (2|y<t| + 2|x| + |c|)·C_forward versus (|y<t| + |x| + |c|)·C_forward for vanilla; roughly two forward passes. Code in HuggingFace. — [arXiv 2312.14335v3](https://arxiv.org/html/2312.14335v3)
- Successors: AdaCAD (Wang et al., 2025; per-step JSD-adaptive weight); CoCoA (arXiv 2508.17670, Aug 2025; entropy-gap and peakedness, evaluated on knowledge-conflict QA rather than summarization); DAGCD (arXiv 2501.01059; attention-guided, includes summarization); FECS (arXiv 2310.14981; contrastive search with context regularization on summarization/dialogue); CFB (ACL Findings 2026); No-Worse CAD (arXiv 2604.16686). Results not retrieved. — [CoCoA](https://arxiv.org/html/2508.17670v1); [DAGCD](https://arxiv.org/pdf/2501.01059); [FECS](https://arxiv.org/pdf/2310.14981); [CFB](https://aclanthology.org/2026.findings-acl.2121.pdf); [No-Worse CAD](https://arxiv.org/pdf/2604.16686)
- Search for llama.cpp/Ollama/vLLM implementations of CAD returned only papers; no engine support found. — [search results incl. CAD repo reference](https://arxiv.org/html/2312.14335v3)

### Inferences
- llama.cpp could in principle do it via two contexts and a custom sampler (logit access exists in-process), but I have no evidence anyone has shipped it. With 32k-token contexts the second pass would be context-free (short), so the extra cost is smaller than 2x for the long-context pass, which is an inference from the FLOPs formula, not a reported result. Hosted OpenAI-style APIs return only top-k logprobs, so CAD cannot be applied faithfully there (inference; not verified in docs).

### Gaps
- No verification of any engine support or of reproducibility-study conclusions on whether CAD actually helps modern instruction-tuned models (full text blocked).

## 5. Training-side methods (background)

### Takeaway
Preference optimization on faithfulness signals is active, mostly on small models; I could not verify released open weights for most.

### Cited Findings
- LongCite-9B/8B (above) are released and Apache-2.0. — [GitHub](https://github.com/THUDM/LongCite)
- PIC-LM 8B (NeurIPS 2025) trained for claim-grounded long-form generation. — [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/115099)
- TrueBrief (arXiv 2601.04212): injected-hallucination preference pairs for small language models. — [arXiv 2601.04212](https://arxiv.org/html/2601.04212v1)
- MPO (arXiv 2409.18618): self-generated preference data, reported to beat DPO/PPO on human-preference data (GPT-J, TL;DR). — [arXiv 2409.18618](https://arxiv.org/pdf/2409.18618v3)
- SCRPO (ICML 2026, above); DetailDPO (arXiv 2604.23113, long regulatory documents); VERI-DPO (arXiv 2603.10494, clinical); CANOE (arXiv 2505.16483, RL with rule-based rewards); perspective summarization DPO (arXiv 2506.15925). — [DetailDPO](https://arxiv.org/html/2604.23113v1); [VERI-DPO](https://arxiv.org/pdf/2603.10494); [CANOE](https://arxiv.org/pdf/2505.16483v3); [perspective](https://www.arxiv.org/pdf/2506.15925)

### Gaps
- No benchmark ranking of open-weight ~30B models by summary faithfulness was found; weight releases, licenses and metrics for all items except LongCite are **UNCONFIRMED**.

## 6. Structured outputs

### Takeaway
Format restriction can hurt content quality, mainly through the format-requesting prompt rather than token masking, with strict schemas worse; frontier closed models show little degradation. Splitting "write freely, then format" is the common mitigation.

### Cited Findings
- "Let Me Speak Freely?" (Tam et al., EMNLP 2024 Industry): JSON-mode degraded reasoning most, followed by format-restricting instructions; NL-to-Format and free text did better; looser schemas recovered some performance. Tasks were reasoning (GSM8K etc.), not summarization. — [arXiv 2408.02442](https://arxiv.org/abs/2408.02442v2); [ACL Anthology](https://aclanthology.org/2024.emnlp-industry.91)
- Schall and de Melo (RANLP 2025): instruction-tuned models often degrade on generation tasks under constrained decoding while classification is stable; log-prob analysis shows pushing toward lower-confidence structured alternatives. — [RANLP 2025](https://aclanthology.org/2025.ranlp-1.124)
- arXiv 2604.03616 (April 2026): JSON requirements substantially degrade reasoning and writing in open-weight models; most cost comes from the format-requesting prompt, not constrained-decoding sampling bias; few-shot and schema descriptions leave most degradation; extended thinking recovers most; recent closed-weight models near-zero degradation (excerpt only). — [arXiv 2604.03616](https://arxiv.org/pdf/2604.03616)
- JSONSchemaBench (Geng et al., 2025) benchmarks six constrained-decoding frameworks on about 10K schemas; argues constrained decoding in principle should not affect quality. — [arXiv 2501.10868](https://arxiv.org/html/2501.10868v3)
- Anthropic: Citations cannot be combined with structured outputs (see section 1). — [docs](https://platform.claude.com/docs/en/build-with-claude/citations)

### Inferences
- For a ~31B local model, free-text or lightly structured leaf summaries (e.g. markdown bullets with IDs, parsed afterward) may preserve more detail than strict schema decoding; allow a free-text field first in the schema. No study found testing this on summarization.

### Gaps
- No study isolating field order or JSON versus prose intermediate summaries for summarization quality or coverage.

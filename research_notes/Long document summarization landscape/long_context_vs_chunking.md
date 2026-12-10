# Long-context single-pass vs chunked/hierarchical summarization (2024 - Dec 2026)

Method note: arxiv.org, aclanthology.org and research.trychroma.com were NOT fetchable from this session (DNS blocked). Only the NoLiMa GitHub README was fetched in full. Everything else comes from web-search result summaries of the named primary sources (URLs given), so numbers other than the NoLiMa table are secondary-read and should be re-verified against the paper before publication. Anything not seen in any source is under Gaps.

## Effective vs advertised context (RULER, NoLiMa, HELMET, LongBench v2, Chroma, Fiction.LiveBench, NoCha, OneRuler)

### Takeaway
Measured reliable length is far below advertised length once literal matching is removed. NoLiMa (ICML 2025, peer-reviewed) shows open-weight models at ~27-70B with effective length of 1K-2K tokens; Gemma 3 27B falls to 9.5% at 32K. Retrieval-style benchmarks (RULER) are much more optimistic than semantic/reasoning ones. I could not obtain figures for HELMET, LongBench v2, NoCha, OneRuler, or any 2026 successor, nor any Gemma 4 / Qwen3.5+ / gpt-oss numbers.

### Cited Findings
- NoLiMa (Adobe Research, ICML 2025): needle questions share minimal lexical overlap with the needle; "effective length" = longest context keeping >=85% of the model's own short-context base score. 13 models claiming >=128K tested; GPT-4o falls from 99.3 to 69.7 at 32K. — [NoLiMa README](https://raw.githubusercontent.com/adobe-research/NoLiMa/main/README.md); [ICML/PMLR](https://proceedings.mlr.press/v267/modarressi25a.html)
- NoLiMa table (score at 4K / 8K / 16K / 32K; base score; claimed -> effective length), from the repo README:
  - Gemma 3 27B: base 88.6; 48.1 / 32.7 / 20.2 / 9.5; 128K -> <1K
  - Gemma 3 12B: base 87.4; 39.9 / 27.4 / 16.8 / 7.3; 128K -> 1K
  - Gemma 3 4B: base 73.6; 16.4 / 7.5 / 2.3 / 0.9
  - Llama 3.3 70B: base 97.3; 81.5 / 72.1 / 59.5 / 42.7; 128K -> 2K
  - Llama 4 Maverick: base 90.1; 68.8 / 49.0 / 34.3 / 24.5; 1M -> 2K
  - Llama 4 Scout: base 81.7; 50.8 / 35.5 / 26.9 / 21.6; 10M -> 1K
  - Mistral Large 2: base 87.9; 73.3 / 51.5 / 32.6 / 18.7; 128K -> 2K
  - Gemini 2.5 Flash (no thinking): base 94.4; 79.4 / 68.2 / 57.9 / 48.4; 1M -> 2K
  - GPT-4.1: base 97.0; 91.7 / 87.5 / 84.9 / 79.8 (64K 69.7, 128K 64.7); 1M -> 16K
  - GPT-4o: 99.3; 95.7 / 89.2 / 81.6 / 69.7 (64K 62.4, 128K 56.0); 128K -> 8K
  - Qwen, gpt-oss, Gemma 4 are absent from that table. — [NoLiMa README](https://raw.githubusercontent.com/adobe-research/NoLiMa/main/README.md) (vendor-independent academic; peer reviewed paper, table may have been updated after publication)
- RULER (NVIDIA, 2024): effective length defined against a fixed threshold (Llama2-7B's 4K score, 85.6%), so effective-length labels depend on that choice. Leaderboard lists Qwen3-4B and Qwen3-30B-A3B at 64K effective, Qwen3 14B/32B/235B ">128K", Llama 3.1 70B 64K, Llama 3.1 8B 32K (Jamba paper). — [RULER README](https://github.com/NVIDIA/RULER/blob/main/README.md); [RULER paper](https://arxiv.org/html/2404.06654.pdf) (search summary only; leaderboard labels are NVIDIA's/community, not Qwen's)
- Qwen3 technical report (vendor): RULER with YaRN factor 4; non-thinking Qwen3-4B 66.0 at 128K, Qwen3-235B-A22B 90.6 at 128K. — [Qwen3 report](https://arxiv.org/pdf/2505.09388) (via search snippet)
- Gemma 3 technical report (vendor): 128K context (1B: 32K); RoPE base raised 10k -> 1M on global layers; local layers keep a sliding window. 27B memory 54.0 GB bf16, 72.7 GB with KV cache at 32K. The report's own long-context benchmark numbers were not retrieved. — [Gemma 3 report](https://arxiv.org/html/2503.19786)
- Chroma "Context Rot" (July 2025, technical report, not peer-reviewed): 18 LLMs (GPT-4.1, Claude 4, Gemini 2.5, Qwen3 incl.); performance degrades with input length even on trivial tasks (e.g. word repetition); semantic matching degrades more than lexical; topically close distractors hurt more; shuffled haystacks beat coherent ones; on LongMemEval, ~300-token focused prompts beat ~113K-token full histories. — [report](https://trychroma.com/research/context-rot); [repo](https://github.com/chroma-core/context-rot); secondary: [The Decoder](https://the-decoder.com/yet-another-study-finds-that-overloading-llms-with-information-leads-to-worse-results/)
- Fiction.LiveBench (community benchmark, 36 questions about 30 stories; the 16k column is used as headline by aggregators): Qwen3 32B 74.2%, Qwen3 14B 62.5%, gpt-oss-120B 44.4%, Qwen3 30B-A3B 40.6%, Gemma 3 27B IT 33.3% (snapshot through ~Jan 2026, aggregator-sourced, which context-length column is unclear). No Gemma 4 entry seen. — [llmrun](https://llmrun.dev/benchmark/fiction-livebench); [Epoch](https://epoch.ai/benchmarks/fictionlivebench); [DataLearner](https://www.datalearner.com/en/benchmarks/fiction-livebench)

### Inferences
- A 31B Gemma-family model at 32K sits at the edge of its measured reliability. NoLiMa-style semantic retrieval for Gemma 3 27B is 9.5% at 32K versus 88.6% base; summarization is less retrieval-like, so this is an upper bound on risk, not a direct prediction. Gemma 4 may differ (UNCONFIRMED, no data found).
- "Fits in the window" is a necessary, not sufficient, condition for choosing direct mode.

### Gaps
- HELMET, LongBench v2, NoCha, OneRuler, and 2026 successors: no figures obtained (searches returned no usable pages; arxiv blocked).
- Per-length (32K/120K) Fiction.LiveBench columns, and any Gemma 4, Qwen3.5/later, gpt-oss-20b, Magistral, DeepSeek V3.x numbers: not found. UNCONFIRMED.

## Position bias in long-input summarization

### Takeaway
Lead and U-shaped bias persist and are measurable in long-form summarization, with faithfulness itself varying by position. I found no 2025-26 study giving a clean per-position omission rate for middle content.

### Cited Findings
- Wan et al., "On Positional Bias of Faithfulness for Long-form Summarization", NAACL 2025 (peer-reviewed): summaries show lead / lost-in-the-middle bias in faithfulness; LLM faithfulness metrics are sensitive to document order; in one setting 1,024-token chunking gave stronger metric correlation than full context. — [arXiv](https://arxiv.org/html/2410.23609v2); [ACL](https://aclanthology.org/2025.naacl-long.442)
- Ravaut et al. 2023 (foundational, pre-2024): long-input summarization shows a strong U-shape; LLMs more lead-biased than references. — [arXiv](https://arxiv.org/pdf/2310.10570v1.pdf)
- Multi-document order study (Dec 2025 preprint, not peer-reviewed): first-position document favored significantly. — [arXiv](https://arxiv.org/html/2512.02665v1)
- PoSum-Bench (EMNLP 2025): conversation summarization where key content is mid-discussion. — [ACL](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.404.pdf)
- SummHay (EMNLP 2024): authors report lost-in-the-middle favoring start/end of context. — [paper](https://arxiv.org/html/2407.01370v1)

### Inferences
- For transcripts and chapters where key content is mid-document, direct mode likely under-covers the middle; hierarchical chunking gives each section equal attention by construction.

### Gaps
- No numeric omission-by-position figures for 32K-128K single-document summaries found.

## Head-to-head: single-pass vs chunk/merge

### Takeaway
No clean, recent head-to-head exists for single-document, 25-50%-length summaries. Adjacent evidence is mixed: retrieval/compression beat full context on multi-document SummHay-type tasks; for books, hierarchical merging is the established baseline and long-context was not shown to win on faithfulness.

### Cited Findings
- SummHay (Laban et al., Salesforce, EMNLP 2024): synthetic ~100K-token haystacks (conversation, news); 10 LLMs, 50 RAG configs; long-context GPT-4o and Claude 3 Opus score below 20% Joint Score without retrieval; estimated human 56%; even oracle-retrieval RAG trails human by 10+ points; RAG improves citation quality but costs insight coverage. — [paper](https://arxiv.org/html/2407.01370v1); [repo](https://github.com/salesforce/summary-of-a-haystack)
- Pratapa & Mitamura (CMU, 2025, preprint): on SummHay, all retrieval-based methods significantly outperform full context; RULER/HELMET often put optimal context far below claimed. — [arXiv 2504.12972](https://arxiv.org/html/2504.12972v1)
- "Scaling Multi-Document Event Summarization: Compression vs Full-Text" (2025 preprint): hierarchical/incremental, good for books and small MDS, underperform on large-scale MDS; full-context also suboptimal; advocates hybrid compression plus long-context. — [arXiv 2502.06617](https://arxiv.org/html/2502.06617v1)
- FABLES (Kim et al., 2024): 3,158 claim-level faithfulness annotations over 26 books, summaries made by hierarchical merging; Claude-3-Opus most faithful, then GPT-4-Turbo. Not a direct single-pass vs chunk comparison. — [arXiv](https://arxiv.org/html/2404.01261v2)
- BooookScore (2023, foundational): hierarchical merging vs incremental updating; incremental gives lower BooookScore but more detail. — [arXiv](https://arxiv.org/html/2310.00785v2)
- HAMLET (EMNLP 2025): hierarchical key-fact comprehension benchmark, 8 LLMs, 4K chunks; comprehension rather than summarization comparison. — [arXiv](https://arxiv.org/pdf/2508.19578)

### Inferences
- The only evidence for a crossover favors chunking/compression when effective context is far below nominal and when information is diffuse; no source I saw shows direct beating hierarchical on faithfulness for local 30B models at 32K+.

### Gaps
- Exact SummHay Joint Scores per model, FABLES per-method percentages, any 2026 head-to-head: not retrieved. UNCONFIRMED.

## Open-weight models and quantization

### Takeaway
Measured long-context ability of open-weight models (NoLiMa, above) is well below advertised. KV-cache q8_0 is widely reported near-lossless; q4_0 KV evidence is conflicting and mostly community, with weak probes.

### Cited Findings
- "Evaluating Quantized LLMs" (2024 academic): for >=4K contexts most LLMs are more sensitive to KV-cache quantization than to weight-only quantization; KV8 near lossless, degradation appears at KV4 (Vicuna, ChatGLM families). — [arXiv 2402.18158](https://arxiv.org/pdf/2402.18158)
- Community: DGX Spark forum, Nemotron-3-Nano-30B at 128K: q8_0 KV ~2x compression with <5% speed loss; q4_0 prompt processing dropped 92.5% at ~64K. — [NVIDIA forum](https://forums.developer.nvidia.com/t/kv-cache-quantization-benchmarks-on-dgx-spark-q4-0-vs-q8-0-vs-f16-llama-cpp-nemotron-30b-128k-context/365138)
- Community (June 2026 blog): Qwen3.6-27B, 6x6 K/V grid at 140K depth, q4_0/q4_0 matched bf16 within noise on exact-match recall; author warns recall is a weak probe. — [blog](https://sanmai.github.io/slop/2026/06/10/kv-quant-recall-report.html)
- Community: Qwen2.5-Coder-7B test claims q4_0 KV wrecks output similarity. — [InventiveHQ](https://inventivehq.com/blog/kv-cache-quantization-quality-benchmark)

### Inferences
- Use q8_0 KV if cache quantization is needed; avoid q4_0 for faithfulness-critical summarization without testing on the task.

### Gaps
- No weight-quantization (4-bit GGUF) long-context study found; no Ollama/llama.cpp discussion on default num_ctx effects fetched (Ollama's silent context truncation behavior not verified here). Gemma 4, Llama 4, Magistral, DeepSeek quantized long-context data: none found.

## Routing guidance (direct vs hierarchical)

### Takeaway
Published guidance supports routing on more than token count: document dependency structure and measured effective length. No vendor guidance on this specific decision was found.

### Cited Findings
- CoDaR (ACL Findings 2026): training-free router that uses long-context methods for weakly context-dependent documents and falls back to full context for strongly dependent ones. — [ACL](https://aclanthology.org/2026.findings-acl.2097.pdf) (title-level read only)
- Pratapa & Mitamura (above): optimal context length is below claimed window; estimate it per task. — [arXiv](https://arxiv.org/html/2504.12972v1)

### Inferences
- Reasonable `auto` rule: direct only if document tokens + prompt + output budget fit AND the document is below a conservatively measured effective length for the specific model (not the advertised window); otherwise hierarchical. Needs local validation.

### Gaps
- No vendor (Google/Qwen/OpenAI) routing guidance located.

## Long-output limits

### Takeaway
Output length is a plausible binding constraint: models historically stop near ~2,000 words regardless of input window, and a 25-50% target of a 10K-100K-word source implies 2.5K-50K words.

### Cited Findings
- LongWriter (Tsinghua/Zhipu, ICLR 2025): all tested models capped near 2,000 words in LongWriter-Ruler; ceiling tracks max output length in SFT data; LongWriter-6k (2K-32K words) pushed outputs past 10,000 words. — [arXiv](https://arxiv.org/pdf/2408.07055); [ICLR](https://iclr.cc/virtual/2025/poster/28586)
- LongGenBench (up to 32K tokens): ten models good on RULER but struggled on long generation, worse with length. — [arXiv](https://arxiv.org/html/2409.02076v6)
- WritingBench: most models top out around 3,000 tokens. — [arXiv](https://arxiv.org/pdf/2503.05244)

### Inferences
- For 25-50% targets beyond a few thousand words, a single pass will likely under-deliver length (and context also must hold the output: at 32K ctx, a 50K-word source cannot fit at all). Per-section generation (hierarchical) sidesteps both.

### Gaps
- Current (2026) max-output-token limits for Gemma, Qwen, gpt-oss and others, and whether recent models still show the ~2K-word ceiling: not verified. UNCONFIRMED.

# Long-document summarization architectures (2024 to Dec 2026)

Method note: only search-result snippets were available. WebFetch could not reach arxiv.org or aclanthology.org (DNS blocked in this session); only github.com and raw.githubusercontent.com were fetchable. Therefore most numbers below are from search summaries, NOT full-paper tables. Anything not directly seen is marked UNCONFIRMED. Coverage of 2026 work is thin: only a few 2026 items surfaced.

## 1. Hierarchical merging vs incremental updating; source context added to merges

### Takeaway
BooookScore (ICLR 2024) found hierarchical merging more coherent but less detailed, incremental updating more detailed but less coherent. Ou & Lapata (Findings of ACL 2025) add source-document context into merge steps and report better faithfulness than plain hierarchical merging, using Llama 3.1 models. Exact context-attachment details and numbers could not be verified.

### Cited Findings
- BooookScore (Chang, Lo, Goyal, Iyyer; ICLR 2024; arXiv 2310.00785): compares hierarchical merging (summarize chunks, merge summaries in separate prompts) vs incremental updating (running global summary updated chunk by chunk). Hierarchical gives higher BooookScore but less detail; incremental lower BooookScore, more detail, sometimes preferred by annotators. — [arXiv abs](https://arxiv.org/abs/2310.00785)
- BooookScore models: GPT-4 and Claude 2 score higher than open-source; LLaMA 2 trails; Mixtral on par with GPT-3.5-Turbo. Larger chunk size did not help hierarchical merging but substantially helped Claude 2 under incremental updating. Metric from 1,193 annotations on GPT-4 summaries of 100 books. — [arXiv HTML v2](https://arxiv.org/html/2310.00785v2)
- BooookScore code and annotations: github.com/lilakk/BooookScore (license not checked) — [arXiv search summary](https://arxiv.org/abs/2310.00785) ; licence UNCONFIRMED.
- Ou & Lapata, "Context-Aware Hierarchical Merging for Long Document Summarization," Findings of ACL 2025, pp. 5534-5561, arXiv 2502.00977 (v1 3 Feb 2025, v2 8 Aug 2025). Claim: recursive merging amplifies hallucination; fix is to add source-document context into intermediate merge stages. Three ways to choose the context: extractive summarization, retrieval, text generation with citations. Two usage modes: replace intermediate summaries with relevant input context, or refine summaries using that context as evidence. — [ACL Anthology](https://aclanthology.org/2025.findings-acl.289) ; [arXiv](https://arxiv.org/abs/2502.00977v1)
- Results (as summarized, not table-verified): on legal and narrative datasets with Llama 3.1 family, contextual augmentation consistently beats zero-shot and plain hierarchical merging baselines; refinement methods perform best paired with extractive selection of relevant input; abstractive intermediate summaries drive comprehensiveness while added source context drives faithfulness. — [ACL Anthology](https://aclanthology.org/2025.findings-acl.289) ; [search summary of arXiv v2](https://arxiv.org/pdf/2502.00977v2)
- CAHM code: github.com/Leonard907/CAHM, MIT license. Scripts take any HF `--model_path`; faithfulness evaluated with AlignScore-large; extractive variants use MemSum; main dataset in commands is multi_lexsum; the "supersummary" narrative dataset is private for copyright reasons (so narrative results are not reproducible). — [GitHub](https://github.com/Leonard907/CAHM)
- Wan et al. 2024 (arXiv 2410.23609): faithfulness drops for content in the middle of long documents, and methods that restructure input (hierarchical merging, incremental updating) hurt faithfulness. — [arXiv](https://arxiv.org/html/2410.23609v2)
- Feb 2025 CMU study (arXiv 2502.06617, as described by search tool; multi-document setting): with Llama-3.1, Command-R, Jamba-1.5, full-context and retrieval win in most settings; compression-based (hierarchical/incremental) better on very large-scale tasks. — [arXiv](https://arxiv.org/pdf/2502.06617v1) (title/authors UNCONFIRMED)
- FABLES uses hierarchical merging to produce book summaries before claim-level faithfulness checking (evaluation covered elsewhere). — [arXiv](https://arxiv.org/pdf/2404.01261)

### Inferences
- CAHM is the closest published analogue to the consumer's "attach original passages at each merge." Its finding that source context buys faithfulness while abstractive intermediates buy comprehensiveness supports keeping both abstractive leaf summaries and attached passages. Whether CAHM's attached context is a fixed number of tokens, and the exact AlignScore deltas, remain unverified.

### Gaps
- Exact CAHM numbers (AlignScore, BooookScore, ROUGE per dataset/model, context sizes) and exact retrieval/extractive configuration: arxiv/ACL fetch blocked. Read arXiv 2502.00977 tables directly.
- No 2026 follow-ups to CAHM found in one search; not exhaustively searched.

## 2. Agentic and multi-agent readers

### Takeaway
Chain of Agents, ReadAgent, MemWalker, LLM×MapReduce are mostly QA-oriented; CoA reports some summarization datasets, LLM×MapReduce-V2/V3 target long-to-long article (survey) generation from many sources, closest to whole-document generation but not single-document summarization. SUMMQ (2025) is an explicit multi-agent summarization framework.

### Cited Findings
- Chain of Agents (Zhang et al., Penn State and Google Cloud AI Research; NeurIPS 2024; arXiv 2406.02818): sequential worker agents each read a short chunk and pass notes forward, a manager agent produces the output. Training-free. Up to 10% gains over RAG, full-context and multi-agent baselines across QA, summarization, code completion; 9 datasets, 6 LLMs (PaLM 2, Gemini, Claude 3). E.g. text-bison +13.30% NarrativeQA, +10.22% MuSiQue. Complexity n^2 to nk. — [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ee71a4b14ec26710b39ee6be113d7750-Abstract.html); [Google Research blog](https://research.google/blog/chain-of-agents-large-language-models-collaborating-on-long-context-tasks/). Specific summarization datasets, code license: UNCONFIRMED. Evaluated on frontier/API models only per snippet.
- ReadAgent (Lee et al., Google DeepMind; ICML 2024; arXiv 2402.09727): paginate into episodes, compress each to a gist, lookup actions retrieve original pages. Evaluated on QuALITY, NarrativeQA, QMSum. Limitation: gist memory size bounded by context length. — [PMLR](https://proceedings.mlr.press/v235/lee24c.html); [search listing](https://arxiv.org/pdf/2402.09727). Query-driven (QA); QMSum is query-based summarization.
- MemWalker (Chen et al., 2023, foundational background; arXiv 2310.05029): builds a summary tree then navigates it per query via iterative prompting. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2310.05029). Query-driven.
- LLM×MapReduce V1 (arXiv 2410.09342, Oct 2024): structured information protocol plus in-context confidence calibration; claims MiniCPM3-4B outperforms 70B-scale models on long-context evaluations. — [README](https://raw.githubusercontent.com/thunlp/LLMxMapReduce/main/README.md). Mostly QA-style long-context benchmarks (UNCONFIRMED).
- LLM×MapReduce-V2 (Wang et al., arXiv 2504.05732, Apr 2025): entropy-driven convolutional test-time scaling for long-to-long article generation from extremely long inputs; stacked convolutional layers, entropy estimation selects best candidate; SurveyEval benchmark; claims at least 32.9% gain in reference-utilization rate over extractive baseline. SurveyEval table (README): Crit. 71.99, Dens. 52.23, Prec. 95.50, Recall 95.80, Num. 474.90 vs Vanilla, +Skeleton, AutoSurvey. Recommends Gemini Flash; supports OpenAI-compatible/vLLM endpoints. Powers SurveyGO. — [arXiv](https://arxiv.org/abs/2504.05732); [README](https://raw.githubusercontent.com/thunlp/LLMxMapReduce/main/README.md). Task is multi-document survey writing, not single-document summarization. README states no license (check repo LICENSE: UNCONFIRMED).
- LLM×MapReduce-V3 (Sept 2025): interactive, modular, self-organized multi-agent system for survey generation; no models/results on README. — [README](https://raw.githubusercontent.com/thunlp/LLMxMapReduce/main/README.md)
- SUMMQ (arXiv 2509.20900, Sept 2025): adversarial multi-agent summarization; a quizzer agent probes coverage, factuality, coherence of the summary; examinee agent checks questions answerable. Models used UNCONFIRMED. — [arXiv](https://arxiv.org/pdf/2509.20900v2) (as described by search tool)
- SPD-RAG (arXiv 2603.08329, Mar 2026): sub-agent per document plus synthesis; multi-document QA, >85% of full-context quality at ~38% API cost. Not summarization. — [arXiv](https://arxiv.org/html/2603.08329)
- Other 2025 hits not examined: CAM constructivist agentic memory for reading comprehension (arXiv 2510.05520), arXiv 2602.10560, 2507.02259, 2509.23040 (titles/contents UNCONFIRMED). — [CAM](https://arxiv.org/html/2510.05520v1)

### Inferences
- Of the named systems, only SUMMQ and (loosely) CoA target query-free summarization; CoA's sequential notes pass resembles BooookScore incremental updating, so expect its detail/coherence trade-off to be similar (inference, not tested).

### Gaps
- No CoA per-dataset summarization numbers, small open-weight results, or licenses verified. No 2026 query-free multi-agent summarizer found beyond SPD-RAG (QA).

## 3. Tree and graph indexes (RAPTOR, GraphRAG, LightRAG)

### Takeaway
These are retrieval/QFS systems. No study found evaluating them on query-free single-document summarization with faithfulness and comprehensiveness. Adjacent evidence: GraphRAG improves comprehensiveness/diversity on global questions; RAG vs GraphRAG studies show GraphRAG broader but less detailed.

### Cited Findings
- RAPTOR (Sarthi et al., Stanford; ICLR 2024; arXiv 2401.18059): cluster chunks, summarize clusters, recurse to build a tree. RAPTOR+GPT-4 82.6 test / 76.2 hard-subset accuracy on QuALITY (about +20 points over previous best). Code github.com/parthsarthi03/raptor (repo license UNCONFIRMED); paper CC BY 4.0. — [ICLR](https://iclr.cc/virtual/2024/poster/19034); [arXiv HTML](https://arxiv.org/html/2401.18059v1). Retrieval for QA, not summarization output.
- GraphRAG (Edge et al., Microsoft, 2024; arXiv 2404.16130): query-focused summarization via entity graph, community summaries, map-reduce over communities; substantial gains in comprehensiveness and diversity over vector RAG on global sensemaking questions over ~1M-token corpora (LLM-judged). — [arXiv](https://arxiv.org/html/2404.16130v2). Query-focused; license UNCONFIRMED.
- Han et al. 2025, "RAG vs. GraphRAG" (arXiv 2502.11371): on single- and multi-document query-based summarization, RAG captures fine detail, GraphRAG gives more diverse multi-faceted summaries; global search can sacrifice detail; LLM-judge results sensitive to candidate order. — [arXiv](https://arxiv.org/html/2502.11371v1)
- GraphRAG-Bench (arXiv 2506.05690, ICLR 2026 version per search summary): RAPTOR highest faithfulness on novel dataset (70.9%) while basic RAG covers more evidence (40.0%); GraphRAG-type methods edge on contextual summarization. Table column meanings not confirmed. — [arXiv](https://arxiv.org/pdf/2506.05690)
- LightRAG: not searched; nothing verified. UNCONFIRMED.

### Inferences
- A summary tree is structurally the same as the consumer's hierarchical merge tree; RAPTOR's contribution is clustering by semantic similarity rather than document order, which the consumer's structure-aware segmentation deliberately avoids (inference).

### Gaps
- LightRAG and 2025-26 successors (e.g. HippoRAG 2 only mentioned) not examined; no query-free single-document evaluation found.

## 4. Structure-aware and plan-first designs

### Takeaway
Little positive evidence found. A 2025 study on plan-guided narrative summarization with small models found planning did not improve results.

### Cited Findings
- "Exploration of Plan-Guided Summarization for Narrative Texts" (arXiv 2504.09071, 2025): neither fine-grained nor narrative-based planning improved over baselines; human evaluation found hallucination rates comparable with or without planning; small models. — [arXiv](https://arxiv.org/html/2504.09071v2) (per search-tool description; model names and venue UNCONFIRMED)
- LLM×MapReduce-V2 "+Skeleton" baseline and structure-first survey generation exist (see section 2). — [README](https://raw.githubusercontent.com/thunlp/LLMxMapReduce/main/README.md)

### Gaps
- Section/discourse-aware segmentation, extract-then-abstract for long input, and content-unit planning (e.g. salient-unit planning) were not searched in depth; no verified results.

## 5. Long-output generation and length control

### Takeaway
Naive prompting misses word targets badly at long lengths; feedback loops, planning with word budgets, and decomposition help, but evidence for multi-thousand-word summaries specifically is sparse. 

### Cited Findings
- LongWriter / AgentWrite (Bai et al.; ICLR 2025; arXiv 2408.07055): AgentWrite plans then writes in sequential subtasks, enabling off-the-shelf models to exceed 20,000 words; LongWriter-glm4-9b generates 10,000+ words; untrained models cap near 2k words. Code github.com/THUDM/LongWriter; weights under GLM-4 license, one mirror lists Apache-2.0, repo license UNCONFIRMED. — [ICLR](https://iclr.cc/virtual/2025/poster/28586); [HF card](https://huggingface.co/THUDM/LongWriter-glm4-9b). Open-weight 9B. It is generation from instructions, not summarization.
- LongEval (arXiv 2502.19103): plan-based paradigm; when required length exceeds 4,000 words most models score below 0.4. — [arXiv](https://arxiv.org/pdf/2502.19103) (via search summary)
- Zero-shot strategies for length-controllable summarization (arXiv 2501.00233, NAACL 2025 Findings): convert targets to words, adjust target from observed deviation, sample filtering, automated revisions; improves compliance while keeping quality. — [arXiv](https://arxiv.org/html/2501.00233v2). Short targets.
- Plan-and-Write (arXiv 2511.01807, AWS, Nov 2025; KDD 2025 workshop per search tool): prompt allocates word budget per section with counting; separate draft and polish; up to 37.6% better length adherence for some models; benefits mostly on short-to-medium targets and on closed models; Llama 3.1 70B already strong with little gain. Not peer-reviewed main venue; no replication found. — [arXiv](https://arxiv.org/html/2511.01807v1); [review](https://www.themoonlight.io/review/plan-and-write-structure-guided-length-control-for-llms-without-model-retraining)
- Can LLMs Track Their Output Length? (arXiv 2601.01768, Jan 2026): feeds length feedback during generation for token/word/sentence targets; can hurt quality under strict ranges. — [arXiv](https://arxiv.org/html/2601.01768v2)
- One-shot exact length control (arXiv 2508.13805); iterative controllability (arXiv 2411.12460: LLMs often fail to measure their own output attributes); LIFEBench (arXiv 2505.16234); MarkerGen (arXiv 2502.13544). Contents beyond listing UNCONFIRMED. — [2508.13805](https://arxiv.org/pdf/2508.13805v1); [2411.12460](https://arxiv.org/pdf/2411.12460v3); [LIFEBench](https://arxiv.org/pdf/2505.16234)

### Inferences
- For a 25-50% target, the robust pattern implied is per-section word budgets (derived from source section sizes) enforced at each merge/leaf, with programmatic counting and re-generation, rather than one-shot long generation (inference from the above, not a tested result).

### Gaps
- No paper found that tests summarization at 25-50% of source length. 

## 6. Small open-weight models (7B-32B, 32k)

### Takeaway
Evidence is thin. BooookScore showed open models (LLaMA 2, Mixtral) lag closed ones; CAHM used Llama 3.1 family and has public MIT code; LongWriter shows a 9B model can be trained for 10k+ word output; LLM×MapReduce-V1 claims a 4B model with its protocol rivals 70B on long-context QA.

### Cited Findings
- See sections 1, 2, 5 for the specific model claims and URLs. Plan-guided narrative summarization study used small models and found no planning gain — [arXiv](https://arxiv.org/html/2504.09071v2). Chain of Agents reported only API models per snippet — [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ee71a4b14ec26710b39ee6be113d7750-Abstract.html).

### Gaps
- Model sizes in CAHM (8B/70B?) UNCONFIRMED.

## Comparison: faithfulness and coverage gains (not just ROUGE)
- CAHM: reports faithfulness (AlignScore) gains from source context and comprehensiveness from abstractive intermediates; magnitudes UNCONFIRMED. Strongest match for the consumer.
- BooookScore: coherence and detail trade-off only; no faithfulness (FABLES covers that).
- LLM×MapReduce-V2: reports recall/precision/density-style survey metrics and reference utilization (multi-document).
- SUMMQ: coverage/factuality via quiz probing (numbers UNCONFIRMED).
- GraphRAG/RAPTOR: comprehensiveness/diversity (GraphRAG, LLM-judged) and faithfulness/evidence coverage (GraphRAG-Bench); QFS/QA, not query-free.
- Wan et al. 2024: negative evidence that merging/incremental reduce faithfulness in the middle of documents.
- Plan-guided summarization: no faithfulness gain.
- Length-control papers: report length adherence only.

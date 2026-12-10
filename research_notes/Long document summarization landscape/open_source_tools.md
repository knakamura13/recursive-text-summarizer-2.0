# Open-source tools for long-document summarization and faithfulness checking

Checked: 2026-12-10 (second pass, same day). Stars are approximate: read from shields.io GitHub star badges in the second pass (rounded), not from github.com pages. Activity dates come from package registries (PyPI, npm) and Hugging Face where a registry package exists, and from raw README/LICENSE files otherwise. Where neither gives a date, the project is marked UNCONFIRMED for activity.

Method limits: github.com repo pages and the GitHub REST API both return 403 with "GitHub access to this repository is not enabled for this session", so repo-page fields (commit dates, release lists) could not be re-read in this pass. Repo LICENSE and README files were read from raw.githubusercontent.com. `git ls-remote` worked, but shallow clones were refused by the permission layer, so no commit dates were taken from git. Hugging Face model metadata and model cards, PyPI, and npm were read directly. Items found only in search snippets are marked as such. Framework docs were read for LangChain, LlamaIndex, and Haystack (see Key questions, section 1). See the Verification log at the end for the full list of pages and queries.

## Inventory

Activity: "Active" = a release or commit dated within the last 12 months (confirmed). "Inactive" = last release or commit older than 12 months. "UNCONFIRMED" = no date seen. Twelve months before today is 2025-12-10.

| # | Project | URL | License | Stars (approx) | Last activity seen | Status | Long-input approach | Faithfulness / citations | Local models | Worth borrowing |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | LangChain | https://github.com/langchain-ai/langchain | MIT (LICENSE) | 151k | PyPI `langchain` 1.5.3 released 2026-12-09 | Active | Current docs: map-reduce via LangGraph `Send` (fan-out over items, reducer merges results); `SummarizationMiddleware` for conversation history, not documents. The older summarize-chain tutorial is no longer in the current docs index | None in the summarization guidance read | README mentions OpenAI only; local integrations not checked | Send-based map-reduce pattern for chunk fan-out |
| 2 | LlamaIndex | https://github.com/run-llama/llama_index | MIT (LICENSE) | 53k | PyPI `llama-index-core` 0.14.26 released 2026-11-13 | Active | Response modes: `refine` (sequential, one LLM call per chunk), `compact` (packs chunks into the window first), `tree_summarize` (bottom-up: repack chunks to fill the window, summarize, recurse until one chunk remains). `DocumentSummaryIndex` stores one LLM summary per document, used to route retrieval | `structured_answer_filtering` filters irrelevant nodes for refine/compact; not a verifier | README mentions Ollama (5) and HuggingFace | TreeSummarize repacking loop is the closest published shape to the consumer's hierarchical merge |
| 3 | Haystack | https://github.com/deepset-ai/haystack | Apache-2.0 (LICENSE) | 27k | PyPI `haystack-ai` 3.5.0 released 2026-12-10 | Active | No dedicated long-document summarization guide found. The one cookbook tagged "Summarization" (legal document analysis) is a RAG pipeline over ~500-word chunks with a Q&A query, and is marked outdated | Sidebar links a "Calculating a Hallucination Score" cookbook (not read) | README mentions OpenAI only | Pipeline-as-graph design; not summarization-specific |
| 4 | DSPy | https://github.com/stanfordnlp/dspy | MIT (LICENSE) | 39k | PyPI `dspy` 3.5.0 released 2026-11-10 | Active | N/A (programming framework) | Not checked | README mentions LiteLLM (routes to local servers) | Optimizing prompts against a metric; could tune a claim-verifier |
| 5 | RAPTOR (reference impl.) | https://github.com/parthsarthi03/raptor | UNCONFIRMED: LICENSE 404 on main and master (earlier pass said MIT) | 1.8k | UNCONFIRMED (commit date not seen) | UNCONFIRMED | Recursive tree: chunk, cluster embeddings, summarize clusters, repeat up the tree | Not a faithfulness checker | README mentions HuggingFace and OpenAI; no Ollama/vLLM | Clustering chunks before summarizing (tree of summaries) |
| 6 | Microsoft GraphRAG | https://github.com/microsoft/graphrag | MIT (LICENSE) | 37k | PyPI `graphrag` 3.3.0 released 2026-10-20. Earlier pass saw a repo commit dated Dec 10, 2026 (not re-checked) | Active | Graph extraction, community detection, hierarchical community summaries | Not a faithfulness checker | README has no Ollama/vLLM mention | Hierarchical community summaries as a map-reduce variant |
| 7 | LightRAG | https://github.com/HKUDS/LightRAG | MIT (LICENSE) | 41k | PyPI `lightrag-hku` 1.5.8 released 2026-12-09 | Active | Graph-based indexing and retrieval (not a summarizer per se) | Earlier pass: retrieval diagnostics and RAGAS evaluation path (not re-checked) | README mentions Ollama (7) and LM Studio | Retrieval diagnostics for debugging evidence selection |
| 8 | BooookScore | https://github.com/lilakk/BooookScore | MIT (LICENSE) | 133 | Earlier pass: last commit Oct 1, 2024 (not re-checked; no registry package) | Inactive (earlier pass) | Chunk-based summaries of long-form text | Evaluates summary coherence | README mentions OpenAI only | Coherence scoring as an evaluation step |
| 9 | LLMxMapReduce | https://github.com/thunlp/LLMxMapReduce | Apache-2.0 (LICENSE) | 873 | UNCONFIRMED (no commit date seen) | UNCONFIRMED | Divide-and-conquer map-reduce for long sequences | Not checked | README mentions vLLM and HuggingFace | Map-reduce with a structured-information merge step |
| 10 | LongCite | https://github.com/THUDM/LongCite | UNCONFIRMED: LICENSE 404 on main and master (earlier pass said Apache-2.0) | 524 | UNCONFIRMED | UNCONFIRMED | Long-context QA (not summarization) | Sentence-level citations in long-context answers | README mentions vLLM, HuggingFace, and transformers | Attaching citation spans to generated text |
| 11 | Open Notebook | https://github.com/lfnovo/open-notebook | MIT (LICENSE) | 43k | UNCONFIRMED | UNCONFIRMED | Notebook-style source ingestion; not read in depth | Not checked | README mentions Ollama (10), LM Studio, and vLLM | Open NotebookLM-style alternative; check source handling |
| 12 | Kotaemon | https://github.com/Cinnamon/kotaemon | UNCONFIRMED: LICENSE 404 on main (earlier pass said Apache-2.0) | 26k | UNCONFIRMED | UNCONFIRMED | RAG over documents; not read in depth | Not checked | README mentions Ollama (12), llama.cpp, and HuggingFace | Document chat UI with RAG; check citation rendering |
| 13 | MiniCheck | https://github.com/Liyan06/MiniCheck | Apache-2.0 (repo LICENSE). PyPI metadata says MIT: conflict, repo file used | 234 | PyPI `minicheck` 0.4.0 released 2026-07-30 | Active | Document-claim checker (chunks grounding document) | Fact-checks LLM output against grounding documents (EMNLP 2024) | README mentions Ollama (6), vLLM (5), HuggingFace (9) | Claim-vs-document checking as a verifier step |
| 14 | AlignScore | https://github.com/yuh-zha/AlignScore | MIT (LICENSE) | 179 | UNCONFIRMED (no PyPI package found: pypi `alignscore` returns 404) | UNCONFIRMED | Chunks long context internally (not checked) | Factual-consistency metric (ACL 2023); used as an eval metric in CAHM (row 33) | README mentions HuggingFace only | Unified consistency scoring between a claim and source |
| 15 | SummaC | https://github.com/tingofurro/summac | Apache-2.0 (LICENSE) | 109 | PyPI `summac` last release 0.0.4 on 2023-10-06 | Likely inactive (no release in 12 months; repo commit date UNCONFIRMED) | Sentence-level NLI aggregation over document chunks | Summary inconsistency detection (TACL) | README mentions HuggingFace | Sentence-to-document NLI aggregation |
| 16 | LettuceDetect | https://github.com/KRLabsOrg/LettuceDetect | MIT (LICENSE and PyPI) | 626 | PyPI `lettucedetect` 0.2.3 released 2026-08-13 (earlier pass said 0.2.2, July 5) | Active | N/A | Span-level grounding verification against provided context | README mentions HuggingFace (18) and transformers; no Ollama/vLLM | Token-span hallucination marks; closest to per-claim evidence marking |
| 17 | DeepEval | https://github.com/confident-ai/deepeval | Apache-2.0 per PyPI metadata; repo LICENSE 404 on main, so repo file unverified | 20k | PyPI `deepeval` 4.3.7 released 2026-12-01 | Active | N/A | Summarization and faithfulness metrics (per earlier notes; metric definitions not read) | README mentions OpenAI only | Test-style evaluation harness |
| 18 | Ragas | https://github.com/explodinggradients/ragas | Apache-2.0 (LICENSE and PyPI) | 17k | PyPI `ragas` 0.4.4 released 2026-11-14. PyPI metadata now lists code at github.com/vibrantlabsai/ragas (possible rename) | Active | N/A | Faithfulness metric: claims extracted and checked against context | README mentions OpenAI only | Claim-extraction-then-verify pattern |
| 19 | TruLens | https://github.com/truera/trulens | MIT (LICENSE and PyPI) | 3.7k | PyPI `trulens` 2.17.0 released 2026-12-04 | Active | N/A | Groundedness feedback functions | README mentions LiteLLM and HuggingFace | Tracing plus groundedness feedback |
| 20 | promptfoo | https://github.com/promptfoo/promptfoo | MIT (LICENSE and npm) | 28k | npm `promptfoo` 0.127.0 published 2026-12-02 | Active | N/A | Test harness; assertions can call LLM judges | README mentions Ollama (1) | Declarative eval configs for regression tests on summaries |
| 21 | UpTrain | https://github.com/uptrain-ai/uptrain | Apache-2.0 (LICENSE) | 2.4k | PyPI `uptrain` last release 0.7.1 on 2024-05-14 | Likely inactive (no release in 12 months; repo commit date UNCONFIRMED) | N/A | Evaluation checks (context relevance, faithfulness) per earlier notes | README mentions Ollama (2) | Lower priority |
| 22 | Vectara hallucination leaderboard | https://github.com/vectara/hallucination-leaderboard | Apache-2.0 (LICENSE) | 3.3k | README says "Last updated November 30, 2026" (not a commit date) | Active per README | Benchmark: summarization of short documents | Ranks with HHEM-2.3 (commercial); points to HHEM-2.1-Open (row 30) | README mentions HuggingFace | Benchmark for judging summaries |
| 23 | Patronus Lynx | https://github.com/patronus-ai/Lynx-hallucination-detection (repo) and https://huggingface.co/PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct | Model: CC-BY-NC-4.0 (HF card and tag; not Llama 3 license as earlier notes said). Repo LICENSE 404, repo README has no license | Repo 47 | Repo: UNCONFIRMED (README has setup steps only). HF 8B weights last modified 2024-07-22 | UNCONFIRMED (repo); weights last updated 2024-07 | N/A | Reference-free RAG hallucination judge; PASS/FAIL against a DOCUMENT | Repo README covers vLLM and mcli inference | Judge model; non-commercial license limits use |
| 24 | gpt-summarizer (mrseanryan) | https://github.com/mrseanryan/gpt-summarizer | MIT (LICENSE) | 20 | UNCONFIRMED | UNCONFIRMED | Multi-file summarization (per README) | Not checked | README mentions Ollama (14) and transformers | Local-first CLI pattern |
| 25 | llm-book-summarization (cognitivetech) | https://github.com/cognitivetech/llm-book-summarization | UNCONFIRMED: LICENSE 404 on main | 627 | Earlier aggregator snippet: last push Jan 2025 (not re-checked) | Likely inactive | Chunked book summarization to bullets | Not checked | README mentions Ollama (16) and HuggingFace (15) | Book-to-bullets pattern |
| 26 | Graph of Agents (code for follow-up paper) | https://github.com/tjoo512/graph-of-agents | MIT (LICENSE) | 15 | UNCONFIRMED | UNCONFIRMED | Multi-agent long-context modeling; HuggingFace pipeline, LongBench evaluation | Not checked | README: HuggingFace pipeline, Llama 3 8B naming | Follow-up to Chain of Agents; not the original |
| 27 | ExtAgents (THUNLP-MT) | https://github.com/THUNLP-MT/ExtAgents | UNCONFIRMED: LICENSE 404 on main | 26 | UNCONFIRMED | UNCONFIRMED | Multi-agent long-context scaling | Not checked | README mentions OpenAI (6) and HuggingFace (2) | Different method from CoA |
| 28 | ReadAgent (Google DeepMind) | Paper: https://arxiv.org/abs/2402.09727 (ICML 2024, PMLR v235). Project page: https://read-agent.github.io/ (HTTP 200, no GitHub link found in HTML) | No official code repo found. Third-party code only (see rows 35–36) | N/A | N/A | No official repo; paper is the reference | Memory "gisting": groups episodes into short gist memories, looks up original passages when needed. Authors: Lee, Chen, Furuta, Canny, Fischer | Not a faithfulness checker | Not checked for the paper | Gist-then-lookup pattern for very long inputs |
| 29 | HHEM (Vectara hallucination evaluation model) | https://huggingface.co/vectara/hallucination_evaluation_model (card titled HHEM-2.1-Open) | Apache-2.0 (card and tag) | N/A | HF `lastModified` 2026-10-06 | Active | Card says "unlimited context length" (HHEM-1.0 was capped at 512 tokens). Foundation T5-base | Premise/hypothesis consistency score 0–1 per pair; per-sentence scores in demo | Runs on CPU, under 600 MB RAM at 32-bit, per card; ~1.5 s for a 2k-token input on CPU | Candidate local per-sentence verifier. Size: 109.6M parameters (HF metadata) |
| 30 | Bespoke-MiniCheck-7B | https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B (card: Llama-3.1-Bespoke-MiniCheck-7B) | CC-BY-NC-4.0 (card text; HF tags empty). Non-commercial; contact vendor for commercial terms | N/A | HF `lastModified` 2024-12-20 | Inactive by last-modified date (last update 2024-12) | Fact-checking of a claim against a document; card says >500 docs/min with vLLM on one A6000 | Document-claim grounding checker (MiniCheck family) | Card recommends vLLM. Base: internlm2_5-7b-chat (card) | Verifier with a non-commercial license |
| 31 | IBM Granite Guardian 3.3 8B | https://huggingface.co/ibm-granite/granite-guardian-3.3-8b | Apache-2.0 (card and tag) | N/A | HF `lastModified` 2025-09-09 | Last update 2025-09 | N/A | Safety/risk guardian model. Groundedness criterion not checked in this pass | Not checked | Permissive-license guardian option. 8.17B parameters (HF metadata). Granite Guardian 3.2 5B not fetched (rate-limited) |

Not found: an official GitHub repo for the original Chain of Agents paper (arXiv 2406.02818). Search returned only the paper, project page, and Google Research post. Treat any CoA "implementation" as unconfirmed until the paper's own page links one.

## Additions from this pass (search results, Task 4)

Each entry was checked for README, license, and stars. Where a field is marked UNCONFIRMED, it was not found.

| # | Project | URL | License | Stars (approx) | Last activity seen | Status | Long-input approach | Faithfulness / citations | Local models | Worth borrowing |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | Attribute First, then Generate | https://github.com/lovodkin93/attribute-first-then-generate | Apache-2.0 (LICENSE) | 33 | UNCONFIRMED | UNCONFIRMED | Multi-document summarization data format with summary spans and offsets | Locally attributable generation (ACL 2024): attributes content to source segments before generating | README has no Ollama/vLLM mention | Span-offset data format for per-sentence attribution |
| 33 | CAHM (Context-aware hierarchical merging) | https://github.com/Leonard907/CAHM (paper: https://arxiv.org/abs/2502.00977) | MIT (LICENSE) | 3 | UNCONFIRMED | UNCONFIRMED (research code) | Hierarchical merging for very long texts (>100K tokens) with four context-selection modes: replace, refine, align via citations, and extractive/retrieval variants | Cite-HMerge and Cite-R/Cite-S modes add citations to the input. AlignScore and SummaC are used as evaluation metrics (`eval.py`), not in the generation loop | README loads HuggingFace models (Llama 3.1 family) | Closest match found so far: long-document hierarchical merge plus citations plus faithfulness metrics. Still not per-claim verification during generation |
| 34 | FABLES | https://github.com/mungg/FABLES | MIT (LICENSE) | 63 | UNCONFIRMED | UNCONFIRMED | N/A (dataset) | Dataset of atomic claims in book-length summaries, each labeled faithful or not with evidence | README mentions OpenAI | Benchmark for claim-level faithfulness of long summaries |
| 35 | WebCiteS | https://github.com/HarlynDN/WebCiteS | Apache-2.0 (LICENSE) | 14 | UNCONFIRMED | UNCONFIRMED | Query-focused summaries of web search results | Attributed summaries with citations (ACL 2024). Dataset and code | Not checked | Citation-annotated summarization data |
| 36 | LLM-OASIS | https://github.com/Babelscape/LLM-Oasis | CC-BY-NC-SA-4.0 (README badge) | 25 | UNCONFIRMED | UNCONFIRMED | N/A (data and evaluation) | Factuality evaluation with evidence-based claim verification | HuggingFace collection | Training data for factuality evaluators; non-commercial |
| 37 | FaithLens | https://github.com/S1s-Z/FaithLens (model: https://huggingface.co/ssz1111/FaithLens; paper arXiv 2512.20182) | UNCONFIRMED | 105 | UNCONFIRMED | UNCONFIRMED | N/A | Faithfulness hallucination detection with explanations | HuggingFace model | Explanation-producing checker; code release status not confirmed |
| 38 | Fact-checking via Raw Evidence | https://github.com/jifan-chen/Fact-checking-via-Raw-Evidence | UNCONFIRMED (no LICENSE found) | 15 | UNCONFIRMED | UNCONFIRMED | Five-stage pipeline: claim decomposition, raw document retrieval, evidence selection, claim-focused summaries, verdict | Claim verification, not long-document summarization | Not checked | Claim decomposition plus evidence selection pattern |
| 39 | gist-any-article (ReadAgent on Cerebras) | https://github.com/f3990/gist-any-article | UNCONFIRMED (no LICENSE found) | 0 | UNCONFIRMED | UNCONFIRMED | ReadAgent workflow over arXiv papers | Not checked | Cerebras Inference SDK (hosted) | Small reference implementation of ReadAgent |
| 40 | Cerebras inference-examples (gist) | https://github.com/Cerebras/inference-examples | MIT (per README) | 87 | UNCONFIRMED | UNCONFIRMED | ReadAgent "gist" example | Not checked | Cerebras hosted inference | Second ReadAgent implementation |
| 41 | rjesh-git/llm-based-advanced-summarization | https://github.com/rjesh-git/llm-based-advanced-summarization | MIT No Attribution (LICENSE) | 0 | UNCONFIRMED | UNCONFIRMED | Several strategies including "stuff it" (whole document in one prompt) | Notebook `detect_attribution`: sentence-level attribution | Not checked | Sentence-level attribution notebook (not verified) |
| 42 | ClaimCheck (idirlab) | https://github.com/idirlab/claimcheck | UNCONFIRMED (no LICENSE found) | 6 | UNCONFIRMED | UNCONFIRMED | N/A | Web-search-based fact-checking pipeline with an evidence summary step | Qwen3-4B cited by authors; Google Programmable Search needed | Modular fact-checker; not long-document |
| 43 | sui-1 (paper only) | https://arxiv.org/abs/2601.08472 | Not checked (paper says weights are public; repo and HF page not located) | N/A | N/A | UNCONFIRMED (no repo found) | 24B model, up to 100K tokens per pass, iterative beyond that | Inline citations to source sentences; automated citation checks (95.2% pass, per paper) | Open weights per paper; not confirmed on HF | Closest in design to the consumer's goal, but no runnable repo found in this pass |
| 44 | DAVinCI | https://github.com/vr25/davinci (search snippet) | UNCONFIRMED: repo returned 404 at vr25/davinci and vr25/DAVinCI | N/A | N/A | UNCONFIRMED | N/A | Attributes evidence passages to LLM outputs; entailment-based supported/refuted/NEI verdicts (per snippet) | Not checked | Attribution-then-entailment design; repo not reachable |

## Key questions

### 1. Framework recipes (LangChain/LangGraph, LlamaIndex, Haystack, DSPy)

Takeaway: All four are active (registry releases from 2026-11 to 2026-12). For documents longer than the context window, LlamaIndex has the clearest built-in recipe (TreeSummarize and refine/compact). LangChain's current docs recommend LangGraph `Send`-based map-reduce, and its built-in summarization middleware is for conversation history. Haystack has no current document-summarization guide. None of the four recommends a faithfulness check in the summarization guidance read.

Cited findings:
- LangChain (current docs at docs.langchain.com, llms-full index): map-reduce via `Send` fan-out with reducers ([LangGraph Send docs](https://docs.langchain.com/oss/python/langgraph/graph-api-send-command)). `SummarizationMiddleware` summarizes message history, not documents. The older summarize-chain tutorial at python.langchain.com/docs/tutorials/summarization now serves a RAG tutorial, so the map-reduce/refine guide is no longer on that URL.
- LlamaIndex response synthesizers ([docs](https://docs.llamaindex.ai/en/stable/module_guides/querying/response_synthesizers/)): `refine` makes one LLM call per chunk; `compact` packs chunks into the window first; `tree_summarize` repacks chunks to fill the window, summarizes, and recurses bottom-up until one chunk remains. `TreeSummarize` API: [reference](https://docs.llamaindex.ai/en/stable/api_reference/response_synthesizers/tree_summarize/). `DocumentSummaryIndex` ([reference](https://docs.llamaindex.ai/en/stable/api_reference/indices/document_summary/)) stores one LLM summary per document (`summary_query`) and uses it to route retrieval. The DocSummary example page returned 404.
- Haystack cookbook ([index](https://haystack.deepset.ai/cookbook/)): the one recipe tagged Summarization is a legal-analysis RAG pipeline (500-word chunks, jina embeddings) and is marked outdated ([recipe](https://haystack.deepset.ai/cookbook/jina-embeddings-v2-legal-analysis-rag/)). The `docs.haystack.deepset.ai/docs/summarizer` page returned 404.

Inferences:
- For the consumer's hierarchical merge, the LlamaIndex `tree_summarize` loop is the most direct reference. Its repacking uses the context window, which fits the 10k–100k+ word target.
- No framework recipe checks faithfulness. Verification would have to be added on top.

Gaps:
- The LangChain map-reduce tutorial's current location is unknown.
- The Haystack "Calculating a Hallucination Score" cookbook was not read.

### 2. Reference implementations of published methods

Takeaway: GraphRAG and LightRAG are the most active (registry releases Oct–Dec 2026). RAPTOR and LLMxMapReduce have no confirmed activity date. BooookScore is inactive since Oct 2024 (earlier pass). Chain of Agents has no official repo found. ReadAgent has no official code repo; two third-party implementations exist. CAHM (added in this pass) is the closest published method to the consumer's design.

Cited findings:
- GraphRAG: MIT, 37k stars, PyPI 3.3.0 released 2026-10-20 — [microsoft/graphrag](https://github.com/microsoft/graphrag)
- LightRAG: MIT, 41k stars, PyPI `lightrag-hku` 1.5.8 released 2026-12-09 — [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG)
- RAPTOR: 1.8k stars; license UNCONFIRMED (LICENSE 404) — [parthsarthi03/raptor](https://github.com/parthsarthi03/raptor)
- BooookScore: MIT, 133 stars, last commit Oct 1, 2024 (earlier pass) — [lilakk/BooookScore](https://github.com/lilakk/BooookScore)
- LLMxMapReduce: Apache-2.0, 873 stars — [thunlp/LLMxMapReduce](https://github.com/thunlp/LLMxMapReduce)
- LongCite: 524 stars; license UNCONFIRMED — [THUDM/LongCite](https://github.com/THUDM/LongCite)
- CAHM: MIT, 3 stars, paper arXiv 2502.00977 "Context-aware hierarchical merging for long document summarization" — [Leonard907/CAHM](https://github.com/Leonard907/CAHM). Modes include Cite-HMerge, Cite-R, and Cite-S. Eval metrics: ROUGE, BERTScore, SummaC, AlignScore.
- ReadAgent: paper [arXiv 2402.09727](https://arxiv.org/abs/2402.09727) (ICML 2024). No official code repo found. Project page [read-agent.github.io](https://read-agent.github.io/) returned 200 with no GitHub link in its HTML. Third-party: [f3990/gist-any-article](https://github.com/f3990/gist-any-article) (0 stars) and [Cerebras/inference-examples](https://github.com/Cerebras/inference-examples) (87 stars, MIT per README).
- Chain of Agents: paper [arXiv 2406.02818](https://arxiv.org/abs/2406.02818). Related follow-ups: [graph-of-agents](https://github.com/tjoo512/graph-of-agents) (MIT, 15 stars), [ExtAgents](https://github.com/THUNLP-MT/ExtAgents) (different methods).

Inferences:
- For the consumer's hierarchical-merge design, CAHM is the closest published code: it covers hierarchical merging, citation-aligned summaries, and faithfulness metrics. Its AlignScore and SummaC use is evaluation, not generation-time verification.
- RAPTOR's cluster-then-summarize tree and LLMxMapReduce's map-reduce remain the closest older shapes.

Gaps:
- Commit dates for RAPTOR, LLMxMapReduce, LongCite, Kotaemon, and CAHM could not be read.
- Chunking details and local-model behavior were not read from code.

### 3. Standalone summarizer apps and local-first tools

Takeaway: Open Notebook (43k stars, MIT) and Kotaemon (26k stars) have the strongest local-model signals in their READMEs (Ollama, LM Studio, vLLM, llama.cpp). Their summarization and citation behavior was still not checked. Small local CLIs (gpt-summarizer, cognitivetech) have Ollama in their READMEs; their activity is unconfirmed.

Cited findings:
- Open Notebook: MIT, 43k stars, README mentions Ollama and LM Studio — [lfnovo/open-notebook](https://github.com/lfnovo/open-notebook)
- Kotaemon: 26k stars, README mentions Ollama and llama.cpp; license UNCONFIRMED (LICENSE 404) — [Cinnamon/kotaemon](https://github.com/Cinnamon/kotaemon)
- gpt-summarizer: MIT (Copyright Sean Ryan, 2023), 20 stars, README mentions Ollama — [mrseanryan/gpt-summarizer](https://github.com/mrseanryan/gpt-summarizer)
- llm-book-summarization: 627 stars, README mentions Ollama; license UNCONFIRMED; last push Jan 2025 (earlier aggregator snippet) — [cognitivetech/llm-book-summarization](https://github.com/cognitivetech/llm-book-summarization)

Inferences:
- Very few local-first summarizers have both recent activity and clear long-input handling. The consumer's niche (hierarchical merge plus claim verification) still looks uncontested among the tools found.

Gaps:
- Activity dates for Open Notebook and Kotaemon were not confirmed.
- Summarization and citation behavior for the standalone apps was not read from code.

### 4. Faithfulness and evaluation tooling

Takeaway: Most claim-level checkers have recent or confirmed activity: LettuceDetect (PyPI 0.2.3, 2026-08), MiniCheck (PyPI 0.4.0, 2026-07). AlignScore has no PyPI package. SummaC and UpTrain show no release in 12 months. The eval frameworks are active (DeepEval 2026-12, promptfoo 2026-12, TruLens 2026-12, Ragas 2026-11). Local-model support is confirmed for MiniCheck (Ollama, vLLM mentioned in README), and for the HHEM and Bespoke-MiniCheck cards.

Cited findings:
- LettuceDetect: MIT, 626 stars, PyPI 0.2.3 released 2026-08-13 (earlier notes said 0.2.2, July 5) — [KRLabsOrg/LettuceDetect](https://github.com/KRLabsOrg/LettuceDetect)
- MiniCheck: 234 stars, PyPI 0.4.0 released 2026-07-30; repo LICENSE Apache-2.0 (PyPI says MIT) — [Liyan06/MiniCheck](https://github.com/Liyan06/MiniCheck)
- AlignScore: MIT, 179 stars; no PyPI package — [yuh-zha/AlignScore](https://github.com/yuh-zha/AlignScore)
- SummaC: Apache-2.0, 109 stars; PyPI last release 2023-10-06 — [tingofurro/summac](https://github.com/tingofurro/summac)
- HHEM: [vectara/hallucination_evaluation_model](https://huggingface.co/vectara/hallucination_evaluation_model). Apache-2.0, 109.6M parameters, T5-base foundation, unlimited context length per card, CPU-friendly (under 600 MB RAM at 32-bit per card). The card's HHEM-2.1-Open link returned 401 when fetched.
- Bespoke-MiniCheck-7B: [bespokelabs](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B). CC-BY-NC-4.0 per card. Non-commercial. Built on internlm2_5-7b-chat.
- Granite Guardian 3.3 8B: [ibm-granite](https://huggingface.co/ibm-granite/granite-guardian-3.3-8b). Apache-2.0, 8.17B parameters. A safety guardian; groundedness criterion not checked.
- Patronus Lynx: weights are CC-BY-NC-4.0 for both the 8B ([PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct](https://huggingface.co/PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct), 8.03B params) and the 70B ([70B](https://huggingface.co/PatronusAI/Llama-3-Patronus-Lynx-70B-Instruct), 70.6B params). The earlier note saying "llama3 license" was wrong. Repo: [patronus-ai/Lynx-hallucination-detection](https://github.com/patronus-ai/Lynx-hallucination-detection), 47 stars, no license file.
- DeepEval: 20k stars; PyPI 4.3.7 released 2026-12-01 — [confident-ai/deepeval](https://github.com/confident-ai/deepeval)
- Ragas: Apache-2.0, 17k stars; PyPI 0.4.4 released 2026-11-14 — [explodinggradients/ragas](https://github.com/explodinggradients/ragas)
- promptfoo: MIT, 28k stars; npm 0.127.0 published 2026-12-02 — [promptfoo/promptfoo](https://github.com/promptfoo/promptfoo)
- TruLens: MIT, 3.7k stars; PyPI 2.17.0 released 2026-12-04 — [truera/trulens](https://github.com/truera/trulens)
- UpTrain: Apache-2.0, 2.4k stars; PyPI last release 0.7.1 on 2024-05-14 — [uptrain-ai/uptrain](https://github.com/uptrain-ai/uptrain)
- LLM-OASIS: CC-BY-NC-SA-4.0; factuality evaluation data — [Babelscape/LLM-Oasis](https://github.com/Babelscape/LLM-Oasis)
- FaithLens: 105 stars; faithfulness detector with explanations — [S1s-Z/FaithLens](https://github.com/S1s-Z/FaithLens)

Inferences:
- LettuceDetect's span output is the closest checker to sentence-level claim verification with evidence spans. It is also the most recently released.
- MiniCheck and SummaC are sentence/claim-level and fit the verifier shape. HHEM is the only permissively licensed checker with a small CPU-friendly size and a card that states unlimited context. Bespoke-MiniCheck is the non-commercial option.
- Patronus Lynx cannot be used in a commercial tool without a separate license.

Gaps:
- Local-model support for LettuceDetect, AlignScore, and SummaC was not read from code beyond README keywords.
- Runtime cost and per-claim latency were not measured.
- Only the HHEM card was read; the HHEM-2.1-Open gated page was not reachable.

### 5. Combined long-document summarization with per-claim verification or citations

Takeaway: No runnable project found that combines long-document summarization with per-claim verification against quoted evidence in a single pipeline. Closest in design: CAHM (hierarchical merge plus citation-aligned generation plus faithfulness metrics; MIT but research code with 3 stars), attribute-first-then-generate (span-attributed summaries; Apache-2.0, 33 stars), and sui-1 (inline citations for long-form summaries; paper only, no repo or weights located in this pass). Verifiers (LettuceDetect, MiniCheck, HHEM) and claim-based faithfulness benchmarks (FABLES, LLM-OASIS) exist as separate pieces.

Cited findings:
- CAHM: hierarchical merge with citations, AlignScore/SummaC evaluation — [Leonard907/CAHM](https://github.com/Leonard907/CAHM)
- Attribute First, then Generate: span-level attribution in summaries — [lovodkin93/attribute-first-then-generate](https://github.com/lovodkin93/attribute-first-then-generate)
- FABLES: claim-level faithfulness labels for book-length summaries — [mungg/FABLES](https://github.com/mungg/FABLES)
- LongCite: sentence-level citations for long-context QA — [THUDM/LongCite](https://github.com/THUDM/LongCite)
- LettuceDetect: span-level grounding checks against context — [KRLabsOrg/LettuceDetect](https://github.com/KRLabsOrg/LettuceDetect)
- sui-1: 24B model with inline citations; paper claims 84% judge accuracy vs 43–56% for baselines (authors' own numbers) — [arXiv 2601.08472](https://arxiv.org/abs/2601.08472)

Inferences:
- The consumer's combination (hierarchical merge plus sentence-level claim verification against quoted evidence) is not present as a single open project in this search. CAHM is the nearest codebase; its generation-time citation alignment could be adapted, and a separate verifier would be needed for per-claim checks.

Gaps:
- Search queries were limited to the set in the Verification log. The GitHub search API and repo-level code search were not reachable.
- Activity and maintenance status for CAHM and attribute-first-then-generate were not confirmed.

## Next steps (not done in this pass)
- Confirm commit dates for UNCONFIRMED repos (RAPTOR, LLMxMapReduce, LongCite, Kotaemon, Open Notebook, CAHM, attribute-first-then-generate, gpt-summarizer, graph-of-agents) once GitHub repo pages or commit APIs are reachable.
- Locate the sui-1 repo and HF weights, and check their license.
- Read the Haystack "Calculating a Hallucination Score" cookbook.
- Read the HHEM-2.1-Open gated page (needs access) and the Granite Guardian 3.2 5B card (rate-limited during this pass).
- Read the LongCite, Kotaemon, and ExtAgents license files from another source, or confirm their license in the repo README.

## Verification log (2026-12-10)

Method note: the github.com repo pages and api.github.com both returned 403 "GitHub access to this repository is not enabled for this session" for every repo tried. Raw README and LICENSE files, PyPI, npm, Hugging Face, and shields.io star badges worked. `git ls-remote` returned refs for langchain. Shallow clones were refused by the permission layer, and that refusal was not retried.

Pages and endpoints fetched:
- github.com repo pages for 27 tracked repos: 403 for all.
- raw.githubusercontent.com README.md for 27 repos: 200 for all. LICENSE: 200 for 19 repos. 404 on main and master for RAPTOR, LongCite, Kotaemon, Lynx, cognitivetech, DeepEval, ExtAgents.
- raw.githubusercontent.com README and LICENSE for the additional repos (Fact-checking-via-Raw-Evidence, LLM-Oasis, FaithLens, attribute-first-then-generate, gist-any-article, Cerebras inference-examples, WebCiteS, FABLES, CAHM, rjesh-git, ClaimCheck): 200 for README, LICENSE 200 for some.
- shields.io star JSON for 40+ repos.
- PyPI JSON: langchain, llama-index-core, haystack-ai, dspy, deepeval, ragas, trulens, uptrain, lightrag-hku, graphrag, lettucedetect, summac, minicheck (200); alignscore (404).
- npm: promptfoo.
- Hugging Face API and raw READMEs: vectara/hallucination_evaluation_model (200, after 429 retry), ibm-granite/granite-guardian-3.3-8b (200, after 429 retry), bespokelabs/Bespoke-MiniCheck-7B (200), PatronusAI Lynx 8B and 70B (200 API; raw README 8B 200; 70B raw 200). vectara/HHEM-2.1-Open (401). ibm-granite/granite-guardian-3.2-5b (429, not retried successfully).
- Framework docs: python.langchain.com/docs/tutorials/summarization/ (now a RAG tutorial); docs.langchain.com/llms.txt and llms-full.txt (index); docs.langchain.com LangChain knowledge-base and LangGraph overview pages; docs.llamaindex.ai response synthesizers page, TreeSummarize API reference, DocumentSummaryIndex API reference, index guide (200). DocSummary example page (404). haystack.deepset.ai cookbook index and legal-analysis recipe (200). docs.haystack.deepset.ai/docs/summarizer (404).
- ReadAgent: read-agent.github.io (200). No GitHub link found in its HTML.

Search queries used (WebSearch):
- "ReadAgent human-inspired reading agent gist memory Google code repository"
- "verified summarization grounded summary citations llm github"
- "faithful summarization pipeline claim verification summary github open source"
- "summarize long document with citations per claim verification llm open source project"
- "summarize with citations llm github"
- "claim verification summary github repository llm"
No query returned a repo that combines long-document summarization with per-claim verification in one pipeline.

Corrections (old → new):
- Patronus Lynx license: "llama3 license (per HF card)" → CC-BY-NC-4.0 for the 8B and 70B weights (HF card and tags). Repo license: UNCONFIRMED → no license file (LICENSE 404) and no license in README.
- Patronus Lynx repo stars: UNCONFIRMED → 47.
- LangChain, LlamaIndex, Haystack, DSPy activity: UNCONFIRMED → Active (PyPI or npm releases dated 2026-10 to 2026-12, see table rows 1–4).
- LlamaIndex and LangChain stars: 150.6k → 151k; 53.2k → 53k (same stars within rounding).
- DSPy stars: 39.5k → 39k.
- LettuceDetect latest release: 0.2.2 (July 5, 2026) → 0.2.3 (PyPI, 2026-08-13).
- Ragas stars: 16.6k → 17k; activity UNCONFIRMED → Active (PyPI 0.4.4, 2026-11-14). PyPI metadata lists code at vibrantlabsai/ragas.
- DeepEval stars: 20.2k → 20k; activity UNCONFIRMED → Active (PyPI 4.3.7, 2026-12-01). Repo LICENSE 404 on main: "Apache-2.0" → Apache-2.0 per PyPI only; repo file unverified.
- promptfoo stars: 28.2k → 28k; activity UNCONFIRMED → Active (npm 0.127.0, 2026-12-02).
- TruLens activity: UNCONFIRMED → Active (PyPI 2.17.0, 2026-12-04).
- UpTrain activity: UNCONFIRMED → Likely inactive (PyPI last release 0.7.1, 2024-05-14).
- SummaC activity: UNCONFIRMED → Likely inactive (PyPI last release 0.0.4, 2023-10-06).
- MiniCheck: UNCONFIRMED → Active (PyPI 0.4.0, 2026-07-30). License: repo LICENSE is Apache-2.0; PyPI metadata says MIT. Kept the repo file.
- Open Notebook stars: 42.7k → 43k.
- Haystack, GraphRAG, LightRAG, BooookScore, Vectara leaderboard: stars unchanged within rounding (Haystack 27k; GraphRAG 37k; LightRAG 41k; BooookScore 133; leaderboard 3.3k).
- RAPTOR license: MIT → UNCONFIRMED (LICENSE 404 on main and master).
- LongCite license: Apache-2.0 → UNCONFIRMED (LICENSE 404 on main and master).
- Kotaemon license: Apache-2.0 → UNCONFIRMED (LICENSE 404 on main).
- ExtAgents: LICENSE 404 on main (added to UNCONFIRMED).
- cognitivetech license: UNCONFIRMED (LICENSE 404 on main); stars 627.
- gpt-summarizer: license UNCONFIRMED → MIT (LICENSE). Stars 20. Ollama confirmed in README (14 mentions).
- LettuceDetect license: MIT confirmed (LICENSE and PyPI).
- AlignScore: MIT confirmed (LICENSE). No PyPI package found.
- SummaC: Apache-2.0 confirmed (LICENSE).
- Vectara leaderboard: Apache-2.0 confirmed (LICENSE).
- Notes said LettuceDetect "Active (release within 12 months)": kept Active with the corrected date.
- "Checked" stars note in the header: stars were read from github.com pages → now read from shields.io.
- Section 4 note "LettuceDetect … latest release 0.2.2" corrected to 0.2.3.
- Section 2 note "Ragas: 16.6k" corrected to 17k.
- Section 3 note "Open Notebook: 42.7k" corrected to 43k.

Additions:
- ReadAgent (row 28): paper, ICML 2024, authors, no official repo; third-party code rows 39–40.
- HHEM (row 29): Apache-2.0, 109.6M params, T5-base, unlimited context, CPU RAM figure.
- Bespoke-MiniCheck-7B (row 30): CC-BY-NC-4.0; base internlm2_5-7b-chat; not permissive.
- Granite Guardian 3.3 8B (row 31): Apache-2.0, 8.17B params; safety guardian.
- Lynx model rows (row 23): weights, sizes, license.
- New candidates from search (rows 32–44): attribute-first-then-generate, CAHM, FABLES, WebCiteS, LLM-OASIS, FaithLens, Fact-checking via Raw Evidence, gist-any-article, Cerebras inference-examples, rjesh-git, ClaimCheck, sui-1 (paper only), DAVinCI (repo unreachable).

Still UNCONFIRMED, and why:
- Commit or release dates for RAPTOR, LLMxMapReduce, LongCite, Kotaemon, Open Notebook, gpt-summarizer, cognitivetech, graph-of-agents, ExtAgents, CAHM, attribute-first-then-generate, WebCiteS, FABLES, FaithLens, LLM-OASIS, Fact-checking via Raw Evidence, gist-any-article, Cerebras examples, rjesh-git, ClaimCheck, AlignScore (no PyPI package), Lynx repo, Bespoke repo. Reason: github.com repo pages and commit APIs are blocked for this session; no registry package to date from.
- Repo license for RAPTOR, LongCite, Kotaemon, DeepEval, ExtAgents, cognitivetech, Lynx repo, Fact-checking via Raw Evidence, gist-any-article, ClaimCheck, FaithLens. Reason: LICENSE file 404 or absent on main and master.
- Local-model support (Ollama, llama.cpp, vLLM) for LettuceDetect, AlignScore, SummaC, HHEM beyond the card, and most standalone apps: README keywords only, not read from code.
- sui-1 repo and HF weights: not located in search results; paper claims are the authors' own.
- HHEM-2.1-Open gated page (401); Granite Guardian 3.2 5B (rate-limited, not fetched).
- Chain of Agents official repo: none found (unchanged).
- Stars: shields.io values are rounded and may lag the GitHub page by a few hundred.

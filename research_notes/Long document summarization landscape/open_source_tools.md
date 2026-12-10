# Open-source tools for long-document summarization and faithfulness checking

Checked: 2026-12-10. Stars are approximate, read from github.com repo pages (rounded). Commit dates are only shown on some pages; where a date is missing, the project is marked UNCONFIRMED for activity.

Method limits: the GitHub REST API returned 403 for this session ("GitHub access to this repository is not enabled"), so metadata came from WebFetch of github.com pages. Pages often omit release dates and commit dates, and some Releases sections were empty. Items found only in search snippets are marked as such. Framework docs (LangChain, LlamaIndex, Haystack, DSPy summarization recipes) were NOT read in depth; that part of the brief is open.

## Inventory

Activity: "Active" = commit dated within the last 12 months (confirmed). "Inactive" = last commit older than 12 months. "UNCONFIRMED" = no commit date seen.

| # | Project | URL | License | Stars (approx) | Last activity seen | Status | Long-input approach | Faithfulness / citations | Local models | Worth borrowing |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | LangChain | https://github.com/langchain-ai/langchain | MIT | 150.6k | Release date not shown | UNCONFIRMED | Not checked in this pass (docs not read) | Not checked | Not checked | Likely the reference for map-reduce/refine recipes; verify in docs |
| 2 | LlamaIndex | https://github.com/run-llama/llama_index | MIT | 53.2k | Release date not shown | UNCONFIRMED | Not checked (TreeSummarize, DocumentSummaryIndex per prior knowledge, unverified) | Not checked | Not checked | Tree-style summary index; verify |
| 3 | Haystack | https://github.com/deepset-ai/haystack | Apache-2.0 | 27.2k | Release date not shown | UNCONFIRMED | Not checked | Not checked | Not checked | Pipeline-as-graph design; general RAG, not summarization-specific |
| 4 | DSPy | https://github.com/stanfordnlp/dspy | MIT | 39.5k | Release date not shown | UNCONFIRMED | N/A (programming framework) | Not checked | Not checked | Optimizing prompts against a metric; could tune a claim-verifier |
| 5 | RAPTOR (reference impl.) | https://github.com/parthsarthi03/raptor | MIT | 1.8k | Commit date not shown (20 commits) | UNCONFIRMED | Recursive tree: chunk, cluster embeddings, summarize clusters, repeat up the tree | Not a faithfulness checker | Not checked | Clustering chunks before summarizing (tree of summaries) |
| 6 | Microsoft GraphRAG | https://github.com/microsoft/graphrag | MIT | 37.0k | Commit dated Dec 10, 2026 (latest commit "fix accesibility issue (#2663)") | Active | Graph extraction, community detection, hierarchical community summaries | Not a faithfulness checker; entity/relationship provenance not verified here | Not checked | Hierarchical community summaries as a map-reduce variant |
| 7 | LightRAG | https://github.com/HKUDS/LightRAG | MIT | 41.1k | Commits dated Dec 10 and Dec 9, 2026 | Active | Graph-based indexing and retrieval (not a summarizer per se) | Includes retrieval diagnostics and an RAGAS-based evaluation path (per commit log) | Not checked | Retrieval diagnostics output (pre/post-rerank) for debugging evidence selection |
| 8 | BooookScore | https://github.com/lilakk/BooookScore | MIT | 133 | Last commit Oct 1, 2024 ("update readme"); master branch page showed no history on one fetch | Inactive (per main-branch commits page) | Package for generating summaries of long-form text (chunk-based; method details not read) | Evaluates summary coherence (per its description) | Not checked | Coherence scoring of summaries as an evaluation step |
| 9 | LLMxMapReduce | https://github.com/thunlp/LLMxMapReduce | Apache-2.0 | 873 | Commit date not shown (42 commits) | UNCONFIRMED | Divide-and-conquer map-reduce for long sequences (per README description) | Not checked | Not checked | Map-reduce with a structured-information merge step |
| 10 | LongCite | https://github.com/THUDM/LongCite | Apache-2.0 | 524 | Commit date not shown (55 commits) | UNCONFIRMED | Long-context QA (not summarization) | Fine-grained citations (sentence-level) in long-context answers | Not checked | Attaching fine-grained citation spans to generated text |
| 11 | Open Notebook | https://github.com/lfnovo/open-notebook | MIT | 42.7k | Release date not shown | UNCONFIRMED | Notebook-style source ingestion; details not read | Not checked | Not checked | Open NotebookLM-style alternative; check its source handling |
| 12 | Kotaemon | https://github.com/Cinnamon/kotaemon | Apache-2.0 | 26.0k | Release date not shown | UNCONFIRMED | RAG over documents; details not read | Not checked | Not checked | Document chat UI with RAG; check citation rendering |
| 13 | MiniCheck | https://github.com/Liyan06/MiniCheck | Apache-2.0 | 234 | Commit date not shown (52 commits) | UNCONFIRMED | N/A (document-claim checker) | Fact-checking of LLM output against grounding documents (EMNLP 2024 per README) | Not checked | Claim-vs-document checking as a verifier step |
| 14 | AlignScore | https://github.com/yuh-zha/AlignScore | MIT | 179 | Commit date not shown (62 commits) | UNCONFIRMED | Chunks long context internally (not checked) | Factual-consistency metric (ACL 2023 per README) | Not checked | Unified consistency scoring between a claim and source |
| 15 | SummaC | https://github.com/tingofurro/summac | Apache-2.0 | 109 | Commit date not shown (43 commits) | UNCONFIRMED | Sentence-level NLI aggregation over document chunks (per paper title/README; not read) | Summary inconsistency detection (TACL) | Not checked | Sentence-to-document NLI aggregation |
| 16 | LettuceDetect | https://github.com/KRLabsOrg/LettuceDetect | MIT | 626 | Latest release 0.2.2, July 5, 2026 | Active (release within 12 months) | N/A | Span-level grounding verification for RAG, code, and tool outputs | Not checked | Span-level (token-span) hallucination marks; closest to per-claim evidence marking |
| 17 | DeepEval | https://github.com/confident-ai/deepeval | Apache-2.0 | 20.2k | Release date not shown | UNCONFIRMED | N/A | Has summarization and faithfulness metrics (per prior knowledge; not read on the page) | Not checked | Test-style evaluation harness; check its summarization metric definition |
| 18 | Ragas | https://github.com/explodinggradients/ragas | Apache-2.0 | 16.6k | Release date not shown | UNCONFIRMED | N/A | Faithfulness metric (claims extracted and checked against context) | Not checked | Claim-extraction-then-verify pattern |
| 19 | TruLens | https://github.com/truera/trulens | MIT | 3.7k | Release date not shown | UNCONFIRMED | N/A | Groundedness evaluation (per prior knowledge; not read) | Not checked | Tracing plus groundedness feedback functions |
| 20 | promptfoo | https://github.com/promptfoo/promptfoo | MIT | 28.2k | Release date not shown | UNCONFIRMED | N/A | Test harness; assertions can call LLM judges | Not checked | Declarative eval configs for regression tests on summaries |
| 21 | UpTrain | https://github.com/uptrain-ai/uptrain | Apache-2.0 | 2.4k | Release date not shown | UNCONFIRMED | N/A | Evaluation checks (context relevance, faithfulness) per prior knowledge | Not checked | Lower priority |
| 22 | Vectara hallucination leaderboard | https://github.com/vectara/hallucination-leaderboard | Apache-2.0 | 3.3k | README says "Last updated November 30, 2026" (not a commit date) | Active per README | Benchmark: summarization of short documents | Uses HHEM-2.3 (commercial) for rankings; references HHEM-2.1-Open | Not checked | Benchmark for judging summaries; HHEM-2.1-Open is a candidate checker |
| 23 | Patronus Lynx | https://github.com/patronus-ai/Lynx-hallucination-detection | Model: llama3 license (per HF card); repo license UNCONFIRMED | UNCONFIRMED | UNCONFIRMED | UNCONFIRMED | N/A | Reference-free RAG hallucination judge (8B and 70B); HaluBench (per authors) | Hosting via vLLM (per NeMo Guardrails docs) | Judge model with HaluBench evaluation |
| 24 | gpt-summarizer (mrseanryan) | https://github.com/mrseanryan/gpt-summarizer | UNCONFIRMED | UNCONFIRMED | UNCONFIRMED | UNCONFIRMED | Multi-file summarization (per search snippet) | Not checked | Ollama supported (per README snippet) | Local-first CLI pattern; not verified |
| 25 | llm-book-summarization / ollama ebook summary (cognitivetech) | https://github.com/cognitivetech/llm-book-summarization | UNCONFIRMED | UNCONFIRMED | Last push Jan 2025 (per aggregator snippet) | Likely inactive | Chunked book summarization to bullets (per snippet) | Not checked | Ollama (per snippet) | Book-to-bullets pattern; unverified |
| 26 | Graph of Agents (code for follow-up paper) | https://github.com/tjoo512/graph-of-agents | UNCONFIRMED | UNCONFIRMED | UNCONFIRMED | UNCONFIRMED | Multi-agent long-context modeling (per arXiv 2509.21848) | Not checked | Not checked | Follow-up to Chain of Agents; not the original |
| 27 | ExtAgents (THUNLP-MT) | https://github.com/THUNLP-MT/ExtAgents | UNCONFIRMED | UNCONFIRMED | UNCONFIRMED | UNCONFIRMED | Multi-agent long-context scaling (per search snippet) | Not checked | Not checked | Different method from CoA |

Not found: an official GitHub repo for the original Chain of Agents paper (arXiv 2406.02818). Search returned only the paper, project page, and Google Research post. Treat any CoA "implementation" as unconfirmed until the paper's own page links one.

Not checked at all (brief asked for them): ReadAgent, Vectara HHEM model repo itself, TruLens/Ragas/DeepEval summarization metric details, LangGraph summarization examples, Haystack summarization example, LlamaIndex TreeSummarize docs, and the 2025–26 tools beyond those above.

## Key questions

### 1. Framework recipes (LangChain/LangGraph, LlamaIndex, Haystack, DSPy)

Takeaway: The repos are very active and widely starred, but I did not read their current long-document docs, so I cannot report what they recommend.

Cited findings:
- LangChain repo: 150.6k stars, MIT, described as "The agent engineering platform." — [LangChain](https://github.com/langchain-ai/langchain)
- LlamaIndex repo: 53.2k stars, MIT, described as "the document processing platform for AI." — [LlamaIndex](https://github.com/run-llama/llama_index)
- Haystack repo: 27.2k stars, Apache-2.0. — [Haystack](https://github.com/deepset-ai/haystack)
- DSPy repo: 39.5k stars, MIT. — [DSPy](https://github.com/stanfordnlp/dspy)

Inferences:
- Framework repos are the lowest-risk dependencies for the consumer's provider-neutral goal, but the summarization recipes still need a docs read before any reuse decision.

Gaps:
- Current map-reduce, refine, and TreeSummarize recommendations were not read. Next step: fetch the LangChain summarization guide, LlamaIndex response-synthesis docs, and Haystack examples.

### 2. Reference implementations of published methods

Takeaway: GraphRAG and LightRAG are the most active (commits on Dec 9–10, 2026). RAPTOR, LLMxMapReduce, and LongCite are older or less-active references. BooookScore appears inactive since Oct 2024. Chain of Agents has no official repo found.

Cited findings:
- GraphRAG: MIT, 37.0k stars, latest commit Dec 10, 2026 — [microsoft/graphrag](https://github.com/microsoft/graphrag); commit list at [commits](https://github.com/microsoft/graphrag/commits/main/)
- LightRAG: MIT, 41.1k stars, commits Dec 9–10, 2026; includes retrieval diagnostics and RAGAS evaluation changes — [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG); [commits](https://github.com/HKUDS/LightRAG/commits/main/)
- RAPTOR: MIT, 1.8k stars, described as a recursive tree of document summaries — [parthsarthi03/raptor](https://github.com/parthsarthi03/raptor)
- BooookScore: MIT, 133 stars, last commit Oct 1, 2024; described as a package for summaries of long-form text and coherence evaluation — [lilakk/BooookScore](https://github.com/lilakk/BooookScore); [commits](https://github.com/lilakk/BooookScore/commits/main/)
- LLMxMapReduce: Apache-2.0, 873 stars, divide-and-conquer map-reduce — [thunlp/LLMxMapReduce](https://github.com/thunlp/LLMxMapReduce)
- LongCite: Apache-2.0, 524 stars, fine-grained citations in long-context QA — [THUDM/LongCite](https://github.com/THUDM/LongCite)
- Chain of Agents: paper at [arXiv 2406.02818](https://arxiv.org/abs/2406.02818); no official repo found in search. Related follow-ups: [graph-of-agents](https://github.com/tjoo512/graph-of-agents), [ExtAgents](https://github.com/THUNLP-MT/ExtAgents) (different methods).

Inferences:
- For the consumer's hierarchical-merge design, RAPTOR's cluster-then-summarize tree and LLMxMapReduce's map-reduce are the closest published shapes. BooookScore's coherence scoring is a candidate evaluation step.

Gaps:
- ReadAgent: no repo checked.
- Chunking details, local-model support, and citation behaviour of each method were not read from code.
- BooookScore activity: the master-branch page showed no history on one fetch; the main-branch page showed Oct 1, 2024. Treated as inactive, but unconfirmed.

### 3. Standalone summarizer apps and local-first tools

Takeaway: Open NotebookLM-style apps (Open Notebook, Kotaemon) are the most-starred and active in this set, but their summarization and citation behaviour was not verified. Small local CLIs appear in search results without checked stats.

Cited findings:
- Open Notebook: MIT, 42.7k stars, "An Open Source implementation of Notebook LM" — [lfnovo/open-notebook](https://github.com/lfnovo/open-notebook)
- Kotaemon: Apache-2.0, 26.0k stars, "RAG-based tool for chatting with your documents" — [Cinnamon/kotaemon](https://github.com/Cinnamon/kotaemon)
- gpt-summarizer: Python CLI, Ollama supported per README snippet, stats UNCONFIRMED — [mrseanryan/gpt-summarizer](https://github.com/mrseanryan/gpt-summarizer)
- Book summarization with Ollama (Mistral-based), last push Jan 2025 per aggregator — [cognitivetech/llm-book-summarization](https://github.com/cognitivetech/llm-book-summarization)

Inferences:
- Very few local-first summarizers appear with both recent activity and clear long-input handling. The consumer's niche (hierarchical merge plus claim verification) looks uncontested in this search, but the search was shallow.

Gaps:
- Paper and book summarizer repos beyond the above were not found. Local-model support was not verified for Open Notebook or Kotaemon.

### 4. Faithfulness and evaluation tooling

Takeaway: Claim-level checkers are available and actively maintained (LettuceDetect, MiniCheck, AlignScore, SummaC), and the eval frameworks (DeepEval, Ragas, promptfoo, TruLens) have large user bases. Most of these were not checked for local-model support or for summarization-specific metrics.

Cited findings:
- LettuceDetect: MIT, 626 stars, latest release 0.2.2 on July 5, 2026, span-level grounding verification — [KRLabsOrg/LettuceDetect](https://github.com/KRLabsOrg/LettuceDetect)
- MiniCheck: Apache-2.0, 234 stars, fact-checking against grounding documents (EMNLP 2024) — [Liyan06/MiniCheck](https://github.com/Liyan06/MiniCheck)
- AlignScore: MIT, 179 stars, factual-consistency metric (ACL 2023) — [yuh-zha/AlignScore](https://github.com/yuh-zha/AlignScore)
- SummaC: Apache-2.0, 109 stars, summary inconsistency detection (TACL) — [tingofurro/summac](https://github.com/tingofurro/summac)
- Vectara hallucination leaderboard: Apache-2.0, 3.3k stars; benchmark on short-document summarization; ranks with HHEM-2.3 (commercial), references HHEM-2.1-Open — [vectara/hallucination-leaderboard](https://github.com/vectara/hallucination-leaderboard)
- Patronus Lynx: reference-free RAG hallucination judge, 8B and 70B; repo [patronus-ai/Lynx-hallucination-detection](https://github.com/patronus-ai/Lynx-hallucination-detection); authors' own benchmark claims, independently unverified — [arXiv 2407.08488](https://arxiv.org/abs/2407.08488); vLLM hosting per [NeMo Guardrails docs](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/third-party/patronus-lynx)
- DeepEval: Apache-2.0, 20.2k stars — [confident-ai/deepeval](https://github.com/confident-ai/deepeval)
- Ragas: Apache-2.0, 16.6k stars — [explodinggradients/ragas](https://github.com/explodinggradients/ragas)
- promptfoo: MIT, 28.2k stars — [promptfoo/promptfoo](https://github.com/promptfoo/promptfoo)
- TruLens: MIT, 3.7k stars — [truera/trulens](https://github.com/truera/trulens)
- UpTrain: Apache-2.0, 2.4k stars — [uptrain-ai/uptrain](https://github.com/uptrain-ai/uptrain)

Inferences:
- LettuceDetect's span-level output is the closest existing match to sentence-level claim verification with evidence spans, and it is the most recently released checker found.
- MiniCheck and SummaC are sentence/claim-level and fit the consumer's verifier shape; both need a check for whether they run on local models.

Gaps:
- Local-model support, runtime cost, and context-length limits were not checked for any checker.
- HHEM-2.1-Open repo and model card were not fetched.
- 2025–26 tools beyond those listed were not searched.

### 5. Combined long-document summarization with per-claim verification or citations

Takeaway: No project found in this pass combines hierarchical long-document summarization with per-claim verification against quoted evidence. The nearest pieces are LongCite (citations in long-context QA), LettuceDetect and MiniCheck (verifiers), and GraphRAG/RAPTOR (hierarchical summaries). This is the main gap to resolve next.

Cited findings:
- LongCite produces sentence-level citations, but for QA rather than summarization — [THUDM/LongCite](https://github.com/THUDM/LongCite)
- LettuceDetect checks spans against provided context — [KRLabsOrg/LettuceDetect](https://github.com/KRLabsOrg/LettuceDetect)

Inferences:
- The consumer's combination appears uncontested in the set checked here. Building the verifier from MiniCheck- or LettuceDetect-style components, with evidence quoting from the LongCite approach, is a plausible path.

Gaps:
- Search for "summary citation verification" and "claim-level summary grounding" repos was not run. Several projects above have unconfirmed citation features.

## Next steps (not done in this pass)
- Read the LangChain, LlamaIndex, and Haystack summarization docs.
- Confirm last commit dates for the UNCONFIRMED repos (LLMxMapReduce, RAPTOR, MiniCheck, AlignScore, SummaC, LongCite, Open Notebook, Kotaemon, DeepEval, Ragas).
- Check local-model support (Ollama, llama.cpp, vLLM) in READMEs for the top checkers and summarizers.
- Search for ReadAgent and any 2025–26 summary-citation projects.

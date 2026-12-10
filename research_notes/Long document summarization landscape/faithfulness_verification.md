# Faithfulness verification and repair for LLM summaries of long documents (2024 – Dec 2026)

*How these notes were sourced (read first).* `arxiv.org` and `llm-aggrefact.github.io` could not be fetched in this session (DNS blocked by the sandbox network policy). Only `github.com` pages were fetched directly, marked **(fetched)**. Every other figure was read from search-engine extracts of the cited primary page (arXiv abstract or HTML, ACL Anthology, Hugging Face model card, vendor page). The URL given is that primary page. **UNCONFIRMED** marks anything that rests only on secondary or aggregator pages, on extracts that disagree with each other, or on 2026 leaderboard snapshots I could not open. Work from before 2024 is marked *foundational*. **Vendor-reported** means the model's own maker ran the evaluation.

## 1. Claim decomposition: FActScore, VeriScore, DnDScore, molecular facts, Claimify and successors. Which granularity suits summaries, and what goes wrong with bad splits?

### Takeaway
Atomic decomposition is not a reliable win. The best evidence (MiniCheck's ablation, *Decomposition Dilemmas* at NAACL 2025, and a 2026 "alignment bottleneck" analysis) shows it helps weaker verifiers, adds noise for strong ones, and costs 2–4× more inference. For summary verification, the best-supported unit is the summary sentence or clause, kept in context (decontextualized or "molecular"). Two steps matter more than the split itself: an explicit selection step that drops non-verifiable content, and an aggregation rule in which any contradicted part defeats the whole.

### Cited Findings
**Foundational**
- *FActScore* (Min et al., EMNLP 2023; foundational) splits text into atomic facts and scores the share supported by a knowledge source. On people biographies it gave ChatGPT 58%, InstructGPT 42% and PerplexityAI 71%. Its automated estimator (retrieval plus a strong LM) had under 2% error in the aggregate score, not per claim. Released as the `factscore` pip package. — [arXiv 2305.14251](https://arxiv.org/abs/2305.14251v1); [arXiv HTML](https://arxiv.org/html/2305.14251)

**Verifiability-aware extraction**
- *VeriScore* (Song, Kim, Iyyer; Findings of EMNLP 2024) extracts only *verifiable* claims. It was built because FActScore and SAFE assume every claim is verifiable, which penalizes hypotheticals and examples. Claims are checked against Google Search results by an LLM. Across 16 models and 8 long-form domains, factuality on one task did not predict factuality on another. Code: github.com/Yixiao-Song/VeriScore. It was designed for open-web verification, not a single long source document. — [ACL Anthology 2024.findings-emnlp.552](https://aclanthology.org/2024.findings-emnlp.552/); [arXiv 2406.19276](https://arxiv.org/abs/2406.19276v1)

**Decontextualization critiques**
- *Molecular Facts* (Gunjal & Durrett, Findings of EMNLP 2024) argues fully atomic facts are the wrong unit. It defines two criteria: *decontextuality* (the claim stands alone) and *minimality* (as little added information as possible). It reports that molecular facts balance minimality with verification accuracy in ambiguous settings. It was developed on biographies. — [ACL Anthology 2024.findings-emnlp.215](https://aclanthology.org/2024.findings-emnlp.215/); [arXiv 2406.20079](https://arxiv.org/abs/2406.20079)
- *DnDScore* (Wanner, Van Durme, Dredze; EMNLP 2025) argues that decomposition and decontextualization pull in opposite directions. It verifies each atomic subclaim *together with* its decontextualized context. The strategy choice changes the factuality score materially. The highest DnDScore (61.51%) came from decontextualizing first, then decomposing, with the decontextualized sentence as context. — [ACL Anthology 2025.emnlp-main.1205](https://aclanthology.org/2025.emnlp-main.1205); [arXiv 2412.13175](https://arxiv.org/abs/2412.13175v1)

**Claimify**
- *Claimify* (Metropolitansky & Larson, Microsoft Research; ACL 2025) runs four stages: sentence splitting, selection, disambiguation, decomposition.
  - It handles referential and structural ambiguity, including separating factual claims from "unverifiable interpretations added by the author".
  - A sentence whose ambiguity it cannot resolve is labelled "Cannot be disambiguated" and excluded, even if it has verifiable parts.
  - It evaluates extraction on entailment, coverage (element-level) and decontextualization. — [ACL Anthology 2025.acl-long.348](https://aclanthology.org/2025.acl-long.348); [arXiv 2502.10855](https://arxiv.org/abs/2502.10855v2); [MSR blog](https://www.microsoft.com/en-us/research/?p=1134179)
- Claimify's reported numbers are **UNCONFIRMED** (secondary summaries only): 99.0% claim entailment (statistically tied with VeriScore; DnD 89.1%) and 87.9% element-level coverage (DnD 76.9%). Its decontextualization figures disagree across summaries (80.6% vs 76.7%/72.5%). — [Emergent Mind topic page](https://www.emergentmind.com/topics/claimify)
- Claimify argues that coverage evaluation should penalize *including unverifiable content*, not only omissions. — [ACL Anthology PDF](https://aclanthology.org/2025.acl-long.348.pdf)

**Does decomposition help?**
- MiniCheck (EMNLP 2024) ablation: decomposing claims into atomic facts gave near-zero change for GPT-4 and mixed changes for specialized checkers. There was "no clear indication" of a consistent gain, while inference cost rose 2–4×. MiniCheck therefore checks without a separate decomposition step and chunks the document instead. — [arXiv 2404.10774](https://arxiv.org/html/2404.10774v2); [ACL Anthology 2024.emnlp-main.499](https://aclanthology.org/2024.emnlp-main.499)
- *Decomposition Dilemmas* (Hu, Long, Wang; NAACL 2025):
  - Claim-level decomposition *raised* ChatGPT's accuracy and *lowered* GPT-4's.
  - It helps on simpler sub-claims and weaker verifiers. For strong verifiers, the added noise offsets the gain, and more sub-claims add more noise.
  - Popular LLM decomposition methods "struggle to consistently improve fact-checking performance". — [ACL Anthology 2025.naacl-long.320](https://aclanthology.org/2025.naacl-long.320); [arXiv 2411.02400](https://arxiv.org/html/2411.02400v2)
- *The Alignment Bottleneck in Decomposition-Based Claim Verification* (arXiv 2602.10380, 2026): decomposition helps only when evidence is aligned at the sub-claim level and sub-claim labels are reliable. Otherwise it degrades verification. — [arXiv 2602.10380](https://arxiv.org/html/2602.10380v1)
- *DecMetrics* (arXiv 2509.04483, 2025) shows decomposition makes scores manipulable:
  - Different decompositions of the same text give different scores.
  - A model that repeatedly paraphrases factual claims can inflate its score.
  - High atomicity over-fragments simple facts into redundant, ambiguous pieces; strict verifiability filtering can drop essential details. — [arXiv 2509.04483](https://arxiv.org/html/2509.04483)

**Summary-specific granularity**
- *FENICE* (2024) aligns summary claims to the source at sentence, paragraph and document granularity using NLI. — [arXiv 2403.02270](https://arxiv.org/pdf/2403.02270)
- *StructScore* (Zhong & Litman, NAACL 2025) found factual errors are more frequent in *complex sentences* and correlate with discourse features. — [ACL Anthology 2025.naacl-long.103](https://aclanthology.org/2025.naacl-long.103)
- *HalluTree* (NewSum 2025) decomposes summaries into subclaims typed as *extractive* (checked by an NLI ensemble) or *inferential* (multi-hop, checked by a generated reasoning program). A summary counts as supported only if **all** verifiable subclaims are supported. Reported "competitive" with Bespoke-MiniCheck on LLM-AggreFact. Code was "to be released upon acceptance"; no release found. — [ACL Anthology 2025.newsum-main.9](https://preview.aclanthology.org/new-sigs/2025.newsum-main.9/)

### Inferences
- For a per-sentence verifier with a strong ~31B model, full atomic decomposition is likely to add cost and noise without accuracy gains (MiniCheck, Decomposition Dilemmas). A split into clauses with context kept (DnDScore and molecular-fact style) matches the evidence better than atomic facts.
- The documented failures of bad splits map onto the tool's two bug classes:
  - Lost context (pronouns, scope, the "according to X" frame) produces false *insufficiently_supported* verdicts. These can cause **true sentences to be removed**.
  - Aggregation that lets an earlier supported clause dominate lets **contradictions inherit support**. HalluTree's rule (supported only if every verifiable part is supported) and a contradiction-dominates ordering (contradicted beats insufficient beats supported) are the documented safeguards.
- Complex, multi-clause sentences are where errors concentrate (StructScore). That argues for clause-level checking exactly where sentences are long or compound, not uniformly.

### Gaps
- No primary study compares sentence, clause and atomic-fact granularity *specifically for LLM summaries of 10k–100k-word sources*. The decomposition studies use short claims, biographies or news (Molecular Facts, DnDScore, Decomposition Dilemmas).
- Claimify's exact metrics could not be read in the primary PDF (arXiv blocked). Whether Microsoft released Claimify code was not confirmed.
- No 2026 successor to Claimify with peer-reviewed results was found.

## 2. Specialized checkers: SummaC, AlignScore, MiniCheck/Bespoke-MiniCheck-7B, HHEM 2.x, Lynx, Granite Guardian, LettuceDetect and 2025–26 checkers. Current LLM-AggreFact standings, and which run locally?

### Takeaway
On LLM-AggreFact (11 datasets, unweighted mean balanced accuracy, BAcc), small checkers caught up with GPT-4-class judges in 2024. The 770M MiniCheck-FT5 scores 75.0 against GPT-4o's 75.9. Bespoke-MiniCheck-7B (77.4) led through 2025. By late 2026, mostly API-only commercial checkers reportedly cluster at 78.7–79.5 (**UNCONFIRMED**), a gain of about 2 points over the 7B open model. On *hard summarization data*, every detector is weak: FaithBench's best is about 58–62% BAcc. Most of these benchmarks use short sources.

### Cited Findings
**LLM-AggreFact benchmark and leaderboard**
- The benchmark aggregates 11 public factual-consistency datasets (closed-book and grounded), with claims mostly generated by recent LLMs. It is on Hugging Face as `lytang/LLM-AggreFact`. The leaderboard launched in August 2024; RAGTruth was added in August 2024. — [MiniCheck GitHub README (fetched)](https://github.com/Liyan06/MiniCheck)
- Leaderboard data file in the official site repo **(fetched)**. Averages are the unweighted mean of 11 dataset BAccs, computed from the file; Claude-3 Opus's stated 74.8 matches.

  | Group | Model (size) | Avg BAcc |
  |---|---|---|
  | Small checkers | SummaC-ZS (0.1B) | 67.7 |
  | | SummaC-CV (0.1B) | 61.0 |
  | | AlignScore (0.4B) | 70.5 |
  | | MiniCheck-DeBERTa-L (0.4B) | 73.1 |
  | | MiniCheck-RoBERTa-L (0.4B) | 73.5 |
  | | MiniCheck-Flan-T5-L (0.8B) | 75.0 |
  | LLM judges | Llama-3.1-8B-Instruct | 70.3 |
  | | Llama-3.1-70B-Instruct | 75.1 |
  | | Llama-3.1-405B-Instruct | 74.4 |
  | | GPT-4o-mini-0718 | 74.0 |
  | | GPT-4o-0513 | 75.9 |
  | | GPT-4-Turbo-0125 | 76.2 |
  | | Mistral-Large 2 | 76.5 |

  The summarization subsets are the hardest. On AggreFact-CNN, MiniCheck-FT5 scores 69.9 and GPT-4o 68.1. This file has no entries for Bespoke-MiniCheck-7B, Granite Guardian, HHEM or Lynx, so it is a legacy snapshot, not the live board. — [llm-aggrefact.github.io repo, scores_data.json (fetched)](https://github.com/llm-aggrefact/llm-aggrefact.github.io/blob/main/scores_data.json)
- **UNCONFIRMED (late-2026 board, snippet only):**
  - nimble-v4-max (Bespoke Labs, 27B) 79.5; Decido-1 Grounding 79.2; Clef 79.0; Decider v1.2 78.7; nimble-v4 (9B) 77.8; Bespoke-MiniCheck-7B 77.4.
  - A third-party paper names TypeSafe's Jev, Cloudflare's Clef, Perplexity's Decider, Liquid AI's d1-ultra and Bespoke's Nimble as the top five.
  - Bespoke says Nimble models are available "via our API service". I found no technical report or open weights for Nimble.
  - — [LLM-AggreFact leaderboard](https://llm-aggrefact.github.io/); [GauntletScore arXiv 2611.22027](https://arxiv.org/abs/2611.22027)

**MiniCheck and Bespoke-MiniCheck-7B**
- *MiniCheck* (Tang, Laban, Durrett; EMNLP 2024):
  - MiniCheck-FT5 (770M) reaches roughly GPT-4 accuracy at more than 400× lower cost.
  - It is trained on GPT-4-synthesized, structured hard examples.
  - API cost on the 13K test set: $107 for GPT-4 and $4.75 for GPT-3.5.
  - — [ACL Anthology 2024.emnlp-main.499](https://aclanthology.org/2024.emnlp-main.499); [arXiv 2404.10774](https://arxiv.org/abs/2404.10774)
- *MiniCheck repo* **(fetched)**:
  - Apache-2.0 code license. Variants: roberta-large, deberta-v3-large, flan-t5-large and Bespoke-MiniCheck-7B.
  - Bespoke-MiniCheck-7B runs the 29K-claim test set in about 30 minutes with prefix caching (55 minutes without) on one A6000 (48 GB).
  - Available on Ollama as `bespoke-minicheck`.
  - "Commercial licensing requires contacting" Bespoke.
  - — [GitHub Liyan06/MiniCheck](https://github.com/Liyan06/MiniCheck)
- *Bespoke-MiniCheck-7B*:
  - Fine-tuned from internlm2_5-7b-chat; licensed CC BY-NC 4.0; default chunk size 32K tokens (configurable).
  - Throughput above 500 docs/min on an A6000 with vLLM; about 200 ms latency per call (vendor-reported).
  - Bespoke reports it at 77.4 on LLM-AggreFact, against 71.8 for HHEM-2.1 (vendor-reported, comparing against a competitor).
  - — [HF model card](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B); [Bespoke product page](https://bespokelabs.ai/bespoke-minicheck)
- *Verifying the Verifiers* (arXiv 2506.13342; v2 February 2026): MiniCheck-7B shows "a notable performance gap" to frontier LLMs on datasets that need complex reasoning. Training on synthetic multi-hop data narrows it. Few-shot o1 was best (macro-F1 88.7 on their cleaned CLEARFACTS set). — [arXiv 2506.13342](https://arxiv.org/abs/2506.13342v1)

**Vectara HHEM**
- *HHEM-2.1-Open* (vendor-reported, model card): Apache-2.0 (gated form); claims "unlimited context length" (HHEM-1.0 was capped at 512 tokens).
  - BAcc: AggreFact-SOTA 76.55, RAGTruth-Summ 64.42, RAGTruth-QA 74.28.
  - RAGTruth-Summ: 64.42 BAcc / 44.83 F1, against GPT-4 zero-shot at 62.62 / 40.59.
  - HHEM-2.1-open was trained on the RAGTruth train set, so RAGTruth is in-distribution for it.
  - The commercial successor is HHEM-2.3 (closed).
  - — [HF model card](https://huggingface.co/vectara/hallucination_evaluation_model); [Vectara HHEM-2.1 blog](https://www.vectara.com/blog/hhem-2-1-a-better-hallucination-detection-model); [FaithJudge arXiv 2505.04847](https://arxiv.org/abs/2505.04847v2)

**Patronus Lynx**
- *Lynx* (Patronus, 2024): fine-tuned from Llama-3 Instruct. HaluBench overall 87.4 (70B) and 84.3 (8B), against 80.1 for Llama-3-70B-Instruct. HaluBench is the authors' own benchmark (about 15k samples). — [arXiv 2407.08488](https://arxiv.org/abs/2407.08488v2)
- Lynx v1.1 8B: 128k max sequence length (the original 8B had 8k); license cc-by-nc-4.0 (seen on the base and GGUF repos; not confirmed on the v1.1 main card). — [HF Lynx-8B-v1.1](https://huggingface.co/PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct-v1.1); [HF Lynx-8B](https://huggingface.co/PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct/tree/main)
- Patronus reports Lynx v2.0 (8B, long-context finance and medicine data) beats Claude-3.5-Sonnet on HaluBench by 2.2 points (vendor-reported). — [Patronus docs](https://docs.patronus.ai/docs/research_and_differentiators/Lynx)
- A third-party benchmark omitted Lynx results on several test sets because Lynx's training data overlapped with them. — [arXiv 2503.21157](https://arxiv.org/pdf/2503.21157)

**IBM Granite Guardian**
- Original paper (NAACL 2025 Industry): AUC 0.854 on RAG-hallucination benchmarks. The 3.0 8B model was best or second-best on several TRUE groundedness datasets. — [arXiv 2412.07724](https://arxiv.org/abs/2412.07724v1)
- IBM says Granite Guardian has "remained in the top 3 on the LLM-AggreFact Leaderboard (as of 10/2/2025)" (vendor-reported; not checked against the board). Granite Guardian 4.1 8B adds "Bring Your Own Criteria". — [IBM Granite Guardian docs](https://www.ibm.com/granite/docs/models/guardian)

**LettuceDetect**
- *LettuceDetect* (KR Labs, arXiv 2502.17125, 2025) is a ModernBERT token classifier trained on RAGTruth.
  - Example-level F1 on RAGTruth: 79.22 for the large model (395M) and about 76.1–76.8 for base (149M); sources differ on the base figure.
  - Comparisons: GPT-4 63.4, Luna 65.4.
  - Span-level F1 for base is about 55.4, so span localization is much weaker than example-level detection.
  - Evaluated in-distribution on RAGTruth (QA, data-to-text, news summaries).
  - — [arXiv 2502.17125](https://arxiv.org/abs/2502.17125v1); [HF model card](https://huggingface.co/KRLabsOrg/lettucedect-large-modernbert-en-v1)

**HallOumi**
- *HallOumi-8B* (Oumi, April 2025): per-sentence verdicts with cited supporting or contradicting context sentences and a rationale. A cheaper classifier variant exists. Fine-tuned from Llama-3.1-8B; license CC-BY-NC-4.0 (because of ANLI data). Macro-F1 77.2 ± 2.2 on Oumi's own groundedness benchmark (vendor-reported); no LLM-AggreFact number found. — [HF HallOumi-8B](https://huggingface.co/oumi-ai/HallOumi-8B); [Oumi blog](https://oumi.ai/blog/posts/introducing-halloumi)

**GauntletScore (2026 preprints)**
- *GauntletScore* (Hobbs & Hinson, arXiv 2611.22027, November 2026; preprint):
  - 79.51 BAcc on the full 29,320-claim test set, statistically indistinguishable from nimble-v4-max (79.45).
  - Uses a fixed Bayesian rule that counts a contradiction only when **two readers agree**, and traces every verdict to stored answers and source passages.
  - 76.45 on AggreFact-CNN.
  - Follow-up *GauntletScore Sovereign* (arXiv 2612.01008): 79.55 using only open-weight models.
  - Not peer-reviewed. Model sizes and cost could not be read. — [arXiv 2611.22027](https://arxiv.org/abs/2611.22027); [arXiv 2612.01008](https://arxiv.org/html/2612.01008)

**Hard summarization data and long inputs**
- *FaithBench* (Vectara and others, NAACL 2025 short) holds human-annotated hallucinations in summaries from 10 modern LLMs, deliberately selected where detectors disagree.
  - Abstract: "most state-of-the-art hallucination detection models have near 50% accuracies".
  - Best BAcc: 62% (F1-macro 57%) in the NAACL version; 58% in arXiv v1.
  - Range in v1: HHEM-1 48.96 up to GPT-4-Turbo zero-shot 57.65.
  - Data: github.com/vectara/FaithBench.
  - — [ACL Anthology 2025.naacl-short.38](https://aclanthology.org/2025.naacl-short.38); [arXiv 2410.13210](https://arxiv.org/html/2410.13210v1)
- *Towards Long Context Hallucination Detection* (Liu et al., AWS/UPenn; Findings of NAACL 2025): a BERT-style encoder with chunked decomposition and learned aggregation. It beats similarly sized models and LLM judges while running much faster. Code: amazon-science/long-context-hallucination-detection. **UNCONFIRMED** (third-party summary): AUC 0.77 vs GPT-4o 0.73 on a BookSum-derived set with *synthetic* labels, about 20× faster. — [ACL Anthology 2025.findings-naacl.436](https://aclanthology.org/2025.findings-naacl.436); [arXiv 2504.19457](https://arxiv.org/abs/2504.19457v1)
- *Fast and Faithful* (arXiv 2603.23508, 2026) extends encoder windows to 32K via RoPE. It reports that truncated 8K baselines struggle on 8K–24K-token documents because evidence can lie anywhere. — [arXiv 2603.23508](https://arxiv.org/pdf/2603.23508)
- *ORION* (Deepchecks, arXiv 2504.15771) pairs per-statement retrieval with a 512-token NLI encoder: response-level F1 0.83 on RAGTruth without training on it (vendor-reported). — [arXiv 2504.15771](https://arxiv.org/abs/2504.15771)

### Inferences
- **Local, permissive-licence candidates:**
  - MiniCheck-FT5 / RoBERTa / DeBERTa (0.4–0.8B; repo Apache-2.0; weight licences not re-checked).
  - HHEM-2.1-open (Apache-2.0, small T5-based).
  - LettuceDetect (149M/395M; licence **UNCONFIRMED**).
  - All run on CPU or a modest GPU. As a cross-family second opinion beside a 31B generator-verifier, they cost little next to an LLM call.
- **Local but non-commercial:** Bespoke-MiniCheck-7B, Lynx-8B and HallOumi-8B (all CC-BY-NC). Granite Guardian 8B's licence was not confirmed here (believed Apache-2.0; **UNCONFIRMED**).
- **The 2026 frontier is API-only:** Nimble, Clef, Decider and Jev do not fit a provider-neutral local tool. GauntletScore Sovereign's open-weight result suggests that multi-reader ensembles of open models can match them.
- LLM-AggreFact averages hide that summarization subsets are hardest (CNN about 65–70) and that the sources are short. A 2-point leaderboard gap is unlikely to matter compared with long-source retrieval errors (see section 4).

### Gaps
- The live LLM-AggreFact board (dates, sizes, licences of the 2026 leaders) could not be opened. All 2026 standings are **UNCONFIRMED**.
- No independent evaluation of HHEM-2.x, Lynx or Granite Guardian on long (10k+ word) summarization sources was found.
- Not verified: CPU latency figures for these checkers, and the LettuceDetect and Granite Guardian licences.

## 3. LLM-as-judge verification: reliability against specialized checkers; self-preference when the generator verifies itself; different verifiers, samples and ensembles; evidence-quoting prompts

### Takeaway
Strong LLM judges match or beat small checkers on reasoning-heavy claims, but no detector dominates across domains. Self-verification is the weak point. Models miss errors in their *own* outputs that they catch in others' outputs (the "self-correction blind spot", about 64.5% failure). Self-preference is strongest exactly when the judge itself erred.

The documented mitigations:
- isolate verification from the generation context (factored or "fresh session" checks);
- use a different model family or a panel;
- give few-shot labelled examples;
- for contradictions, require agreement between independent readers.

No controlled study isolating "quote evidence before verdict" was found.

### Cited Findings
**Judges against specialized checkers**
- Across 6 RAG domains, no evaluator was best everywhere. TLM and LLM-as-judge did well on complex-reasoning tasks; Prometheus did best in science; HHEM is efficient but weaker. The study is by Cleanlab, maker of TLM (affiliation from background knowledge, **UNCONFIRMED** here). — [arXiv 2503.21157](https://arxiv.org/abs/2503.21157)
- *FaithJudge* (Vectara/Waterloo, EMNLP 2025 Industry) found fine-tuned detectors like HHEM have "poor effectiveness" and zero-shot LLM judges only "moderate effectiveness" on FaithBench. Its fix: the judge (o3-mini-high) reads ~9 *human-annotated* responses to the same source before ruling. That gives state-of-the-art human agreement, but it needs annotations per source. — [ACL Anthology 2025.emnlp-industry.54](https://aclanthology.org/2025.emnlp-industry.54); [arXiv 2505.04847](https://arxiv.org/abs/2505.04847v2)
- *Verifying the Verifiers* (arXiv 2506.13342):
  - About 16% of benchmark items are ambiguous or mislabelled, enough to change model rankings.
  - Few-shot examples "significantly improve performance across almost all evaluated LLMs".
  - Small fine-tuned verifiers lag frontier LLMs on multi-hop claims. — [arXiv 2506.13342](https://arxiv.org/abs/2506.13342v1)
- *The Illusion of Progress* (EMNLP 2025): ROUGE-based evaluation of hallucination detectors has very low precision. Under human-aligned (LLM-judge) evaluation, reported detector performance falls by up to 45.9% (Perplexity) and 30.4% (EigenScore). Simple length heuristics rival sophisticated detectors. This concerns intrinsic and uncertainty detectors more than grounded checkers. — [ACL Anthology 2025.emnlp-main.1761](https://aclanthology.org/2025.emnlp-main.1761/); [arXiv 2508.08285](https://arxiv.org/abs/2508.08285v1)
- *On a Scale from 1 to 5* (Expedia; Findings of NAACL 2025): on four travel-domain datasets, GPT-4 gave accurate faithfulness judgements and explanations, and NLI models tuned on synthetic data improved. The paper reports latency and cost trade-offs. — [ACL Anthology 2025.findings-naacl.433](https://aclanthology.org/2025.findings-naacl.433)

**Self-preference and same-model verification**
- *Do LLM Evaluators Prefer Themselves…* (arXiv 2504.03846, revised December 2025): *harmful* self-preference (favouring its own wrong outputs) persists when the evaluator was itself wrong as a generator, and stronger models show more of it in those cases. Long chain-of-thought before the verdict reduces it. — [arXiv 2504.03846](https://arxiv.org/abs/2504.03846v3)
- *Are LLM Evaluators Really Narcissists?* (arXiv 2601.22548, 2026) argues much measured self-preference is false positives on items the judge itself got wrong. — [arXiv 2601.22548](https://arxiv.org/html/2601.22548v2)
- *Self-Preference Bias in LLM-as-a-Judge* (arXiv 2410.21819, 2024): judges favour lower-perplexity (more familiar) text, whether or not they wrote it. — [arXiv 2410.21819](https://arxiv.org/pdf/2410.21819)
- *Blind to the Human Touch* (arXiv 2602.07673, 2026; 9 LLMs, 1B–12B): self-preference on *summaries* is strongest when the model's summaries share few n-grams with human summaries, and appears even in small models. — [arXiv 2602.07673](https://arxiv.org/html/2602.07673v1)
- Contrary null result: arXiv 2611.37292 (2026) found a self-judge within about 1.5 points of panel consensus. The authors note it is one model with no human anchor. — [arXiv 2611.37292](https://arxiv.org/pdf/2611.37292)
- *Self-Correction Bench* (Tsui, arXiv 2507.02778, 2025; NeurIPS 2025 workshop):
  - 14 open non-reasoning models failed to correct errors in their *own* outputs 64.5% of the time on average, yet reliably fixed identical errors attributed to an external source.
  - Appending "Wait" reduced the blind spot by 89.3%.
  - An RL-trained reasoning model did not show it.
  - — [arXiv 2507.02778](https://arxiv.org/abs/2507.02778)
- *Cross-Context Review* (arXiv 2603.12123, March 2026; single-author preprint):
  - A reviewer in a fresh session that sees only the artifact got F1 28.6% on 150 injected errors.
  - Comparisons: same-session self-review 24.6%, repeated self-review 21.7%, context-aware subagent review 23.8%.
  - The follow-up *More Rounds, More Noise* (arXiv 2603.16244) found a second review round generally *hurt*.
  - Absolute scores are low.
  - — [arXiv 2603.12123](https://arxiv.org/abs/2603.12123); [arXiv 2603.16244](https://arxiv.org/pdf/2603.16244)
- *Chain-of-Verification (CoVe)* (Dhuliawala et al., Findings of ACL 2024; preprint 2023, foundational): "factored" variants answer each verification question *without attending to the original draft*, so the model does not copy its own hallucination. Factored variants improved all three tasks. **UNCONFIRMED** (secondary): factor+revise FActScore 71.4 on biographies, against 58.7 for ChatGPT. — [ACL Anthology 2024.findings-acl.212](https://aclanthology.org/2024.findings-acl.212.pdf)
- A 2026 news-summary correction paper notes that self-correction reusing the same model for generation and verification "can reproduce the original reasoning bias". — [arXiv 2608.05302](https://arxiv.org/html/2608.05302v1)

**Ensembles and multiple readers**
- *PoLL* (Verga et al., Cohere, 2024): a panel of three small models from different families (Command R, Haiku, GPT-3.5) correlated better with humans than a single GPT-4 judge, cost over 7× less, and reduced intra-model bias. Tested on QA and chat-style tasks, not long-source faithfulness. — [arXiv 2404.18796](https://arxiv.org/abs/2404.18796v2)
- GauntletScore counts a contradiction only when two readers agree, and reaches top-of-board LLM-AggreFact accuracy (preprint). — [arXiv 2611.22027](https://arxiv.org/abs/2611.22027)
- HalluTree verifies extractive claims with an *ensemble* of lightweight NLI models. — [ACL Anthology 2025.newsum-main.9](https://preview.aclanthology.org/new-sigs/2025.newsum-main.9/)
- *Decomposing judgments into sub-criteria* (arXiv 2604.22891, 2026) reports an average 31.5% reduction in self-preference. — [arXiv 2604.22891](https://arxiv.org/html/2604.22891v2)

**Reliability of judge explanations**
- *The Judge Who Never Admits* (arXiv 2602.07996) and *The Silent Judge* (arXiv 2509.26072) find judges reach decisions for reasons their explanations do not acknowledge. A judge's free-text rationale is therefore not a reliable audit trail unless tied to checkable evidence. — [arXiv 2602.07996](https://arxiv.org/html/2602.07996v1); [arXiv 2509.26072](https://arxiv.org/pdf/2509.26072)

### Inferences
- **Same-model verification is the documented highest-risk configuration.** The literature points to these mitigations, in order of cost:
  1. Verify in a fresh context that excludes the generation prompt and draft, as in CoVe-factored and Cross-Context Review.
  2. Require a reasoning or "Wait" step before the verdict (2504.03846; Self-Correction Bench).
  3. Add a cross-family cheap checker (MiniCheck-FT5, HHEM-2.1-open) as a second reader. Escalate or abstain when the two disagree.
  4. Add a few labelled in-domain examples to the judge prompt (FaithJudge; Verifying the Verifiers).
- **Two-reader agreement on contradiction** (GauntletScore) is a cheap guard against both over-deletion and false contradictions.
- Self-preference is worst where the generator erred. Same-model verification is therefore least reliable on exactly the sentences that need catching.

### Gaps
- No study was found that measures self-verification *of summary faithfulness against a long source* using the same ~30B open model, or that compares quote-first with verdict-first prompts in a controlled ablation (a search returned none).
- FaithJudge and PoLL were evaluated on short sources (RAG passages, news, QA).

## 4. Long-source verification: evidence spread across a book or report. FABLES findings, evidence retrieval per claim, 2025–26 work on 50k+ word sources, multi-hop or global claims, and omission detection

### Takeaway
Claims that need *indirect reasoning across a narrative* (events, character states, relationships) are the hardest. Every automatic configuration tested on book-length sources was unreliable:
- FABLES: LLM raters failed to reliably flag unfaithful claims, even with the full book.
- NoCha: GPT-4o 55.8%; no open model above chance on global-reasoning pairs.
- Short-form metrics give inconsistent scores on semantically equivalent long-document summaries; wider context windows help unevenly.

Retrieval designs vary: fixed chunks, adaptive expansion, discourse chunks, retrieve-then-NLI-then-LLM cascades. None is validated on 50k+ words with human labels beyond FABLES and NoCha. Omission detection exists but is mostly clinical and immature.

### Cited Findings
**FABLES and NoCha**
- *FABLES* (Kim et al., COLM 2024):
  - Data: 3,158 claim-level faithfulness annotations on LLM summaries of 26 books published in 2023–24, at a cost of $5.2K.
  - Most unfaithful claims concern events and character or relationship states, and generally *require indirect reasoning over the narrative to invalidate*.
  - "All of our metric configurations struggle to reliably identify unfaithful claims." The best fed much of the book to a long-context LLM with a single claim.
  - Configurations compared: no evidence, human evidence, BM25-retrieved passages, full book. Full-book prompting was tested only on a 7-book subset because of cost.
  - Annotators often flagged *omissions* of key events, details and themes.
  - — [arXiv 2404.01261](https://arxiv.org/abs/2404.01261v2); [GitHub mungg/FABLES](https://github.com/mungg/FABLES)
- *STORYSUMM* (2024): the FABLES-style approach with GPT-4 was the best automatic method, at about 67% BAcc; human experts were only about 2 points higher. Short stories, not books. — [arXiv 2407.06501](https://arxiv.org/pdf/2407.06501)
- *NoCha* (Karpinska et al., EMNLP 2024):
  - 1,001 minimal pairs of true and false claims about 67 recent novels; credit only if both members of a pair are labelled correctly.
  - The largest share of pairs needs global reasoning over the whole book.
  - No open-weight model was above chance; GPT-4o was best at 55.8%.
  - Models were much better on sentence-level-retrieval pairs than on global ones.
  - The full dataset is not released (copyright).
  - — [arXiv 2406.16264](https://arxiv.org/abs/2406.16264); [GitHub marzenakrp/nocha](https://github.com/marzenakrp/nocha)

**Retrieval and context strategies (2023–25)**
- *LongDocFACTScore* (2023, foundational): scores each summary sentence against its most similar source sentences plus neighbours, without truncating the source. — [arXiv 2309.12455](https://arxiv.org/pdf/2309.12455)
- *InFusE* (2024): finds the best premise for each summary sentence by successively expanding source sentences under NLI. — [ACL Anthology 2024.findings-acl.841](https://aclanthology.org/2024.findings-acl.841.pdf)
- *StructScore* (NAACL 2025): discourse-inspired source chunking plus discourse-weighted aggregation. Gains on DiverSumm, LongSciVerify, LongEval and LegalSumm. Code released. — [ACL Anthology 2025.naacl-long.103](https://aclanthology.org/2025.naacl-long.103)
- *Stress Testing Factual Consistency Metrics for Long-Document Summarization* (Mujahid, Wright, Augenstein; ACL 2026):
  - Six reference-free metrics were stress-tested with seven meaning-preserving perturbations on sci-fi, legal and scientific long-document benchmarks.
  - They gave *inconsistent scores for semantically equivalent summaries*.
  - Most benefit from broader retrieval windows, with domain variation.
  - Reliability *drops for information-dense claims that overlap large parts of the source*.
  - Code: zainmujahid/metricEval-longSum.
  - — [ACL Anthology 2026.acl-long.1472](https://aclanthology.org/2026.acl-long.1472/); [arXiv 2511.07689](https://arxiv.org/abs/2511.07689)
- A deep-research hallucination evaluation (arXiv 2601.22984, 2026) uses a cascade: 15-sentence chunks, bge-m3 retrieval with a threshold, a reranker, then NLI as gatekeeper. Entailment with confidence above 0.99 is final; ambiguous cases go to an LLM judge. — [arXiv 2601.22984](https://arxiv.org/pdf/2601.22984)
- *HallDetect* (INLG 2026) picks the best entailing and best contradicting chunk independently across five chunking granularities, and exposes a claim-to-evidence-span map. — [ACL Anthology 2026.inlg-long.26](https://aclanthology.org/2026.inlg-long.26.pdf)
- MiniCheck and Bespoke-MiniCheck chunk long documents (default 32K chunks for the 7B) and aggregate per chunk. — [HF Bespoke-MiniCheck-7B](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B)
- Long-context encoders: AWS chunk-and-aggregate (Findings of NAACL 2025) and the 32K RoPE encoder (arXiv 2603.23508). The latter reports that 8K-truncated baselines fail on 8–24K-token documents. — [arXiv 2504.19457](https://arxiv.org/abs/2504.19457v1); [arXiv 2603.23508](https://arxiv.org/pdf/2603.23508)

**2025–26 benchmarks and multi-hop work**
- *LongNovel* (arXiv 2608.18082, 2026): a bilingual (Chinese–English), multi-scale benchmark for hallucination detection in long-novel summarization, with four length levels and eight hallucination types. "Challenging for current models"; scores not read. — [arXiv 2608.18082](https://arxiv.org/pdf/2608.18082)
- *Hallucination Detection in Long-Form Text…* (Findings of ACL 2026): the LHD benchmark plus multi-hop reasoning over hyper-relational knowledge graphs. — [ACL Anthology 2026.findings-acl.1673](https://aclanthology.org/2026.findings-acl.1673/)
- HalluTree routes *inferential* (multi-hop) claims to a generated reasoning program instead of NLI. — [ACL Anthology 2025.newsum-main.9](https://preview.aclanthology.org/new-sigs/2025.newsum-main.9/)

**Omission detection**
- *Detecting Omissions in LLM-Generated Medical Summaries* (EMNLP 2025 Industry): EmbedKDECheck, combining embeddings with anomaly detection; French medical data. — [ACL Anthology 2025.emnlp-industry.22](https://aclanthology.org/2025.emnlp-industry.22)
- A general-domain comprehensiveness study (arXiv 2510.07926, 2025) compares NLI-based, QA-based and end-to-end LLM methods for finding source atomic facts missing from a summary. — [arXiv 2510.07926](https://arxiv.org/pdf/2510.07926v1)
- *OmitEHR* (arXiv 2611.19343): reference-free, $0.03–0.13 per discharge summary. — [arXiv 2611.19343](https://arxiv.org/pdf/2611.19343)
- *COVERAGE-TRACE* (arXiv 2611.25539): source-side counterfactual tracing; names semantic invariance as the open problem. — [arXiv 2611.25539](https://arxiv.org/pdf/2611.25539)
- *Benouaklil et al.* (INLG 2026): a graded omission benchmark with known deleted-fact rates. — [ACL Anthology 2026.inlg-long.77](https://aclanthology.org/2026.inlg-long.77/)

### Inferences
- **Per-sentence quote-based verification fits local, extractive claims.** It will systematically mark FABLES-type claims (event sequences, character states, causal or thematic statements) as *insufficiently_supported*, because no single quote supports them.
- **Removing those sentences biases the summary** toward extractive trivia and strips the global content readers most want. That interacts directly with over-deletion.
- **Options, in rising cost:**
  1. Tag claims as extractive or inferential, as HalluTree does. Allow multi-quote support from separate locations for inferential claims.
  2. Widen retrieval (multiple chunks, adaptive expansion) before declaring insufficiency (Stress Testing; InFusE).
  3. Escalate inferential claims to a long-context pass instead of deleting them (FABLES' best configuration).
- **Omission is invisible to sentence-level verification.** It needs a separate source-side check, such as source atomic facts or section coverage against the summary. Given the target 25–50% compression ratio, this check matters, but tooling is immature.

### Gaps
- Apart from FABLES, NoCha and LongNovel (scores unread), no human-labelled evaluation of *claim verification against 50k+ word sources* was found for 2025–26. In particular, there is none for non-fiction reports.
- No study compares retrieval, provenance tracking (keeping chunk-to-summary lineage) and full-context verification head-to-head at book length. FABLES did a partial comparison on a 7-book subset.
- The 2026 omission papers were read only as abstracts or snippets.

## 5. Quote- or span-grounded verification: do exact supporting quotes improve precision? Exact-match problems and fuzzy alignment

### Takeaway
Pointing to *source spans* (rather than free-text rationale) is the common design of the most auditable 2025–26 checkers: HallOumi, HallDetect, GauntletScore, LettuceDetect spans. LLM-generated "quotes" are often fabricated, so they must be checked in code. However, no controlled study was found showing that a *quote requirement* improves verifier precision.

Practice converges on layered matching: exact match, then normalized, then fuzzy with a lower-confidence flag. Thresholds are project-specific, and published work on PDF artifacts (ligatures, hyphenation) in verification is essentially absent.

### Cited Findings
**Checkers that cite evidence**
- HallOumi returns, per sentence, the context sentences that support or contradict it, plus a rationale (vendor-reported quality). — [HF HallOumi-8B](https://huggingface.co/oumi-ai/HallOumi-8B)
- HallDetect (INLG 2026) exposes a claim-to-evidence-span mapping using the best entailing and best contradicting chunk. — [ACL Anthology 2026.inlg-long.26](https://aclanthology.org/2026.inlg-long.26.pdf)
- GauntletScore defines auditability as tracing each verdict to stored answers and *source passages*. — [arXiv 2611.22027](https://arxiv.org/abs/2611.22027)
- LettuceDetect localizes unsupported *answer* spans (tokens above a 0.5 threshold, merged), but span-level F1 (about 55) is far below example-level F1 (about 76–79). — [arXiv 2502.17125](https://arxiv.org/abs/2502.17125v1)

**Fabricated quotes and matching practice**
- A practitioner reports that many LLM-produced "quotes" never appeared in the source while reading as credible. They recommend storing source-span pointers and checking them in code, not with a second LLM (blog; anecdotal). — [DEV Community](https://dev.to/hannune/how-i-caught-my-llm-fabricating-its-own-evidence-1i8d)
- Layered matching practice (blog): exact match, then normalized (collapse whitespace, unify quotation marks), then split elided quotes at "…" and match each fragment. OCR-style fuzzy near-matches count only as a weaker result. — [DEV Community](https://dev.to/olivier-coreprose/when-nonfiction-lies-engineering-lessons-from-ai-fabricated-quotes-in-the-future-of-truth-28h7)
- *OpenNovelty* (arXiv 2601.01576, 2026) verifies quotes with difflib SequenceMatcher. A quote is verified if similarity exceeds 0.6 with an anchor of at least 20 characters; failures get `found=false`. — [arXiv 2601.01576](https://arxiv.org/pdf/2601.01576)
- *TimeStampEval* (arXiv 2511.11594) uses a fuzzy-matching step to improve retrieval of quoted spans. — [arXiv 2511.11594](https://arxiv.org/pdf/2511.11594)

**Evidence that span checking is not enough**
- Judges "often reach consistent decisions for reasons they never acknowledge". A verified quote plus a verdict does not prove the verdict *follows* from the quote. — [arXiv 2602.07996](https://arxiv.org/html/2602.07996v1)
- *Mixed-context hallucination* (Findings of ACL 2025): many judge misclassifications came from relying on *intrinsic knowledge* instead of the supplied context. That is the failure an evidence-first design targets, but the paper does not test quoting. — [ACL Anthology 2025.findings-acl.847](https://aclanthology.org/2025.findings-acl.847.pdf)

### Inferences
- **A quote-overlap rule mainly guards against fabricated evidence**, not wrong inference. It does nothing for claims that are true but need synthesis across spans (section 4), and those will fail a per-clause quote-overlap rule. Allowing multiple non-contiguous quotes per clause, plus an "inferential" path, avoids penalizing correct global statements.
- **Normalization choices are engineering, not literature-backed.** Unicode NFKC folds ligature code points (U+FB01 "ﬁ" becomes "fi"); this is standard Unicode behaviour, not sourced in this session. De-hyphenating line breaks risks merging true hyphenated compounds. Ellipsis-splitting and a minimum anchor length (OpenNovelty uses 20 characters) are the only concrete published parameters found.
- **Treat fuzzy matches as weaker evidence**: e.g. "supported, low confidence", never silently equal to an exact match.

### Gaps
- No peer-reviewed ablation of quote-required against quote-free verification (precision and recall) was found.
- No published study of PDF artifacts (ligatures, soft hyphens, line-end hyphenation, headers and footers) as a cause of false "unsupported" verdicts was found.
- No benchmark for quote-span grounding was found.

## 6. Repairing flagged content: RARR, CoVe, factual error correction for summaries, FactEdit-style editing and 2025–26 work. Rewrite vs delete, and the risk of over-deletion

### Takeaway
The repair literature has measured over-correction since RARR: attribution alone can be gamed by replacing text, so *preservation* must be scored alongside it. Iterative critic-editor loops with chain-of-thought (locate span, then classify error, then edit) raise faithfulness, about 50% between first and last rounds on news. Conservative thresholds (touch only confident contradictions) are the 2026 guard against damaging faithful text.

Direct evidence on rewrite vs delete, or on how deletion affects coverage in long summaries, is thin.

### Cited Findings
**Foundational methods**
- *RARR* (Gao et al., 2022/ACL 2023, foundational) researches evidence and revises unsupported content with *minimal edits*, measuring both attribution and *preservation*. The authors note an adversarial editor could reach 100% attribution by swapping in retrieved text, which is why preservation is needed. — [arXiv 2210.08726](https://arxiv.org/abs/2210.08726v3)
- **UNCONFIRMED** (secondary survey): on Natural Questions, the supervised editor EFEC gained 12.9 attribution points but preserved intent in only 16.0% of cases; RARR gained 8.0 points with 90.0% preserved. — [arXiv 2401.01313](https://arxiv.org/pdf/2401.01313)
- *FactEdit* (Balachandran et al., EMNLP 2022, foundational): 20% of training data is original *correct* summaries, teaching the editor not to "over-correct" accurate text. — [Lacuna summary (secondary)](https://lacuna.tiptreesystems.com/work/correcting-diverse-factual-errors-in-abstractive-summarization-via-post-editing/wrk_975d059c63fb7ce444249b10be9bb84f)
- *CompEdit* (compression-based post-editing, foundational) *deletes* unsupported entities. A later comparison notes this inflates ROUGE relative to LLM rewriting editors. — [arXiv 2501.11273](https://arxiv.org/html/2501.11273v1)

**2025–26 work**
- *Multi-round, Chain-of-thought Post-editing for Unfaithful Summaries* (Lee, Li, Ouyang; arXiv 2501.11273, January 2025):
  - The LLM acts as both critic and editor in a loop: judge, edit if unfaithful, re-judge.
  - CoT prompts locate the error span, categorize the error type and explain it.
  - About 50% improvement between first and final rounds, with a higher editing success rate than prior work.
  - It can still output incorrect summaries.
  - Evaluated on news (short).
  - — [arXiv 2501.11273](https://arxiv.org/html/2501.11273v1)
- *Correcting Hallucinations in News Summaries* (FEVER workshop 2025): CoVe and RARR on SummEdits. In the gold-article setting, normalized edit distance was 0.49 for CoVe and 0.21 for RARR, so few-shot RARR preserves far more of the original. — [ACL Anthology 2025.fever-1.9](https://aclanthology.org/2025.fever-1.9.pdf); [arXiv 2506.19607](https://arxiv.org/html/2506.19607v1)
- *MECV* (cross-platform verification for news summaries; arXiv 2608.05302, 2026): the contradiction threshold is set so that *no faithful summary is touched*. Cross-source agreement reduces over-correction. It warns that same-model self-correction reproduces bias. — [arXiv 2608.05302](https://arxiv.org/html/2608.05302v1)
- *PoCO* (EMNLP 2025; grammatical error correction, not summaries) deliberately over-corrects for recall, then filters to keep only correct edits. This is the inverse design: separate the edit-proposal and edit-acceptance stages. — [ACL Anthology 2025.emnlp-main.1431](https://aclanthology.org/2025.emnlp-main.1431.pdf)

**Iterating repairs**
- *More Rounds, More Noise* (2026): repeated cross-context review rounds generally hurt. This is consistent with a single rewrite attempt rather than open-ended loops. — [arXiv 2603.16244](https://arxiv.org/pdf/2603.16244)

### Inferences
- **The tool's "one rewrite, then delete" policy** matches the evidence that extra review rounds add noise. Deletion is the highest-risk action, because:
  - the verifier is weakest on inferential and global claims (section 4);
  - self-verification is biased (section 3);
  - deletion has no preservation counterpart.
- **Over-deletion guards with literature backing:**
  1. Delete only on *contradicted*, or on insufficient support confirmed by a second, independent reader or a widened retrieval pass (MECV's "never touch faithful" threshold; GauntletScore's two-reader rule).
  2. Score preservation as well as faithfulness: track the share of originally-supported content removed per run (RARR).
  3. Re-verify the rewrite against the *same* evidence, and never let a rewrite inherit the original sentence's verdict.
  4. Prefer minimal-edit rewrites (RARR-style), which preserve more than CoVe-style full rewrites.
- **Coverage cost of deletion:** at 25–50% compression, each deleted sentence is a larger share of a section's coverage. An omission check after repair (section 4) would detect coverage collapse.

### Gaps
- No study was found that quantifies rewrite vs delete for faithfulness *and* coverage in long-document summaries, or that measures true-content over-deletion rates under self-verification.
- The 2025 repair studies use short news (SummEdits, CNN/XSum-style).
- Exact RARR and EFEC preservation numbers and CoVe's biography numbers were not read in primary text.

## 7. Non-checkable content: subjective, editorial, framing or transitional sentences, and abstention or calibration thresholds

### Takeaway
2025 work formalizes non-checkable content as explicit categories rather than forcing a verdict:
- Claimify drops sentences it cannot disambiguate and separates author interpretation from fact.
- VeriScore extracts only verifiable claims.
- *Gray Zone* adds "No-Fact" and "Out-Dependent" (needs outside knowledge) labels.

Inter-annotator agreement is low for highly abstractive or subjective text. Threshold practice in the literature is conservative: accept entailment automatically only at very high confidence (above 0.99) and escalate ambiguous cases to a stronger judge.

### Cited Findings
**Category schemes**
- Claimify's selection stage removes non-verifiable sentences. Its disambiguation treats "unverifiable interpretations added by the author" as a structural ambiguity to separate from facts. Sentences with unresolvable ambiguity are excluded ("Cannot be disambiguated"). — [ACL Anthology 2025.acl-long.348](https://aclanthology.org/2025.acl-long.348)
- VeriScore extracts only verifiable claims, so it does not penalize hypotheticals or examples. — [ACL Anthology 2024.findings-emnlp.552](https://aclanthology.org/2024.findings-emnlp.552/)
- *The Gray Zone of Faithfulness* (Ding et al., arXiv 2510.21118, 2025):
  - Annotation ambiguity in unfaithfulness benchmarks comes from the ill-defined boundary of *permissible external knowledge*.
  - It adds an **Out-Dependent** category and a **No-Fact** class for non-verification-worthy sentences, e.g. conversational closers.
  - It builds VeriGray (2,044 sentences) and reports that even GPT-5 hallucinates in about 6% of summary sentences.
  - — [arXiv 2510.21118](https://arxiv.org/abs/2510.21118v3)
- *Verifying the Verifiers* filters ambiguous and subjective statements (pure opinion or preference) out of fact-verification benchmarks. About 16% ambiguous or mislabelled items were enough to change rankings. — [arXiv 2506.13342](https://arxiv.org/abs/2506.13342v1)
- *Trust but Verify* (RANLP 2025 survey): studies "consistently report low IAA, especially for highly abstractive summaries". — [ACL Anthology 2025.ranlp-1.74](https://aclanthology.org/anthology-files/pdf/ranlp/2025.ranlp-1.74.pdf)

**Thresholds and calibration**
- Example cascade: NLI entailment above 0.99 is final; anything ambiguous goes to an LLM judge. — [arXiv 2601.22984](https://arxiv.org/pdf/2601.22984)
- MECV sets its contradiction threshold so that no faithful summary is altered. — [arXiv 2608.05302](https://arxiv.org/html/2608.05302v1)
- Stress Testing (ACL 2026) recommends "context-aware calibration", because metric scores shift under meaning-preserving rewrites and with information density. — [arXiv 2511.07689](https://arxiv.org/abs/2511.07689)

### Inferences
- **The tool's *not_meaningfully_verifiable* verdict aligns with No-Fact and Claimify's selection step.** The literature adds two cautions:
  1. Framing or editorial sentences often *embed* checkable claims ("the report's central and alarming finding is X"). Claimify splits interpretation from fact rather than exempting the whole sentence.
  2. "Out-Dependent" content, true only with world knowledge outside the source, should be its own class. Otherwise it is either wrongly deleted as unsupported or wrongly passed.
- **An exemption class is a loophole without a check on its rate.** A generator that verifies itself could drift toward labelling claims "not verifiable". Track the share of sentences per summary given this verdict, and spot-check them with the second reader.
- **Calibration evidence favours asymmetric thresholds**:
  - a high bar for automatic *supported* (to catch hallucinations);
  - an even higher bar, or two-reader agreement, for *contradicted* leading to deletion (to prevent over-deletion);
  - escalation for the middle band rather than a single cutoff.

### Gaps
- No study was found on how *summary* verifiers should treat transitional, framing or evaluative sentences specifically in long-document summaries.
- No published calibration thresholds for a ~30B open model as a faithfulness verifier were found.
- No evidence on whether "not verifiable" labels are abused under self-verification was found.

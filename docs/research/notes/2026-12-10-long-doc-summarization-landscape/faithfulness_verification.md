# Faithfulness verification and repair for LLM summaries of long documents (2024 – Dec 2026)

*Sourcing conventions.*
- **[verified: …]** means the claim was checked against the primary document. Papers (arXiv/ACL PDFs), Hugging Face model cards and the live LLM-AggreFact page were fetched with `curl` on 2026-12-10; the tag names the table or section. Full list in the Verification log at the end.
- Untagged claims come from search-engine extracts of the cited page.
- **UNCONFIRMED** marks claims resting only on secondary pages, or that could not be matched in the primary text.
- **Vendor-reported** means the model's maker ran the evaluation.
- Work before 2024 is labelled *foundational*.

## 1. Claim decomposition: FActScore, VeriScore, DnDScore, molecular facts, Claimify and successors. Which granularity suits summaries, and what goes wrong with bad splits?

### Takeaway
Atomic decomposition is not a reliable win. In MiniCheck's ablation it moved LLM-AggreFact accuracy by −3.3 to +1.2 points across checkers while roughly doubling GPT-4 cost. *Decomposition Dilemmas* (NAACL 2025) found it helps weak verifiers and hurts strong ones.

For summary verification, the evidence favours:
- sentence- or clause-level units kept in context (decontextualized or "molecular");
- an explicit *selection* step that sets aside non-verifiable content. Removing Claimify's selection stage cut its element-level coverage F1 from 83.7 to 54.4;
- an aggregation rule in which any unsupported or contradicted part defeats the whole sentence.

### Cited Findings
**Foundational**
- *FActScore* (Min et al., EMNLP 2023; foundational) splits text into atomic facts and scores the share supported by a knowledge source. On people biographies it gave ChatGPT 58%, InstructGPT 42% and PerplexityAI 71%. The automated estimator had under 2% error in the *aggregate* score, not per claim. Released as a pip package. — [arXiv 2305.14251](https://arxiv.org/abs/2305.14251v1)

**Verifiability-aware extraction**
- *VeriScore* (Song, Kim, Iyyer; Findings of EMNLP 2024) extracts only *verifiable* claims. FActScore and SAFE wrongly assume every claim is verifiable. Claims are checked against Google Search results by an LLM. Over 16 models and 8 domains, factuality on one task did not predict another. Open-web verification, not a single long source; code on GitHub. — [ACL Anthology 2024.findings-emnlp.552](https://aclanthology.org/2024.findings-emnlp.552/)

**Decontextualization critiques**
- *Molecular Facts* (Gunjal & Durrett, Findings of EMNLP 2024) argues fully atomic facts are the wrong unit. It sets two criteria: *decontextuality* (the claim stands alone) and *minimality* (little added information). Molecular facts balance minimality and verification accuracy in ambiguous settings. Built on biographies. [verified: abstract] — [ACL Anthology 2024.findings-emnlp.215](https://aclanthology.org/2024.findings-emnlp.215/); [arXiv 2406.20079](https://arxiv.org/abs/2406.20079)
- *DnDScore* (Wanner, Van Durme, Dredze; EMNLP 2025) says decomposition and decontextualization conflict. It verifies each subclaim *together with* its decontextualized context. The best configuration was decontextualize → decompose, with the decontextualized sentence as context: 61.51% DnDScore. [verified: results table, "Decontext → Decomp 61.51"] — [ACL Anthology 2025.emnlp-main.1205](https://aclanthology.org/2025.emnlp-main.1205); [arXiv 2412.13175](https://arxiv.org/abs/2412.13175v1)

**Claimify (Microsoft, ACL 2025)**
- Four stages: sentence splitting, selection, disambiguation, decomposition. Disambiguation handles referential and structural ambiguity, including separating factual claims from "unverifiable interpretations added by the author". [verified: §3]
- Sentences with unresolvable ambiguity are labelled "Cannot be disambiguated" and excluded. That was 2.4–5.4% of sentences, depending on the model (DeepSeek-V3 2.4%, gpt-4o 3.2%, mistral-large 5.4%). [verified: §3 footnote 7]
- Entailment of extracted claims: 99.0% (DnD 89.1%). [verified: entailment table]
- Element-level coverage: accuracy 87.9% and macro-F1 83.7% (DnD accuracy 76.9%). [verified: §5.2]
- Decontextualization "desirable" outcomes: 80.6 (Google) / 80.5 (Bing), against 78.2–79.3 for DnD, SAFE and VeriScore. Only a small edge, not significant against VeriScore on Bing (p = 0.159). [verified: Table 3]
- Ablation: **removing Selection drops element-level coverage from 83.7 to 54.4**; removing Disambiguation drops it to 75.9. [verified: ablation table]
- Only a dataset release is announced (aka.ms/claimify-dataset); I found no code release.
- — [ACL Anthology 2025.acl-long.348](https://aclanthology.org/2025.acl-long.348); [arXiv 2502.10855](https://arxiv.org/abs/2502.10855v2)

**Does decomposition help?**
- *MiniCheck* (Tang, Laban, Durrett; EMNLP 2024), §7: "claim decomposition is not needed in our settings", and "decontextualization doesn't help on our benchmark". [verified: §7, Tables 4–5]
  - Setup: each claim was split into atomic facts (typically 2–4 per claim) and counted as supported only if all facts were.
  - Accuracy change with decomposition: GPT-4 +0.3, MiniCheck-FT5 −1.4, AlignScore +1.1, SummaC-CV −3.3, SummaC-ZS +1.2.
  - Cost on the 13K test set: $212 with decomposition vs $107 without for GPT-4; $161 with decontextualization.
  - — [arXiv 2404.10774](https://arxiv.org/abs/2404.10774)
- *Decomposition Dilemmas* (Hu, Long, Wang; NAACL 2025): decomposition *raised* ChatGPT's accuracy and *lowered* GPT-4's. It helps weaker verifiers on simpler sub-claims, but extra sub-claims add retrieval and decomposition noise that offsets gains. [verified: §1 and §5] — [ACL Anthology 2025.naacl-long.320](https://aclanthology.org/2025.naacl-long.320); [arXiv 2411.02400](https://arxiv.org/html/2411.02400v2)
- *The Alignment Bottleneck…* (arXiv 2602.10380, 2026): the inconsistent results come from two overlooked factors, *evidence alignment* and *sub-claim error profiles*. Decomposition helps only with sub-claim-aligned evidence and reliable sub-claim labels. [verified: abstract] — [arXiv 2602.10380](https://arxiv.org/abs/2602.10380)
- *DecMetrics* (arXiv 2509.04483, 2025): scores vary with how many atomic claims a decomposer produces; paraphrase repetition can inflate claim-level scores; high atomicity over-fragments simple facts. — [arXiv 2509.04483](https://arxiv.org/html/2509.04483)

**Summary-specific granularity**
- *FENICE* (Findings of ACL 2024) aligns summary claims to the source at sentence, paragraph and document level with NLI. — [arXiv 2403.02270](https://arxiv.org/pdf/2403.02270)
- *StructScore* (Zhong & Litman, NAACL 2025): factual errors in long-document summaries "are more common in complex sentences" and are linked to discourse features. [verified: abstract] — [ACL Anthology 2025.naacl-long.103](https://aclanthology.org/2025.naacl-long.103)
- *HalluTree* (NewSum 2025) splits summaries into *extractive* subclaims (checked by AlignScore and MiniCheck-FT5) and *inferential* subclaims (checked by an LLM-generated reasoning chain). A summary is supported only if all verifiable subclaims are. [verified: §3, Table 1]
  - Mean BAcc over 5 LLM-AggreFact subsets: HalluTree 74.6 vs Bespoke-MiniCheck-7B 76.1, MiniCheck-FT5 73.5, GPT-4o 72.6. It *trails* Bespoke-MiniCheck on average despite the "competitive" framing.
  - — [ACL Anthology 2025.newsum-main.9](https://aclanthology.org/2025.newsum-main.9.pdf)
- Bespoke-MiniCheck-7B's card advises splitting multi-sentence claims into sentences before checking. [verified: HF card] — [HF card](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B)

### Inferences
- **For a strong ~31B verifier, atomic decomposition is likely cost without accuracy.** MiniCheck's GPT-4 gained only +0.3 at double the cost. Clause-level checking with sentence context (DnDScore and molecular-fact style) fits the evidence better.
- **Bad splits map onto the tool's two bug classes**:
  - Lost context (pronouns, the "according to X" frame, scope) produces false *insufficiently_supported* verdicts, so **true sentences get removed**.
  - Aggregation that lets an earlier supported clause dominate lets **contradictions inherit support**. The documented safeguard is HalluTree's and MiniCheck's all-parts-must-hold rule, plus a dominance order (contradicted > insufficient > supported).
- **Use clause-level checking where errors concentrate**: StructScore finds them in complex sentences, so split long or compound sentences rather than every sentence.
- **Selection matters more than the splitting method.** Claimify's ablation shows it: a sentence-typing step before verification has the largest measured effect.

### Gaps
- No primary study compares sentence, clause and atomic granularity *for LLM summaries of 10k–100k-word sources*. The evidence comes from biographies, news, QA and RAG.
- No peer-reviewed 2026 successor to Claimify was found.

## 2. Specialized checkers: SummaC, AlignScore, MiniCheck/Bespoke-MiniCheck-7B, HHEM 2.x, Lynx, Granite Guardian, LettuceDetect and 2025–26 checkers. Current LLM-AggreFact standings, and which run locally?

### Takeaway
On the live LLM-AggreFact board (51 entries, read 2026-12-10), nine systems cluster at 78.5–79.6 mean BAcc. The leaders are 2026 multi-reader engines (GauntletScore) and "decision models", several of them **open-weight under Apache-2.0**: Clef 27B, Clef-Flash 9B, Decido-1 26B-A4B, and Decider v1.2 27B (gated repo).

The best older open checkers: Bespoke-MiniCheck-7B (77.4, non-commercial), Granite Guardian 3.3 8B (76.5, Apache-2.0), FactCG-DeBERTa-L (75.6, 0.4B), MiniCheck-FT5 (75.0, 0.8B, MIT) and HHEM-2.1-open (71.8, 0.1B, Apache-2.0).

Leaderboard gains are about 2 points over 2024. On the summary subset most like this use case (AggreFact-CNN: full news articles against multi-sentence summaries), nearly all systems sit at 61–70. On human-hard summarization data (FaithBench), the best detector reaches about 62% BAcc. Almost all of these benchmarks use short sources.

### Cited Findings
**Live leaderboard** [verified: llm-aggrefact.github.io HTML]

Averages are the unweighted mean of the 11 per-dataset BAccs embedded in the page; the page shows one decimal. The page carries no update date. The Sovereign paper says the highest listed average on 28 Nov 2026 was 79.5, so the Sovereign row was added after that.

| Model | Size | Avg | CNN | Licence / weights |
|---|---|---|---|---|
| GauntletScore Sovereign 1.0 | n/a | 79.55 | 75.1 | proprietary |
| GauntletScore | n/a | 79.5 | 76.5 | proprietary |
| nimble-v4-max (Bespoke) | 27B | 79.45 | 67.6 | API |
| Decido-1 Grounding | n/a | 79.18 | 70.1 | |
| Clef (Cloudflare) | 27B | 79.05 | 67.3 | |
| Decider v1.2 (Perplexity) | 27B | 78.73 | 65.5 | |
| Jev 1.13.0 (TypeSafe) | n/a | 78.7 | 67.2 | |
| Decido-1 | 26B, 4B active | 78.53 | 69.7 | |
| d1-ultra (Liquid AI) | n/a | 78.47 | 63.9 | |
| nimble-v4 | 9B | 77.76 | 67.8 | |
| Bespoke-MiniCheck-7B | 7B | 77.41 | 65.5 | |
| Claude-3.5 Sonnet | n/a | 77.21 | 67.6 | |
| Clef Flash | 9B | 76.55 | 61.0 | |
| Granite Guardian 3.3 | 8B | 76.49 | 67.0 | |
| Drex v1.5 | 9B | 76.48 | 65.8 | |
| Mistral-Large 2 | 123B | 76.48 | 64.8 | |
| GPT-4o-2024-05-13 | n/a | 75.92 | 68.1 | |
| FactCG-DeBERTa-L | 0.4B | 75.63 | 70.1 | |
| Qwen2.5-72B-Instruct | 72B | 75.57 | 63.6 | |
| MiniCheck-Flan-T5-L | 0.8B | 75.0 | 69.9 | |
| QwQ-32B-Preview | 32B | 71.77 | n/a | |
| HHEM-2.1-open | 0.1B | 71.76 | 62.8 | |
| AlignScore | 0.4B | 70.48 | 52.4 | |
| Llama-3.1-8B-Instruct | 8B | 70.27 | n/a | |
| SummaC-ZS | 0.1B | 67.68 | 51.1 | |

— [LLM-AggreFact leaderboard](https://llm-aggrefact.github.io/)

**2026 open-weight "decision models"** [verified: HF cards]

These are general typed-question classifiers, not dedicated fact-checkers. They return a probability per option in one forward pass, with no text generation. Their LLM-AggreFact scores are submissions to the board, not independent replications.
- **Clef** (Cloudflare): 27B, post-trained from Qwen3.8-27B, Apache-2.0, default max input 16,384 tokens, tested on one H200. **Clef-Flash**: 9B from Qwen3.5-9B, Apache-2.0. — [HF Cloudflare/clef](https://huggingface.co/Cloudflare/clef); [HF Cloudflare/clef-flash](https://huggingface.co/Cloudflare/clef-flash)
- **Decider v1.2** (Perplexity): 27B on Qwen3.8-27B, Apache-2.0, but "the repository is private: authenticate with a Hugging Face token that has access". Needs about 52 GiB of BF16 weights. Trained on sequences up to about 32k tokens; longer inputs are only spot-checked. — [HF perplexity-ai/pplx-decider-v1.2](https://huggingface.co/perplexity-ai/pplx-decider-v1.2)
- **Decido-1**: Gemma-4-26B-A4B plus a LoRA, Apache-2.0 weights and code.
  - Runs on a laptop CPU (32 GB+ RAM) via GGUF: about 4.1 s CPU / 1.1 s Mac GPU on an M4 Pro for a 1k-token document with 5 questions (vendor-reported).
  - The card warns its probabilities are calibrated on held-out tasks, "not on your data".
  - — [HF decido-ai/decido-1-26b-a4b](https://huggingface.co/decido-ai/decido-1-26b-a4b)
- **Drex v1.5** (Nace.AI): 9B, "nace-ai-open-rail-m" licence, 16k context by default and up to 131k. Vendor-reported long-document accuracy: 89.5% at 8k–32k tokens and 93.4% at 32k–128k, against 76.5% / 78% when truncated to 8k (task mix unspecified). — [HF nace-ai/drex-v1.5](https://huggingface.co/nace-ai/drex-v1.5)
- **Nimble** (Bespoke): the leaderboard links only to Bespoke's API console. No technical report was found.

**GauntletScore** (Hobbs & Hinson, Genstrata Inc.; arXiv 2611.22027, 17 Nov 2026; preprint) [verified: abstract, §3–4]
- 79.51 BAcc on all 29,320 test claims (95% CI 78.47–80.53), level with nimble-v4-max (79.45).
- Method: typed closed questions go to independent "readers" from different providers, and a fixed Bayesian rule combines the answers. **A contradiction counts only when two readers agree.** Every verdict is traceable to stored answers and passages.
- **Readers are unnamed**: A and B are "commercial decision models", C is "a general-purpose frontier model". C was still needed on about four claims in five; A+B alone settled 20% of claims at 98.7% accuracy.
- Best on AggreFact-CNN: 76.45, against 70.1 for the next best and 63.9–67.8 for the top six. This is the format closest to long summaries.
- Benchmark mode disables retrieval.
- — [arXiv 2611.22027](https://arxiv.org/abs/2611.22027)

**GauntletScore Sovereign 1.0** (arXiv 2612.01008, 1 Dec 2026) [verified: abstract, §1]
- 79.55 using three open-weight judges served on one GPU. The paired difference from the hosted version is +0.04 (CI −0.76 to +0.83).
- It approved fewer unsupported claims (20.61% vs 22.83%) but also kept fewer supported ones (79.72% vs 81.86%).
- **Base models, prompts, thresholds and training data are undisclosed or proprietary**, so the result cannot be reproduced.
- — [arXiv 2612.01008](https://arxiv.org/abs/2612.01008)

**MiniCheck** (EMNLP 2024) [verified: §6.2, Tables 3–4]
- MiniCheck-FT5 (770M) "has almost the same performance as GPT-4 but is more than 400 times cheaper".
- Cost on the 13K test set: $0.24 at $0.8/GPU-hr, against $107 for GPT-4 and $4.75 for GPT-3.5 via API.
- MiniCheck-FT5 weights are MIT-licensed [verified: HF card]; the repo is Apache-2.0 [verified: GitHub].
- — [arXiv 2404.10774](https://arxiv.org/abs/2404.10774); [HF lytang/MiniCheck-Flan-T5-Large](https://huggingface.co/lytang/MiniCheck-Flan-T5-Large); [GitHub Liyan06/MiniCheck](https://github.com/Liyan06/MiniCheck)

**Bespoke-MiniCheck-7B** [verified: HF card, GitHub README]
- Licence **CC BY-NC 4.0** (commercial use by contacting Bespoke).
- Documents need chunking only above 32K tokens.
- Above 500 docs/min on one A6000 with vLLM; the 29K-claim test set takes about 30 min with prefix caching.
- Available on Ollama as `bespoke-minicheck`.
- — [HF card](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B); [GitHub](https://github.com/Liyan06/MiniCheck)
- *Verifying the Verifiers* (arXiv 2506.13342) found that MiniCheck 7B trails few-shot o1 especially on complex-reasoning datasets; synthetic multi-hop training data helps. [verified: §1] — [arXiv 2506.13342](https://arxiv.org/abs/2506.13342)

**HHEM-2.1-Open** (Vectara; vendor-reported) [verified: HF card]
- Apache-2.0; flan-t5-base backbone; "unlimited context length" (HHEM-1.0 was capped at 512).
- Under 600 MB RAM, about 1.5 s per 2k-token input on a modern x86 CPU.
- BAcc: AggreFact-SOTA 76.55 (below HHEM-1.0's 78.87), RAGTruth-Summ 64.42 (GPT-4 zero-shot 62.62), RAGTruth-QA 74.28.
- RAGTruth was in its training data, per the FaithJudge paper.
- The commercial successor HHEM-2.3 is closed.
- — [HF vectara/hallucination_evaluation_model](https://huggingface.co/vectara/hallucination_evaluation_model); [arXiv 2505.04847](https://arxiv.org/abs/2505.04847)

**Patronus Lynx** (arXiv 2407.08488) [verified: Table 3]
- HaluBench overall accuracy: Lynx-70B 87.4, **Lynx-8B 82.9**, GPT-4o 86.5, GPT-4-Turbo 85.0, Llama-3-70B-Instruct 80.1.
- HaluBench is the authors' own benchmark, and Lynx-70B beats GPT-4o by only 0.9 points on it.
- v1.1 8B: 128k max sequence, **cc-by-nc-4.0**. [verified: HF card]
- Patronus's Lynx v2.0 claims are vendor-reported and were not verified.
- — [arXiv 2407.08488](https://arxiv.org/abs/2407.08488v2); [HF Lynx-8B-v1.1](https://huggingface.co/PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct-v1.1)

**IBM Granite Guardian**
- 3.3 8B: Apache-2.0, a hybrid thinking/non-thinking judge with a pre-baked "groundedness" criterion; 76.49 on the board. [verified: HF card; leaderboard] — [HF ibm-granite/granite-guardian-3.3-8b](https://huggingface.co/ibm-granite/granite-guardian-3.3-8b)
- IBM's "top 3 as of 10/2/2025" claim is vendor-reported and was not checked. As of December 2026 it ranks about 14th. — [IBM docs](https://www.ibm.com/granite/docs/models/guardian)

**LettuceDetect** (KR Labs, arXiv 2502.17125) [verified: Table 2, licence text]
- ModernBERT token classifier (up to 8k tokens), **MIT** licence.
- Example-level F1 on RAGTruth: large 79.22, base 76.07. Per task: data-to-text 88.5 but **summarization only 59.7 (large) / 50.5 (base)**.
- The fine-tuned RAG-HAT LLM scores higher overall (83.9), so "state of the art" applies among encoders.
- Out of distribution on LLM-AggreFact subsets (HalluTree Table 1): LettuceDetect-large averages 68.1, with CNN 58.3.
- — [arXiv 2502.17125](https://arxiv.org/abs/2502.17125); [HF card](https://huggingface.co/KRLabsOrg/lettucedect-large-modernbert-en-v1); [ACL Anthology 2025.newsum-main.9](https://aclanthology.org/2025.newsum-main.9.pdf)

**HallOumi-8B** (Oumi, 2025)
- Per-sentence verdicts with cited context sentences and a rationale.
- **CC-BY-NC-4.0** "due to ANLI data". [verified: HF card]
- Vendor-reported macro-F1 77.2 ± 2.2 on Oumi's own benchmark; not on the LLM-AggreFact board.
- — [HF oumi-ai/HallOumi-8B](https://huggingface.co/oumi-ai/HallOumi-8B)

**Hard summarization data and long inputs**
- *FaithBench* (NAACL 2025): human-annotated hallucinations in summaries from 10 modern LLMs. "All hallucination detectors are found to correlate poorly with human-annotated ground truth, with the best balanced accuracy and F1-macro score at 62% and 57%." (arXiv v1 reported 58%.) [verified: NAACL abstract] — [ACL Anthology 2025.naacl-short.38](https://aclanthology.org/2025.naacl-short.38)
- *Towards Long Context Hallucination Detection* (AWS/UPenn; Findings of NAACL 2025): a chunk-and-aggregate BERT-style encoder on a BookSum-derived set with **synthetic** (LLM-inserted) hallucinations. [verified: Tables 2–3]
  - BAcc: 67.22, against 57.42 for zero-shot GPT-4o-mini (labelled "GPT-4o") and 53.99 for RefChecker.
  - Precision is only 54.5 (recall 73.2); about 20× faster than the LLM baseline.
  - The AUC figures (0.77 vs 0.73) I earlier took from a third-party summary are **not in the paper** and are withdrawn.
  - — [arXiv 2504.19457](https://arxiv.org/abs/2504.19457)
- *Fast and Faithful* (arXiv 2603.23508, 2026): encoder windows scaled to 32K tokens, because classifiers with ~8K windows truncate evidence in 15K–30K-token contracts. [verified: abstract, §1] — [arXiv 2603.23508](https://arxiv.org/abs/2603.23508)

### Inferences
- **Local, commercially usable second readers** beside a 31B generator-verifier:
  - MiniCheck-FT5 (0.8B, MIT; 75.0);
  - FactCG-DeBERTa-L (0.4B; 75.6; licence not checked);
  - HHEM-2.1-open (0.1B, Apache-2.0, CPU-friendly; 71.8);
  - Granite Guardian 3.3 8B (Apache-2.0; 76.5);
  - Decido-1 (Apache-2.0, CPU-capable MoE; 78.5);
  - Clef-Flash 9B / Clef 27B (Apache-2.0; 76.6 / 79.1).

  The decision models need their own runtimes and are general classifiers. Their grounding accuracy *on long sources* is untested apart from Drex's vendor long-context claim.
- **Non-commercial**: Bespoke-MiniCheck-7B, Lynx and HallOumi are all CC-BY-NC.
- **The summary-relevant number is AggreFact-CNN, not the average.** Only GauntletScore (76.5), FactCG and Decido-1 Grounding (70.1) and MiniCheck-FT5 (69.9) reach about 70 or more. Several 2026 leaders are *below* MiniCheck-FT5 on CNN (Clef 67.3, Decider 65.5).

### Gaps
- No independent (non-vendor) evaluation of the 2026 decision models, HHEM-2.x, Lynx or Granite Guardian on 10k+ word summarization sources was found.
- Nimble, Jev, d1-ultra and Decido-1 Grounding have no public technical reports that I could locate.
- FactCG's licence was not checked.

## 3. LLM-as-judge verification: reliability against specialized checkers; self-preference when the generator verifies itself; different verifiers, samples and ensembles; evidence-quoting prompts

### Takeaway
Strong LLM judges match or beat small checkers on reasoning-heavy claims, but no evaluator wins across domains, and few-shot examples help almost every LLM judge.

Self-verification is the weak point:
- non-reasoning models fail to fix 64.5% of errors in their *own* outputs that they fix when the same errors are attributed elsewhere;
- harmful self-preference is concentrated where the judge itself erred;
- a second review in the *same* session made results worse.

Mitigations with evidence:
- factored verification that cannot see the draft (CoVe);
- a fresh context (Cross-Context Review), with modest and partly non-significant gains;
- reasoning before the verdict;
- heterogeneous panels;
- two-reader agreement on contradictions (GauntletScore).

No controlled study isolates "quote the evidence first".

### Cited Findings
**Judges against specialized checkers**
- *Real-Time Evaluation Models for RAG* (Sardana, arXiv 2503.21157): across six RAG domains, no evaluator won everywhere. TLM and LLM-as-judge did well on reasoning tasks; Prometheus did best in science. [verified: abstract]
  - Possible conflict of interest: the author lists San Jose State University, but the benchmark code is in **Cleanlab's** repository, and TLM is Cleanlab's product.
  - — [arXiv 2503.21157](https://arxiv.org/abs/2503.21157)
- *FaithJudge* (Vectara/Waterloo; EMNLP 2025 Industry): fine-tuned detectors such as HHEM have "poor effectiveness" on FaithBench. The judge (o3-mini-high) is given "the other nine annotated summaries" of the same source as context, which raises agreement with humans. This needs human annotations per source. [verified: §4, results tables] — [ACL Anthology 2025.emnlp-industry.54](https://aclanthology.org/2025.emnlp-industry.54); [arXiv 2505.04847](https://arxiv.org/abs/2505.04847)
- *Verifying the Verifiers* (arXiv 2506.13342; v2 2026): [verified: §1]
  - About 16% of benchmark items are ambiguous or mislabelled, enough to reorder rankings.
  - Few-shot examples improved 11 of 12 LLMs; few-shot o1 was best.
  - Small fine-tuned verifiers lag on multi-hop claims.
  - — [arXiv 2506.13342](https://arxiv.org/abs/2506.13342)
- *The Illusion of Progress* (EMNLP 2025): ROUGE-based evaluation of hallucination detectors has very low precision. Under human-aligned evaluation, detector performance drops by up to 45.9% (Perplexity) and 30.4% (EigenScore), and length heuristics rival complex detectors. [verified: abstract] — [ACL Anthology 2025.emnlp-main.1761](https://aclanthology.org/2025.emnlp-main.1761/)

**Self-preference and same-model verification**
- *Do LLM Evaluators Prefer Themselves…* (arXiv 2504.03846): [verified: abstract]
  - Stronger models' self-preference is *mostly legitimate*: they really are better.
  - *Harmful* self-preference persists when the evaluator erred as a generator, and stronger models show more of it in those cases; they "struggle to recognize when they are wrong".
  - Long chain-of-thought before the verdict reduces harmful self-preference.
  - — [arXiv 2504.03846](https://arxiv.org/abs/2504.03846)
- *Are LLM Evaluators Really Narcissists?* (arXiv 2601.22548): much measured self-preference is false positives on items the judge got wrong. — [arXiv 2601.22548](https://arxiv.org/html/2601.22548v2)
- *Blind to the Human Touch* (arXiv 2602.07673; 9 LLMs, 1B–12B): judges prefer their own summaries more when those overlap less with human summaries. [verified: abstract] — [arXiv 2602.07673](https://arxiv.org/abs/2602.07673)
- Contrary null result (arXiv 2611.37292): a single self-judge was within about 1.5 points of panel consensus. — [arXiv 2611.37292](https://arxiv.org/pdf/2611.37292)
- *Self-Correction Bench* (Tsui, arXiv 2507.02778): 14 open non-reasoning models showed a **64.5%** average "self-correction blind spot". Appending "Wait" reduced it by 89.3%. [verified: abstract, §1] — [arXiv 2507.02778](https://arxiv.org/abs/2507.02778)
- *Cross-Context Review* (arXiv 2603.12123, 2026; single author; 30 artifacts, 150 injected errors): [verified: abstract, Table 2]
  - A fresh-session review (F1 28.6%) robustly beat a *second review in the same session* (21.7%; p < 0.001).
  - Averaged over runs, it was **not** significantly ahead of a single same-session review (27.1%; p = 0.26) or a context-aware subagent (23.8%; p = 0.057).
  - Absolute F1 is low.
  - Follow-up arXiv 2603.16244: more review rounds add noise.
  - — [arXiv 2603.12123](https://arxiv.org/abs/2603.12123); [arXiv 2603.16244](https://arxiv.org/abs/2603.16244)
- *Chain-of-Verification* (Dhuliawala et al., Findings of ACL 2024; foundational): factored variants answer verification questions *without attending to the original response*, so they do not copy its hallucinations. [verified: §3, biography table]

  | Llama 65B, biographies | FActScore | Avg facts |
  |---|---|---|
  | Few-shot | 55.9 | 16.6 |
  | CoVe joint | 60.8 | 12.8 |
  | CoVe factored | 63.7 | 11.7 |
  | CoVe factor+revise | 71.4 | 12.3 |
  | ChatGPT zero-shot (reference) | 58.7 | 34.7 |

  Higher precision came with **26% fewer facts**. — [ACL Anthology 2024.findings-acl.212](https://aclanthology.org/2024.findings-acl.212.pdf)
- MECV (arXiv 2608.05302) notes self-correction with one model for generation and verification can reproduce the original bias, and therefore uses a two-model heterogeneous jury. [verified: §2–3] — [arXiv 2608.05302](https://arxiv.org/abs/2608.05302)

**Ensembles and multiple readers**
- *PoLL* (Cohere, 2024): three small judges from different families beat a single GPT-4 judge in human correlation, at over 7× lower cost with less intra-model bias. Tested on QA and chat, not long-source faithfulness. — [arXiv 2404.18796](https://arxiv.org/abs/2404.18796)
- GauntletScore: two-reader agreement for contradictions, cheap readers first, an expensive reader only when the cheap ones are not both confident. Cheap readers alone settled 20% of claims at 98.7% accuracy. [verified: §3] — [arXiv 2611.22027](https://arxiv.org/abs/2611.22027)

**Reliability of judge explanations**
- *The Judge Who Never Admits* (arXiv 2602.07996) and *The Silent Judge* (arXiv 2509.26072): judges' stated reasons often omit what drove the verdict. Free-text rationales are not an audit trail. — [arXiv 2602.07996](https://arxiv.org/html/2602.07996v1); [arXiv 2509.26072](https://arxiv.org/pdf/2509.26072)

### Inferences
- **Same-model verification is the highest-risk configuration documented.** Mitigations in order of cost:
  1. Verify in a fresh context without the generation prompt or draft (CoVe-factored). Avoid same-session re-review loops; this is the only robust CCR result.
  2. Require reasoning before the verdict.
  3. Add a cheap cross-family second reader (MiniCheck-FT5, HHEM-2.1-open or Granite Guardian), and escalate on disagreement.
  4. Add a few labelled in-domain examples to the verifier prompt.
- **Self-preference is worst where the generator erred**, so a same-model verifier is least reliable on exactly the sentences that need catching.
- **Score preservation too**: CoVe's fact-count drop shows verification-driven revision can raise precision partly by saying less.

### Gaps
- No study measures same-model (~30B open) self-verification *of summary faithfulness against long sources*.
- No ablation of quote-first against verdict-only judge prompts was found.

## 4. Long-source verification: evidence spread across a book or report. FABLES findings, evidence retrieval per claim, 2025–26 work on 50k+ word sources, multi-hop or global claims, and omission detection

### Takeaway
FABLES' book-length annotations show what is hardest: claims about events and character or relationship states, half of which need *indirect reasoning* to refute.

Retrieval-based checking performs poorly on them:
- the best FABLES auto-rater (Claude-3-Opus given about 125k-token chunks of the book) reached only 58.2 F1 on unfaithful claims;
- BM25 retrieval gave 24.9;
- *human-selected evidence* gave 25.9: localized evidence is not enough;
- NoCha confirms global-reasoning claims are far harder (41.6% vs 59.8% pair accuracy for sentence-level retrieval).

Short-form metrics are unstable on long documents, and wider context helps unevenly. Omission detection exists but is mostly clinical.

### Cited Findings
**FABLES** (Kim et al., COLM 2024) [verified: §3–5, Table 5]
- Data: 3,158 claims from 130 summaries of 26 books published 2023–24, annotated at $5.2K ($40 per summary).
- **Of 205 unfaithful claims**:
  - 31.5% concern events, 38.6% the state of a character or relationship;
  - **50.2% require indirect reasoning to refute**.
- Auto-raters: zero-shot claim-level, given no evidence, human evidence, BM25 passages, or the "entire book" (125k chunks), on a 7-book subset because of cost. Unfaithful-class F1, overall:

  | Configuration | Unfaithful F1 |
  |---|---|
  | No context | 0.167 |
  | Human evidence | 0.259 |
  | BM25 | 0.249 |
  | Entire book, GPT-4-Turbo | 0.386 |
  | Entire book, Claude-3-Opus | 0.582 |

  Faithful-class F1 was high throughout (0.93–0.96 with the entire book). Raters rarely flag unfaithful claims.
- The authors: human evidence "underperforms both retrieval and the entire book setting, suggesting that the LLM requires more context"; the best auto-rater "performs too poorly to be a reliable auto-rater".
- Claude-3-Opus's errors concentrate on non-narrative information (23.1%), common-sense assessments (20.5%) and character confusions (12.8%).
- **Omissions**: 33.3–65.4% of summaries (by model) lack key events, and 16.7–38.5% lack significant details. Summaries over-emphasize events near the end of the book.
- — [arXiv 2404.01261](https://arxiv.org/abs/2404.01261); [GitHub mungg/FABLES](https://github.com/mungg/FABLES)

**NoCha and STORYSUMM**
- *NoCha* (Karpinska et al., EMNLP 2024): [verified: abstract, §1]
  - 1,001 true/false claim pairs about 67 novels; no open-weight model above chance; GPT-4o best at 55.8%.
  - Pairs needing only sentence-level retrieval: 59.8%. Pairs needing global reasoning: 41.6%.
  - — [arXiv 2406.16264](https://arxiv.org/abs/2406.16264)
- *STORYSUMM* (2024): a FABLES-style GPT-4 rater was the best automatic method at about 67% BAcc on short stories. — [arXiv 2407.06501](https://arxiv.org/pdf/2407.06501)

**Retrieval and context strategies**
- *LongDocFACTScore* (2023, foundational) uses the most similar source sentences plus neighbours. *InFusE* (2024) expands premises adaptively under NLI. — [arXiv 2309.12455](https://arxiv.org/pdf/2309.12455); [ACL Anthology 2024.findings-acl.841](https://aclanthology.org/2024.findings-acl.841.pdf)
- *StructScore* (NAACL 2025) uses discourse-inspired chunking and discourse-weighted aggregation, with gains on DiverSumm, LongSciVerify, LongEval and LegalSumm. [verified: abstract] — [ACL Anthology 2025.naacl-long.103](https://aclanthology.org/2025.naacl-long.103)
- *Stress Testing Factual Consistency Metrics for Long-Document Summarization* (ACL 2026): six short-form metrics under seven meaning-preserving perturbations. [verified: abstract]
  - They give "inconsistent scores for semantically equivalent summaries".
  - Most benefit from broader retrieval windows, varying by domain.
  - Reliability falls for information-dense claims overlapping large parts of the source.
  - — [arXiv 2511.07689](https://arxiv.org/abs/2511.07689); [ACL Anthology 2026.acl-long.1472](https://aclanthology.org/2026.acl-long.1472/)
- Retrieve-then-verify cascade (arXiv 2601.22984, 2026): 15-sentence chunks, bge-m3 retrieval, reranker, then NLI as gatekeeper (entailment above 0.99 is final; ambiguous cases go to an LLM judge). [verified: appendix] — [arXiv 2601.22984](https://arxiv.org/abs/2601.22984)
- *HallDetect* (INLG 2026) picks the best entailing and best contradicting chunk across five chunk granularities and maps claims to evidence spans. — [ACL Anthology 2026.inlg-long.26](https://aclanthology.org/2026.inlg-long.26.pdf)
- Long-context encoders: AWS chunk-and-aggregate (BAcc 67.2 on synthetic BookSum labels); 32K RoPE encoders (2603.23508); Drex's vendor-reported 32k–128k accuracy (section 2). — [arXiv 2504.19457](https://arxiv.org/abs/2504.19457); [arXiv 2603.23508](https://arxiv.org/abs/2603.23508)

**2025–26 benchmarks and multi-hop work**
- *LongNovel* (arXiv 2608.18082): a bilingual, multi-scale (four length levels, eight hallucination types) benchmark for hallucination detection in long-novel summaries. Scores not read. — [arXiv 2608.18082](https://arxiv.org/pdf/2608.18082)
- *LHD benchmark* (Findings of ACL 2026) with multi-hop knowledge-graph reasoning. — [ACL Anthology 2026.findings-acl.1673](https://aclanthology.org/2026.findings-acl.1673/)
- HalluTree routes inferential claims to reasoning chains. [verified] — [ACL Anthology 2025.newsum-main.9](https://aclanthology.org/2025.newsum-main.9.pdf)

**Omission detection** (abstracts and snippets only)
- EmbedKDECheck (EMNLP 2025 Industry; clinical, French). — [ACL Anthology 2025.emnlp-industry.22](https://aclanthology.org/2025.emnlp-industry.22)
- Comprehensiveness study comparing NLI, QA and end-to-end LLM approaches (arXiv 2510.07926). — [arXiv 2510.07926](https://arxiv.org/pdf/2510.07926v1)
- OmitEHR, $0.03–0.13 per summary (arXiv 2611.19343). — [arXiv 2611.19343](https://arxiv.org/pdf/2611.19343)
- COVERAGE-TRACE (arXiv 2611.25539). — [arXiv 2611.25539](https://arxiv.org/pdf/2611.25539)
- A graded omission benchmark (INLG 2026). — [ACL Anthology 2026.inlg-long.77](https://aclanthology.org/2026.inlg-long.77/)

### Inferences
- **Per-sentence quote verification fits local, extractive claims.** It will systematically flag FABLES-type claims (event sequences, character states, causal or thematic statements) as *insufficiently_supported*.
- **Even perfectly localized evidence underperforms wider context** (FABLES' human-evidence result). Deleting such sentences after a narrow-evidence check is the main over-deletion risk for long sources.
- **Options, in rising cost:**
  1. Classify claims as extractive or inferential, and allow multi-quote support for inferential ones.
  2. Widen retrieval before declaring insufficiency.
  3. Escalate inferential claims to a long-context pass rather than delete them.
- **Omission is invisible to sentence-level verification** and needs a source-side coverage check. FABLES' end-of-book over-emphasis suggests checking coverage per source section.

### Gaps
- Apart from FABLES, NoCha and LongNovel, no human-labelled 2025–26 evaluation of claim verification against 50k+ word sources, especially non-fiction reports, was found.
- No head-to-head comparison of retrieval, provenance tracking and full-context verification at book length beyond FABLES' 7-book subset.

## 5. Quote- or span-grounded verification: do exact supporting quotes improve precision? Exact-match problems and fuzzy alignment

### Takeaway
Span-pointing outputs are the common design of the most auditable checkers: HallOumi, HallDetect, GauntletScore, LettuceDetect spans. LLM-produced "quotes" must be verified in code because models fabricate them.

But no controlled study shows that *requiring* a quote raises verifier precision. FABLES even found human-selected evidence *worse* than wider context for LLM raters.

Matching practice is layered (exact, then normalized, then fuzzy flagged as weaker). The only concrete published parameters found are difflib similarity above 0.6 and a minimum anchor of 20 characters (OpenNovelty). Nothing published addresses PDF ligature or hyphenation artifacts in verification.

### Cited Findings
**Checkers that point at spans**
- HallOumi cites supporting or contradicting context sentences per claim sentence. — [HF HallOumi-8B](https://huggingface.co/oumi-ai/HallOumi-8B)
- HallDetect maps claims to evidence spans. — [ACL Anthology 2026.inlg-long.26](https://aclanthology.org/2026.inlg-long.26.pdf)
- GauntletScore stores the passage behind every verdict. [verified] — [arXiv 2611.22027](https://arxiv.org/abs/2611.22027)
- LettuceDetect's span-level detection is much weaker than its example-level detection. — [arXiv 2502.17125](https://arxiv.org/abs/2502.17125)

**Evidence that narrow evidence can hurt**
- FABLES: LLM raters given *human-selected* evidence scored lower (unfaithful F1 0.259) than with BM25 (0.249) or whole-book context (0.386–0.582). [verified: Table 5] — [arXiv 2404.01261](https://arxiv.org/abs/2404.01261)

**Matching practice**
- *OpenNovelty* (arXiv 2601.01576): difflib SequenceMatcher; a quote is verified if its confidence (a weighted mix of anchor coverage and similarity) exceeds 0.6; minimum anchor length 20 characters; failures marked `found=false`. [verified: appendix] — [arXiv 2601.01576](https://arxiv.org/abs/2601.01576)
- Practitioner reports (blogs; anecdotal):
  - exact, then normalized (whitespace, quote marks), then elision-split matching; treat OCR-style fuzzy matches as weaker. — [DEV Community](https://dev.to/olivier-coreprose/when-nonfiction-lies-engineering-lessons-from-ai-fabricated-quotes-in-the-future-of-truth-28h7)
  - store span pointers and check them in code rather than with a second LLM. — [DEV Community](https://dev.to/hannune/how-i-caught-my-llm-fabricating-its-own-evidence-1i8d)
- *Mixed-context hallucination* (Findings of ACL 2025): many judge errors come from relying on parametric knowledge instead of the supplied context. Quoting is not tested. — [ACL Anthology 2025.findings-acl.847](https://aclanthology.org/2025.findings-acl.847.pdf)

### Inferences
- **A quote-overlap rule guards against fabricated evidence, not against wrong inference.** Per FABLES it may *hurt* recall on inferential claims if each clause must match a local quote. Allowing several non-contiguous quotes per clause, plus an inferential route, avoids penalizing correct global statements.
- **Normalization is unsourced engineering.** Unicode NFKC folds ligature code points (U+FB01 "ﬁ" becomes "fi"); this is standard Unicode behaviour, not sourced here. Line-end de-hyphenation risks merging real compounds. Report fuzzy matches as lower-confidence support.

### Gaps
- No ablation of quote-required against quote-free verification was found.
- No study of PDF artifacts as a source of false "unsupported" verdicts was found.
- No quote-span grounding benchmark was found.

## 6. Repairing flagged content: RARR, CoVe, factual error correction for summaries, FactEdit-style editing and 2025–26 work. Rewrite vs delete, and the risk of over-deletion

### Takeaway
Repair methods are judged on *two* axes, attribution or faithfulness and preservation, because attribution alone can be gamed.
- RARR kept 90% of original intent; the supervised editor EFEC kept 16%, despite EFEC's larger attribution gain.
- Minimal-edit, few-shot RARR produced summaries much closer to the human-corrected gold than zero-shot CoVe (normalized edit distance to gold 0.21 vs 0.49 on SummEdits).
- CoVe's FActScore gains came with 26% fewer facts.
- The 2026 conservative design (MECV) touches a summary only when a two-model jury's contradiction score exceeds a threshold, and leaves every faithful summary untouched.
- Iterative critic-editor loops improve faithfulness by about 50% across rounds on news.

There is no direct study of rewrite vs delete for long summaries.

### Cited Findings
**Foundational methods**
- *RARR* (Gao et al., ACL 2023; foundational): research-and-revise with minimal edits, scored on attribution *and* preservation. [verified: §3, NQ results table]
  - The authors note "an adversarial editor could ensure 100% attribution by simply replacing" the text.
  - On NQ: EFEC raised attribution from 45.6 to 64.3 but preserved intent in only 16.0%. RARR raised it from 45.6 to 54.9 with 90.0% preservation.
  - — [arXiv 2210.08726](https://arxiv.org/abs/2210.08726)
- *FactEdit* (EMNLP 2022; foundational) mixes 20% already-correct summaries into training to avoid over-correction. *(secondary source)* — [Lacuna summary](https://lacuna.tiptreesystems.com/work/correcting-diverse-factual-errors-in-abstractive-summarization-via-post-editing/wrk_975d059c63fb7ce444249b10be9bb84f)

**2025–26 work**
- *Multi-round, Chain-of-thought Post-editing for Unfaithful Summaries* (arXiv 2501.11273, 2025): an LLM critic and editor loop with CoT prompts (locate the error span, then classify its type, then explain it). Multiple rounds give "about a 50% improvement" between first and final rounds, with a higher editing success rate than prior work. News only. [verified: abstract, §1] — [arXiv 2501.11273](https://arxiv.org/abs/2501.11273)
- *Correcting Hallucinations in News Summaries* (FEVER 2025), CoVe vs RARR on SummEdits, gold article as evidence. Metrics compare output to the **gold (human-written) summary**, not to the input. [verified: §3, Table 1]
  - Normalized edit distance to gold: CoVe 0.49, RARR 0.21.
  - NLI entailment: 43 vs 47. Contradiction: 18 vs 19.
  - G-Eval overall: 70 vs 75.
  - With web search, RARR's edit distance to gold rose to 0.32–0.34 using full pages.
  - — [ACL Anthology 2025.fever-1.9](https://aclanthology.org/2025.fever-1.9.pdf)
- *MECV* (arXiv 2608.05302, 2026): preserves the original summary "unless claim-level contradiction evidence exceeds a threshold", then applies *localized minimal-edit* rewriting to flagged claims. [verified: §3–4]
  - Jury of K = 2 heterogeneous models (GPT-4o-mini + DeepSeek-Chat); contradiction threshold τ = 0.5.
  - The authors report τ = 0.5 "is conservative enough that no faithful summary is touched".
  - They warn that aggressive rewriting can change a summary's framing and emphasis.
  - — [arXiv 2608.05302](https://arxiv.org/abs/2608.05302)
- *CoVe*: factor+revise raised FActScore from 55.9 to 71.4 while average facts fell from 16.6 to 12.3. [verified] — [ACL Anthology 2024.findings-acl.212](https://aclanthology.org/2024.findings-acl.212.pdf)
- *PoCO* (EMNLP 2025; grammatical error correction, not summaries) deliberately over-corrects, then filters edits. It separates edit proposal from edit acceptance. — [ACL Anthology 2025.emnlp-main.1431](https://aclanthology.org/2025.emnlp-main.1431.pdf)

### Inferences
- **"One rewrite, then delete" is consistent with the round-limiting evidence** (CCR follow-up). Deletion lacks any preservation counterweight, and the verifier is weakest on inferential claims.
- **Over-deletion guards with literature backing:**
  1. Delete only on *contradicted*, or on insufficiency confirmed by a second independent reader or a widened retrieval pass (MECV and GauntletScore).
  2. Track a preservation metric per run: the share of verified-supported content removed (RARR).
  3. Re-verify every rewrite from scratch; it must never inherit the original's verdict.
  4. Prefer minimal edits (RARR) over full rewrites (CoVe). In SummEdits, unfaithful summaries are small edits of the gold, so RARR's closeness to gold also suggests it rewrites less; that link is my inference, not the paper's claim.
- **At 25–50% compression, each deletion removes proportionally more coverage.** A post-repair omission check helps.

### Gaps
- No study quantifies rewrite vs delete for faithfulness *and* coverage in long-document summaries, or measures how often true content is over-deleted under self-verification.
- All 2025–26 repair studies use short news.

## 7. Non-checkable content: subjective, editorial, framing or transitional sentences, and abstention or calibration thresholds

### Takeaway
2025–26 work treats non-checkable content as explicit categories:
- Claimify's selection stage, and dropping unresolvable ambiguity (2–5% of sentences);
- VeriScore's verifiable-only extraction;
- *Gray Zone*'s No-Fact and Out-Dependent labels. About 9% of LLM summary sentences on average needed outside knowledge;
- GauntletScore lists opinions and forecasts without scoring them.

Thresholds in the literature are asymmetric and conservative: auto-accept entailment only above 0.99, rewrite only above a contradiction threshold that leaves faithful text untouched, escalate the middle band.

### Cited Findings
**Category schemes**
- Claimify separates "unverifiable interpretations added by the author" from facts. Unresolvable sentences are excluded (2.4–5.4% by model), and selection is the stage with the largest effect on coverage. [verified] — [ACL Anthology 2025.acl-long.348](https://aclanthology.org/2025.acl-long.348)
- VeriScore extracts only verifiable claims. — [ACL Anthology 2024.findings-emnlp.552](https://aclanthology.org/2024.findings-emnlp.552/)
- *The Gray Zone of Faithfulness* (arXiv 2510.21118, 2025): [verified: abstract, §1]
  - Annotation ambiguity comes from the unspecified "acceptable extent" of external knowledge such as common sense.
  - Adds an **Out-Dependent** category and a No-Fact class.
  - VeriGray benchmark: even GPT-5 hallucinates in about 6% of summary sentences, and **about 9% of generated sentences on average are Out-Dependent**.
  - — [arXiv 2510.21118](https://arxiv.org/abs/2510.21118)
- GauntletScore's audit reports list "statements judged to be opinions or forecasts without scoring them". [verified: §3] — [arXiv 2611.22027](https://arxiv.org/abs/2611.22027)
- *Verifying the Verifiers*: about 16% ambiguous or mislabelled items change rankings. [verified] — [arXiv 2506.13342](https://arxiv.org/abs/2506.13342)
- *Trust but Verify* (RANLP 2025 survey): inter-annotator agreement is consistently low for highly abstractive summaries. — [ACL Anthology 2025.ranlp-1.74](https://aclanthology.org/anthology-files/pdf/ranlp/2025.ranlp-1.74.pdf)

**Thresholds and calibration**
- NLI entailment above 0.99 is final; everything else goes to an LLM judge. [verified] — [arXiv 2601.22984](https://arxiv.org/abs/2601.22984)
- MECV's τ = 0.5 contradiction threshold touched no faithful summary. [verified] — [arXiv 2608.05302](https://arxiv.org/abs/2608.05302)
- Decido-1's card: probabilities "calibrated on held-out tasks, not on your data — check calibration on a labelled sample before relying on thresholds". [verified] — [HF decido-ai/decido-1-26b-a4b](https://huggingface.co/decido-ai/decido-1-26b-a4b)
- Stress Testing recommends "context-aware calibration". [verified] — [arXiv 2511.07689](https://arxiv.org/abs/2511.07689)

### Inferences
- **The tool's *not_meaningfully_verifiable* verdict matches No-Fact and Claimify's selection step.** Three refinements follow:
  1. Split framing sentences that embed checkable claims ("the report's central finding is X") instead of exempting them.
  2. Add an "Out-Dependent" class for claims needing world knowledge outside the source; Gray Zone found about 9% of summary sentences.
  3. Monitor the exemption rate per summary, so a self-verifier cannot drift claims into "not verifiable".
- **Use asymmetric thresholds**: a high bar for auto-*supported*, a higher bar or two-reader agreement for *contradicted* leading to deletion, and escalation for the middle band.

### Gaps
- No study addresses transitional, framing or evaluative sentences in *long-document* summary verification.
- No published calibration thresholds exist for a ~30B open model as a faithfulness verifier.
- Misuse of "not verifiable" labels under self-verification is unmeasured.

## Verification log (2026-12-10)

**Method.** WebFetch could not reach arxiv.org, aclanthology.org, huggingface.co or llm-aggrefact.github.io (DNS blocked). Per coordinator instructions, primary documents were downloaded with `curl` through the session proxy into a scratch directory, converted with `pdftotext`/`pandoc`, and searched with grep. HTML was parsed with an isolated Python script. The arXiv export API returned "Rate exceeded" for discovery queries, and OpenAlex search returned off-topic results, so no new late-2026 papers were added from discovery.

**Primary sources fetched**

| Type | Documents |
|---|---|
| Live leaderboard | llm-aggrefact.github.io HTML (51 entries with per-dataset scores) |
| arXiv PDFs | 2404.10774 (MiniCheck), 2611.22027 and 2612.01008 (GauntletScore, Sovereign), 2404.01261 (FABLES), 2411.02400 (Decomposition Dilemmas), 2412.13175 (DnDScore), 2502.10855 (Claimify), 2406.20079 (Molecular Facts), 2407.08488 (Lynx), 2502.17125 (LettuceDetect), 2507.02778 (Self-Correction Bench), 2603.12123 (Cross-Context Review), 2510.21118 (Gray Zone), 2406.16264 (NoCha), 2511.07689 (Stress Testing), 2504.19457 (AWS long-context), 2506.13342 (Verifying the Verifiers), 2504.03846 (self-preference), 2501.11273 (multi-round post-editing), 2210.08726 (RARR), 2608.05302 (MECV), 2603.23508 (Fast and Faithful), 2505.04847 (FaithJudge), 2602.07673 (Blind to the Human Touch), 2410.13210 (FaithBench v1), 2503.21157 (Real-Time Eval), 2602.10380 (Alignment Bottleneck), 2509.04483 (DecMetrics), 2601.22984 (deep-research cascade), 2601.01576 (OpenNovelty) |
| ACL Anthology PDFs | 2025.naacl-short.38 (FaithBench), 2024.findings-acl.212 (CoVe), 2025.fever-1.9, 2025.newsum-main.9 (HalluTree), 2025.naacl-long.103 (StructScore), 2026.inlg-long.26 (HallDetect), 2025.emnlp-main.1761 (Illusion of Progress) |
| Hugging Face model cards | Cloudflare/clef, Cloudflare/clef-flash, perplexity-ai/pplx-decider-v1.2, decido-ai/decido-1-26b-a4b, nace-ai/drex-v1.5, ibm-granite/granite-guardian-3.3-8b, vectara/hallucination_evaluation_model, bespokelabs/Bespoke-MiniCheck-7B, PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct-v1.1, KRLabsOrg/lettucedect-large-modernbert-en-v1, oumi-ai/HallOumi-8B, lytang/MiniCheck-Flan-T5-Large |
| GitHub | Liyan06/MiniCheck; llm-aggrefact/llm-aggrefact.github.io (`scores_data.json` is a legacy 2024 snapshot, superseded by the live page) |

**Corrections made against the first draft**
1. **Lynx-8B HaluBench overall is 82.9**, not 84.3 (Table 3). The 84.3 figure appears in GPT-4o's row. Lynx-70B (87.4) beats GPT-4o (86.5) by only 0.9.
2. **AWS long-context detector**: the third-party AUC 0.77 vs 0.73 is not in the paper and was withdrawn. The paper reports BAcc 67.22 vs 57.42 for zero-shot GPT-4o-mini, precision 54.5, and about 20× speed.
3. **Cross-Context Review**: in v2 the fresh session (28.6) is significant only against a *second* same-session review (21.7). It is not significant against a single same-session review (27.1; p = 0.26). The earlier "24.6" figure was from another version or summary and was replaced.
4. **The 2026 leaderboard leaders are partly open-weight.** Clef 27B, Clef-Flash 9B and Decido-1 are Apache-2.0; Decider v1.2 is Apache-2.0 but a gated or private repo; Drex v1.5 is under an open RAIL-M variant. This corrects the earlier claim that "the 2026 frontier is API-only". Nimble remains API-only.
5. **Leaderboard values are now confirmed** from the live page (previously UNCONFIRMED). The previously unconfirmed top five is confirmed and extended: GauntletScore Sovereign 79.55 (added after 28 Nov 2026), Granite Guardian 3.3 at 76.49, HHEM-2.1-open at 71.76, FactCG-DeBERTa-L at 75.63.
6. **Real-Time Eval paper**: the author lists SJSU, not Cleanlab. The benchmark code sits in Cleanlab's repository, and TLM is Cleanlab's product, so a conflict of interest remains possible.
7. **Claimify numbers confirmed** in the paper (were UNCONFIRMED): 99.0 entailment, 87.9 accuracy / 83.7 macro-F1 element coverage, decontextualization 80.6/80.5. Added the ablation (without Selection: 54.4) and the 2.4–5.4% "Cannot be disambiguated" rates.
8. **MiniCheck decomposition**: the "2–4×" in the first draft conflated "2–4 atomic facts per claim" with cost. Corrected to the measured GPT-4 cost of $212 vs $107 (Table 4) and the per-model deltas (Table 5).
9. **CoVe**: confirmed 71.4 vs 58.7 (was UNCONFIRMED). Added that the average fact count fell from 16.6 to 12.3.
10. **RARR**: confirmed EFEC 16.0 vs RARR 90.0 preservation (was UNCONFIRMED via a survey).
11. **FABLES**: added the exact percentages (31.5 / 38.6 / 50.2), Table 5 F1s, the 125k-chunk definition of "entire book", the human-evidence finding, and the omission rates.
12. **FEVER 2025 CoVe vs RARR**: edit distance and NLI scores are measured against the *gold* summary, not the original. "Entailment 70/75" in the draft was actually G-Eval overall; true entailment is 43/47. Corrected.
13. **HalluTree**: its LLM-AggreFact 5-subset average (74.6) is *below* Bespoke-MiniCheck-7B (76.1), contrary to the "competitive with" framing in secondary text.
14. **LettuceDetect**: MIT licence confirmed. Summarization-task F1 is only 59.7 / 50.5.
15. **HHEM-2.1-open**: added flan-t5-base backbone, under 600 MB RAM and about 1.5 s per 2k tokens on CPU (vendor).
16. **Licences confirmed** on the HF cards:

    | Licence | Models |
    |---|---|
    | MIT | MiniCheck-FT5 |
    | Apache-2.0 | HHEM-2.1-open, Granite Guardian 3.3, Clef, Clef-Flash, Decido-1, Decider v1.2 (gated) |
    | cc-by-nc-4.0 | Lynx v1.1 |
    | CC-BY-NC-4.0 | HallOumi |
    | CC BY-NC 4.0 | Bespoke-MiniCheck-7B |

**Still UNCONFIRMED or unverified in primary text**
- Nimble, Jev, d1-ultra and Decido-1 Grounding: no technical reports found. Their board scores are submissions, and their sizes are partly unstated.
- GauntletScore's reader models and Sovereign's base models are undisclosed, so their results cannot be reproduced.
- IBM's "top 3 on LLM-AggreFact as of 10/2/2025" claim; Patronus' Lynx v2.0 claims; HallOumi's 77.2 macro-F1 (vendor benchmark).
- FactEdit's 20% correct-summary training mix (secondary page only).
- PoLL cost and correlation details, VeriScore and FENICE details, and the omission-detection papers (2510.07926, 2611.19343, 2611.25539, INLG 2026) were read only as abstracts or snippets.
- LongNovel and the LHD benchmark (ACL 2026 Findings): results not read.
- Practitioner quote-matching advice (blogs) is anecdotal.
- FactCG's licence.

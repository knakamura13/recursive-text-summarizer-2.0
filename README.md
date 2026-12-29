# Recursive Text Summarizer

Recursive Text Summarizer turns a normalized UTF-8 text or Markdown document into one source-grounded summary. It is provider-neutral and makes no assumptions about the document's subject or genre. Small documents can be summarized directly; larger documents are segmented and reduced through a balanced, source-grounded hierarchy before a final editorial pass.

The project supports OpenAI, OpenRouter, and locally served Ollama and llama.cpp models through the same pipeline. The default reader-facing output is plain text. Optional citations and a validated JSON audit artifact expose the source and tree metadata without copying raw source or generated prose into the audit file.

## Supported input

The CLI reads one non-empty UTF-8 text file. Markdown is supported as text; headings, paragraphs, lists, indentation, and internal blank lines remain meaningful to segmentation. Ingestion removes a leading BOM, normalizes CRLF/CR to LF, removes trailing spaces and tabs on each line, and trims blank lines at the document edges. The web app supports additional formats and OCR as described below; the CLI does not.

Source text is treated as untrusted data. Instructions inside the source cannot replace the summarization instructions. An empty file, an invalid UTF-8 file, or an unreadable path fails before a final output is published.

## Installation and provider configuration

Requirements are Python 3.10 or newer and one of an OpenAI API key, an OpenRouter API key, a running Ollama service, or a running llama-server.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For OpenAI, export the key before a run:

```sh
export OPENAI_API_KEY="your-api-key"
```

The OpenAI provider reads `OPENAI_API_KEY` when the provider is first used. The key is not accepted as a CLI value and is not written to logs, cache descriptors, audit artifacts, or output. The application does not automatically load a `.env` file; export environment variables explicitly or configure them through your process manager.

For Ollama, install it from [ollama.com/download](https://ollama.com/download), start the service, and pull a model. A local Ollama provider does not require an API key:

```sh
ollama serve
ollama pull gemma3:4b
```

The default Ollama endpoint is `http://localhost:11434`. Use `--ollama-host` for another endpoint. The application does not pull models automatically. A missing model and an unavailable service produce actionable provider errors.

Ollama does not reject a prompt that exceeds `num_ctx`. It truncates the prompt and logs that only at debug level. Every request here is budgeted to fit, so this should not happen. As a guard, the Ollama adapter checks `prompt_eval_count` after each response. If it is larger than `num_ctx - num_predict`, the run fails with a `PromptBudgetExceededError`, which is not retried. This holds during verification too, where other provider errors only fail the check in progress. The cause is a token count that is too low for the model, or truncated input. Check the model's token counter, or set `--context-window`. The check cannot misfire on a prompt-cache hit, because caching only lowers the count. It can miss truncation on a cached request.

Settings that affect long inputs are set on the Ollama server, not in this project:

- KV cache quantization needs Flash Attention. Set `OLLAMA_FLASH_ATTENTION=1`, then `OLLAMA_KV_CACHE_TYPE`.
- `q8_0` usually has no noticeable impact on quality. The loss from `q4_0` may be more noticeable at higher context sizes. Prefer `f16` or `q8_0` for long documents.
- `OLLAMA_NUM_PARALLEL` multiplies the context memory Ollama allocates. A 32k context with 4 parallel requests needs memory for 128k. Keep it in line with `--max-concurrency`.

For llama.cpp, start `llama-server` yourself with the model to run. Give the model a name with `--alias`, and keep `--jinja` on so the server applies the model's chat template:

```sh
llama-server -m model.gguf --alias my-model --jinja -c 32768
```

The default llama-server endpoint is `http://127.0.0.1:8080`. Use `--llamacpp-host` for another endpoint. `--model` must match the name the server lists at `/v1/models`, which is the `--alias` value. Each request gets the server's context divided by its slots (`-c` divided by `-np`), and a smaller explicit `--context-window` lowers it. Token counts come from the server's `/tokenize` endpoint, so they are exact for the served model.

For OpenRouter, export its key before a run. The key is read from `OPENROUTER_API_KEY` only, when the provider is first used:

```sh
export OPENROUTER_API_KEY="your-api-key"
```

OpenRouter sends document text to a third party and bills per request, so use only documents that may leave the machine and give the key a spend cap. The provider uses OpenRouter's chat-completions endpoint with strict JSON-schema output and `require_parameters`, so a request never routes to an endpoint that ignores the schema. It does not use the OpenAI client, so `OPENAI_BASE_URL` and the other `OPENAI_*` variables have no effect on it.

## Basic usage

With no arguments, the CLI reads `input.txt` and writes `output.txt` in the current directory:

```sh
python main.py
```

Choose paths and a hosted model explicitly:

```sh
python main.py --input source.txt --output summary.txt --model gpt-4o-mini
```

Use Ollama with any model tag already installed in the service:

```sh
python main.py --provider ollama --model gemma3:4b
python main.py --provider ollama --model qwen3.8 --ollama-host http://localhost:11434
```

Use llama.cpp with the name set by `--alias`. `--model` is required:

```sh
python main.py --provider llamacpp --model my-model
python main.py --provider llamacpp --model my-model --llamacpp-host http://127.0.0.1:8081
```

Use OpenRouter with a vendor-qualified model name. `--model` is required, because the default name belongs to OpenAI:

```sh
python main.py --provider openrouter --model meta-llama/llama-3.3-70b-instruct
python main.py --provider openrouter --model meta-llama/llama-3.3-70b-instruct --openrouter-upstream deepinfra
```

An OpenRouter run differs from a local one by design. Hosted adapters do not enforce the quote-candidate and segment-identifier constraints that the Ollama path sends to its decoder, so results from the two are not directly comparable. Token counts are an upper bound, one token per UTF-8 byte, because OpenRouter routes to models whose tokenizers are not available locally and a byte-level tokenizer never emits fewer than one byte per token. The run says so on stderr and the audit records `counter_exact: false`. The price is smaller budgets: English text runs 4 to 5 characters per token, so segments come out about four times smaller than the window allows, which matters most for small windows (at the default 4096-token output allowance an 8k window has no room; lower `--max-output-tokens` or use a larger window). The context window is read from OpenRouter's model listing, bounded by an explicit `--context-window`; a model with no listed length falls back to the assumed window. The run logs its chat request count when it ends.

A successful run publishes one final editorial summary only after all required stages succeed. Provider failures, invalid configuration, missing input, and exhausted retries return a nonzero exit status and do not replace the final output with an error message.

### Dry run

`--dry-run` reads and normalizes the source and reports the measured budget and selected strategy without constructing a provider, making a model request, or writing the final output:

```sh
python main.py --dry-run
```

For `--provider openrouter` the dry run also prints the provider, model, pinned upstream, where the context window came from, and whether token counts are estimates. It stays offline, so the window is the explicit `--context-window` or an assumed value; only a real run reads OpenRouter's model listing.

`--target-ratio R` sets the target to the source's word count times `R`, rounded and at least 1, counting words as the length band does (whitespace-separated). It is resolved once the source is read, so a `--resume` run with the same source and ratio resolves to the same target and matches its descriptor. The dry run prints the resolved `Target words` and the ratio. The run descriptor and the audit's `configuration.pipeline` record `target_ratio` only when the option is used, beside the resolved `target_words`.

`--verifier-provider`, `--verifier-model`, `--verifier-host` and `--verifier-context-window` run `--verify` on a different model, and each requires `--verify`. The verifier is built like the main provider (same retry policy and timeout), and its context window is resolved the same way: the explicit value, else what the provider reports, else the known model table, else an assumed window that stderr flags. A verifier whose window minus the verification output reserve and safety margin is below the verification request budget (8192 tokens) fails before any request. An OpenRouter verifier inherits a pinned `--openrouter-upstream`. With `--cache-dir`, cached verification results are keyed by the verifier's provider, model and host, so changing `--verifier-host` verifies again. The dry run prints the verifier provider, model, token-count kind and window without contacting any provider, and runs the same capacity check. The one exception is an `ollama`, `llamacpp` or `openrouter` verifier with no `--verifier-context-window`: its window is read from the provider when the run starts, so the dry run says the check happens then. The audit records which verifier ran.

An explicit-source example is:

```sh
python main.py --input source.md --strategy auto --dry-run
```

Dry run is for configuration and budget inspection. It is not a summary-quality evaluation.

## Strategies and token budgets

The strategy decision measures the real request overhead, reserved output, and safety margin before selecting a path:

- `auto` (default) chooses `direct` only when the complete document provably fits a known context window and any direct-size cap. Otherwise it chooses `hierarchical`.
- `direct` sends the complete document in one structured summarization call and fails before a provider call if the budget cannot fit it.
- `hierarchical` uses token-aware, structure-aware segments, structured leaf summaries, balanced merge levels, original-source passages for grounding, and one final editorial call.

Every model request is budgeted against the context window before it is sent, and carries the output allowance it was budgeted with (Ollama `num_predict`, OpenAI `max_output_tokens`). Direct, leaf, and merge summaries use `--max-output-tokens`. The editorial request uses `3 × --target-words + 1024` tokens, or `--max-output-tokens` if that is larger. A compression chunk uses its own size plus a small envelope, and verification requests use the verifier's output reserve. Each re-askable request also reserves room for one correction note. A request that cannot be budgeted fails with the full subtraction and a classification: `output_exceeds_context` (the output allowance alone fills the usable context), `no_input_capacity`, `input_exceeds_capacity`, or `merge_pair_exceeds_capacity`. The editorial budget is checked before any model call, and the first merge budget before any leaf call. Each classification describes the request configuration, not the requested target, and no allowance is lowered to make a request fit.

A model whose context window is not known uses an assumed window for reporting; `auto` does not gamble on a direct request in that case. `--context-window` supplies an explicit window. OpenAI models with a registered `tiktoken` encoding use exact counts; Ollama and non-OpenAI providers, including OpenRouter, use a conservative UTF-8-byte estimator by default (OpenRouter's carries its own label, `estimate:utf8-bytes-upper-bound`). Library callers can supply `encoding_name` to `resolve_token_counter` to select an exact `tiktoken` counter for any provider. An unknown OpenAI model reports an actionable token-accounting error rather than silently falling back. Constructing a `tiktoken` counter may download an uncached vocabulary; counting afterwards is local.

Segmentation prefers headings, paragraphs/lists, and sentences, then uses a token-safe character fallback for an oversized unit. A segment has a stable identifier (`S000001`, etc.), a disjoint core range, and optional overlap context. Overlap provides context only; it does not duplicate evidence ownership or move core boundaries. By default, source-segment cores are capped at one quarter of the safely measured leaf input capacity so adaptive merge planning retains a viable two-child grounding fallback; an explicit `--chunk-tokens` value remains authoritative. Merge fan-out is measured from the complete request, and the default hierarchy narrows child groups when selected source passages need more room. An explicit internal `GroundingPolicy` can instead provide a fixed source-token reserve. `--max-merge-children` can impose a smaller ceiling to force a deeper hierarchy. In the offline evaluator's expanded hierarchy case, that ceiling is fixed at 2 to force a two-child merge ceiling and produce more than one merge level; a default run leaves it unset and derives fan-out from the measured request capacity.

## CLI reference

Run `python main.py --help` for parser-generated help. The complete options are:

| Option                                           | Default                  | Purpose                                                                                                                                |
| ------------------------------------------------ | ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------- |
| `--input PATH`                                   | `input.txt`              | UTF-8 source text or Markdown file.                                                                                                    |
| `--output PATH`                                  | `output.txt`             | Final plain-text summary path.                                                                                                         |
| `--provider {openai,ollama,openrouter,llamacpp}` | `openai`                 | Provider adapter.                                                                                                                      |
| `--model MODEL`                                  | `gpt-4o-mini`            | Provider model identifier. Required for `openrouter` and `llamacpp`.                                                                   |
| `--ollama-host URL`                              | `http://localhost:11434` | Ollama service endpoint.                                                                                                               |
| `--llamacpp-host URL`                            | `http://127.0.0.1:8080`  | llama-server endpoint.                                                                                                                 |
| `--openrouter-upstream NAME`                     | unset                    | Pin every OpenRouter request to one upstream provider, with fallbacks off.                                                             |
| `--timeout SECONDS`                              | `180`                    | Per-provider request timeout.                                                                                                          |
| `--max-retries N`                                | `5`                      | Maximum attempts for retryable provider failures.                                                                                      |
| `--strategy {auto,direct,hierarchical}`          | `auto`                   | Execution strategy.                                                                                                                    |
| `--context-window TOKENS`                        | unset                    | Explicit total context window; otherwise use the model table/assumed value.                                                            |
| `--max-output-tokens TOKENS`                     | `4096`                   | Output allowance for each direct, leaf, and merge summary request.                                                                     |
| `--safety-margin-tokens TOKENS`                  | `256`                    | Fixed budget safety floor.                                                                                                             |
| `--safety-margin-fraction FRACTION`              | `0.02`                   | Fractional safety margin; the larger margin applies.                                                                                   |
| `--max-direct-tokens TOKENS`                     | unset                    | Optional direct-path cap used by `auto`.                                                                                               |
| `--target-words N`                               | `300`                    | Target size for final editorial writing.                                                                                               |
| `--target-ratio R`                               | unset                    | Target size as `R` times the source's word count (`0 < R <= 1`); excludes `--target-words`.                                            |
| `--chunk-tokens TOKENS`                          | unset                    | Maximum leaf segment tokens; unset uses measured hierarchical capacity.                                                                |
| `--overlap-tokens TOKENS`                        | `0`                      | Context overlap around adjacent segment cores.                                                                                         |
| `--max-merge-children N`                         | unset                    | Optional upper bound on children per merge.                                                                                            |
| `--verify`                                       | off                      | Verify final-draft claims against bounded source evidence.                                                                             |
| `--verifier-provider {openai,ollama,openrouter,llamacpp}` | `--provider`             | With `--verify`, run verification on another provider. Needs `--verifier-model` unless it equals `--provider`.                         |
| `--verifier-model MODEL`                         | `--model`                | With `--verify`, the model that verifies; same naming rules as `--model`.                                                              |
| `--verifier-host URL`                            | main host option         | With `--verify` and an `ollama` or `llamacpp` verifier, the server for verification requests.                                          |
| `--verifier-context-window TOKENS`               | unset                    | With `--verify`, the verifier's total context window; otherwise the provider's report, the model table, or an assumed value.           |
| `--max-repair-passes N`                          | `1`                      | Maximum verification repair passes (`0` disables repairs while verification remains enabled).                                          |
| `--citations`                                    | off                      | Append a deterministic, source-ordered `Sources:` list.                                                                                |
| `--audit PATH`                                   | unset                    | Write validated audit JSON (`audit/2`, `audit/3` with direct-run reliability metadata, or `audit/4` for hierarchical merge grounding). |
| `--cache-dir PATH`                               | unset                    | Opt into the local JSON cache and resumable run manifest. An actual cached run also requires `--run-id` and `--audit`.                 |
| `--run-id ID`                                    | unset                    | Stable identifier required when cache is enabled.                                                                                      |
| `--resume`                                       | off                      | Resume the manifest named by `--run-id`; requires `--cache-dir` and `--run-id`.                                                        |
| `--max-concurrency N`                            | `1`                      | Maximum in-flight leaf/merge calls; values above `1` require `--cache-dir`; output order remains deterministic.                        |
| `--preserve-sections`                            | off                      | Summarize Markdown by heading, one section at a time. Without headings, runs as without the flag and prints a notice.                  |
| `--dry-run`                                      | off                      | Report budget/strategy without provider construction or final-output writes.                                                           |
| `--no-record`                                    | off                      | Do not record the run in the web app's database (see below).                                                                           |

`--preserve-sections` takes the outline from the Markdown headings in the source (`#` through `######`) and summarizes each section from its own text. The final summary is those sections' verified prose in source order, each under its Markdown heading (`#` repeated by level, up to six, then the heading as written); text before the first heading comes first with no heading, and a section with nothing to publish shows its heading alone. No root summary is written, so there is no separate editorial pass or its verification. A section's prose more than about 10% above its share of the target is lightly trimmed and verified again; if it cannot be shortened without dropping facts, the longer prose is published. If the source has no headings, the run is identical to one without the flag and stderr says `This document has no headings, so it was summarized without preserving sections.` With `--dry-run`, the report adds a `Sections: N` line giving the section count at the requested `--target-words`.

A run (not a `--dry-run`) records itself in the web app's database by default, so the web app shows it on its Document with live progress, labelled "Command line". The database is the web app's, under `SUMMARIZER_DATA_DIR` when it is set (see Application data). The input becomes a Document, or reuses the Document whose text is the same. Stop in the web app stops the run; Resume is not offered, since the run's command-line options are not all stored. If the database cannot be written, the run prints one warning and finishes without recording. `--no-record` turns recording off.

`--chunk-size` and `--max-chunks` are removed. They are not aliases: the pipeline no longer exposes the old character-chunk and prefix-truncation controls.

## Output and audit artifacts

The output path contains the final editorial text. Without `--citations`, it contains only that text. With citations, a source-ordered list such as `Sources: [S000001, S000004]` is appended from validated root provenance. Merge references remain valid across all segments covered by their children even when the grounding budget supplies only a subset of source passages: omitted child references are preserved locally, while grounded references may be explicitly dropped after correction. Verbatim quotation checks apply only to passages actually supplied. Citations are not invented by the editorial model.

`--audit PATH` writes a canonical, validated JSON artifact. The top-level audit fields are:

- `schema_version`: `audit/2` for ordinary direct output, `audit/3` for direct output with reliability metadata, or `audit/4` when a hierarchy executes a merge;
- `source_id`, `strategy`, and `model`;
- safe `configuration` and budget metadata;
- `source_segments` with identifiers, source order, core/context ranges, token counts, overlap counts, and boundary kind;
- `tree_nodes` and `root_node_id`, including levels, child links, structural covered segments, narrowed provenance, content-unit classifications, and evidence links. `audit/4` additionally records each executed merge's selected IDs, budget omissions, fixed reserve or adaptive request capacity, and reason;
- source-ordered `citations` and provider `usage` metadata when available;
- closed-code `warnings` and `failures`;
- `verification`, including pass/claim/evidence links, verdicts, repair actions, usage, warnings, limitations, and failures;
- `reliability` in `audit/3` and reliable `audit/4` output, including cache outcomes, retry categories, resume state, reuse count, and recomputation count.

Every `--audit` artifact uses durable same-directory replacement: the replacement file and its parent directory are flushed and synced. With `--cache-dir`, audit and summary publication additionally uses a manifest-witnessed protocol; the pair is not a single cross-file atomic transaction.

Audit artifacts deliberately do not contain raw source text, generated summary prose, quotations, prompts, request bodies, provider request IDs, or authentication data. Source-derived text may still exist in cache payloads, so cache directories are sensitive local data even though descriptors and audit projections are secret-safe.

## Cache, resume, retries, and concurrency

Caching is opt-in. `--cache-dir` enables a JSON object store and run manifests; an actual cached run also requires `--run-id` and `--audit` for witnessed paired publication. `--resume` requires cache and run ID. Dry-run may inspect the budget without opening the cache or writing artifacts. A new run may reuse compatible, validated objects already in the cache. Missing, corrupt, wrong-version, or incompatible objects are safe misses and are recomputed.

Only parsed and locally validated terminal results are reusable. Raw provider responses, exceptions, failed work items, and failed verification do not become cache references. Cache directories are created with restrictive permissions, but the cache is not encrypted. Do not commit it.

Retryable timeout, rate-limit, connection, and server failures use bounded exponential backoff; non-retryable authentication, request, and configuration errors fail immediately. `--max-retries` controls the attempt limit. A leaf, merge, or editorial response that fails validation, including an incomplete or malformed response, is re-asked up to twice with the validator's one-line reason; if the third answer is still invalid, the run fails naming that item. Concurrent independent work is bounded by `--max-concurrency` when cache reliability is enabled, while manifest order, source order, merge-level barriers, and audit entries remain deterministic. Each leaf and merge is recorded in the run manifest as soon as it finishes, so `--resume` after an interrupted or failed run recomputes only the work that had not finished. Final paired publication (summary plus reliable audit/3 or audit/4) uses a manifest witness so an incomplete run is not accepted as complete; separate processes must not publish different runs to the same output pair.

## Verification limitations

`--verify` decomposes the editorial draft into claims, retrieves bounded complete source cores, classifies claims as `supported`, `contradicted`, `insufficiently_supported`, or `not_meaningfully_verifiable`, and may qualify, replace, or remove a problematic span within the repair budget. A `supported` verdict is evidence-scoped, not proof of factual perfection. Retrieval can be incomplete, and malformed verification, capacity failures, or unresolved material contradictions fail closed. Verification uses the selected provider by default and can consume additional requests and budget.

When verification ran, `publication.preservation` (and each verified section publication's `preservation`) reports what verification cost the draft: `draft_sentences` and `draft_words` (the editorial draft as it entered the first verification pass, before any repair, substitution, or removal; a cut-off last sentence still counts), `published_sentences` and `published_words`, `removed_sentences` and `removed_words` (totals over `removed_sentences[]`), and `removed_by_verdict[]` with one `{verdict, sentences, words}` entry per verdict that occurs, in the order the audit module lists the verdicts. Section-mode records also carry `unresolved_sentences` and `unresolved_words` when sentences were left unresolved. Words use the same counter as the length band, so draft words need not equal published plus removed words: repairs rewrite sentences. The key is absent when verification was off and in older audits. The run prints one line on stderr, for example `Verification kept 1,234 of 1,500 draft words; removed 6 sentences (412 words): insufficiently_supported 4, orphaned_reference 2.`

Each supporting quote must be a contiguous passage of its named evidence. Spacing, curly quotes and apostrophes, and dash variants are ignored when matching, because models return a source's line breaks and typographic marks as plain characters. The audit records the source's own text and offsets. A quote that differs in any other character does not count as support.

When a decomposition or claim-check answer omits, repeats, or misanswers some spans or claims, only those items are asked again, under their original ids: first in groups half the size of the largest first batch (skipped when that batch held one item), then one at a time, so no item is asked more than three times. An item still unfinished after that is recorded in the audit pass's `unresolved[]` (`omitted`, `invalid_response`, or `capacity`), its sentence is never published, and the run reports `verification_incomplete`. Sentences whose claims were all checked and supported can still publish as a verified subset; its last audit pass is then not `complete` and keeps the `unresolved[]` entries for the sentences it withheld.

The editorial writer asks again, within its re-ask budget, when a draft's last sentence stops before its end. With a JSON response format, a local model's draft ends at the first unescaped double quotation mark, so the prompt asks for quotations in single quotation marks. If no re-ask returns a complete draft, the latest one is kept. When verification is on, that draft loses its unfinished last sentence before verification. The audit lists it in `removed_sentences[]` with verdict `unfinished`, and the rest of the draft is verified and published as a verified subset. A draft that is only an unfinished sentence is not published. Earlier sentences without terminal punctuation are not treated as unfinished, because they may be headings or list items.

The offline evaluator uses a deterministic, source-sensitive fake provider. It tests orchestration, provenance, source mutation behavior, and rubric evidence; it does not measure live-model coherence or quality. Live OpenAI/Ollama quality must be inspected separately and is not guaranteed by this project.

## Migration from the original workflow

The no-argument contract remains:

```sh
python main.py   # reads input.txt, writes output.txt
```

The migration intentionally changes the internals and several controls:

- fixed character-size sentence chunks, independent summaries, and newline concatenation are replaced by token-aware segmentation, direct or hierarchical execution, and a final editorial synthesis;
- `--chunk-size` and `--max-chunks` are removed rather than accepted as misleading aliases; use `--chunk-tokens`, `--strategy`, `--max-direct-tokens`, or `--max-merge-children` for the new controls;
- the old sentence-tokenizer injection seam is replaced by a token-counter seam for the pipeline;
- dry-run no longer writes the source or a final output and does not construct a provider; it reports budget/strategy only;
- model/provider settings are runtime options, with `OPENAI_API_KEY` supplied through the environment and Ollama usable without a key;
- failures use nonzero exit status and never become summary text or misleading partial output;
- the historical `omscs-ml-lectures/` scripts and input data remain untouched and are not the modern entry point.

No `.env` file is loaded automatically. Existing automation should export its credentials and migrate removed flags before invoking the CLI.

## Tests and offline evaluation

Install development dependencies and run the offline suite:

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m pytest -q --import-mode=importlib
```

The suite blocks outbound network access and uses deterministic provider fakes. It does not require an API key, an Ollama service, or a downloaded model. Relevant coverage includes `tests/test_ingestion.py`, `tests/test_tokenization.py`, `tests/test_segmentation.py`, `tests/test_budget.py`, `tests/test_hierarchy.py`, `tests/test_pipeline.py`, `tests/test_cli.py`, `tests/test_documented_cli.py`, the provider tests under `tests/providers/`, reliability tests (`tests/test_cache.py`, `tests/test_checkpoint.py`, `tests/test_pipeline_reliability.py`, `tests/test_scheduler.py`), audit/publication tests, and verification tests.

The repeatable five-genre integration evaluator is:

```sh
python -m tests.support.evaluation --output-dir <temporary-directory>
```

It writes one `evaluation.json` plus per-case audit artifacts in the requested temporary directory. `tests/test_evaluation.py` validates the deterministic fake, direct/auto paths, multi-level hierarchy, citations, provenance, audit links, and source-sensitive mutation behavior. See [docs/evaluation.md](docs/evaluation.md) for the rubric, output schema, manual inspection procedure, regression dispositions, and parent definition-of-done evidence map. Do not commit evaluator output, caches, credentials, or temporary files.

## Contributing

Before closing an implementation issue, the merged diff must pass an adversarial review against the issue's acceptance criteria. Green CI is not sufficient on its own.

**Reviewer checklist before closing:**

- **Diff review**: Read the actual merged diff against each acceptance criterion. Confirm the implementation satisfies them, not merely that tests pass.
- **Real-dependency checks**: Where behavior depends on a real provider, file format, or external integration, verify against those real dependencies—not only mock-based coverage.
- **Documentation vs. executable behavior**: Run the documented commands (CLI flags, example invocations, README snippets). Confirm the documented behavior matches the code path reached by those commands.
- **Test mutation**: Where practical, mutate or negate new tests (remove an assertion, invert a condition) to confirm they fail when the implementation is broken. A test that passes under mutation is not providing coverage.
- **Source-tree verification**: Check the actual merged source tree for the fix—locate the changed function or module and read it. Do not rely on CI artifact reports as a proxy for reading the code.

**Closing comment requirements:**

The closing issue comment must record:

1. The merge evidence (PR number, merge commit SHA).
2. Which acceptance criteria were verified and how (commands run, files read, tests mutated).
3. Any findings or limitations discovered during the review.

## Web application

The browser UI lives in `frontend/` and is served by the FastAPI application in `summarizer_web/`.

### Development

```sh
python -m pip install -r requirements-dev.txt
cd frontend && pnpm install && cd ..
./scripts/dev.sh
```

Vite serves the SPA at `http://127.0.0.1:5173` and proxies `/api` to the backend on port `8000`.

### Production

```sh
cd frontend && pnpm install --frozen-lockfile && pnpm build && cd ..
uvicorn summarizer_web.main:app --host 127.0.0.1 --port 8000
```

The web app is for one local user. Keep it on loopback: it has no authentication and only allows local Hosts and Origins. Imports run in the background with progress and an Import report; one Run may be active at a time. Stop keeps completed work, and Resume starts a new Attempt. Turn on Verify to check summary sentences against source evidence. When Verify is off, sentences are explicitly marked unchecked.

### Application data

Private documents, SQLite state, cache, and run artifacts are stored outside the repository. Override the location with:

```sh
export SUMMARIZER_DATA_DIR="$HOME/.local/share/recursive-text-summarizer"
```

### Study summaries

A study summary can stand in for one chapter or article. Claude writes headings, lists and tables in one request. A second request checks every sentence against the reading.

1. Create an API key in the [Claude Console](https://platform.claude.com/), in a workspace of its own.
2. Set a monthly spend limit on that workspace. The app shows an estimate before each Run but enforces no limit. The upper figure includes the second check, which runs only when the first one finds a contradicted sentence.
3. Export the key and start the server:

   ```sh
   export ANTHROPIC_API_KEY="your-api-key"
   uvicorn summarizer_web.main:app --host 127.0.0.1 --port 8000
   ```

4. Open a Document and choose **Study summary**.
5. Choose the whole Document, one section, or some pages. One chapter at a time works best. The limit is 60,000 words.
6. Choose a setting:

   | Setting | Model | Length | Check |
   |---|---|---|---|
   | Speed | Haiku 5.5 | about half of the reading | none |
   | Balanced | Sonnet 5.6 | about 40% | Sonnet 5.6 |
   | Quality | Sonnet 5.6 | more than half | Sonnet 5.6 |

Select a sentence to see where the reading says it. A `?` marks a doubtful sentence. When two checks find that the reading contradicts a sentence, the app corrects it from the reading, or removes it if the check gives no usable correction. The page lists each of these sentences with the reason.

The text of a PDF page often loses formulas and figures. Claude therefore gets a page picture of each page of the reading that has a formula, a figure or a scan. Each picture adds less than $0.01 to a Balanced Run, and the estimate counts them. A PNG or JPEG photo of a page is sent as well. A reading can have at most 300 such pages. Pictures inside DOCX and EPUB files are not sent.

The chosen text and its page pictures are sent to Anthropic. If a safety filter declines a Sonnet request, Anthropic answers it with another Claude model, and the summary records which models answered. The key is read from the environment only. It is never stored or logged.

### Model setup for the web UI

A prose summary runs on Ollama, llama.cpp, or OpenRouter. Choose the provider in the Run form. A study summary needs a Claude key, as described in [Study summaries](#study-summaries). Settings stores the default provider and model, the Ollama address, and the llama-server address. Test connection checks a typed address without saving it.

For Ollama, start the service and pull a model before the first run. The application does not pull models automatically.

```sh
ollama serve
ollama pull gemma3:4b
```

For llama.cpp, start `llama-server` as shown in [Installation and provider configuration](#installation-and-provider-configuration). Settings lists the model name the server serves and its context per request, and the Run form offers that name. The application does not start or stop llama-server.

### Supported imports in the web UI

- Text and Markdown in common encodings, pasted text, SRT/VTT subtitles, HTML, PDF, DOCX, ODT, RTF, and EPUB.
- PNG, JPEG, and TIFF images through Tesseract OCR. PDF pages with sparse text layers are OCR'd when Tesseract is installed. The import restores letters that a PDF font drops ("refective"), and it reads side-by-side columns one after the other.

Uploads are streamed to disk (500 MiB limit); paged Documents are limited to 5,000 pages. File type is detected from content. Imports with no usable text fail instead of entering the library as ready. Install Tesseract with English language data to import scanned images and OCR sparse PDF pages.

## Limitations

The system is an orchestration and grounding implementation, not a guarantee of model truth. Conservative token estimates can reduce packing efficiency; context-window tables are maintained metadata and may require an explicit context window; large or unusual blocks can be split at a hard fallback boundary. Ollama and OpenAI differ in transport behavior, so provider errors remain possible. Verification is best effort and bounded. Audio, external research, and multi-user or network-hosted operation are outside the supported scope.

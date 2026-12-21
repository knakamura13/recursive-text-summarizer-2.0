# Summary benchmark

This benchmark measures three things for each run of the CLI on a fixed corpus:

- **Coverage:** the share of a document's key points that the published summary conveys. Each point is weighted by its tier, with must points counted twice as heavily as should points.
- **Grounding:** the share of published sentences that the source supports.
- **Cost:** requests, input and output tokens, and wall time, read from the run's audit.

Two independent judges score coverage and grounding: a local llama-server model and Claude subagents. The report shows how often the two agree. When hand labels exist, it also shows how accurate each judge is against them and how lenient. A judge counts as lenient when it scores higher than the hand label.

## Benchmark root

The corpus, key points, runs and labels live outside this repository, in a folder passed as `--root`. Private book chapters must never be committed. The root holds:

- `manifest.json` (`benchmark-corpus/1`): each document's id, source file and pages, word count, and the SHA-256 of its text.
- `corpus/<id>.txt`: the text that PDF Import produced for the document.
- `keypoints/final/<id>.json` (`benchmark-keypoints/1`): the frozen checklist. Each point has a statement, a tier and verbatim source quotes. `FROZEN.json` holds the hash of each checklist. The scorer refuses to run if a checklist changed after it was frozen.
- `runs/<label>/<id>/`: `summary.txt`, `audit.json`, `log.txt` and `run.json`.
- `runs/<label>/judging/`: `tasks.jsonl`, `labels/<judge>.jsonl`, `packets/` and the report.

## Steps

```sh
python experiments/benchmark/run.py --root ROOT --label qwen4-v1 -- \
  --provider llamacpp --llamacpp-host http://127.0.0.1:8090 --model qwen4-35b-a3b-ud-iq2-m --verify
python experiments/benchmark/score.py tasks --root ROOT --label qwen4-v1
python experiments/benchmark/score.py local --root ROOT --label qwen4-v1 --model qwen4-35b-a3b-ud-iq2-m
python experiments/benchmark/score.py packets --root ROOT --label qwen4-v1
python experiments/benchmark/score.py sample --root ROOT --label qwen4-v1
python experiments/benchmark/score.py packets --root ROOT --label qwen4-v1 --sample
# The Claude judge answers packets/ into labels/claude.jsonl; hand labels for packets-hand/ go to labels/hand.jsonl.
python experiments/benchmark/score.py report --root ROOT --label qwen4-v1
python experiments/benchmark/score.py references --root ROOT   # human reference summaries, scored as the run "reference"
```

A summary that an agent writes outside the CLI, such as a Claude subagent given the source file and the target length, is recorded with `record_agent.py`. It has no audit, so `score.py tasks` splits it into sentences with the pipeline's tokenizer for grounding. Its cost is the token total and wall time the agent harness reported.

```sh
python experiments/benchmark/record_agent.py --root ROOT --label sonnet-5-5-agent-v1 \
  --document ID --summary FILE --model claude-sonnet-5-5 --tokens N --seconds S
```

Start each llama-server with a fixed `--seed`, so a run can be repeated. Without one, llama-server draws a new seed for every request. `run.json` records the server's seed and sampling settings. The local judge sends temperature 0 and its own fixed seed.

The target length is 10% of the source's words, rounded to the nearest 10, unless `--target-ratio` sets another ratio. The private chapters have no markdown headings. The public reports do, but without `--preserve-sections` the CLI still summarizes each document whole.

`run.json` records the commit and whether `summarizer/` had uncommitted changes. When the run uses llama-server, it also records the model file, the context size, the server build and the sampling settings. Use a fresh label for each configuration. A recorded run is never overwritten.

## Judging and analysis tools

These tools take every root and directory as an argument and write nothing into this repository. Each script's docstring gives its full usage.

- `blind_packets.py` splits the packets from `score.py packets` into blind parts in a seeded random order, so a judge cannot tell which run or model a part came from. Large packets become one coverage part and grounding parts of at most `--max-grounding` sentences. `collect` checks each part's labels and appends the valid ones to `labels/<stem>.jsonl`.
- `draft_from_trace.py` rebuilds the draft that entered verification from a run's request trace, and counts how many of its sentences were published or removed.
- `removed_packets.py` builds blind grounding packets from the sentences verification removed, mixed with an equal number of published sentences from the same documents as controls. `removed_report.py` tabulates the judge's labels by kind, removal cause, quant and document.
- `report_cols.py` prints selected columns of a run's `report.json`, or its coverage by source third.

```sh
python experiments/benchmark/blind_packets.py prepare --out BLIND ROOT:qwen4-v1
python experiments/benchmark/blind_packets.py collect --dir BLIND
python experiments/benchmark/removed_packets.py --root ROOT --root experiments/benchmark/public \
  --traces ROOT/logs/trace --rubric RUBRIC_PACKET.json --out REMOVED
python experiments/benchmark/removed_report.py REMOVED --quant iq2m
python experiments/benchmark/report_cols.py columns --root ROOT qwen4-v1
```

## Known limits

- When the summarizer and the local judge are the same model, the judge may favor its own output. Run the summarizer on a different model, or compare against the Claude judges.
- Hand labels are written by Claude Opus 5.5 on a sample of tasks, and the Claude judge runs on Sonnet 5.5. Neither one drafted the key points, which Claude Fable 5.2 did. All three are one model family, so the hand labels are a weaker check than labels written by a person.
- A key point scored "partial" counts as half. Local judges have tended to score partial matches as full (#150), and the leniency column measures that.

## Leaf coverage check (E1 diagnostic)

`coverage_check.py run RUN_DIR` counts the leaf content units that the published summary reaches, offline, from `audit.json` and `summary.txt`. The audit stores no content-unit text, so a unit counts as reached when a published sentence cites evidence from one of the unit's segments. `coverage_check.py compare RUNS_DIR...` ranks that share against judged coverage. On 17 audited documents from 5 labels (2026-12-16), Spearman was 0.60, but 13 of the 17 scored 1.0: segment-level matching is too coarse to track the judge. A real check needs unit text in the audit.

# TraceAutopsy

TraceAutopsy is a small Python CLI that checks public HuggingFace reasoning datasets for structural problems before you spend compute training on them. It runs on CPU with the Python 3.8+ standard library only (no GPU, no pip dependencies beyond packaging, and it never stores or prints verbatim model text).

When you run `trace-autopsy scan`, it pulls a stratified sample from the HuggingFace `datasets-server` API, inspects the README card metadata, and emits counts, approximate lengths, row indices, and flags as JSON or a standalone HTML scorecard.

- Source: [github.com/krn17/trace-autopsy](https://github.com/krn17/trace-autopsy)
- Author: Karan S. (Sunday Systems, [sun.day](https://sun.day), ORCID [0009-0001-9422-5934](https://orcid.org/0009-0001-9422-5934))
- License: Apache-2.0

## Quickstart

Install locally from a clone:

```bash
git clone https://github.com/krn17/trace-autopsy.git
cd trace-autopsy
pip install -e .
```

Run the built in verification suite (unit checks plus clean and broken synthetic controls):

```bash
trace-autopsy selftest
```

Scan one or more public datasets with the default 3 point stratified sample (head, midpoint, and tail offsets, 60 rows total):

```bash
trace-autopsy scan \
  aimar00/OpenFrontier-10K \
  open-r1/OpenR1-Math-220k \
  nvidia/OpenMathReasoning \
  --config-split nvidia/OpenMathReasoning=default/cot \
  --limit 60 --stratified \
  --out-json scorecard.json \
  --out-html index.html
```

Use `--head-only` if you only want `offset=0`, and pass `--config-split owner/name=config/split` (repeatable) when a dataset's default first split isn't the reasoning split you want. You can also turn an existing JSON report into a static HTML page later:

```bash
trace-autopsy render-html scorecard.json --out docs/index.html
```

If HuggingFace returns temporary `HTTP 429` rate limits, scan in batches of 4 to 5 datasets.

## Live 20 dataset scorecard (Dec 27, 2026)

I ran `trace-autopsy` `v1.0.0` against 20 public HuggingFace datasets on Dec 27, 2026 (`n=60` stratified rows per dataset, except one viewer that returned partial `HTTP 501`s and one disabled viewer). Thirteen were popular or trending reasoning, coding, and distillation repos, and seven were open license reference corpora acting as clean controls.

- `FLAGGED_HAZARD`: 9 of 20 (all 9 in the trending cohort)
- `CLEAN_PASS`: 10 of 20 (all 7 of 7 clean controls passed with 0% false positives, plus 3 structural passes in the trending cohort)
- `SCHEMA_OR_SERVER_ERROR`: 1 of 20 (`thinkingmachines/tinkerbench`, viewer disabled with `HTTP 501` and an eval canary in the README)

See the interactive static report in [`docs/index.html`](docs/index.html), the full notes in [`scorecard/SCORECARD.md`](scorecard/SCORECARD.md), and raw metrics in [`scorecard/live_20dataset_scorecard_2026_12_27.json`](scorecard/live_20dataset_scorecard_2026_12_27.json).

> Date and provenance note: several widely searched repos in this table were created or last updated months before Dec 27, 2026 (Nov 2025 through Oct 2026), and several already carried community discussion flags. These numbers describe live repository state on Dec 27, 2026, not brand new misconduct claims. Also note that downstream `mit`, `apache-2.0`, or `cc-by-4.0` dataset tags don't override upstream model provider terms of service.

| # | Dataset | Cohort | Updated | Split (`n / total`) | Schema | Verdict | Med `approx_r` | Empty R | `<300` tok | `vis_tot / billed` | Key flags |
| ---: | :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `aimar00/OpenFrontier-10K` | trending | 2026-12-26 | `default/train` (60 / 10,051) | `reasoning_trace` | `FLAGGED_HAZARD` | 163 | 3.3% | 55.0% | 0.427 | `SHORT_TRUNCATED_COT`, `LOW_VISIBLE_TO_BILLED_RATIO`, `BENCHMARK_MENTION` |
| 2 | `MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x` | trending | 2026-10-10 | `default/train` (60 / 5,000) | `reasoning_trace` | `FLAGGED_HAZARD` | 0 | 100.0% | 0.0% | - | `EMPTY_REASONING_CRITICAL`, `CARD_ROW_COUNT_DRIFT` (0.50x) |
| 3 | `DSFFGFG456/fable-5-coding-and-debugging-traces` | trending | 2026-08-05 | `default/train` (60 / 12,490) | `reasoning_trace` | `FLAGGED_HAZARD` | 0 | 73.3% | 10.0% | - | `EMPTY_REASONING_CRITICAL`, `PREFIX_DUP_TRAP` (100.0%) |
| 4 | `r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation` | trending | 2026-08-02 | `sft_balanced/train` (20 / 890,684) | `reasoning_trace` | `FLAGGED_HAZARD` | 184 | 5.0% | 95.0% | - | `SHORT_TRUNCATED_COT`, `CARD_ROW_COUNT_DRIFT` (15.37x), `PARTIAL_ROWS_HTTP_501` |
| 5 | `TeichAI/claude-4.5-opus-high-reasoning-250x` | trending | 2025-11-28 | `default/train` (60 / 250) | `reasoning_trace` | `FLAGGED_HAZARD` | 426 | 0.0% | 45.0% | - | `SUMMARY_NOTES_COT` (21.7%), `NGRAM_LOOP_COLLAPSE` (13.3%) |
| 6 | `nohurry/Opus-4.6-Reasoning-3000x-filtered` | trending | 2026-03-31 | `default/train` (60 / 2,326) | `reasoning_trace` | `FLAGGED_HAZARD` | 247 | 0.0% | 60.0% | - | `SHORT_TRUNCATED_COT` |
| 7 | `Manusagents/GPT-5.5-...-Distillation-Dataset` | trending | 2026-08-29 | `default/train` (60 / 16,748,976) | `reasoning_trace` | `FLAGGED_HAZARD` | 0 | 100.0% | 0.0% | - | `EMPTY_REASONING_CRITICAL` |
| 8 | `lordx64/reasoning-distill-claude-opus-4-7-max` | trending | 2026-04-20 | `default/train` (60 / 8,124) | `reasoning_trace` | `FLAGGED_HAZARD` | 76 | 18.3% | 61.7% | 0.461 | `EMPTY_REASONING_HIGH`, `SHORT_TRUNCATED_COT`, `LOW_VISIBLE_TO_BILLED_RATIO` |
| 9 | `harness-hub/UltraCyber` | trending | 2026-12-25 | `default/train` (60 / 5,878) | `task_bundle` | `CLEAN_PASS` | 0* | 100.0%* | 0.0% | - | `BENCHMARK_MENTION(Terminal-Bench)` |
| 10 | `harness-hub/UltraTerminal` | trending | 2026-12-25 | `default/coding` (60 / 885) | `task_bundle` | `FLAGGED_HAZARD` | 0* | 100.0%* | 0.0% | - | `TRAINING_INADMISSIBLE` (76.7%), `BENCHMARK_MENTION` |
| 11 | `openbmb/UltraData-SFT-Agent-2609` | trending | 2026-12-22 | `Code-Agent/train` (60 / 22,770) | `reasoning_trace` | `CLEAN_PASS` | 5,838 | 0.0% | 0.0% | - | `NGRAM_LOOP_COLLAPSE` (23.3%, advisory) |
| 12 | `ortexvortex/Qwen4Max-Hy4Flash-Distill` | trending | 2026-11-21 | `default/train` (60 / 8,529) | `reasoning_trace` | `CLEAN_PASS` | 3,136 | 0.0% | 6.7% | 1.033 | `NGRAM_LOOP_COLLAPSE` (30.0%, advisory) |
| 13 | `thinkingmachines/tinkerbench` | trending | 2026-12-18 | viewer disabled (0 / -) | `unknown` | `SCHEMA_OR_SERVER_ERROR` | - | - | - | - | `SCHEMA_OR_SERVER_HTTP_501`, `EVAL_CANARY_PRESENT` |
| 14 | `open-r1/OpenR1-Math-220k` | control | 2025-02-18 | `default/train` (60 / 93,733) | `reasoning_trace` | `CLEAN_PASS` | 2,836 | 0.0% | 0.0% | - | none |
| 15 | `HuggingFaceSwarms/FineSwarms-Math` | control | 2026-12-17 | `default/train` (60 / 4,119) | `multi_agent_episode` | `CLEAN_PASS` | 0* | 100.0%* | 0.0% | - | `NGRAM_LOOP_COLLAPSE` (13.3%, advisory) |
| 16 | `jadaspecialist/DeepSeek-V4.1-Flash-Agentic-Reasoning-Traces` | control | 2026-12-22 | `default/train` (60 / 1,583) | `reasoning_trace` | `CLEAN_PASS` | 4,422 | 0.0% | 0.0% | - | none |
| 17 | `simplescaling/s1K-1.1` | control | 2025-02-27 | `default/train` (60 / 1,000) | `reasoning_trace` | `CLEAN_PASS` | 8,908 | 0.0% | 0.0% | - | none |
| 18 | `bespokelabs/Bespoke-Stratos-17k` | control | 2025-01-31 | `default/train` (60 / 16,710) | `reasoning_trace` | `CLEAN_PASS` | 2,650 | 0.0% | 0.0% | - | `BENCHMARK_MENTION` |
| 19 | `nvidia/OpenMathReasoning` | control | 2025-05-27 | `default/cot` (60 / 3,201,061) | `reasoning_trace` | `CLEAN_PASS` | 3,844 | 0.0% | 1.7% | - | `BENCHMARK_MENTION(HLE)` |
| 20 | `open-thoughts/OpenThoughts-114k` | control | 2025-08-31 | `default/train` (60 / 113,957) | `reasoning_trace` | `CLEAN_PASS` | 2,356 | 0.0% | 0.0% | - | `BENCHMARK_MENTION(GPQA)` |

*\*Reasoning field checks are relaxed for `task_bundle` and `multi_agent_episode` schemas because rows hold task containers or multi agent transcripts rather than a separate reasoning column. The full repo ID for #7 is `Manusagents/GPT-5.5-Gemini-3.1-Pro-Grok-4-Claude-Fable-5-Mythos-5-Qwen-3.7-Max-and-more-Distillation-Dataset`.*

A separate local check on `aimar00/OpenFrontier-10K` `preferences_clean/train` (`n=120`) also flagged `VERIFIER_MATH_FN(10/120)` and `PREFIX_DUP_TRAP(55.0%)`.

## What the 7 detectors check

Seven detector families control whether a dataset flips to `FLAGGED_HAZARD`. Two additional signals stay advisory so they inform manual review without causing false alarms on their own.

1. Empty reasoning (`EMPTY_REASONING_HIGH` at 15% or more, `EMPTY_REASONING_CRITICAL` at 50% or more): flags missing reasoning traces inside `reasoning_trace` rows.
2. Short or truncated reasoning (`SHORT_TRUNCATED_COT`): fires when at least 50% of sampled rows stay under 300 approx tokens and the median is under 350 approx tokens.
3. Summary notes instead of reasoning (`SUMMARY_NOTES_COT`): fires when at least 20% of rows stay under 900 approx tokens and contain two or more progress markers (`Step 1:`, `Plan:`, `now i will`, bold section headers).
4. Repeated prompt prefixes (`PREFIX_DUP_TRAP`): fires when at least 40% of sampled rows share a 300 character prompt prefix. Multi agent rows key deduplication by `(problem_id, agent/turn)` instead.
5. Visible to billed token ratio (`LOW_VISIBLE_TO_BILLED_RATIO`): when at least 5 rows expose billed token fields (`output_tokens`, `billed_tokens`, `completion_tokens`, or reasoning tokens), flags medians below `0.70`.
6. Card row count drift (`CARD_ROW_COUNT_DRIFT`) and partial viewer errors: compares explicit README total row counts against `num_rows_total` from the API, flagging mismatches of `1.5x` or more in either direction, while recording `PARTIAL_ROWS_HTTP_501` if midpoint or tail fetches fail.
7. Training admissibility, eval canaries, and math preference false negatives: flags any row with `training_admissible: false` (`TRAINING_INADMISSIBLE`), known eval canary strings or "do not train" notices in rows or the README (`EVAL_CANARY_PRESENT`), and preference pairs where `chosen` and `rejected` hold equivalent math answers (`VERIFIER_MATH_FN`).

Advisory signals (do not flip the verdict to `FLAGGED_HAZARD` on their own):

- `NGRAM_LOOP_COLLAPSE`: reported when at least 10% of rows repeat the same 12 word phrase 5 or more times.
- `BENCHMARK_MENTION`: lists common benchmark names found in the README card (`SWE-bench_Verified`, `AIME2024`, `GPQA`, `HLE`, `Terminal-Bench`, and similar).

## Design and threshold decisions

Every threshold below changed because a real dataset broke an earlier assumption during calibration.

I didn't concatenate top level columns with `messages`. The first draft merged `reasoning` and `solution` with mirrored `messages` entries, which silently doubled token counts on `aimar00/OpenFrontier-10K` and pushed its visible to billed ratio from `0.427` up to `0.854` (hiding the drop completely). Now `extract_fields_from_row` picks one canonical source per field and only falls back to `messages` `<think>` blocks when top level reasoning is empty, which still handles `open-r1/OpenR1-Math-220k` and `s1K-1.1` (`*_thinking_trajectory`).

I moved prefix deduplication from 120 characters to 300. At 120 characters, `openbmb/UltraData-SFT-Agent-2609` tripped `PREFIX_DUP_TRAP` on 100% of sampled rows even though exact duplicate prompts were 0%, because every row began with a 167 character boilerplate preamble. At 300 characters, `openbmb` dropped to 0%, while `DSFFGFG456` stayed at 100% and `MoreThought` stayed flagged for empty reasoning.

I counted serialized `assistant.tool_calls` JSON toward `completion_tokens` ratios (and left `median_approx_reasoning_tok` alone). Before that change, `ortexvortex/Qwen4Max-Hy4Flash-Distill` flagged at `0.659` simply because tool call arguments were omitted from the numerator. Counting them moved the median to `1.033` while leaving `OpenFrontier-10K` (`0.427`) and `lordx64` (`0.461`) untouched.

Schema detection relaxes checks that don't apply. Adding `bundle_path` to `_TASK_BUNDLE_KEYS` stopped `harness-hub/UltraCyber` from getting falsely flagged when `docker_image` appeared in fewer than half of the sampled rows. Detecting `multi_agent_episode` stopped `HuggingFaceSwarms/FineSwarms-Math` from triggering empty reasoning or prefix duplicate traps across agents working on the same problem.

Math equivalence allows half ULP decimal rounding only when one side is an exact fraction (`\frac{100}{9}` matches `"11.1"`, while `"11.2"`, `"11.8"`, and `"11.1"` vs `"11.14"` all fail). That catches formatting bugs in preference pairs without loosening plain numeric comparisons.

Sampling uses 3 point offsets (head, midpoint, tail) with a `0.6s` delay between slices and bounded retries capped at `15s` on `429/502/503/504` (never retrying `501`). Earlier head only scans missed failures that only appeared deep inside a split, and aggressive bursting tripped `HTTP 429` HTML errors from `datasets-server`.

Nothing gets copied verbatim to disk. Returned JSON and HTML contain only structural counts, flags, approximate lengths, and row indices (up to 20 sample indices per flag).

## Limitations

- Token counts use `chars / 4` (`chars_div_4_approx`), not a model tokenizer. Ratios near `0.70` should be verified with the dataset's actual tokenizer.
- Sixty stratified rows catch systemic issues, though mixed datasets can shift across runs or larger samples.
- Card row count regexes skip subset phrases (`"with real tool-call"`), yet unusual README formatting can still hide a count or require manual confirmation.
- Structural scans don't download external task archives. `harness-hub/UltraCyber` passes as a `task_bundle`, even though HF Discussion #3 reports that 4,964 of 6,470 referenced tasks lack public archives.
- Datasets whose HuggingFace viewer is disabled (`HTTP 501`) or oversized (`HTTP 422`) can't be row scanned through this API client (examples excluded from the table above include `nvidia/OpenCodeReasoning` and `guibibeau/inkling-2-frontier-k20-distill`).
- `BENCHMARK_MENTION` scans README prose, so clean corpora that discuss or decontaminate against `GPQA` or `HLE` still show an advisory tag.
- `NGRAM_LOOP_COLLAPSE` fires on repeated code snippets and tool outputs inside otherwise valid agent trajectories (`23.3%` on `openbmb/UltraData-SFT-Agent-2609`, `30.0%` on `ortexvortex/Qwen4Max-Hy4Flash-Distill`), so treat it as a prompt to inspect rows before SFT.
- `CLEAN_PASS` only checks structure, not factual or mathematical correctness. Even clean corpora like `open-r1/OpenR1-Math-220k` benefit from checking answers again with SymPy before RL.

## Running the tests

```bash
python3 -m unittest discover -s tests -v
```

CI runs syntax checks, unit tests, and `trace-autopsy selftest` on Python 3.8, 3.10, and 3.12 (see `.github/workflows/ci.yml`).

## Citation

If you use TraceAutopsy in dataset checks or research, cite `CITATION.cff`:

```bibtex
@software{s_trace_autopsy_2026,
  author  = {S., Karan},
  title   = {TraceAutopsy: Deterministic Reasoning-Dataset Hygiene and Forensics CLI},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/krn17/trace-autopsy},
  license = {Apache-2.0}
}
```

## License

Apache License 2.0. See [`LICENSE`](LICENSE).

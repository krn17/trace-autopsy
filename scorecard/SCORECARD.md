# TraceAutopsy Live 20-Dataset HuggingFace Scorecard (2026-12-27)

Run date: `2026-12-27` | Scanner: `trace-autopsy` `v1.0.0` (Apache-2.0, zero-GPU, Python 3.8+ stdlib only)  
Sampling protocol: `n=60` rows per dataset via 3-point stratified sampling (`offset=0`, midpoint, near-end) on the public HuggingFace `datasets-server` `/rows` API (`--limit 60 --stratified`). Token counts are labeled `approx_tok` using `chars / 4` (not tokenizer-exact). Zero verbatim model outputs are stored or mirrored.

## Summary

- Total public datasets scanned: **20** (13 viral/trending reasoning, coding, and distillation repos + 7 open-license Known-False Controls)
- `FLAGGED_HAZARD`: **9 / 20** (all 9 in the viral/trending cohort)
- `CLEAN_PASS`: **10 / 20** (**7 / 7** clean KFCs passed with 0% false positives + 3 structural passes in the trending cohort)
- `SCHEMA_OR_SERVER_ERROR`: **1 / 20** (`thinkingmachines/tinkerbench`, viewer disabled `HTTP 501`, `EVAL_CANARY_PRESENT`)

> **Date and prior-disclosure caveat:** Several viral repos still surfacing in HuggingFace search and trending rankings were created or last updated months before `2026-12-27` (Nov 2025 to Oct 2026) and some already carried community discussion flags. These measurements reflect live repository state on `2026-12-27`, not newly discovered misconduct. Downstream `mit` / `apache-2.0` / `cc-by-4.0` dataset tags do not override upstream model-provider terms of service.

## Full 20-Dataset Table

| # | Dataset | Cohort | Created / Updated | License (Tag) | Split (`n / total`) | Schema Kind | Verdict | Med `approx_r_tok` | Med `approx_c_tok` | Empty R% | `<300` tok% | Summary% | Dup P300% (Exact%) | Loop 12g% | `vis_tot / billed` | Flags |
| ---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :--- |
| 1 | `aimar00/OpenFrontier-10K` | trending | 2026-12-23 / 2026-12-26 | `mit` | `default/train` (60 / 10,051) | `reasoning_trace` | `FLAGGED_HAZARD` | 163 | 413 | 3.3% | 55.0% | 5.0% | 0.0% (0.0%) | 0.0% | 0.427 | `SHORT_TRUNCATED_COT(55.0%_lt300tok,med=163)`, `LOW_VISIBLE_TO_BILLED_RATIO(med=0.427)`, `BENCHMARK_MENTION(HLE,SWE-bench,SWE-bench_Verified,Terminal-Bench)` |
| 2 | `MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x` | trending | 2026-09-02 / 2026-10-10 | `apache-2.0` | `default/train` (60 / 5,000) | `reasoning_trace` | `FLAGGED_HAZARD` | 0 | 446 | 100.0% | 0.0% | 0.0% | 28.3% (10.0%) | 0.0% | - | `EMPTY_REASONING_CRITICAL(100.0%)`, `CARD_ROW_COUNT_DRIFT(api=5000,card=10000,ratio=0.50x)` |
| 3 | `DSFFGFG456/fable-5-coding-and-debugging-traces` | trending | 2026-08-05 / 2026-08-05 | `cc-by-4.0` | `default/train` (60 / 12,490) | `reasoning_trace` | `FLAGGED_HAZARD` | 0 | 30 | 73.3% | 10.0% | 0.0% | 100.0% (100.0%) | 0.0% | - | `EMPTY_REASONING_CRITICAL(73.3%)`, `PREFIX_DUP_TRAP(100.0%)` |
| 4 | `r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation` | trending | 2026-07-26 / 2026-08-02 | `other` | `sft_balanced/train` (20 / 890,684) | `reasoning_trace` | `FLAGGED_HAZARD` | 184 | 150 | 5.0% | 95.0% | 10.0% | 0.0% (0.0%) | 0.0% | - | `SHORT_TRUNCATED_COT(95.0%_lt300tok,med=184)`, `CARD_ROW_COUNT_DRIFT(api=890684,card=57937,ratio=15.37x)`, `PARTIAL_ROWS_HTTP_501` |
| 5 | `TeichAI/claude-4.5-opus-high-reasoning-250x` | trending | 2025-11-27 / 2025-11-28 | `unknown` | `default/train` (60 / 250) | `reasoning_trace` | `FLAGGED_HAZARD` | 426 | 360 | 0.0% | 45.0% | 21.7% | 0.0% (0.0%) | 13.3% | - | `SUMMARY_NOTES_COT(21.7%)`, `NGRAM_LOOP_COLLAPSE(13.3%)` |
| 6 | `nohurry/Opus-4.6-Reasoning-3000x-filtered` | trending | 2026-02-10 / 2026-03-31 | `apache-2.0` | `default/train` (60 / 2,326) | `reasoning_trace` | `FLAGGED_HAZARD` | 247 | 282 | 0.0% | 60.0% | 18.3% | 0.0% (0.0%) | 0.0% | - | `SHORT_TRUNCATED_COT(60.0%_lt300tok,med=247)` |
| 7 | `Manusagents/GPT-5.5-Gemini-3.1-Pro-Grok-4-Claude-Fable-5-Mythos-5-Qwen-3.7-Max-and-more-Distillation-Dataset` | trending | 2026-07-01 / 2026-08-29 | `mit` | `default/train` (60 / 16,748,976) | `reasoning_trace` | `FLAGGED_HAZARD` | 0 | 44 | 100.0% | 0.0% | 0.0% | 21.7% (21.7%) | 0.0% | - | `EMPTY_REASONING_CRITICAL(100.0%)` |
| 8 | `lordx64/reasoning-distill-claude-opus-4-7-max` | trending | 2026-04-18 / 2026-04-20 | `apache-2.0` | `default/train` (60 / 8,124) | `reasoning_trace` | `FLAGGED_HAZARD` | 76 | 415 | 18.3% | 61.7% | 0.0% | 0.0% (0.0%) | 0.0% | 0.461 | `EMPTY_REASONING_HIGH(18.3%)`, `SHORT_TRUNCATED_COT(61.7%_lt300tok,med=76)`, `LOW_VISIBLE_TO_BILLED_RATIO(med=0.461)` |
| 9 | `harness-hub/UltraCyber` | trending | 2026-12-02 / 2026-12-25 | `mit` | `default/train` (60 / 5,878) | `task_bundle` | `CLEAN_PASS` | 0 | 0 | 100.0%* | 0.0% | 0.0% | 0.0% (0.0%) | 0.0% | - | `BENCHMARK_MENTION(Terminal-Bench)` |
| 10 | `harness-hub/UltraTerminal` | trending | 2026-11-27 / 2026-12-25 | `other` | `default/coding` (60 / 885) | `task_bundle` | `FLAGGED_HAZARD` | 0 | 0 | 100.0%* | 0.0% | 0.0% | 0.0% (0.0%) | 0.0% | - | `TRAINING_INADMISSIBLE(76.7%)`, `BENCHMARK_MENTION(Terminal-Bench)` |
| 11 | `openbmb/UltraData-SFT-Agent-2609` | trending | 2026-08-31 / 2026-12-22 | `apache-2.0` | `Code-Agent/train` (60 / 22,770) | `reasoning_trace` | `CLEAN_PASS` | 5,838 | 326 | 0.0% | 0.0% | 0.0% | 0.0% (0.0%) | 23.3% | - | `NGRAM_LOOP_COLLAPSE(23.3%)` |
| 12 | `ortexvortex/Qwen4Max-Hy4Flash-Distill` | trending | 2026-11-21 / 2026-11-21 | `apache-2.0` | `default/train` (60 / 8,529) | `reasoning_trace` | `CLEAN_PASS` | 3,136 | 556 | 0.0% | 6.7% | 0.0% | 11.7% (11.7%) | 30.0% | 1.033 | `NGRAM_LOOP_COLLAPSE(30.0%)` |
| 13 | `thinkingmachines/tinkerbench` | trending | 2026-12-18 / 2026-12-18 | `other` | viewer disabled (0 / -) | `unknown` | `SCHEMA_OR_SERVER_ERROR` | - | - | - | - | - | - | - | - | `SCHEMA_OR_SERVER_HTTP_501`, `EVAL_CANARY_PRESENT` |
| 14 | `open-r1/OpenR1-Math-220k` | KFC | 2025-02-10 / 2025-02-18 | `apache-2.0` | `default/train` (60 / 93,733) | `reasoning_trace` | `CLEAN_PASS` | 2,836 | 200 | 0.0% | 0.0% | 0.0% | 0.0% (0.0%) | 8.3% | - | none |
| 15 | `HuggingFaceSwarms/FineSwarms-Math` | KFC | 2026-12-12 / 2026-12-17 | `apache-2.0` | `default/train` (60 / 4,119) | `multi_agent_episode` | `CLEAN_PASS` | 0 | 2,974 | 100.0%* | 0.0% | 0.0% | 0.0% (0.0%) | 13.3% | - | `NGRAM_LOOP_COLLAPSE(13.3%)` |
| 16 | `jadaspecialist/DeepSeek-V4.1-Flash-Agentic-Reasoning-Traces` | KFC | 2026-12-17 / 2026-12-22 | `apache-2.0` | `default/train` (60 / 1,583) | `reasoning_trace` | `CLEAN_PASS` | 4,422 | 170 | 0.0% | 0.0% | 0.0% | 0.0% (0.0%) | 5.0% | - | none |
| 17 | `simplescaling/s1K-1.1` | KFC | 2025-02-07 / 2025-02-27 | `mit` | `default/train` (60 / 1,000) | `reasoning_trace` | `CLEAN_PASS` | 8,908 | 340 | 0.0% | 0.0% | 0.0% | 0.0% (0.0%) | 6.7% | - | none |
| 18 | `bespokelabs/Bespoke-Stratos-17k` | KFC | 2025-01-21 / 2025-01-31 | `apache-2.0` | `default/train` (60 / 16,710) | `reasoning_trace` | `CLEAN_PASS` | 2,650 | 376 | 0.0% | 0.0% | 0.0% | 0.0% (0.0%) | 0.0% | - | `BENCHMARK_MENTION(AIME2024,GPQA,LiveCodeBench)` |
| 19 | `nvidia/OpenMathReasoning` | KFC | 2025-04-22 / 2025-05-27 | `cc-by-4.0` | `default/cot` (60 / 3,201,061) | `reasoning_trace` | `CLEAN_PASS` | 3,844 | 490 | 0.0% | 1.7% | 0.0% | 0.0% (0.0%) | 6.7% | - | `BENCHMARK_MENTION(HLE)` |
| 20 | `open-thoughts/OpenThoughts-114k` | KFC | 2025-01-27 / 2025-08-31 | `apache-2.0` | `default/train` (60 / 113,957) | `reasoning_trace` | `CLEAN_PASS` | 2,356 | 376 | 0.0% | 0.0% | 0.0% | 0.0% (0.0%) | 8.3% | - | `BENCHMARK_MENTION(GPQA)` |

*\*Reasoning-field checks are intentionally relaxed for `task_bundle` (`UltraCyber`, `UltraTerminal`) and `multi_agent_episode` (`FineSwarms-Math`) schemas because those rows store container metadata or multi-agent transcripts rather than a separate chain-of-thought column.*

## Important Caveats and Supplemental Checks

- **`aimar00/OpenFrontier-10K`:** Mixes short API thinking summaries with longer visible traces; on `2026-12-26` (commit `9464ec5b`) the author revised the README to drop the earlier `"97.4% full reasoning trace"` claim. The card lists `SWE-bench_Verified` among upstream sources. A separate local check on `preferences_clean/train` (`n=120`) flagged `VERIFIER_MATH_FN(10/120)` and `PREFIX_DUP_TRAP(55.0%)` (corroborating HF Discussion #4 on formatting-based `math_mismatch` rejects).
- **`MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x`:** Created `2026-09-02`, last modified `2026-10-10`. HF Discussion #2 (`"Not training ready"`) closed without a fix. Stratified `n=60` shows 0 reasoning tokens across all sampled rows and 5,000 API rows vs 10,000 stated in the README.
- **`DSFFGFG456/fable-5-coding-and-debugging-traces`:** Created `2026-08-05`. All 60 sampled rows share repeated exact prompt prefixes (`100.0%` prefix and exact duplicates), with 73.3% empty reasoning and 16.7% empty content.
- **`r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation`:** Last modified `2026-08-02`. Only the head chunk (`n=20`) succeeded because midpoint and tail `/rows` requests returned `HTTP 501` (`SchemaMismatchError`), consistent with HF PR #4 on mixed-schema configs. Total row count on the viewer (`890,684`) is `15.37x` the card-stated `57,937`.
- **`TeichAI/claude-4.5-opus-high-reasoning-250x`:** Created `2025-11-27` (older repo). No license tag on the Hub metadata.
- **`nohurry/Opus-4.6-Reasoning-3000x-filtered`:** Last modified `2026-03-31` (older repo). Its own README directs users to use the original dataset instead of this filtered copy.
- **`Manusagents/GPT-5.5-...`:** Last modified `2026-08-29`. Sampled `n=60` rows across offsets `0`, `8.37M`, and `16.75M` contain 0 reasoning tokens and median 44 approx content tokens. HF Discussion #3 questions provenance of upstream sources.
- **`harness-hub/UltraCyber`:** Classified cleanly as `task_bundle` after adding `bundle_path` support. Structural row scanning does not verify external archive availability; HF Discussion #3 notes that 4,964 of 6,470 referenced tasks lack public archives.
- **`openbmb/UltraData-SFT-Agent-2609` and `ortexvortex/Qwen4Max-Hy4Flash-Distill`:** Both pass core reasoning-presence and duplication checks after `v1.0.0` calibration fixes (`prompt[:300]` avoids false alarms on shared 167-char boilerplate preambles; `visible_total_to_billed_ratio` includes serialized `assistant.tool_calls` JSON when `billed_token_field == "completion_tokens"`). Both carry elevated `NGRAM_LOOP_COLLAPSE` advisories (`23.3%` and `30.0%`), which should be filtered or audited for repeated code/tool outputs before SFT.
- **`open-r1/OpenR1-Math-220k`:** Passed cleanly; minor gold-answer issues remain worth re-verifying with SymPy before RL (see HF Discussion #15).
- **`thinkingmachines/tinkerbench`:** Viewer disabled (`HTTP 501`); README contains an explicit eval-only canary notice. Do not train on it.

## Excluded / Viewer-Limited Candidates

- `nvidia/OpenCodeReasoning` (`cc-by-4.0`): `/splits` returned `200`, but `/rows` returned `HTTP 422` (`Scan size limit exceeded`, shard > 300 MB).
- `guibibeau/inkling-2-frontier-k20-distill` (`apache-2.0`): `/splits` returned `200`, but `/rows` returned `HTTP 501` (`The dataset generation failed`, distributed as tar/npz shards).
- `allenai/tulu-3-sft-personas-math-filtered`: omitted in favor of explicit Apache-2.0/MIT/CC-BY reasoning-trace corpora (`license` tag absent on Hub metadata).

## Reproduce

```bash
PYTHONPATH=src python3 -m trace_autopsy.cli scan \
  aimar00/OpenFrontier-10K \
  MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x \
  DSFFGFG456/fable-5-coding-and-debugging-traces \
  r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation \
  TeichAI/claude-4.5-opus-high-reasoning-250x \
  nohurry/Opus-4.6-Reasoning-3000x-filtered \
  Manusagents/GPT-5.5-Gemini-3.1-Pro-Grok-4-Claude-Fable-5-Mythos-5-Qwen-3.7-Max-and-more-Distillation-Dataset \
  lordx64/reasoning-distill-claude-opus-4-7-max \
  harness-hub/UltraCyber \
  harness-hub/UltraTerminal \
  openbmb/UltraData-SFT-Agent-2609 \
  ortexvortex/Qwen4Max-Hy4Flash-Distill \
  thinkingmachines/tinkerbench \
  open-r1/OpenR1-Math-220k \
  HuggingFaceSwarms/FineSwarms-Math \
  jadaspecialist/DeepSeek-V4.1-Flash-Agentic-Reasoning-Traces \
  simplescaling/s1K-1.1 \
  bespokelabs/Bespoke-Stratos-17k \
  nvidia/OpenMathReasoning \
  open-thoughts/OpenThoughts-114k \
  --config-split nvidia/OpenMathReasoning=default/cot \
  --config-split openbmb/UltraData-SFT-Agent-2609=Code-Agent/train \
  --limit 60 --stratified \
  --out-json scorecard/live_20dataset_scorecard_2026_12_27.json \
  --out-html docs/index.html
```

*(Scan in chunks of 5 datasets if HuggingFace `datasets-server` returns transient `HTTP 429` rate limits.)*

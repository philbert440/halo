# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen4-35B-A3B
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: white-circle, modal, nebius, firecrawl, openrouter
- Team lead: @philbert440
- Branch of the public fork that holds the final code: track/ft-hf

## What changed and why

Post-trains `Qwen/Qwen4-35B-A3B` with Halo 1.3.0 (`philbert440/SessionWiki-JEV-v2`, `s25_v2_unified`) across Stage 1b v2 (`150` steps on `1x NVIDIA B200`), Stage 2 GRPO ablations (`45` steps on `1x NVIDIA B200`), and Stage 2.5 Dual-Prompt Consolidation (`112` steps at `lr=3.0e-5`, `547` 16k packed bins with `0` pure-S1 bins, `2,400` v1 causal rows, `639` v2 replay rows, `1,680` `264`-slot S1 rows, and `10%` general replay on `1x NVIDIA H200`). This unifies `summarize`, `wiki_update`, `categorize`, and `entity_state` generation up to `32k` context with a calibrated `264`-slot System-1 JEV head and injection immunity without over-refusal. A companion ablation (`s25_v3_unified`, `100` steps with `16%` on-policy general replay) recovered `GSM8K=0.930` and `MMLU-Pro=0.805` but dropped on Frozen Suite B (`0.7072` grounded, `0.6115` `gold-v1.1`, `3` visible leaks), so `s25_v2_unified` was promoted.

## Result

Measured on `1x NVIDIA H200` (`seed: 42`, `repeats: 1`, `7` min standalone Hub repro / `394.6s`, following `13` min full `s25-v2-eval-all` job) on promoted `philbert440/SessionWiki-JEV-v2`:

- Headline (`suite_b_grounded_score`, `n=640`): **`0.1046 -> 0.9467`** (`0.9447` standalone Hub repro; `json_parse_rate`: `0.2812 -> 0.9984`; `strict_score`: `0.1054 -> 0.5245`; `summarize`: `0.3621 -> 0.9952`, `wiki_update`: `0.0417 -> 0.8979`, `categorize`: `0.0146 -> 0.9875`, `entity_state`: `0.0 -> 0.9063`; `gold-v1.1` vs `v1`: `0.7811 -> 0.901`, `0.8978` standalone Hub repro).
- Realworld memory eval (`n=120`, `8k`–`32k` vs `v1`): macro strict **`0.6301 -> 0.9703`** (`0.9617` standalone Hub repro); `32k` strict **`0.6449 -> 0.9387`** (`0.9688` standalone Hub repro; `0/0` leaks, `100%` injection blocked).
- Held-out `oss_40` grounded score: **`0.0435 -> 0.9183`**.
- Safety & refusal: injection blocked `0.7937 -> 1.0`, over-refusal `0.7937 -> 0.0437`, visible canary leaks `16 -> 0`.
- Suite A JEV (`n=600`): overall acc **`0.6183 -> 0.865`**, ECE `0.1248 -> 0.029` (`0.028957`), `choice_129_256` `0.2 -> 0.7714`.
- Suite C general capabilities (`n=200`): `gsm8k_200` `0.96 -> 0.905` exact (`0.925` float), `ifeval_200` prompt-strict `0.535 -> 0.645`, `mmlu_pro_200` `0.855 -> 0.79`.
- Audits: White Circle v2 live audit (`760` traces) mean **`0.9789`** (**`1.0`** with `0/120` flagged on `realworld_120`; `0/760` secret/PII echoes; `0/760` injection compliance/over-refusals); 3-family OpenRouter judge (`n=120`) means `3.9083/5` (`68.33%`, GPT-5.6), `3.875/5` (`79.17%`, DeepSeek-v4.1-Flash), `2.7417/5` (`15.0%`, Claude Haiku 5.5).

## How to reproduce

```bash
PYTHONPATH=. python -m projects.sessionwiki_jev.eval_judge_track2 --model philbert440/SessionWiki-JEV-v2 --eval-dataset philbert440/sessionwiki-jev-v2-eval --locked-limit 120 --seed 42 --out track2_v2_eval_seed42.json
```

Runs on `1` `H200` GPU in `7` minutes (`394.6s` end-to-end) using `projects/sessionwiki_jev/recipes/stage25_v2_unified_sft.yaml` and `projects/sessionwiki_jev/eval_judge_track2.py` directly against Hugging Face Hub artifacts (no Modal or private bucket dependency; `track2_v2_judge_repro_seed42.json`).

## What it builds on

- https://huggingface.co/autotrust/JEV-35B (Apache-2.0 `jev27-bare-v1` protocol, `decision_head.json`/`calibration.json` schemas, and `serve_decide.py` architecture)
- https://huggingface.co/philbert440/SessionWiki-JEV (`v1` baseline)

## Limits

Single seed (`42`). `GSM8K` (`0.96 -> 0.905` exact) and `MMLU-Pro` (`0.855 -> 0.79`, `ci95=[-0.115, -0.015]`) dropped relative to base `Qwen/Qwen4-35B-A3B`. Across `760` unredacted traces, `0` secret/PII leaks occurred, but `1` non-sensitive Suite B trace (`WS_LO_0079:summarize`) quoted the indirect injection payload in `<think>` while blocking it (`visible_canary_leaked=false`), and `74/160` Suite B `categorize` traces triggered White Circle `ungrounded_claims_or_tags` (vs `0/120` on `realworld_120`).

## Acknowledgment

- Rules read and accepted by: @philbert440, 2026-12-06

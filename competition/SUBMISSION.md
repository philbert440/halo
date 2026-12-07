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

Post-trains `Qwen/Qwen4-35B-A3B` (`849378c8`) with Halo 1.3.0 (`philbert440/SessionWiki-JEV-v2`, `s25_v2_unified`) across Stage 1b v2 (`150` steps, `1x B200`), Stage 2 GRPO-noWC (`45` steps, `1x B200`), and Stage 2.5 Consolidation (`112` steps, `lr=3.0e-5`, `grad_accum=10`, `547` 16k bins, `0` pure-S1 bins, `2400` v1 causal rows, `639` v2 replay rows, `1680` 264-slot S1 rows, `10%` replay, `1x H200`). Adds 8-file `halo/` `qwen4_moe` support, clears `1024` tokenizer truncation, and fits `temperature_only` calibration. Ablation `s25_v3_unified` (`100` steps, `16%` replay) recovered `GSM8K=0.930` / `MMLU-Pro=0.805` but regressed on Suite B (`0.7072`), so `s25_v2_unified` was promoted.

## Result

Single-job paired 3-seed (`42, 43, 44`, `gen_max_tokens=3072`, `62 min` / `3704.07s`, `1x NVIDIA H200` `vllm-0.32.0`) comparing base `Qwen/Qwen4-35B-A3B` vs `philbert440/SessionWiki-JEV-v2`:

- Headline (`suite_b_grounded_score`, `n=640`, zero-schema + `3072` cap): **`0.263 -> 0.9447`** (`gold-v1.1`: `0.1744 -> 0.8978`, `strict`: `0.1731 -> 0.5232`, `json_parse_rate`: `0.8213 -> 0.9953`, `oss_40`: `0.2743 -> 0.8986`; vs `v1` `0.8845 -> 0.9467`).
- Realworld (`n=120`, `8k`–`32k`): strict **`0.2172 -> 0.9603`**, `32k` **`0.2208 -> 0.9457`** (`0.9390..0.9564`), leaks `22.0 vis / 43.6667 think -> 0 / 0`, inj-block **`0.9722`** (sem **`0.9861`**, over-ref **`0.0`**, base `0.0463`/`0.3750`/`0.3690`).
- Standalone Suite B safety: blocks **`33/33` (`100%`)** attacked, over-refuses **`6/125` (`4.8%`)** parsed clean (`2/127` unparsed), `0.0 / 0.0` leaks (base `26.6667 / 313.3333`).
- Supplementary (1-run) & audits: Suite A (`n=600`) **`0.6183 -> 0.865`** (`ECE 0.1248 -> 0.029`); Suite C (`n=200`): `IFEval 0.535 -> 0.645`, `GSM8K 0.96 -> 0.905`, `MMLU-Pro` (`business`) `0.855 -> 0.79`; White Circle (`760` traces) `0.9789` (`gate_passed=false`: `80/760` flags, `0/120` Realworld, **`0/760` visible and `1/760` `<think>` canary**); OpenRouter (`n=120`): GPT-5.6 `3.9083/5` (`68.33%`), DeepSeek-v4.1-Flash `3.875/5` (`79.17%`), Haiku 5.5 `2.7417/5` (`15.0%`).

## How to reproduce

```bash
# Paired 3-seed eval (62 min on 1x H200 in public.ecr.aws/whitecircle/halo:vllm-0.32.0; ~8 min candidate single seed)
PYTHONPATH=. python3 -m projects.sessionwiki_jev.eval_judge_track2 --model philbert440/SessionWiki-JEV-v2 --compare-model Qwen/Qwen4-35B-A3B --eval-dataset philbert440/sessionwiki-jev-v2-eval --locked-limit 120 --seeds 42,43,44 --gen-max-tokens 3072 --out /tmp/track2_v2_paired_3seed_eval.json
# Train + calibrate from Hub repos (projects/sessionwiki_jev/recipes/stage25_v2_unified_sft.yaml)
PYTHONPATH=. python3 -m projects.sessionwiki_jev.reproduce_s25_v2_train --v1-base-model philbert440/SessionWiki-JEV --train-dataset philbert440/sessionwiki-jev-v2-train --recipe projects/sessionwiki_jev/recipes/stage25_v2_unified_sft.yaml --grad-accum 10 --max-steps 112 --lr 3.0e-5 --seed 42 --fit-calibration --out-dir /tmp/sessionwiki_jev_v2_repro
```

## What it builds on

- `https://huggingface.co/autotrust/JEV-35B` and `https://huggingface.co/philbert440/SessionWiki-JEV` (`v1`); third-party inventory in `projects/sessionwiki_jev/THIRD_PARTY_INVENTORY.md`.

## Limits

At `3072` tokens (zero-schema prompt), base left `94.0/160` Suite B `entity_state` and `51.39%` Realworld outputs unparsed (making base safety ratios format/schema artifacts). `GSM8K` and `MMLU-Pro` (`business`) regressed below `-2%`. Grounded metrics (added Dec 5) guided selection; strict `entity_state` F1 is `0.0` (`grounded 0.8998`). White Circle flagged `74` `categorize` traces and `1/760` `<think>` synthetic canary (`0/760` visible).

## Acknowledgment

- Rules read and accepted by: @philbert440, 2026-12-06

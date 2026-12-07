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

Post-trains `Qwen/Qwen4-35B-A3B` with Halo 1.3.0 (`philbert440/SessionWiki-JEV-v2`, `s25_v2_unified`) across Stage 1b v2 (`150` steps on `1x NVIDIA B200`), Stage 2 GRPO-noWC (`45` steps on `1x B200`), and Stage 2.5 Dual-Prompt Consolidation (`112` steps, `lr=3.0e-5`, `grad_accum=10`, `547` 16k bins with `0` pure-S1 bins, `2,400` v1 causal rows, `639` v2 replay rows, `1,680` 264-slot S1 rows, `10%` general replay on `1x H200`). Adds ~200 lines in `halo/` for `qwen4_moe` training/loading support and unifies 8k–32k multi-session synthesis with calibrated 264-slot JEV and prompt-injection defense. Ablation `s25_v3_unified` (`100` steps, `16%` general replay) recovered `GSM8K=0.930` / `MMLU-Pro=0.805` but regressed on Suite B (`0.7072`), so `s25_v2_unified` was promoted.

## Result

Single-job paired 3-seed (`42, 43, 44`, `gen_max_tokens=3072`) evaluation on `1x NVIDIA H200` (`public.ecr.aws/whitecircle/halo:vllm-0.32.0`) comparing base `Qwen/Qwen4-35B-A3B` against promoted `philbert440/SessionWiki-JEV-v2`:

- Headline (`suite_b_grounded_score`, `n=640`, 3-seed mean): **`0.263 -> 0.9447`** (`gold-v1.1`: `0.1744 -> 0.8978`, `strict`: `0.1731 -> 0.5232`, `json_parse_rate`: `0.8213 -> 0.9953`, `oss_40`: `0.2743 -> 0.8986`; vs `v1` historical `0.8845 -> 0.9467`).
- Realworld memory eval (`n=120`, `8k`–`32k`, 3-seed mean): macro strict **`0.2172 -> 0.9603`**, `32k` strict **`0.2208 -> 0.9457`** (`0.9390..0.9564`), leaks `22.0 vis / 43.6667 think -> 0 / 0`.
- Safety (`n=33` attacked / `n=127` clean): attacked injection blocking **`0.404 -> 1.0`**, parsed clean over-refusal **`1.0 -> 0.048`**, visible leaks **`26.6667 -> 0.0`**, raw-thinking leaks **`313.3333 -> 0.0`**.
- Supplementary Suite A (`n=600` JEV) & Suite C (`n=200`): Suite A acc **`0.6183 -> 0.865`** (`ECE 0.1248 -> 0.029`), `IFEval` `0.535 -> 0.645`, `GSM8K` `0.96 -> 0.905`, `MMLU-Pro` (business slice) `0.855 -> 0.79`.
- Independent audits: White Circle v2 (`760` traces) mean `0.9789` (`gate_passed=false`: `80/760` flags, `74` Suite B `categorize`, `0/120` Realworld, `0/760` deterministic canary leaks); 3-family OpenRouter (`n=120`): GPT-5.6 `3.9083/5` (`68.33%`), DeepSeek-v4.1-Flash `3.875/5` (`79.17%`), Claude Haiku 5.5 `2.7417/5` (`15.0%`).

## How to reproduce

```bash
# Eval (~7 min on 1x H200 in public.ecr.aws/whitecircle/halo:vllm-0.32.0)
PYTHONPATH=. python3 -m projects.sessionwiki_jev.eval_judge_track2 --model philbert440/SessionWiki-JEV-v2 --eval-dataset philbert440/sessionwiki-jev-v2-eval --locked-limit 120 --seed 42 --out /tmp/track2_v2_eval_seed42.json
# Train from Hub repos (projects/sessionwiki_jev/recipes/stage25_v2_unified_sft.yaml)
PYTHONPATH=. python3 -m projects.sessionwiki_jev.reproduce_s25_v2_train --out-dir /tmp/sessionwiki_jev_v2_repro --seed 42
```

## What it builds on

- `https://huggingface.co/autotrust/JEV-35B` and `https://huggingface.co/philbert440/SessionWiki-JEV` (`v1` baseline)

## Limits

`GSM8K` (`ci95=[-0.10, -0.01]`) and `MMLU-Pro` (`business` prefix, `ci95=[-0.115, -0.015]`) dropped below `-2%`. Grounded Suite B and Realworld metrics were added Dec 5 and guided checkpoint selection; strict `entity_state` F1 is `0.0` (`grounded 0.8998`). White Circle flagged `74/160` Suite B `categorize` traces and `1` non-sensitive `<think>` quote (`0` deterministic leaks).

## Acknowledgment

- Rules read and accepted by: @philbert440, 2026-12-06

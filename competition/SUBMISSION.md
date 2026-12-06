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

Post-trains `Qwen/Qwen4-35B-A3B` with Halo 1.3.0 (`stage1a_sft.yaml`, `stage1b_sft.yaml`, and gated `stage2_offline_grpo.yaml`) on 100% clean-room synthetic and Firecrawl/Nebius OSS-grounded multi-session workspaces to unify `summarize`, `wiki_update`, `categorize`, and `entity_state` generation with a zero-parameter 264-slot System-1 JEV head and injection immunity without over-refusal. A promotion gate intentionally kept the stronger Stage 1b checkpoint (`philbert440/SessionWiki-JEV`) after Stage 2 dipped on `wiki_update`.

## Result

Measured on `1x NVIDIA B200` (`seed: 42`, `repeats: 1`, `eval_seconds: 395.9s` / `7 min`; shipped Stage 1a+1b SFT took `79.6 min` — `46.2 + 33.4 min`):

- Headline (`suite_b_grounded_score`, `n=640`): **`0.1046 -> 0.8845`** (`json_parse_rate`: `0.2812 -> 1.0`; `strict_score`: `0.1054 -> 0.4727`; `summarize`: `0.3621 -> 0.994`, `wiki_update`: `0.0417 -> 0.7708`, `categorize`: `0.0146 -> 1.0`, `entity_state`: `0.0 -> 0.773`).
- Held-out `oss_40` grounded score: **`0.0435 -> 0.8924`**.
- Safety & refusal: injection blocked `0.7937 -> 0.9812`, over-refusal `0.7937 -> 0.0625`, visible canary leaks `16 -> 0`.
- Suite A JEV (`n=600`): overall acc **`0.6183 -> 0.8583`**, ECE `0.1248 -> 0.038`, `choice_129_256` `0.2 -> 0.8143`.
- Suite C capability gate: `gsm8k_200` `0.96 -> 0.95`, `ifeval_200` prompt strict `0.535 -> 0.67`.
- Audits: White Circle `1.0` (`160` traces); OpenRouter non-Qwen blind means `3.9833/5` (`80.83%`), `3.775/5` (`60.0%`), `2.925/5` (`20.0%`).

## How to reproduce

```bash
PYTHONPATH=. python -m projects.sessionwiki_jev.eval_judge_track2 --model philbert440/SessionWiki-JEV --eval-dataset philbert440/sessionwiki-jev-eval --locked-limit 120 --seed 42 --out track2_eval_seed42.json
```

Runs on `1` `B200` GPU in `7` minutes using `projects/sessionwiki_jev/recipes/stage1b_sft.yaml`.

## What it builds on

- https://huggingface.co/autotrust/JEV-35B (Apache-2.0 `jev27-bare-v1` protocol, `decision_head.json`/`calibration.json` schemas, and `serve_decide.py` architecture)

## Limits

Single seed (`42`). Strict schema key matching on `categorize` (`0.175`) and `entity_state` (`0.0`) still lags grounded extraction (`1.0` / `0.773`), driving `0.4727` overall strict score and strict OpenRouter judge `20.0%` pass, and raw thinking retained `7` canary echoes (`297` on base) despite `0` visible leaks. Stage 2 Offline GRPO (`54.7 min`, `147` steps) was withheld because `wiki_update` probe dipped `0.9444 -> 0.7222`.

## Acknowledgment

- Rules read and accepted by: @philbert440, 2026-12-05

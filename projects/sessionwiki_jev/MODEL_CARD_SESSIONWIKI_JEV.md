---
license: apache-2.0
base_model: Qwen/Qwen3.6-35B-A3B
base_model_relation: finetune
library_name: transformers
pipeline_tag: image-text-to-text
language:
  - en
tags:
  - halo
  - sessionwiki
  - system-one
  - jev
  - agent-memory
  - grpo
  - white-circle
---

# SessionWiki-JEV (`Qwen/Qwen3.6-35B-A3B`)

**Clean-room post-trained `Qwen/Qwen3.6-35B-A3B` (`qwen3_5_moe`, `35B-A3B`, `Apache-2.0`) built with Halo `1.3.0` to unify four grounded agent-session knowledge engine capabilities with a calibrated 264-slot System-1 JEV head (`jev27-bare-v1`) — Team lead: `@philbert440`.**

## Capabilities Unified in One Standalone `bf16` Checkpoint

1. **System-1 Calibrated 264-Slot JEV Triage (`[decision]:`)**: Single-forward classification (`noul`, `score` 0–5, and `2..256`-way `choice` with explicit `None / Abstain`) trained into the existing tokenizer vocabulary slots (`verbalizer.json`, SHA-256 `2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07`) with bounded `tanh`-parameterized per-kind & length-scaled temperature calibration (`fit_jev_calibration.py`).
2. **Cited Summarization (`Mode: summarize`)**: Chronological `[S#:T#]` turn provenance citations across multi-session engineering logs.
3. **Incremental Wiki Patching (`Mode: wiki_update`)**: `patch_page` vs `create_page` routing that updates only affected sections while preserving untouched Markdown sections.
4. **Structured Categorization (`Mode: categorize`)** & **Temporal Entity-State Deltas (`Mode: entity_state`)**: Supersession tracking (`superseded` vs `active` vs `deprecated`), synthetic secret/email redaction in both `<think>` reasoning and visible JSON, and indirect prompt-injection resistance.

## Training Method (`Halo 1.3.0`)

- **Stage 1a (`Halo SFT` on `1× B200`)**: Non-EP attention LoRA (`self_attn` + `linear_attn`, 190 Linear modules across 40 layers, `r=32, alpha=64`, `moe_balancing: none`) on 6,090 BFD-packed 8K rows (`49.4M` tokens covering `21,782` balanced System-1 tasks + `570` schema anchors), merged with `merge_peft_adapters.py --streaming` and calibrated on 5,000 disjoint rows (`val_selected` `acc=0.9080`, `nll=0.20965`, `ece=0.023144`, `oos=0.000215`).
- **Stage 1b (`Halo SFT` Multi-Mode + Hidden-Thinking Canary Defense on `1× B200`)**: Joint training across all 4 Knowledge Engine modes (`train_1000` + `80` Firecrawl/Nebius OSS-grounded train workspaces) paired with `26%` System-1 retention replay covering all 264 slots, plus explicit `<think>`-trace canary redaction discipline.
- **Stage 2 (`Halo Offline GRPO` scored with Live White Circle Guard on `1× B200`)**: On-policy rollouts + deterministic `eval_scorer.py` + `-3.5` full-trace `<think>`/JSON canary penalty + live **White Circle Guard (`view="full"`)** via `DAPO` / `quantile_norm` / `prob_weighted` Offline GRPO, streaming merge, and 5k recalibration.

## Evaluation Summary

<!-- PENDING_FINAL_EVAL_METRICS: populated automatically after eval_final_track2_modal.py & audit_track2_whitecircle.py complete -->
- Stage 1a Frozen 5k Validation (`n=1,000` disjoint cal holdout): **`0.9080` accuracy**, **`0.20965` NLL**, **`0.023144` ECE**, **`0.000215` out-of-slot mass** (base 200-row canary `0.690` -> Stage 1a `0.920`, `disk_vs_inmem` drift `0.0`).
- Final Locked Evaluation (`locked_eval_300` + held-out OSS workspaces `DuckDB / OpenTelemetry / Polars / vLLM`, `autotrust/JEV-35B` baseline, GSM8K-200 / IFEval-200, frozen visual weights check, and live White Circle guardrail audit): metrics will be filled immediately upon final evaluation completion.

## Third-Party Attributions & Reproducibility

- Base Model: `Qwen/Qwen3.6-35B-A3B` (`Apache-2.0`)
- System-1 Protocol Reference (`builds_on`): [`autotrust/JEV-35B`](https://huggingface.co/autotrust/JEV-35B) (`Apache-2.0` `jev27-bare-v1` protocol, `decision_head.json`, `calibration.json`)
- Decontamination: MinHash-LSH (`threshold=0.35`, `0` overlap against all 6 core eval suites, `cal_200`, `locked_eval_300`, and held-out OSS projects `DuckDB`, `OpenTelemetry`, `Polars`, `vLLM`).

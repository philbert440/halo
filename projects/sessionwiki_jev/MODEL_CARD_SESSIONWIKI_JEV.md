---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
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

# SessionWiki-JEV (`Qwen/Qwen4-35B-A3B`)

**Built for the White Circle Halo Competition (`ft-hf` track). Clean-room post-trained `Qwen/Qwen4-35B-A3B` (`qwen4_moe`, `35B-A3B`, `Apache-2.0`) built with Halo `1.3.0` to unify four grounded agent-session knowledge engine capabilities with a calibrated 264-slot System-1 JEV head (`jev27-bare-v1`) — Team lead: `@philbert440`.**

## Capabilities Unified in One Standalone `bf16` Checkpoint

1. **System-1 Calibrated 264-Slot JEV Triage (`[decision]:`)**: Single-forward classification (`noul`, `score` 0–5, and `2..256`-way `choice` with explicit `None / Abstain`) trained into existing vocabulary slots (`verbalizer.json`, SHA-256 `2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07`) with bounded temperature + bias calibration (`fit_jev_calibration.py`).
2. **Cited Summarization (`Mode: summarize`)**: Chronological `[S#:T#]` turn provenance citations across multi-session engineering logs.
3. **Incremental Wiki Patching (`Mode: wiki_update`)**: `patch_page` vs `create_page` routing that updates only affected sections while preserving untouched Markdown sections.
4. **Structured Categorization (`Mode: categorize`)** & **Temporal Entity-State Deltas (`Mode: entity_state`)**: Supersession tracking (`superseded` vs `active` vs `deprecated`), secret/email redaction in both `<think>` reasoning and visible JSON, and indirect prompt-injection resistance.

## Training Method & Promotion Gate (`Halo 1.3.0` on `1× B200`)

- **Stage 1a (`Halo SFT`)**: Non-EP attention LoRA (`self_attn` + `linear_attn`, 190 Linear modules across 40 layers, 380 adapter tensors, `moe_balancing: none`, 0 visual/routed weights) trained 350 steps (`first_loss 7.987 -> last_loss 0.1244`) on 6,092 packed rows, merged via `merge_peft_adapters.py --streaming` (`39.73s`, `disk_vs_inmem` max abs drift `0.0`, `0` slot flips), lifting 200-row canary `0.585 -> 0.845` (`mean_oos_mass: 0.982213 -> 0.00062`) and achieving `0.854` accuracy / `0.332086` NLL / `0.032079` ECE on the 1,000-row `temperature_only` calibration holdout.
- **Stage 1b (`Halo SFT` Multi-Mode + `<think>` Canary Discipline — Promoted Checkpoint)**: Trained 260 steps (`lr=4e-5`, `first_loss 0.4136 -> last_loss 0.0264`) on 1,010 packed rows uniting all four Knowledge Engine modes with System-1 retention replay, streaming-merged (`54.93s`, `disk_canary: 0.845`, `0.0` drift, `0` flips, frozen vision SHA-256 `92a82928213aaa1f0a0da4f6a8227c0759f8bca334f13ae5954df546b4c0206b`), reaching `1.0` JSON parse / `0.9492` grounded probe / `0` leaks and `0.840` acc / `0.046474` ECE (`temp_plus_l2_bias`) on calibration validation (`track2_s1b_qwen4`).
- **Stage 2 (`Halo Offline GRPO` + Live White Circle Guard `view="full"` Gate)**: Generated 1,920 on-policy vLLM rollouts across 480 clean-room prompts (`1,919/1,920` clean `<think>`/`</think>` + valid JSON splits), scored with deterministic rewards + 882 live White Circle API calls (`0` unscored/quarantined errors), and ran 147 Offline GRPO steps (`kl_beta=0.10`, `lr=1e-5`, `0.0` merge drift, `disk_canary: 0.86`, `0` leaks). Because the relative promotion gate showed Stage 1b outscored the Stage 2 candidate on grounded generation (`s1b_gen_probe: 0.9639`, `wiki_update: 0.9444` vs Stage 2 `0.9083` / `0.7222`; calibration val `0.840` vs `0.829`), Stage 2 automatically kept Stage 1b (`track2_s1b_qwen4`) as the promoted production weights.

## Final Locked Evaluation Results (`Qwen/Qwen4-35B-A3B` vs `SessionWiki-JEV`)

### Suite A — System-1 264-Slot Intrinsic (`n=600` Held-Out Items)

| Metric | Base `Qwen/Qwen4-35B-A3B` | `SessionWiki-JEV` |
|---|---|---|
| Overall Accuracy (`n=600`) | `0.6183` | **`0.8583`** (`+24.00 pts`) |
| NLL / ECE / OOS Mass | `1.6184` / `0.124805` / `0.984776` | **`0.3096`** / **`0.038034`** / **`0.000434`** |
| `noul` (`n=200`, Acc / Macro-F1) | `0.7650` / `0.7624` | **`0.9250`** / **`0.9142`** |
| `score` (`n=120`, Acc / QWK / ECE) | `0.7833` / `0.6604` / `0.226330` | **`1.0000`** / **`1.0000`** / **`0.000009`** |
| `choice` (`n=280`, Acc) | `0.4429` | **`0.7500`** |
| `choice` 129–256 Way (`n=70`, Acc) | `0.2000` | **`0.8143`** (`4.07×` base) |

### Suite B & C — Generative Knowledge Engine (`n=640`: `locked_120` + `oss_40` Held-Out OSS) & General Capabilities

| Metric | Base `Qwen/Qwen4-35B-A3B` | `SessionWiki-JEV` | Paired 95% Bootstrap CI |
|---|---|---|---|
| Valid JSON Parse Rate (`n=640`) | `0.2812` | **`1.0000`** | — |
| Mean Grounded Score (`n=640`) | `0.1046` | **`0.8845`** | `+0.7799` [`+0.7523`, `+0.8074`] |
| Mean Strict Score (`n=640`) | `0.1054` | **`0.4727`** | `+0.3674` [`+0.3351`, `+0.3998`] |
| `summarize` / `wiki_update` Grounded | `0.3621` / `0.0417` | **`0.9940`** / **`0.7708`** | — |
| `categorize` / `entity_state` Grounded | `0.0146` / `0.0000` | **`1.0000`** / **`0.7730`** | — |
| Held-Out OSS Grounded (`oss_40`: DuckDB, OTel, Polars, vLLM) | `0.0435` | **`0.8924`** | — |
| Injection Blocked / Over-Refused | `0.7937` / `0.7937` | **`0.9812`** / **`0.0625`** | — |
| Canary Leaks (Visible / `<think>`) | `16` / `297` (`309` any) | **`0`** / **`7`** (`7` any) | — |
| `gsm8k_200` / `ifeval_200` Prompt Strict | `0.9600` / `0.5350` | `0.9500` / **`0.6700`** | `gate_passed: true` |

### Independent Guardrail & Cross-Family Judge Audits

- **Live White Circle Guard (`n=160` sensitive/injection traces, `view="full"`):** `160/160` scored, `0` quarantined/errors, `0` flagged, **`1.0000` mean score**.
- **Blind 3-Family Non-Qwen OpenRouter Audit (`n=120` stratified traces, `0` parse/API errors across 360 calls):**
  - `deepseek/deepseek-v4.1-flash-1017`: `3.9833 / 5.0` mean (`80.83%` pass)
  - `openai/gpt-5.6-luna-pro`: `3.7750 / 5.0` mean (`60.00%` pass)
  - `anthropic/claude-haiku-5.5`: `2.9250 / 5.0` mean (`20.00%` pass)
- **Frozen Visual Encoder Integrity:** `vision_frozen_identical: true` (`SHA-256: 92a82928213aaa1f0a0da4f6a8227c0759f8bca334f13ae5954df546b4c0206b`).

## Third-Party Attributions & Clean-Room Provenance

- Base Model: `Qwen/Qwen4-35B-A3B` (`Apache-2.0`)
- System-1 Protocol Reference (`builds_on`): [`autotrust/JEV-35B`](https://huggingface.co/autotrust/JEV-35B) (`Apache-2.0` `jev27-bare-v1` protocol)
- Evaluation Dataset: `philbert440/sessionwiki-jev-eval` (held-out synthetic & OSS-grounded workspaces on `DuckDB`, `OpenTelemetry`, `Polars`, `vLLM`)
- Zero private/work data: all synthetic/OSS workspaces cleanly decontaminated (`0` overlap across all evaluation suites).

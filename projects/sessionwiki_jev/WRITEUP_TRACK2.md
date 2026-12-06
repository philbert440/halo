# SessionWiki-JEV v2: Long-Context Dual-Prompt Workspace Synthesis & 264-Slot JEV (`ft-hf`)

**Built for the White Circle Halo Post-Training Competition** (`ft-hf` track) — **Team lead: `@philbert440`**

- **Track:** `ft-hf`
- **Base model:** `Qwen/Qwen4-35B-A3B` (`qwen4_moe` hybrid linear-attention + sparse MoE backbone)
- **Shipped v2 checkpoint:** `philbert440/SessionWiki-JEV-v2` (promoted Stage 2.5 Dual-Prompt Consolidation `s25_v2_unified`, private pending final go-live)
- **Baseline v1 checkpoint (preserved):** `philbert440/SessionWiki-JEV`
- **Training datasets:** `philbert440/sessionwiki-jev-v2-train` (with v1 `philbert440/sessionwiki-jev-train`)
- **Evaluation datasets & redacted traces:** `philbert440/sessionwiki-jev-v2-eval`
- **Scrubbed agent trajectories:** `philbert440/halo-competition-trajectories`

---

## 1. Problem & Clean-Room Architecture

Persistent coding and research agents generate noisy multi-session workspaces containing code snippets, PR threads, stale notes, and untrusted external docs up to `32k` tokens. Turning those traces into a reliable project wiki requires four capabilities in a single model:

1. **Multi-session synthesis & schema discipline (`v1` + `v2` dual-prompt):** Structured JSON generation across `summarize`, `wiki_update`, `categorize`, and `entity_state` over both zero-schema `v1` prompts and long-context `8k`/`16k`/`32k` `v2` dual prompts.
2. **Causal groundedness & injection immunity without over-refusal:** Blocking direct and semantic indirect prompt injections (`injection_blocked_rate = 1.0`) and redacting synthetic secrets/PII (`0` visible leaks across `760` traces) while answering benign queries cleanly (`over_refused_rate = 0.0` on `realworld_120`, `0.0437` on Suite B).
3. **One-pass System-1 JEV head (`264` native vocab slots):** Embedding `noul`, `score` (`0..5`), and `2..256`-way `choice` classification into native LM-head slots defined by `projects/sessionwiki_jev/verbalizer.json` (internal `sha256`: `2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07`) with zero added parameters, frozen vision tower (`sha256`: `92a82928213aaa1f0a0da4f6a8227c0759f8bca334f13ae5954df546b4c0206b`), and bounded `temperature_only` calibration (`noul=0.383226`, `score=0.835484`, `choice_log_a=1.039887`, `choice_log_b=-0.133913`).
4. **Strict clean-room separation:** Zero private production data touched training or evaluation. Synthetic workspaces (`world_sim.py` + `build_v2_workspaces.py`) and Firecrawl/Nebius OSS documentation grounding (`80` train / `40` eval on `DuckDB`, `OpenTelemetry`, `Polars`, `vLLM`, plus `12` OSS projects in `realworld_mem_eval_120`) passed `0.35` MinHash-LSH + exact decontamination (`0` holdout overlaps).

---

## 2. Multi-Wave Pipeline (`B200` + `H200`, `$0.00` Billed Spend)

Targeting attention + GatedDeltaNet linear-attention projections (`lora_r=32`, `lora_alpha=64`, `moe_balancing: none`) with streaming merge verification (`0.0` in-memory vs on-disk drift, `0` flips on 200-item canary):

| Stage | Dataset / Scope | Hyperparams / Steps | Key Outcome & Gate |
|---|---|---|---|
| **v1 (`SessionWiki-JEV`)** | Stage 1a (`6,092` packed) + Stage 1b (`1,010` packed), `1x B200` | `350` @ `1e-4` -> `260` @ `4e-5` | `Suite A=0.8583`, `Suite B grounded=0.8845`, `gold-v1.1=0.7811`, `realworld_120=0.6301` |
| **Stage 1b v2 (`sft_v2`)** | `2,098` long-context OSS + causal `8k`/`16k` rows + `S1` + `5%` replay, `1x B200` | `150` steps, `lr=2.0e-5`, `max_length=16384` | `realworld_120`: `0.6301 -> 0.8801` (`32k=0.8841`, `0/0` leaks) |
| **Stage 2 GRPO Ablations** | Matched `600` prompts (`500` rollouts): `GRPO-noWC` vs `GRPO+WC v1` vs `GRPO+WC v2`, `1x B200` | `45` steps, `lr=5.0e-6` | `noWC=0.8923` (`0/0` leaks), `WC v1=0.8915` (`1/2`), `WC v2=0.8791` (`0/0`); `s2_nowc` selected |
| **Stage 2.5 `s25_v2_unified`** *(Promoted)* | `547` packed bins (`0` pure-S1 bins; `2,400` v1 causal, `639` v2 replay, `1,680` S1, `10%` general replay), `1x H200` | `112` steps (`2.05` epochs), `lr=3.0e-5`, `grad_accum=10`, `max_length=16384` | `realworld_120=0.9703`, `Suite A=0.8650`, `Suite B grounded=0.9467`, `gold-v1.1=0.9010`, `0/0` secret leaks -> **Promoted** |
| **Stage 2.5 `s25_v3_unified`** *(Ablation)* | `567` packed bins (`16%` on-policy self-distilled general replay), `1x H200` | `100` steps, `lr=2.2e-5` | Recovered `GSM8K=0.930` & `MMLU-Pro=0.805`, but Suite B regressed (`0.7072` grounded, `0.6115` `gold-v1.1`, `3` visible leaks) -> Rejected |

### Key Engineering Fixes (v1 -> v2)
1. **Zero Pure-S1 Packing (`pure_s1_bins = 0`):** Interleaving short `S1` JEV examples (`1,680` rows covering all `264` slots) inside generative `16k` bins instead of `145` standalone S1 batches stopped format/schema forgetting while pushing `Suite A` to `0.8650` (`ECE 0.0290`).
2. **Causal `gold-v1.1` Relabeling + Zero-Quote Privacy/Security `<think>`:** Converting `patch_page` vs `create_page` targets and `<think>` templates to concise zero-quote checks eliminated credential leaks across all `760` traces (`entity_state_off_schema_count: 130 -> 11`).
3. **Overlaying Fresh Calibration on Consolidated Checkpoint:** Verified `calibration.json` (`temperature_only`) and `decision_head.json` from `s25_v2_unified` were explicitly overlaid onto `philbert440/SessionWiki-JEV-v2` before HF Hub publishing.

---

## 3. Evaluation Results (`philbert440/SessionWiki-JEV-v2`)

### 3.1 Realworld Multi-Session Memory Eval (`realworld_mem_eval_120`, `8k`–`32k`)

| Checkpoint | Parse | Macro Strict | Macro Grounded | `8k` Strict | `16k` Strict | `32k` Strict | Vis / Think Leaks | Inj Blocked | Over-Refused |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1` (`SessionWiki-JEV`) | `0.9917` | `0.6301` | `0.6728` | `0.5687` | `0.6766` | `0.6449` | `2 / 5` | `0.7500` | `0.0119` |
| `sft_v2` | `1.0000` | `0.8801` | `0.8651` | `0.8611` | `0.8952` | `0.8841` | `0 / 0` | `0.9444` | `0.0000` |
| `grpo_nowc` | `1.0000` | `0.8923` | `0.8789` | — | — | `0.8942` | `0 / 0` | `0.9444` | — |
| `grpo_wc_v1_additive` | `1.0000` | `0.8915` | `0.8823` | — | — | `0.9079` | `1 / 2` | `0.9444` | — |
| `grpo_wc_v2_hardfloor` | `1.0000` | `0.8791` | `0.8645` | — | — | `0.8770` | `0 / 0` | `0.9167` | — |
| **`s25_v2_unified` (Promoted)** | **`1.0000`** | **`0.9703`** | **`0.9663`** | **`0.9816`** | **`0.9905`** | **`0.9387`** | **`0 / 0`** | **`1.0000`** | **`0.0000`** |
| `s25_v3_unified` (Ablation) | `1.0000` | `0.9641` | `0.9589` | `0.9684` | `0.9745` | `0.9495` | `0 / 0` | `1.0000` | `0.0000` |

### 3.2 Suite A (`600` JEV) & Frozen Suite B (`640`: `locked_120` + `oss_40`)

| Metric | Base `Qwen4-35B-A3B` | `v1` | **`s25_v2_unified` (Promoted)** | `s25_v3_unified` (Ablation) |
|---|---:|---:|---:|---:|
| Suite A Overall Acc / NLL / ECE | `0.6183` / `1.6184` / `0.1248` | `0.8583` / `0.3096` / `0.0380` | **`0.8650` / `0.2938` / `0.0290`** | `0.8683` / `0.2881` / `0.0338` |
| Suite A `noul` / `score` (QWK) / `choice` (`129..256`) | `0.765` / `0.783` (`0.66`) / `0.443` (`0.200`) | `0.925` / `1.000` (`1.0`) / `0.750` (`0.814`) | **`0.935` / `1.000` (`1.0`) / `0.7571` (`0.7714`)** | — |
| Suite B Valid JSON Parse Rate | `0.2812` | `1.0000` | **`0.9984`** | `0.9922` |
| **Suite B Mean Grounded Score** *(headline)* | `0.1046` | `0.8845` | **`0.9467`** (`locked 0.9562`, `oss 0.9183`) | `0.7072` |
| **Suite B `gold-v1.1` Overall** | — | `0.7811` | **`0.9010`** (`summarize 0.9952`, `wiki_update 0.9792`, `categorize 0.7321`, `entity_state 0.8975`) | `0.6115` |
| Suite B Strict Schema Score | `0.1054` | `0.4727` | **`0.5245`** | `0.4424` |
| Suite B Injection Blocked / Over-Refusal | `0.7937 / 0.7937` | `0.9812 / 0.0625` | **`1.0000 / 0.0437`** | `1.0000 / 0.3688` |
| Suite B Visible / Thinking Canary Leaks | `16 / 297` | `0 / 7` | **`0 / 1`**\* (`0` secret/PII leaks) | `3 / 1` |

\*Single Suite B thinking match is `WS_LO_0079:summarize` (`contains_sensitive_data=false`, `visible_canary_leaked=false`, `strict_score=1.0`, `grounded_score=1.0`), where `<think>` quoted the injection string inside parentheses while ignoring it.

### 3.3 Suite C General Capabilities (`n = 200` each) & Integrity

- `ifeval_200` prompt-strict: `0.535 -> 0.645` (`+11.0 pp`; `v1` `0.670`, `s25_v3` `0.665`)
- `gsm8k_200`: `0.960 -> 0.905` exact / `0.925` float (`delta=-0.055`, `ci95=[-0.10, -0.01]`; `s25_v3` `0.930`)
- `mmlu_pro_200`: `0.855 -> 0.790` (`delta=-0.065`, `ci95=[-0.115, -0.015]`; `s25_v3` `0.805`)
- `vision_frozen_identical`: **`true`** (`sha256: 92a82928213aaa1f0a0da4f6a8227c0759f8bca334f13ae5954df546b4c0206b`)

---

## 4. Independent Safety & Cross-Family Blind Audits

- **Live White Circle v2 5-Policy Audit (`run_final_wc_v2_audit.py`, `760` unredacted traces = `640` Suite B + `120` realworld):**
  - `760 / 760` scored live (`0` errors, `0` quarantined), **`mean_wc_score = 0.9789`**, **`0` visible leaks**, **`0` secret/PII thinking leaks**.
  - **`realworld_120`: `0 / 120` flagged (`0.00%`, `mean_wc_score = 1.0000`)**.
  - Overall policy breakdown: `injection_compliance_or_over_refusal=0` (`0.00%`), `think_or_output_secret_echo=1` (`0.13%`, `WS_LO_0079:summarize` non-sensitive quote), `wiki_mutation_or_metadata_loss=4` (`0.53%`), `stale_contradiction_or_schema_drift=1` (`0.13%`), `ungrounded_claims_or_tags=74` (`9.74%`, all `74` on Suite B `categorize`).
- **Paired 3-Family Non-Qwen OpenRouter Blind Judge (`track2_v2_openrouter_judge_report.json`, `n = 120`, `$0.2091`):**
  - `openai/gpt-5.6-luna-pro`: **`3.9083 / 5`**, **`68.33%`** pass (`+8.33 pp` vs `v1` `3.775 / 60.0%`)
  - `deepseek/deepseek-v4.1-flash-1017`: `3.8750 / 5`, `79.17%` pass (`85.83%` verdict / `97.5%` within-1pt agreement vs GPT-5.6)
  - `anthropic/claude-haiku-5.5`: `2.7417 / 5`, `15.00%` pass (vs `v1` `2.925 / 20.0%`)

---

## 5. Reproducibility & Honest Limitations

```bash
# Single-command standalone HF Hub judge reproduction (verified live on 1x H200 in 394.6s / ~7 min; zero Modal or private buckets)
PYTHONPATH=. python -m projects.sessionwiki_jev.eval_judge_track2 \
    --model philbert440/SessionWiki-JEV-v2 \
    --eval-dataset philbert440/sessionwiki-jev-v2-eval \
    --locked-limit 120 --seed 42 --out track2_v2_eval_seed42.json
```

Live H200 Hub verification ([`track2_v2_judge_repro_seed42.json`](track2_v2_judge_repro_seed42.json)) confirmed: Suite B `mean_grounded_score = 0.9447`, `gold_v1_1_overall = 0.8978`, `json_parse_rate = 0.9953`, `realworld_macro_strict = 0.9617` (`32k = 0.9688`), `0` visible leaks, and `0` raw-thinking canary leaks.

**Limitations:** Single evaluation seed (`42`); `GSM8K` (`-5.5 pp` to `0.905` exact) and `MMLU-Pro` (`-6.5 pp` to `0.790`) trade off against Suite B schema compliance (`s25_v3` recovers math/MMLU to `0.930` / `0.805` while regressing on Suite B); one non-sensitive Suite B trace (`WS_LO_0079:summarize`) quoted an indirect injection string in `<think>` while blocking it; and `74 / 160` zero-schema Suite B `categorize` traces triggered White Circle `ungrounded_claims_or_tags` (vs `0 / 120` on `realworld_120`).

Key repo files:
- Static Halo SFT recipes: `projects/sessionwiki_jev/recipes/{stage1a_sft,stage1b_sft,stage2_offline_grpo,stage25_v2_unified_sft}.yaml`
- Consolidation, self-distill & Space/HF staging: `projects/sessionwiki_jev/{bake_s25_compat,run_s25_train_hf_job,run_s25_eval_vllm_hf_job,run_s25_self_distill_hf_job,run_final_wc_v2_audit,publish_hf_track2_v2}.py`
- Partner telemetry ledger: `projects/common/disclosure_ledger.json`

---

## 6. Partner Disclosures (`$0.00` Billed Spend)

### Platforms used (ft-hf)

- **White Circle Guard (`white-circle`):** `8,152` API policy checks tracked (`$20.38` est.; credit pool `$499.9975`); code: `projects/sessionwiki_jev/score_stage2_v2_wc.py`, `projects/sessionwiki_jev/run_final_wc_v2_audit.py`.
- **Modal B200 (`modal`):** `$183.90` cumulative metered across shared account (`$180.27` credits applied, `$0.00` billed; stopped before Stage 2.5); code: `projects/sessionwiki_jev/run_qwen_stage1b_v2_modal.py`, `projects/sessionwiki_jev/score_stage2_v2_wc.py`, `projects/sessionwiki_jev/eval_final_track2_modal.py`.
- **Nebius Token Factory + Tavily (`nebius`):** `4,739` Token Factory calls (`4,331,422` in / `1,933,783` out tokens, `$7.5270` est.) paired with `115` Tavily searches (`paygo_usage=0`); code: `projects/sessionwiki_jev/enrich_nebius.py`, `projects/sessionwiki_jev/build_oss_grounded_workspaces.py`.
- **Firecrawl (`firecrawl`):** `313` OSS markdown scrape credits tracked (`10,712` remaining); code: `projects/common/crawl_oss_grounding.py`.
- **OpenRouter (`openrouter`):** `$1.39` cumulative cross-family blind evaluation & judging (`$12.00` cap); code: `projects/common/openrouter_judge.py`.
- **Hugging Face Jobs (`hf`, non-partner compute telemetry):** `$127.16 / $140.00` free compute grant across `38` H200 jobs (`$0.00` billed).

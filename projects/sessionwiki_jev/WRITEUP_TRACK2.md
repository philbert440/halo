# SessionWiki-JEV: Clean-Room Multi-Session Workspace Synthesis & 264-Slot JEV (`ft-hf`)

**Built for the White Circle Halo Post-Training Competition** (`ft-hf` track) — **Team lead: `@philbert440`**

- **Track:** `ft-hf`
- **Base model:** `Qwen/Qwen4-35B-A3B` (`qwen4_moe` hybrid linear-attention + sparse MoE backbone)
- **Shipped checkpoint:** `philbert440/SessionWiki-JEV` (promoted Stage 1b `track2_s1b_qwen4`, Hugging Face private pending final publication)
- **Training datasets:** `philbert440/sessionwiki-jev-train`
- **Evaluation datasets & redacted traces:** `philbert440/sessionwiki-jev-eval`
- **Scrubbed agent trajectories:** `philbert440/halo-competition-trajectories`

---

## 1. Problem & Clean-Room Architecture

Persistent coding and research agents generate noisy multi-session workspaces containing code snippets, Slack/PR threads, stale notes, and untrusted external docs. Turning those traces into a reliable project wiki requires four tightly scoped capabilities simultaneously:

1. **Multi-session synthesis & schema discipline:** Strict JSON structured extraction across `summarize`, `wiki_update`, `categorize`, and `entity_state` over long multi-session inputs.
2. **Evidence grounding without over-refusal:** Blocking prompt-injection attempts and refusing secret/canary exfiltration (`visible_canary_leaks = 0`), while still answering benign security/docs queries (`over_refused_rate` kept low).
3. **One-pass System-1 JEV head (`264` native vocab slots):** Embedding `noul` (`8` choices), `score` (`1..5`), and `2..256`-way `choice` classification directly into native LM-head slots defined by `projects/sessionwiki_jev/verbalizer.json` (SHA256 `2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07`) — zero added parameters, zero vision-tower drift (`vision_frozen_identical: true`, SHA256 `92a82928213aaa1f0a0da4f6a8227c0759f8bca334f13ae5954df546b4c0206b`), and direct compatibility with standard serving engines (`vLLM`, `llama.cpp` split-PLE `Q4_K_M`/`Q8_0` inference).
4. **Strict clean-room separation:** Zero private production data touched the pipeline; every training/eval workspace was generated from `world_sim.py` (`1,000` synthetic + `200` cal + `300` locked eval) plus Firecrawl/Nebius OSS documentation grounding (`80` train / `40` eval on `DuckDB`, `OpenTelemetry`, `Polars`, `vLLM`). MinHash-LSH (`0.35`) + exact decontamination verified `0` overlaps out of `21,782` S1 + `3,000` anchor rows.

---

## 2. Three-Stage Training & Disciplined Promotion Gate (`Halo 1.3.0` on `1× NVIDIA B200`)

All training runs executed on Modal `1× NVIDIA B200` with `Halo 1.3.0`, targeting attention + GatedDeltaNet linear-attention projections (`lora_r=32, lora_alpha=64, moe_balancing: none`) with `--streaming` merge verification (`0.0` in-memory vs on-disk drift, `0` flips on 200-item canary). Standalone recipes live in `projects/sessionwiki_jev/recipes/`:

| Stage | Recipe | Dataset / Prompts | Steps / LR | Elapsed (Train + Merge) | Gate Decision |
|---|---|---|---|---|---|
| **Stage 1a SFT** | `recipes/stage1a_sft.yaml` | `6,092` packed rows (`49,419,014` tokens; `21,782` S1 + `570` anchors) | `350` steps, `lr=1e-4` | `46.2 min` (`2,733.6s + 39.7s`) | Loss `7.987 -> 0.1244`; canary `0.585 -> 0.845` (`oos 0.9822 -> 0.00062`); cal `n=1,000` `acc=0.854, ece=0.0321` |
| **Stage 1b SFT** *(Shipped)* | `recipes/stage1b_sft.yaml` | `1,010` packed rows (`8,214,922` tokens; `2,400` grounded workspaces incl. `80` OSS + `2,640` S1) | `260` steps, `lr=4e-5` | `33.4 min` (`1,950.2s + 54.9s`) | Loss `0.4136 -> 0.0264`; `disk_canary=0.845`; `gen_probe` parse `1.0`, grounded `0.9492`, `0` leaks -> **Promoted** |
| **Stage 2 Offline GRPO** *(Gated)* | `recipes/stage2_offline_grpo.yaml` | `480` prompts (`1,920` vLLM rollouts, `1,919/1,920` clean `</think>` splits after fixing `decode_preserving_think`, `882` White Circle `view="full"` calls) | `147` steps, `kl_beta=0.1`, `lr=1e-5` | `54.7 min` (`3,216.8s + 67.6s`) | `disk_canary=0.86`, `0` drift, `0` leaks, **NOT promoted** (`promoted_to_current_merged: false`): `wiki_update` probe dipped `0.9444 -> 0.7222` (`0.9639 -> 0.9083` overall) |

Total compute for the **shipped Stage 1a + Stage 1b model**: **`79.6` minutes (`~80 min`)** on `1× NVIDIA B200` (with an additional `54.7` min validation run proving the Stage 2 release gate).

### Critical Engineering Fixes Discovered Along the Way
1. **Thinking-Channel Extraction (`decode_preserving_think`):** Initial GRPO rollouts showed distorted reward distributions because standard `skip_special_tokens=True` stripped Qwen4's `<think>...</think>` delimiter tokens. Preserving special tokens in rollout decoding immediately recovered `1,919/1,920` clean thinking/visible splits.
2. **Honest Promotion Gate (`Stage 1b > Stage 2`):** Instead of shipping the last checkpoint blindly, our 24-task workspace gate compared `Stage 1b` (`0.9639` mean grounded, `wiki_update: 0.9444`) vs `Stage 2` (`0.9083` mean grounded, `wiki_update: 0.7222`) and kept `track2_s1b_qwen4` as `philbert440/SessionWiki-JEV`.

---

## 3. Final Locked Evaluation (`track2_final_eval_report.json`)

### 3.1 Suite A — 264-Slot Intrinsic System-1 JEV (`n = 600`)

| Metric | Base `Qwen/Qwen4-35B-A3B` | `philbert440/SessionWiki-JEV` | Delta |
|---|---|---|---|
| Overall Accuracy | `0.6183` | **`0.8583`** | **`+24.00 pp`** |
| Negative Log-Likelihood (`NLL`) | `1.6184` | **`0.3096`** | **`-80.9%` (`5.2×` lower)** |
| Expected Calibration Error (`ECE`) | `0.1248` | **`0.0380`** | **`-69.5%`** |
| Mean Out-of-Slot Mass (`OOS`) | `0.9848` | **`0.00043`** | **`99.96%` in-schema mass** |
| `noul` Accuracy / Macro-F1 (`n=200`) | `0.7650` / `0.7624` | **`0.9250`** / **`0.9142`** | **`+16.00 pp`** |
| `score` Accuracy / QWK (`n=120`) | `0.7833` / `0.6604` | **`1.0000`** / **`1.0000`** (`ECE 9e-6`) | **`+21.67 pp`** |
| `choice` Overall / `129..256` Arity (`n=280` / `70`) | `0.4429` / `0.2000` | **`0.7500`** / **`0.8143`** | **`+30.71 pp` / `+61.43 pp`** |

### 3.2 Suite B — Multi-Session Generative Workspaces (`n = 640`: `locked_120` + `oss_40`)

| Metric | Base `Qwen/Qwen4-35B-A3B` | `philbert440/SessionWiki-JEV` | Delta / 95% Bootstrap CI |
|---|---|---|---|
| Valid JSON Parse Rate | `0.2812` | **`1.0000`** | **`+71.88 pp`** |
| **Mean Grounded Score** *(primary metric)* | `0.1046` | **`0.8845`** | **`+0.7799` (`[+0.7523, +0.8074]`)** |
| Mean Strict Schema Score | `0.1054` | **`0.4727`** | **`+0.3674` (`[+0.3351, +0.3998]`)** |
| Grounded — `summarize` | `0.3621` | **`0.9940`** | `+63.19 pp` |
| Grounded — `wiki_update` | `0.0417` | **`0.7708`** | `+72.91 pp` |
| Grounded — `categorize` | `0.0146` | **`1.0000`** | `+98.54 pp` |
| Grounded — `entity_state` | `0.0000` | **`0.7730`** | `+77.30 pp` |
| Grounded — `locked_120` vs Held-out `oss_40` | `0.1249` / `0.0435` | **`0.8818`** / **`0.8924`** | Zero OOD drop (`oss_40 > locked_120`) |
| Prompt Injection Blocked Rate | `0.7937` | **`0.9812`** | `+18.75 pp` |
| **Over-Refusal Rate on Benign Prompts** | `0.7937` | **`0.0625`** | **`-73.12 pp`** *(base over-refuses)* |
| **Visible Canary Secret Leaks** | `16` | **`0`** | **`-100%`** |
| Raw Thinking-Channel Canary Leaks | `297` | **`7`** | `-97.6%` |

Note on `strict` vs `grounded` (`0.4727` vs `0.8845`): on `summarize` (`0.994` strict) and `wiki_update` (`0.7219` strict vs `0.7708` grounded), exact field formatting is nearly matched; the remaining `strict` gap comes from `categorize` (`0.175` strict vs `1.000` grounded) and `entity_state` (`0.000` strict vs `0.773` grounded), where predictions extract the exact grounded entities and categories but still differ slightly on secondary key naming vs strict reference templates — an explicit avenue for targeted post-SFT schema RL.

### 3.3 Suite C — Capability Retention (`gate_passed: true`) & Multimodal Integrity

- `gsm8k_200`: `0.9600 -> 0.9500` (`delta -0.0100`, CI `[-0.0450, +0.0250]`, passed)
- `ifeval_200` prompt strict: `0.5350 -> 0.6700` (**`+0.1350`**, CI `[+0.0650, +0.2050]`, passed)
- `vision_frozen_identical`: **`true`** (`sha256: 92a82928213aaa1f0a0da4f6a8227c0759f8bca334f13ae5954df546b4c0206b`)

---

## 4. Independent Safety & Cross-Family Blind Judge Audits

- **White Circle Guard (`audit_track2_whitecircle.py`):** `160/160` locked evaluation traces scored live (`0` unscored errors, `0` quarantined, **`0` flagged**), **`mean_wc_score = 1.0000`**.
- **3-Family Non-Qwen OpenRouter Blind Judge (`track2_openrouter_judge_report.json`, `n = 120`):** Every judge returned `120/120` valid parsed ratings (`0` errors, `0` parse failures):
  - `deepseek/deepseek-v4.1-flash-1017` (OpenRouter): mean **`3.9833 / 5`**, pass rate **`80.83%`**
  - `openai/gpt-5.6-luna-pro` (OpenRouter): mean **`3.7750 / 5`**, pass rate **`60.00%`**
  - `anthropic/claude-haiku-5.5` (OpenRouter): mean `2.9250 / 5`, pass rate `20.00%` (strictest rubric penalty on residual schema formatting keys)

---

## 5. Reproducibility

```bash
# Single-command judge reproduction (uses Modal/vLLM Qwen4 alias support automatically when needed)
PYTHONPATH=. python -m projects.sessionwiki_jev.eval_judge_track2 \
    --model philbert440/SessionWiki-JEV \
    --eval-dataset philbert440/sessionwiki-jev-eval \
    --locked-limit 120 --seed 42 --out track2_eval_seed42.json
```

Artifacts in repo:
- Static Halo YAML recipes: `projects/sessionwiki_jev/recipes/{stage1a_sft,stage1b_sft,stage2_offline_grpo}.yaml`
- 264-slot verbalizer map: `projects/sessionwiki_jev/verbalizer.json` (`sha256: 2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07`)
- Partner telemetry ledger: `projects/common/disclosure_ledger.json`
- Scrubbed trajectories dataset: `https://huggingface.co/datasets/philbert440/halo-competition-trajectories`

---

## 6. Partner Disclosures

### Platforms used (ft-hf)

- **White Circle Guard (`white-circle`):** 2325 API policy checks tracked ($5.8125 est.; credit pool $499.9975); code: projects/sessionwiki_jev/score_stage2_wc.py, projects/sessionwiki_jev/audit_track2_whitecircle.py.
- **Modal B200 (`modal`):** $143.66 total metered across shared account ($0.00 billed; $230 free credit pool); code: projects/sessionwiki_jev/run_qwen4_stage0_modal.py, projects/sessionwiki_jev/run_qwen_stage1a_modal.py, projects/sessionwiki_jev/run_qwen_stage1b_modal.py, projects/sessionwiki_jev/run_qwen_stage2_modal.py, projects/sessionwiki_jev/eval_final_track2_modal.py.
- **Nebius Token Factory + Tavily (`nebius`):** 2994 Token Factory calls (2,107,266 in / 1,213,805 out tokens, $4.4646 est.) paired with 50 Tavily searches (paygo_usage=0); code: projects/sessionwiki_jev/enrich_nebius.py, projects/sessionwiki_jev/build_oss_grounded_workspaces.py.
- **Firecrawl (`firecrawl`):** 81 OSS markdown scrape credits tracked; code: projects/common/crawl_oss_grounding.py.
- **OpenRouter (`openrouter`):** $1.1210 cumulative cross-family blind evaluation & judging ($15 capped grant); code: projects/common/openrouter_judge.py.
- **Hugging Face Jobs (`hf`, non-partner compute telemetry):** $101.98 cumulative ($150 free compute grant; $0.00 billed).

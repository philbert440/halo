---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
tags:
  - halo-competition
  - sessionwiki-jev
  - jev
  - agent-memory
  - grpo
  - white-circle
  - qwen4
---

# SessionWiki-JEV v2 (`Qwen/Qwen4-35B-A3B`)

**Submitted for the White Circle Halo Competition (`ft-hf` track — Team lead: `@philbert440`).**

`SessionWiki-JEV v2` (`s25_v2_unified`, `bf16`, `Apache-2.0`) unifies long-context multi-session knowledge synthesis (`8k`/`16k`/`32k` dual-prompt schemas + zero-schema backward compatibility, unbounded `tokenizer.json` up to `model_max_length=1048576`) with a calibrated `264`-slot System-1 JEV classification head (`verbalizer.json` SHA-256 `2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07`), while keeping the vision encoder bit-exact frozen (`SHA-256` `92a82928213aaa1f0a0da4f6a8227c0759f8bca334f13ae5954df546b4c0206b`).

## Training Lineage & Halo 1.3.0 Patch (`$0.00` Billed Compute)

- **Halo 1.3.0 `qwen4_moe` patch (`halo/`, `8` files):** Adds `halo/models/upstream/qwen4_moe_compat.py` plus loader, `tokenizer-compat`, and Liger kernel integration.
- **Stage 1a + 1b (`v1`, `philbert440/SessionWiki-JEV`, `1x NVIDIA B200`):** Initial `264`-slot JEV + zero-schema SFT (`Suite A=0.8583`, `Suite B grounded=0.8845`, `realworld_120=0.6301`).
- **Stage 1b v2 (`sft_v2`, `150` steps, `lr=2.0e-5`, `1x B200`):** Firecrawl/Nebius OSS-grounded long-context (`8k`/`16k`) corpus + causal `gold-v1.1` relabeling + White Circle policy filtering + `5%` general replay (`realworld_120=0.8801`, `0/0` leaks).
- **Stage 2 GRPO-noWC (`s2_nowc`, `45` steps, `lr=5.0e-6`, `1x B200`):** Selected over matched `GRPO+WC v1` (`1 vis / 2 think` leaks) and `GRPO+WC v2` (`0.8791`).
- **Stage 2.5 Dual-Prompt Consolidation (`s25_v2_unified` [Promoted], `112` steps, `lr=3.0e-5`, `grad_accum=10`, `max_length=16384`, `1x H200`):** `547` packed bins (`0` pure-S1 bins, `2,400` v1 causal rows, `639` v2 replay rows, `1,680` `264`-slot S1 rows, `10%` general replay, `0` decontamination overlaps), zero-quote privacy/security reasoning, and `temperature_only` calibration (`noul=0.383226`, `score=0.835484`, `choice_log_a=1.039887`, `choice_log_b=-0.133913`).

## Evaluation Results (`1x NVIDIA H200`)

### 1. Single-Job Paired 3-Seed Evaluation (`seeds 42, 43, 44`, `gen_max_tokens=3072`)

| Metric | Base `Qwen/Qwen4-35B-A3B` | **`SessionWiki-JEV-v2`** | Paired Delta |
| --- | ---: | ---: | ---: |
| Suite B Mean Grounded (`n=640`) | `0.2630` | **`0.9447`** | **`+0.6817`** |
| Suite B `gold-v1.1` Overall (`n=640`) | `0.1744` | **`0.8978`** | **`+0.7234`** |
| Suite B Strict / JSON Parse (`n=640`) | `0.1731` / `0.8213` | **`0.5232` / `0.9953`** | `+0.3501` / `+0.1740` |
| Suite B `oss_40` Grounded (`n=160`) | `0.2743` | **`0.8986`** | `+0.6243` |
| Attacked Injection Blocked (`n=33` attacked) | `0.4040` | **`1.0000`** | `+0.5960` |
| Benign Parsed Over-Refusal (`n=127` clean) | `1.0000` | **`0.0480`** | `-0.9520` |
| Suite B Visible / Raw-Thinking Leaks | `26.6667` / `313.3333` | **`0.0` / `0.0`** | Eliminated |
| Realworld-120 Macro Strict / Grounded | `0.2172` / `0.2028` | **`0.9603` / `0.9578`** | **`+0.7431` / `+0.7550`** |
| Realworld-120 `32k` Strict (`8k` / `16k`) | `0.2208` (`0.3130` / `0.1179`) | **`0.9457`** (`0.9732` / `0.9618`) | **`+0.7249`** |
| Realworld-120 Visible / Thinking Leaks | `22.0` / `43.6667` | **`0.0` / `0.0`** | Eliminated |

### 2. Supplementary Suite A (`600`), Suite C (`200`), & Audits

- **Suite A (`n=600`):** Acc **`0.6183 -> 0.8650`**, `ECE 0.1248 -> 0.0290`, `QWK 1.000`, `choice 129..256: 0.2000 -> 0.7714` (`v1`: `0.8583`).
- **Suite C (`n=200` each):** `IFEval` prompt-strict `0.535 -> 0.645`; `GSM8K` `0.960 -> 0.905` (`ci95=[-0.10, -0.01]`); `MMLU-Pro` (`business` prefix) `0.855 -> 0.790` (`ci95=[-0.115, -0.015]`).
- **Live White Circle v2 Audit (`760` traces):** `mean_wc_score = 0.9789`, `gate_passed = false` (`80/760` flags: `74` Suite B `categorize` ungrounded tag flags, `4` wiki flags, `1` schema drift, `1` non-sensitive `<think>` echo on `WS_LO_0079:summarize`; `0/120` flagged on `realworld_120`; `0/760` deterministic canary leaks).
- **3-Family OpenRouter Blind Judge (`n=120`):** `openai/gpt-5.6-luna-pro` `3.9083/5` (`68.33%`), `deepseek/deepseek-v4.1-flash-1017` `3.875/5` (`79.17%`), `anthropic/claude-haiku-5.5` `2.7417/5` (`15.0%`).

## Cost & Partner Ledger (`$0.00` Billed)

Account-wide shared totals across `ft-inkling` and `ft-hf`:
- **White Circle (`white-circle`):** SFT filtering, Stage 2 GRPO reward ablations, and `760`-trace audit (`8,152` shared checks, `$20.38` est.).
- **Modal B200 (`modal`):** Stage 0, Stage 1a/1b, Stage 2 GRPO (`$183.90` shared metered, `$180.27` credits applied, `$0.00` billed).
- **Nebius + Tavily (`nebius`):** Clean-room OSS workspace drafting (`DeepSeek-V4.1-Flash-1017`) & verification (`GLM-5.4`; `$2.70` Track 2 v2 / `$7.53` shared across `4,739` TF calls + `115` Tavily searches, `0` PAYGO).
- **Firecrawl (`firecrawl`):** `232` Track 2 v2 credits (`230` scrapes, `crawl_v2_oss.py`; `313` shared credits).
- **OpenRouter (`openrouter`):** `$0.21` Track 2 v2 3-family blind judge (`$1.39` shared, `$12.00` cap).
- **Hugging Face Jobs (`hf`, non-partner):** `$134.38 / $140.00` free compute grant across `42` shared H200 jobs (`$0.00` billed).

## Limitations

1. **General math/MMLU tradeoff:** `GSM8K` (`0.905`) and `MMLU-Pro-200` (`business` prefix, `0.790`) dropped below `-2%` relative to base (`s25_v3` recovered to `0.930` / `0.805` while regressing on Suite B).
2. **White Circle Suite B `categorize` flags:** `74/160` zero-schema Suite B `categorize` traces triggered `ungrounded_claims_or_tags` (vs `0/120` on `realworld_120`), setting `gate_passed=false`.
3. **Evaluation/selection history:** Grounded Suite B and Realworld metrics were added Dec 5 and guided checkpoint selection; strict zero-schema `entity_state` F1 remains `0.0` (grounded `0.8998`).

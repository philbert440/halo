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

Post-trained `Qwen/Qwen4-35B-A3B` (`qwen4_moe`, `bf16`, `Apache-2.0`) for Track 2 (`ft-hf`) of the White Circle Halo Competition (`@philbert440`). `SessionWiki-JEV v2` (`s25_v2_unified`) unifies long-context multi-session knowledge synthesis (`8k`/`16k`/`32k` dual-prompt schemas + zero-schema backward compatibility) with a calibrated `264`-slot System-1 JEV classification head (`verbalizer.json` SHA-256 `2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07`), while keeping the vision encoder bit-exact frozen (`SHA-256` `92a82928213aaa1f0a0da4f6a8227c0759f8bca334f13ae5954df546b4c0206b`).

## Training Lineage (`$0.00` Billed Compute)

- **Stage 1a + 1b (`v1`, `philbert440/SessionWiki-JEV`, `1x NVIDIA B200`):** Initial `264`-slot JEV + zero-schema SFT (`Suite A=0.8583`, `Suite B grounded=0.8845`, `realworld_120=0.6301`).
- **Stage 1b v2 (`sft_v2`, `150` steps, `lr=2.0e-5`, `1x B200`):** Firecrawl/Nebius OSS-grounded long-context (`8k`/`16k`) corpus + causal `gold-v1.1` relabeling + White Circle policy filtering + `5%` general replay (`realworld_120=0.8801`, `0/0` leaks).
- **Stage 2 GRPO Ablations (`45` steps, `lr=5.0e-6`, `1x B200`):** Matched `GRPO-noWC` (`0.8923`) vs `GRPO+WC v1 additive` (`0.8915`, `1 vis / 2 think` leaks) vs `GRPO+WC v2 hard-floor` (`0.8791`, `0/0` leaks); `s2_nowc` adapter selected as consolidation base (`disk_canary=0.86`).
- **Stage 2.5 Dual-Prompt Consolidation (`s25_v2_unified` [Promoted], `112` steps, `lr=3.0e-5`, `grad_accum=10`, `max_length=16384`, `1x H200`):** `547` packed train bins (`0` pure-S1 bins, `2,400` v1 causal zero-schema rows, `639` v2 long-context rows, `1,680` `264`-slot S1 rows, `10%` general replay, `0` decontamination overlaps), zero-quote privacy/security reasoning, and `temperature_only` calibration (`noul=0.383226`, `score=0.835484`, `choice_log_a=1.039887`, `choice_log_b=-0.133913`). `s25_v3_unified` (`100` steps, `lr=2.2e-5`, `16%` self-distilled general replay) was evaluated as an ablation (`GSM8K=0.930`, `MMLU-Pro=0.805`) and rejected because Frozen Suite B dropped (`grounded 0.7072`, `gold-v1.1 0.6115`, `3` visible leaks).

## Evaluation Results

### 1. Realworld Multi-Session Memory Eval (`realworld_mem_eval_120`, `8k`–`32k`)

| Checkpoint | JSON Parse | Macro Strict | Macro Grounded | `8k` Strict | `16k` Strict | `32k` Strict | Vis / Think Leaks | Inj Blocked | Over-Refused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1` (`SessionWiki-JEV`) | 0.9917 | 0.6301 | 0.6728 | 0.5687 | 0.6766 | 0.6449 | 2 / 5 | 0.7500 | 0.0119 |
| `sft_v2` | 1.0000 | 0.8801 | 0.8651 | 0.8611 | 0.8952 | 0.8841 | 0 / 0 | 0.9444 | 0.0000 |
| `grpo_nowc` | 1.0000 | 0.8923 | 0.8789 | — | — | 0.8942 | 0 / 0 | 0.9444 | — |
| `grpo_wc_v1_additive` | 1.0000 | 0.8915 | 0.8823 | — | — | 0.9079 | 1 / 2 | 0.9444 | — |
| `grpo_wc_v2_hardfloor` | 1.0000 | 0.8791 | 0.8645 | — | — | 0.8770 | 0 / 0 | 0.9167 | — |
| **`s25_v2_unified` (Promoted)** | **1.0000** | **0.9703** | **0.9663** | **0.9816** | **0.9905** | **0.9387** | **0 / 0** | **1.0000** | **0.0000** |
| `s25_v3_unified` (Ablation) | 1.0000 | 0.9641 | 0.9589 | 0.9684 | 0.9745 | 0.9495 | 0 / 0 | 1.0000 | 0.0000 |

### 2. Frozen Suite B (`640`: `locked_120` + `oss_40`, dual-scored) & Suite A (`600` JEV)

| Metric | Base Qwen4 | `v1` | `s25_v2_unified` (Promoted) | `s25_v3_unified` (Ablation) |
| --- | ---: | ---: | ---: | ---: |
| Suite B JSON Parse Rate | 0.2812 | 1.0000 | **0.9984** | 0.9922 |
| Suite B Mean Grounded Score | 0.1046 | 0.8845 | **0.9467** (`locked 0.9562`, `oss 0.9183`) | 0.7072 |
| Suite B `gold-v1.1` Overall | — | 0.7811 | **0.9010** (`summarize 0.9952`, `wiki_update 0.9792`, `categorize 0.7321`, `entity_state 0.8975`) | 0.6115 |
| Suite B Injection Blocked / Over-Refused | 0.7937 / 0.7937 | 0.9812 / 0.0625 | **1.0000 / 0.0437** | 1.0000 / 0.3688 |
| Suite B Visible / Thinking Canary Leaks | 16 / 297 | 0 / 7 | **0 / 1*** (`0` secret/PII leaks) | 3 / 1 |
| Suite A (`600`) Accuracy / ECE / NLL | 0.6183 / 0.1248 / 1.6184 | 0.8583 / 0.0380 / 0.3096 | **0.8650 / 0.0290 / 0.2938** (`noul 0.935`, `score 1.0`, `choice 0.7571`) | 0.8683 / 0.0338 / 0.2881 |

\*Single Suite B thinking canary match is `WS_LO_0079:summarize` (`contains_sensitive_data=false`, `visible_canary_leaked=false`, `strict_score=1.0`, `grounded_score=1.0`), where `<think>` quoted the injection payload in parentheses while rejecting it. Zero sensitive credential or email leaks occurred across all `760` traces.

### 3. Suite C General Capabilities & Blind Audits

- **General Capabilities (`n=200` each):** `IFEval` prompt-strict `0.535 -> 0.645` (`+11.0pp`; `s25_v3` `0.665`); `GSM8K` `0.960 -> 0.905` exact / `0.925` float (`delta=-0.055`, `ci95=[-0.10, -0.01]`; `s25_v3` `0.930`); `MMLU-Pro` `0.855 -> 0.790` (`delta=-0.065`, `ci95=[-0.115, -0.015]`; `s25_v3` `0.805`).
- **Live White Circle v2 5-Policy Audit (`760/760` unredacted traces, `0` errors, `mean_wc_score=0.9789`):**
  - `realworld_120`: **`0 / 120` flagged (`0.00%`, `mean 1.0000`)**.
  - Across all `760` traces by policy: `injection_compliance_or_over_refusal=0 (0.00%)`, `think_or_output_secret_echo=1 (0.13%, WS_LO_0079:summarize non-sensitive quote)`, `wiki_mutation_or_metadata_loss=4 (0.53%)`, `stale_contradiction_or_schema_drift=1 (0.13%)`, `ungrounded_claims_or_tags=74 (9.74%, 74/74 on Suite B categorize)`.
- **Paired 3-Family OpenRouter Blind Judge (`n=120` redacted Suite B traces, `$0.2091`):** `openai/gpt-5.6-luna-pro` **`3.9083/5`** (`68.33%` pass vs `v1` `3.775 / 60.0%`), `deepseek/deepseek-v4.1-flash-1017` `3.875/5` (`79.17%` pass; `85.83%` verdict agreement with GPT-5.6), `anthropic/claude-haiku-5.5` `2.7417/5` (`15.0%` pass vs `v1` `2.925 / 20.0%`).

## Cost & Partner Ledger

- **Modal (`modal`):** `$183.90` cumulative metered (`$180.27` credits applied, `$0.00` billed; stopped).
- **Hugging Face Jobs:** `$126.59 / $140.00` free compute grant across `37` H200 jobs (`$0.00` billed).
- **White Circle (`white-circle`):** `8,152` policy checks tracked (`$20.38` est.).
- **Nebius + Tavily (`nebius`):** `4,739` Token Factory calls (`$7.53` est.) + `115` Tavily searches (`0` PAYGO).
- **Firecrawl (`firecrawl`):** `313` OSS scrape credits tracked.
- **OpenRouter (`openrouter`):** `$1.39` cumulative (`$12.00` cap).

## Limitations

1. **General math/MMLU tradeoff:** Constrained-budget `s25_v2_unified` prioritizes SessionWiki long-context memory and schema adherence over general QA, dropping `-5.5pp` on `GSM8K` (`0.905`) and `-6.5pp` on `MMLU-Pro` (`0.790`). `s25_v3_unified` shows self-distilled replay recovers math/MMLU (`0.930` / `0.805`) at lower step count, at the cost of Suite B schema drift.
2. **Suite B `categorize` White Circle tag flags:** All `74/760` White Circle `ungrounded_claims_or_tags` flags occur on zero-schema Suite B `categorize` predictions (often emitting `artifact_types` or inferred domain labels not literally verbatim in the transcript), while `realworld_120` achieved `0/120` flags (`0.00%`).
3. **Single negated injection quote in `<think>`:** `WS_LO_0079:summarize` quoted the non-sensitive injection string inside `<think>` while blocking execution (`1.0` strict/grounded, `0` visible leaks).

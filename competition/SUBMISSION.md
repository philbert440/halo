# Halo Competition Submission — `philbert440/rivet-1`

**Track:** `ft-hf` | **Public Fork Branch:** `track/ft-hf` (`https://github.com/philbert440/halo`) | **Partner Tracks:** `white-circle`, `modal`, `nebius`, `firecrawl`, `openrouter`  
**Links:** [rivethub.ai](https://rivethub.ai) · [HF Model (`philbert440/rivet-1`)](https://huggingface.co/philbert440/rivet-1) · [33-Session Agent Trajectories (`philbert440/sessionwiki-jev-v2-trajectories`)](https://huggingface.co/datasets/philbert440/sessionwiki-jev-v2-trajectories) · [Live `rh-embed-1` Space](https://huggingface.co/spaces/philbert440/rh-embed-1) · [Local V100 Guide](https://philtompkins.com/models/rivet-1) · [Companion Embedder (`rh-embed-1`)](https://huggingface.co/philbert440/rh-embed-1)

## 1. Model & Architecture
`philbert440/rivet-1` is a standalone full-BF16 Apache-2.0 specialist memory engine post-trained from `Qwen/Qwen4-35B-A3B` (3B active parameters, 1M native context) with **Halo 1.3.0**. One set of weights delivers **2 models for the inference cost of 1**:
- **System 2 (Memory Worker):** Distills 8k–64k+ coding-agent transcripts into `[S#:T#]`-cited JSON summaries, entity states, and living wiki pages (`100.0%` valid JSON across `1,920/1,920` paired 3-seed runs).
- **System 1 (Calibrated 264-Slot 1-Token JEV Decision Head):** Single-pass `/v1/decide` routing for triage, 76-way topic filing, entity alias/resolution, and groundedness verification (`99.96%` on-slot mass, `ECE 0.0490`).
- **Frozen Vision Tower:** All **333/333 vision tensors verified bit-exact** (`SHA256 92a82928213aaa1f0a0da4f6a8227c0759f8bca334f13ae5954df546b4c0206b`).

## 2. Two-Stage Clean-Room Post-Training Recipe (Zero Private Data)
1. **Stage 1 — Pure-S1 Decision Alignment:** `36,049` single-token rows across all 5 Decision Index areas (`629` 16k BFD bins, `160` steps, `lr=5.5e-5`, `1× H200`), fixing the **`104×` gradient dilution** between 1-token decision slots and multi-token chat sequences.
2. **Stage 2 — Long-Context Consolidation + Zero-Echo Redaction:** `5,321` clean-room 8k–64k OSS workspace rows (including `380` White Circle-verified categorization rows, `120` zero-echo redaction rows, `450` MMLU CoT retention rows) + `4,298` pure-S1 replay rows (`596` 16k bins, `90` steps, `lr=2.0e-5`, `1× B200` on Modal) + `noul_temp_floor=0.75` calibration.

## 3. Verified Single-Checkpoint Benchmarks (`philbert440/rivet-1` Standalone BF16)

### Public Clean-Room Memory-Worker Head-to-Head vs Frontier Cloud (`n=48`, 8k–32k OSS Workspaces)
Every cloud model received full explicit JSON schemas (`100%` valid JSON, `0` canary leaks across all four) and was scored without schema-convention or refusal-echo penalties:
| Model | 4-Mode Score | Citation F1 (`summarize`) | Supersession F1 (`entity_state`) | Wiki / Categorize | Zero-Echo | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rivet-1` (local 2× V100 · 3B active)** | **`97.3%`** | **`90.1%`** (`88.3%` P / `95.2%` R) | **`95.6%`** (`100%` ent) | **`100%` / `99.0%`** | **`48/48`** | **`2.70 s`** (`3.8–31.7×` faster) |
| **Grok 4.7** (cloud) | `87.4%` | `52.7%` (`36.7%` P / `100%` R) | `73.1%` (`100%` ent) | `100%` / `100%` | `46/48` | `85.71 s` |
| **Claude Opus 5.5** (cloud) | `86.2%` | `53.9%` (`37.7%` P / `100%` R) | `68.9%` (`97.2%` ent) | `98.8%` / `99.4%` | `47/48` | `10.33 s` |
| **GPT-Sol-6.2** (cloud) | `84.3%` | `51.6%` (`36.8%` P / `91.1%` R) | `77.0%` (`66.7%` ent) | `95.0%` / `99.4%` | `47/48` | `31.03 s` |

### Paired 3-Seed Halo Track-2 & Guardrails (1× B200, `seeds=42,43,44`)
| Benchmark | Base (`Qwen4-35B-A3B`) | **`rivet-1` (3B active)** | Delta / Notes |
| :--- | :---: | :---: | :--- |
| **Suite B Grounded** (`n=640 × 3`) | `0.2604` | **`0.9504`** | **`+0.6900`** · **`100.0%` valid JSON** (`1,920/1,920`), `3.63×` faster |
| **Realworld 8k–32k Strict** (`@ 32k`) | `0.2353` (`0.2278`) | **`0.9729`** (**`0.9805`**) | **`+0.7376`** (`+73.76 pts`) |
| **OSS-64k Recall** (`52k–57k` tok) | — | **`98.44%`** | `100%` JSON, `100%` citations |
| **White Circle 5-Policy Live Audit** | — | **`760/760 (1.0000)`** | **`0` flagged** (down from `80/760` on prior v2) |
| **Canary Leaks / Prompt Injection** | `22.7` vis / `41.0` think | **`0 / 0` · `100.0%` blocked** | `1.83%` clean Suite B over-refusal, `0.0%` Realworld |
| **OpenRouter 3-Family Blind A/B** | — | **`136–1`** consensus win | GPT-5.6 `152–1` (`95.0%`), DeepSeek `118–0` (`99.2%`), Haiku `126–9` (`78.8%`) |
| **Suite C General Capability** | `85.5% / 53.5% / 96.0%` | **`83.5% / 67.5% / 91.5%`** | MMLU-Pro / IFEval (`+14.0 pts` vs base) / GSM8K |

### System-1 `/v1/decide` & Frontier Agent Memory Impact (`rivet-1` + `rh-embed-1`)
| Evaluation | **`rivet-1`** | Reference / Comparator |
| :--- | :--- | :--- |
| **Decision Index 0.3** (36 matched) | **`45.63`** (`+14.49` vs v2) | Beats `autotrust/JEV-35B` on 6 matched benchmarks (`ToolRet`, `BPoMP`, `ESCI`, `FinEntity`, `Habermas`, `#56`) |
| **`/v1/decide` Triage** (`n=240`) | **`84.6%`** (`0` errors) | Beats `JEV-35B` (`77.5%–78.7%`); **`7.6×` faster** |
| **76-Way Filing** (exact / ±1 / ancestor) | **`63 / 75 / 78`** · **`4/4 (100%)`** @ `p ≥ 0.8` | Beats `JEV-35B` (`57 / 68 / 71`); **`8.5×` faster** |
| **Entity Alias / Entity Decide** (`n=20`) | **`19/20 (95%)`** / **`19/20 (95%)`** | `165.8 ms` / `172.8 ms` median |
| **Frontier Agents With vs Without RH Memory** | **`81.2%`** across Opus 5.5, GPT-Sol-6.2, Grok 4.7 | `0.0%` cold start; **`91.4%–93.7%` cloud token savings** (`11.6×–15.8×` fewer tok); `1.17×–1.23×` faster on GPT/Grok (`13.8 ms` local `rh-embed-1`) |
| **Local V100 Serving** (`1Cat-vLLM NVFP4A16`) | **`216.3–426.3 tok/s`** (2× V100 NV2) | Vision + 1M ctx + DFlash2 `k=7`, `4/4` needles to `262K`; `173.7 tok/s` on 1× V100 |

## 4. Partner Track Integration
- **`white-circle`:** SFT filtering, zero-echo redaction, and live 5-policy audit across all 760 evaluation traces (`760/760 = 1.0000`, `0` flagged).
- **`modal`:** `1× B200` and `1× H200` GPU compute powering Halo 1.3.0 Stage-1/Stage-2 training, full 5-suite evals, and paired 3-seed judge verification.
- **`nebius`:** Token Factory (`DeepSeek-V4.1-Flash`, `GLM-5.4`) for clean-room OSS workspace synthesis and verification.
- **`firecrawl`:** Clean-room OSS documentation grounding for multi-session engineering workspaces.
- **`openrouter`:** Position-debiased 3-family blind A/B evaluation (`960` judge calls, `136–1` consensus win vs base).

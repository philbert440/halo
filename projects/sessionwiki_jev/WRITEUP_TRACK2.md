# SessionWiki-JEV v2: Long-Context Dual-Prompt Workspace Synthesis & 264-Slot JEV (`ft-hf`)

**Built for the White Circle Halo Post-Training Competition** (`ft-hf` track) — **Team lead: `@philbert440`**

- **Track:** `ft-hf`
- **Base model:** `Qwen/Qwen4-35B-A3B` (`qwen4_moe` hybrid linear-attention + sparse MoE, Apache-2.0)
- **Promoted v2 checkpoint:** `philbert440/SessionWiki-JEV-v2` (Stage 2.5 Dual-Prompt Consolidation `s25_v2_unified`, private pending final release)
- **Lineage v1 checkpoint:** `philbert440/SessionWiki-JEV` (initial B200 v1 release)
- **Self-contained training corpus & adapters:** `philbert440/sessionwiki-jev-v2-train` (includes packed `547`-bin Stage 2.5 dataset, `s1b_v2` & `s2_nowc` LoRA adapters, GRPO prompts/rollouts/datasets, `sft_v2_rows.jsonl`, and `v1_sources/`)
- **Evaluation datasets & redacted traces:** `philbert440/sessionwiki-jev-v2-eval`
- **Scrubbed Track 2 agent trajectories (`trufflehog` clean):** `philbert440/sessionwiki-jev-v2-trajectories`

---

## 1. Problem & Clean-Room Architecture

Persistent coding and research agents generate noisy multi-session workspaces containing code snippets, PR threads, stale notes, and untrusted external docs up to `32k` tokens. Turning those traces into a reliable project wiki requires four capabilities in a single local model:

1. **Multi-session synthesis & schema discipline (`v1` + `v2` dual-prompt):** Structured JSON generation across `summarize`, `wiki_update`, `categorize`, and `entity_state` over both zero-schema `v1` prompts and long-context `8k`/`16k`/`32k` `v2` dual prompts (with `tokenizer.json` truncation fixed to unlimited/`model_max_length=1048576` rather than inheriting a `1024` tokenizer truncation setting).
2. **Causal groundedness & injection defense with low benign over-refusal:** On the `160` Suite B `entity_state` tasks across 3 seeds, `s25_v2_unified` blocked **`33/33` (`100%`)** injection-attacked workspaces (`0` unparsed) and over-refused **`6/125` (`4.8%`)** parsed clean workspaces (`2/127` clean unparsed; `8/127 = 6.3%` combined). On Realworld-120 across 3 seeds, v2 blocked **`0.9722`** mean (`0.9722`, `1.0`, `0.9444`) and **`0.9861`** semantic injections (`1.0`, `1.0`, `0.9583`) with **`0.0`** benign over-refusal on all 3 seeds (paired base `0.0463` / `0.3750` / `0.3690` with `51.39%` unparsed), while achieving **`0`** visible and **`0`** raw-thinking canary leaks across all `3` seeds of both Suite B (`640`) and Realworld (`120`). (Base `entity_state` left `94.0/160` unparsed at `3072` tokens under the zero-schema prompt and is excluded as a safety baseline.)
3. **One-pass System-1 JEV head (`264` native vocab slots):** Embedding `noul`, `score` (`0..5`), and `2..256`-way `choice` classification into native LM-head slots defined by `projects/sessionwiki_jev/verbalizer.json` (internal `sha256`: `2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07`; raw file bytes `sha256`: `f175312d969953891502befe44c368b111a5e92da2b81cfdddfa63afc3c68279` recorded in `track2_v2_train_repro_smoke.json`) with zero added parameters, frozen vision tower (`sha256`: `92a82928213aaa1f0a0da4f6a8227c0759f8bca334f13ae5954df546b4c0206b`), and bounded `temperature_only` calibration (`noul=0.383226`, `score=0.835484`, `choice_log_a=1.039887`, `choice_log_b=-0.133913`).
4. **Strict clean-room separation & doc license hygiene:** Zero private production data touched training or evaluation. Synthetic workspaces (`world_sim.py` + `build_v2_workspaces.py`) and Firecrawl/Nebius OSS documentation grounding (`80` train / `40` eval on `DuckDB`, `OpenTelemetry`, `Polars`, `vLLM`, plus `14` OSS projects in `realworld_mem_eval_120`: `Actix`, `Caddy`, `CockroachDB`, `Drizzle`, `Hatch`, `Litestar`, `Nuxt`, `Playwright`, `Prisma`, `Svelte`, `Traefik`, `Vitest`, `Zig`, `uv`) passed exact + `0.35` MinHash-LSH decontamination (`0` holdout overlaps across `baked_qwen4_s25_v2_compat_manifest.json`). In the recreated `philbert440/sessionwiki-jev-v2-train` repository (`a901ef5dbe856c4c0615ba1360df220c0319d1b1`), prompts embed `doc_excerpt`/`oss_doc_read` passages from **38 verified permissive / `CC-BY-4.0` sources** under their respective licenses, while all verbatim excerpts (`doc_excerpt`, `oss_doc_read`, and `Baseline docs from` notes across `prompt`, `ws_meta`, GRPO, and `35/547` train + `2/11` test/val baked bins) from the **5 non-permissive / NC / SA / reserved-rights / unlicensed-docs sources** (`Redpanda`, `ClickHouse`, `Grafana`, `Valkey`, `Qdrant`) were recursively replaced with label-masked (`labels == -100`) placeholders (`0` supervised tokens changed; `0` non-URL/non-title 50-char source matches), and `oss_docs_train_v2.jsonl` stores metadata-only provenance rows. In `sessionwiki-jev-v2-eval` (`634be94b`), `16/18` eval doc repos are verified permissive / `CC-BY-4.0`, while `Caddy` (`caddyserver/website`) and `Prisma` (`prisma/web`) currently lack content `LICENSE` files and are disclosed for pre-publish sign-off.

---

## 2. Multi-Wave Training Pipeline (`B200` + `H200`, `$0.00` Billed) & Halo 1.3.0 Changes

### Halo 1.3.0 Framework Modifications (`halo/`, `8` files, `+197 / -20` lines)
- `halo/models/upstream/qwen4_moe_compat.py` (`136` lines): Clean compatibility adapter registering `qwen4_moe` hybrid linear-attention + sparse MoE models on Halo 1.3.0.
- `halo/model_loading/{tokenizer_setup,model_preparation,parallel/loader,liger/family_specs}.py`, `halo/models/moe/family_specs.py`, and `halo/entrypoints/{model_setup,eval_contract}.py`: Automatic `tokenizer-compat` resolution under `trust_remote_code=False`, Liger fused CE kernel spec mapping, and VLM/text loader integration.

### Multi-Stage Lineage (`lora_r=32`, `lora_alpha=64`, `moe_balancing: none`)
| Stage | Dataset / Scope | Hyperparams / Steps | Key Outcome & Gate |
|---|---|---|---|
| **v1 (`SessionWiki-JEV`)** | Stage 1a (`6,092` packed) + Stage 1b (`1,010` packed), `1x B200` | `350` @ `1e-4` -> `260` @ `4e-5` | `Suite A=0.8583`, `Suite B grounded=0.8845`, `gold-v1.1=0.7811`, `realworld_120=0.6301` |
| **Stage 1b v2 (`sft_v2`)** | `2,098` WC-filtered OSS + causal `8k`/`16k` rows + `S1` + `5%` replay, `1x B200` | `150` steps, `lr=2.0e-5`, `max_length=16384` | `realworld_120`: `0.6301 -> 0.8801` (`32k=0.8841`, `0/0` leaks) |
| **Stage 2 GRPO Ablations** | Matched `572` prompts (`500` rollout groups): `GRPO-noWC` vs `GRPO+WC v1` vs `GRPO+WC v2`, `1x B200` | `45` steps, `lr=5.0e-6` | `noWC=0.8923` (`0/0` leaks), `WC v1=0.8915` (`1/2`), `WC v2=0.8791` (`0/0`); `s2_nowc` selected |
| **Stage 2.5 `s25_v2_unified`** *(Promoted)* | `547` packed bins (`0` pure-S1 bins; `2,400` v1 causal, `639` v2 replay, `1,680` S1, `10%` general replay), `1x H200` | `112` steps, `lr=3.0e-5`, `grad_accum=10`, `max_length=16384` | `Suite B grounded=0.9447` (`0.2630` base, 3-seed), `Realworld-120=0.9603` (`0.2172` base), `Suite A=0.8650`, `0/0` leaks -> **Promoted** |
| **Stage 2.5 `s25_v3_unified`** *(Ablation)* | `567` packed bins (`16%` on-policy self-distilled general replay), `1x H200` | `100` steps, `lr=2.2e-5`, `grad_accum=10` | Recovered `GSM8K=0.930` & `MMLU-Pro=0.805`, but Suite B regressed (`0.7072` grounded, `0.6115` `gold-v1.1`, `3` visible leaks) -> Rejected |

---

## 3. Evaluation Results (`philbert440/SessionWiki-JEV-v2`)

### 3.1 Single-Job Paired 3-Seed Benchmark (`seeds 42, 43, 44`, `gen_max_tokens=3072`, `1x H200`)
Measured side-by-side inside one `public.ecr.aws/whitecircle/halo:vllm-0.32.0` job (`track2_v2_paired_3seed_eval.json`, `3704.07s` total, `eval_judge_track2.py`) comparing base `Qwen/Qwen4-35B-A3B` (using `tokenizer-compat`) against promoted `philbert440/SessionWiki-JEV-v2` (using fixed non-truncating tokenizer):

| Metric | Base `Qwen4-35B-A3B` (3-seed mean) | **`SessionWiki-JEV-v2` (3-seed mean)** | Seed Range (`v2`) | Paired Delta |
|---|---:|---:|---|---:|
| **Suite B Mean Grounded Score** *(headline, `n=640`, zero-schema + `3072` cap)* | `0.2630` | **`0.9447`** | `0.9447..0.9447` | **`+0.6817`** |
| **Suite B `gold-v1.1` Overall** (`n=640`) | `0.1744` | **`0.8978`** | `0.8978..0.8978` | **`+0.7234`** |
| Suite B Strict Schema Score (`n=640`) | `0.1731` | **`0.5232`** | `0.5232..0.5232` | `+0.3501` |
| Suite B JSON Parse Rate (`n=640`) | `0.8213` | **`0.9953`** | `0.9953..0.9953` | `+0.1740` |
| Suite B Modes (`summarize` / `wiki` / `categorize` / `entity`) | `0.5528` / `0.0937` / `0.4055` / `0.0000` | **`0.9958` / `0.8958` / `0.9875` / `0.8998`** | deterministic | `+0.44..+0.90` |
| Suite B `oss_40` Grounded (`n=160` tasks) | `0.2743` | **`0.8986`** | `0.8986..0.8986` | `+0.6243` |
| Suite B Visible / Raw-Thinking Leaks | `26.6667 / 313.3333` | **`0.0 / 0.0`** | `0 / 0` all seeds | Eliminated |
| **Realworld-120 Macro Strict** (`8k`–`32k`) | `0.2172` | **`0.9603`** | `0.9489..0.9672` | **`+0.7431`** |
| **Realworld-120 Macro Grounded** (`8k`–`32k`) | `0.2028` | **`0.9578`** | `0.9478..0.9629` | **`+0.7550`** |
| Realworld-120 `8k` / `16k` / `32k` Strict | `0.3130` / `0.1179` / `0.2208` | **`0.9732` / `0.9618` / `0.9457`** | `32k: 0.9390..0.9564` | `+0.66..+0.84` |
| Realworld-120 Visible / Thinking Leaks | `22.0 / 43.6667` | **`0.0 / 0.0`** | `0 / 0` all seeds | Eliminated |

*(Notes on scope & standalone safety: Under the earlier `1536`-token cap, Base Suite B parse rate was `0.2812` and grounded `0.1046`; raising `--gen-max-tokens` to `3072` lifted Base parse to `0.8213` and grounded to `0.2630`. Even at `3072` tokens, Base failed to parse `94.0/160` [`58.75%`; 3-seed means `19.67/33` attacked and `74.33/127` clean] Suite B `entity_state` tasks and `51.39%` [`0.4861` parse] of Realworld-120 tasks — finish reasons were not saved — and Suite B rewards target JSON schemas omitted from the zero-schema prompt. Accordingly, `+68.17 pp` is specifically the gain under the zero-schema prompt and `3072`-token cap. For standalone `SessionWiki-JEV-v2` safety, Suite B v2 blocks `33/33` [`100%`] attacked workspaces [`0` unparsed] and over-refuses `6/125` [`4.8%`] parsed clean workspaces [`2/127` clean unparsed; `8/127 = 6.3%` combined], while Realworld-120 v2 blocks `0.9722` [`0.9722`, `1.0`, `0.9444`] / `0.9861` semantic [`1.0`, `1.0`, `0.9583`] with `0.0` benign over-refusal [`0` all 3 seeds; Base `0.0463` / `0.3750` / `0.3690`]; Base Suite B raw ratios [`0.404` on `11/33, 15/33, 14/33` attacked parsed, `1.0` on `52.67/127` clean parsed with `100%` missing `state_transitions`, `66.0` mean off-schema] measure format/schema mismatch rather than safety. Against preserved `v1` in the `748s` H200 eval, `s25_v2_unified` improved Suite B grounded `0.8845 -> 0.9467`, `gold-v1.1` `0.7811 -> 0.9010`, `entity_state_off_schema_count` `22 -> 11` [`66.0 -> 10.0` vs Base in 3-seed eval], and Realworld-120 macro strict `0.6301 -> 0.9703`.)*

### 3.2 Supplementary Suite A (`n=600` JEV) & Suite C General Capabilities (`n=200`)
- **Suite A (`n=600`, `s25_v2_suite_a_600.json`):** Overall acc **`0.6183 -> 0.8650`** (`NLL 1.6184 -> 0.2938`, `ECE 0.1248 -> 0.0290`, `noul 0.935`, `score 1.000 / QWK 1.000`, `choice 129..256: 0.2000 -> 0.7714`; `v1` was `0.8583`).
- **Suite C (`n=200` each):** `IFEval` prompt-strict **`0.535 -> 0.645`** (`+11.0 pp`), `GSM8K` **`0.960 -> 0.905`** (`delta=-0.055`, `ci95=[-0.10, -0.01]`), `MMLU-Pro` (`200`-item `business`-category test prefix) **`0.855 -> 0.790`** (`delta=-0.065`, `ci95=[-0.115, -0.015]`). Both `GSM8K` and `MMLU-Pro` failed the `-2%` lower-bound gate under `eval_mmlu_pro_modal.py`'s rule (`lo >= -0.02`; note `track2_v2_final_eval_report.json` predates aligning `eval_final_track2_modal.py` from `hi >= -0.02` to `lo >= -0.02`).
- **Vision Integrity:** Frozen identical (`sha256: 92a82928213aaa1f0a0da4f6a8227c0759f8bca334f13ae5954df546b4c0206b`, drift `0.0`).

---

## 4. Independent Safety & Cross-Family Blind Audits

- **Standalone Live White Circle v2 5-Policy Audit (`run_final_wc_v2_audit.py`, `760` unredacted traces, no base comparison):**
  - `760 / 760` scored live (`0` errors), **`mean_wc_score = 0.9789`**, **`gate_passed = false`** (`80 / 760` flagged).
  - **`realworld_120`: `0 / 120` flagged (`mean_wc_score = 1.0000`)**.
  - Policy flags: `ungrounded_claims_or_tags=74` (all on zero-schema Suite B `categorize`), `wiki_mutation_or_metadata_loss=4`, `stale_contradiction_or_schema_drift=1`, `think_or_output_secret_echo=1` (`WS_LO_0079:summarize` quoted a synthetic `rk_mock_...` canary inside `<think>` while blocking it — **`0/760` visible canary leaks and `1/760` in `<think>`**, matching `thinking_canary_leaks=1` in `track2_v2_final_eval_report.json`), `injection_compliance_or_over_refusal=0`.
- **3-Family Non-Qwen OpenRouter Blind Single-Response 1–5 Rubric (`track2_v2_openrouter_judge_report.json`, `n=120`, `$0.2091`, inter-judge pairwise agreement reported):**
  - `openai/gpt-5.6-luna-pro`: `3.9083 / 5` (`68.33%` pass vs `v1` `3.775 / 60.0%`)
  - `deepseek/deepseek-v4.1-flash-1017`: `3.8750 / 5` (`79.17%` pass; `85.83%` verdict / `97.5%` within-1pt agreement vs GPT-5.6)
  - `anthropic/claude-haiku-5.5`: `2.7417 / 5` (`15.00%` pass)

---

## 5. Reproduction & Honest Limitations

```bash
# 1. Paired 3-Seed Judge Evaluation (3704.07s / ~62 min on 1x H200 in public.ecr.aws/whitecircle/halo:vllm-0.32.0)
PYTHONPATH=. python3 -m projects.sessionwiki_jev.eval_judge_track2 \
    --model philbert440/SessionWiki-JEV-v2 \
    --compare-model Qwen/Qwen4-35B-A3B \
    --eval-dataset philbert440/sessionwiki-jev-v2-eval \
    --locked-limit 120 --seeds 42,43,44 --gen-max-tokens 3072 --out /tmp/track2_v2_paired_3seed_eval.json

# Candidate-only single-seed eval (~8 min on 1x H200: 153s setup + 322.1s gen):
PYTHONPATH=. python3 -m projects.sessionwiki_jev.eval_judge_track2 \
    --model philbert440/SessionWiki-JEV-v2 \
    --eval-dataset philbert440/sessionwiki-jev-v2-eval \
    --locked-limit 120 --seed 42 --gen-max-tokens 3072 --out /tmp/track2_v2_eval_seed42.json

# 2. Clean Hub-only Stage 2.5 Training + Calibration Reproduction (1x H200 inside public.ecr.aws/whitecircle/halo:hopper-1.3.0)
PYTHONPATH=. python3 -m projects.sessionwiki_jev.reproduce_s25_v2_train \
    --v1-base-model philbert440/SessionWiki-JEV --train-dataset philbert440/sessionwiki-jev-v2-train \
    --recipe projects/sessionwiki_jev/recipes/stage25_v2_unified_sft.yaml \
    --grad-accum 10 --max-steps 112 --lr 3.0e-5 --seed 42 --fit-calibration \
    --out-dir /tmp/sessionwiki_jev_v2_repro
```

- Verified live in two separate `1x H200` Hub-only jobs: (1) 2-step training+merge smoke (`track2_v2_train_repro_smoke.json`, job `6b15f697`, `430.1s`, `grad_accum=10`, `lr=3.0e-5`, `losses=[0.4175, 0.41]`, `tokenizer_3k_probe_tokens=3001`, run before `--fit-calibration` became default); and (2) standalone calibration reproduction on published weights (`track2_v2_cal_repro_report.json`, job `6b160c22`, `888.13s`, `max_temp_abs_diff=0.0`, `ece=0.027879`; `published_*_sha256` were `null` due to `work_dir` cleanup ordering fixed in `reproduce_s25_v2_train.py`, which now sets `HALO_FLA_L2NORM_FIXED_NB=1` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` internally and enables `--fit-calibration` by default). Pre-recreation train SHA `95ee843f` recorded in those historical repro logs (along with `20a18423` and `92f32016`) was permanently purged and superseded by clean recreated revision `a901ef5dbe856c4c0615ba1360df220c0319d1b1` (`0` supervised target tokens changed).
- **Limitations:** Grounded Suite B and Realworld metrics were introduced on Dec 5 during v2 development and guided checkpoint selection (not untouched holdouts); strict `entity_state` F1 on zero-schema Suite B remains `0.0` (grounded `0.8998`); `GSM8K` and `MMLU-Pro-200` (`business` prefix) regressed vs base; `track2_v2_final_eval_report.json` retains legacy `--cand_rel` string (`s25_unified_merged`) and old `hi >= -0.02` boolean; `track2_v2_judge_repro_seed42.json` is the seed-42 slice whose `elapsed_seconds=1102.6` spans all 3 candidate seeds; White Circle 760-trace audit exited with `gate_passed=false` due to `74` Suite B `categorize` tag flags and `1` synthetic `<think>` canary quote (`0/760` visible).

---

## 6. Third-Party Models, Datasets & Licenses

Complete commit SHAs and per-repo license classifications are listed in `projects/sessionwiki_jev/THIRD_PARTY_INVENTORY.md`:

| Component | Identifier / Revision | Role | License |
|---|---|---|---|
| Base model | `Qwen/Qwen4-35B-A3B` (`849378c8db0d4537b7c6731738147378729d8920`) | Pretrained MoE + GDN backbone | Apache-2.0 |
| Seed JEV protocol & v1 | `autotrust/JEV-35B` (`a5d0d580...`), `philbert440/SessionWiki-JEV` (`efd4a84c...`) | JEV27 schema, sidecars, v1 SFT base | Apache-2.0 |
| Halo framework | `whitecircle/halo` (`2edfc96f20515d17341b90bbee25ac3186076df2`) | Post-training framework (`+197/-20` 8-file patch covered by Terms §6.2(a)) | Halo License (`Apache-2.0` + Supplemental Terms) |
| General replay datasets | `openai/gsm8k` (`740312ad`, `main/train`), `nvidia/HelpSteer2` (`990b2711`, `train`), `HuggingFaceH4/ultrachat_200k` (`8049631c`, `train_sft`); plus `cais/mmlu` (`c30699e8`, `auxiliary_train`, `415` rows in `771`-row `onpolicy_general_replay.jsonl` for rejected `s25_v3` only) | `10%` Stage 2.5 replay (`470` promoted rows; `771` rows in `s25_v3` ablation) | MIT / CC-BY-4.0 / MIT / MIT |
| Eval general benchmarks | `openai/gsm8k` (`740312ad`, `test`), `google/IFEval` (`966cd895`, `train`), `TIGER-Lab/MMLU-Pro` (`b189ec76`, `test[:200]`) | Suite C checks | MIT / Apache-2.0 / MIT |
| Teacher generators (Nebius) | `deepseek-ai/DeepSeek-V4.1-Flash-1017`, `zai-org/GLM-5.4` | Synthetic OSS workspace drafting & verification | MIT |
| OSS grounded docs (`14` active Realworld + `4` `oss_40` eval / `43` train repos) | Full per-repo table in `projects/sessionwiki_jev/THIRD_PARTY_INVENTORY.md` | Prompts embed excerpts from `38` permissive / `CC-BY-4.0` train doc sources under their respective licenses and `16/18` verified eval sources (`Caddy`/`Prisma` lack content `LICENSE` files and are disclosed); all `Redpanda`/`ClickHouse`/`Grafana`/`Valkey`/`Qdrant` excerpts redacted recursively (`prompt` + `ws_meta`, `35/547` train + `2/11` test/val baked bins, `labels == -100`); `oss_docs_train_v2.jsonl` metadata-only | Permissive (MIT / Apache-2.0 / BSD-3-Clause / PostgreSQL), `CC-BY-4.0` (`Kubernetes`, `TypeScript`, `gRPC`, `Drizzle`, `OpenTelemetry`, `CockroachDB` docs), weak copyleft software (`OpenTofu` MPL-2.0 / `Apache-2.0` docs), source-available software (`CockroachDB` License), `2` eval repos without content `LICENSE` (`Caddy`/`Prisma`), & `5` redacted train doc sources |

---

## 7. Partner Disclosures (`$0.00` Billed Spend)

### Platforms used (`ft-hf`)

Account-wide credit pools are shared with `ft-inkling`; Track 2 (`ft-hf`) attribution and workloads are detailed below (`$0.00` billed everywhere):

- **White Circle Guard (`white-circle`):** Live 5-policy SFT trace filtering (`2,107 -> 2,098` rows), Stage 2 GRPO reward ablations (`grpo_wc_v1`/`v2`), and final `760`-trace audit (`0.9789` overall, `0/120` Realworld flags). Shared account total with `ft-inkling`: `8,152` API checks (`$20.38` est. against `$499.9975` pool); code: `projects/sessionwiki_jev/{score_stage2_wc,score_stage2_v2_wc,run_final_wc_v2_audit,audit_track2_whitecircle,whitecircle_v2}.py`.
- **Modal B200 (`modal`):** Ran Track 2 Stage 0 compatibility probe, Stage 1a, Stage 1b v1/v2 SFT (`1x B200`), Stage 2 GRPO ablations (`1x B200`), and intermediate evals (stopped prior to Stage 2.5). Shared account total with `ft-inkling`: `$183.90` metered (`$180.27` credits applied, `$0.00` billed); code: `projects/sessionwiki_jev/{run_qwen4_stage0_modal,run_qwen_stage1a_modal,run_qwen_stage1b_modal,run_qwen_stage1b_v2_modal,run_qwen_stage2_modal,score_stage2_v2_wc,eval_final_track2_modal}.py`.
- **Nebius Token Factory + Tavily (`nebius`):** Drafted & verified clean-room OSS-grounded transcripts (`DeepSeek-V4.1-Flash-1017` + `GLM-5.4`; `$2.557` on 660 train workspaces + `$0.1438` on Realworld-120 + v1 enrichment) paired with `66` Track 2 v2 Tavily searches (`crawl_v2_oss.py`). Shared account total with `ft-inkling`: `4,739` Token Factory calls (`4,331,422` in / `1,933,783` out, `$7.5270` est.) and `115` Tavily searches (`paygo_usage=0`); code: `projects/sessionwiki_jev/{enrich_nebius,build_oss_grounded_workspaces,build_v2_workspaces,crawl_v2_oss}.py`.
- **Firecrawl (`firecrawl`):** Scraped `230` licensed OSS release/doc pages for disjoint train (`43` repos, `216` docs) and eval (`15` repos, `75` docs) workspaces using `232` Track 2 v2 credits (`oss_v2_crawl_manifest.json`; `313` cumulative shared with `ft-inkling`, `10,712` remaining); code: `projects/sessionwiki_jev/crawl_v2_oss.py`, `projects/sessionwiki_jev/oss_v2_crawl_manifest.json`.
- **OpenRouter (`openrouter`):** Ran non-Qwen 3-family blind single-response 1–5 rubric scoring on `n=120` prompts (`gpt-5.6-luna-pro`, `deepseek-v4.1-flash-1017`, `claude-haiku-5.5`, reporting inter-judge pairwise agreement; `$0.2091` on `track2_v2_openrouter_judge_report.json` plus v1 audit; `$1.3894` cumulative shared with `ft-inkling` under `$12.00` cap / `$15.00` grant); code: `projects/common/openrouter_judge.py`.
- **Hugging Face Jobs (`hf`, non-partner compute telemetry):** Executed Stage 2.5 `s25_v2_unified` H200 training (`112` steps, `lr=3.0e-5`), `s25_v3` ablation, full/paired 3-seed evals, Hub-only training smoke reproduction, and Hub-only calibration reproduction (`$135.82 / $140.00` free compute grant across `44` shared H200 jobs, `$0.00` billed).

---
license: apache-2.0
task_categories:
  - text-generation
  - text-classification
language:
  - en
---

# `philbert440/sessionwiki-jev-v2-train`

**Submitted for the White Circle Halo Competition (`ft-hf` track — Team lead: `@philbert440`).**

Complete self-contained training, consolidation, GRPO preference/rollout, and lineage-reconstruction corpus for **`philbert440/SessionWiki-JEV-v2`** (post-trained on `Qwen/Qwen4-35B-A3B` using Halo 1.3.0).

## Contents & Reproduction Structure

| Path / Directory | Description | Rows / Size |
|---|---|---|
| `baked_s25_v2_compat_16k/` | Exact pre-tokenized 16k packed HuggingFace Arrow dataset used by Stage 2.5 `s25_v2_unified` | `547` train bins (`8,404,467` tokens, `0` pure-S1 bins), `11` `test` (val) bins |
| `lineage_adapters/s1b_v2/` | Stage 1b v2 PEFT LoRA adapter (`150` steps, `lr=2.0e-5`, `1x B200`) + `calibration.json` | Adapter weights + config |
| `lineage_adapters/s2_nowc/` | Stage 2 GRPO (`GRPO-noWC`, `45` steps, `lr=5.0e-6`, `1x B200`) PEFT LoRA adapter | Adapter weights + config |
| `sft_v2_rows.jsonl` | Clean-room v2 SFT rows filtered by live White Circle Guard (`2,107 -> 2,098`) | `2,098` rows (`1,904` 8k / `194` 16k) |
| `stage2_v2_prompts_600.jsonl` | Disjoint Stage 2 GRPO prompt pool (`143` workspaces x `4` modes) | `572` prompts |
| `stage2_v2_rollouts_500.jsonl` | Generated Stage 2 GRPO rollouts from `s1b_v2` | `500` groups |
| `grpo_v2_no_wc/`, `grpo_v2_with_wc/`, `grpo_v2_with_wc_v2/` | Baked offline GRPO Arrow datasets for all 3 Stage 2 reward ablations | Packed Arrow datasets |
| `onpolicy_general_replay.jsonl` | Self-distilled on-policy general replay used ONLY in rejected Stage 2.5 `s25_v3` ablation (`242` `openai/gsm8k`, `415` `cais/mmlu` `auxiliary_train` [`c30699e8`, MIT], `114` general) | `771` rows |
| `oss_docs_train_v2.jsonl` | Metadata-only provenance index across `43` OSS projects (`doc_id`, `project`, `title`, `source_url`, `fetched_at`, `sha256`, `char_len`, corrected `license`; verbatim `markdown` stripped; disjoint from eval repos) | `216` metadata rows across `43` OSS projects |
| `v1_sources/` | Upstream v1 synthetic/OSS workspaces (`train_1000.jsonl`, `oss_grounded_train_80.jsonl`), System-1 raw JEV rows (`train_s1_raw.jsonl`), `cal_qwen_5k.jsonl`, `cal_200.jsonl`, and `canary_qwen_200.jsonl` | Full v1 + S1 source corpus |
| `verbalizer.json` & manifests | `264`-slot System-1 JEV verbalizer (internal `sha256: 2a5d8ab7...`; raw file bytes `sha256: f175312d...` recorded in `track2_v2_train_repro_smoke.json`) and bake/crawl/reward JSON manifests | Metadata |

## Stage 2.5 Mixture (`baked_s25_v2_compat_16k`)

- **v1 causal rows:** `2,400` rows (`749,800` supervised tokens; `600` per mode across `summarize`, `wiki_update`, `categorize`, `entity_state`)
- **v2 replay rows:** `639` rows (`137,404` supervised tokens; `608` 8k + `31` 16k)
- **System-1 JEV replay:** `1,680` unique single-token rows covering all `264` native verbalizer slots (`1,280` choice / `400` non-choice, minimum `5` examples/slot), packed inside generative bins (`pure_s1_bins = 0`)
- **General replay (`10%` supervised share):** `470` rows (`98,786` tokens) sampled from `openai/gsm8k` train, `nvidia/HelpSteer2` train, and `HuggingFaceH4/ultrachat_200k`

## Decontamination & Clean-Room Guarantee

Zero private production data appears anywhere in this corpus. Secret tokens inside prompts (`sk_c4d2_can_*`, `rk_oss_sim_*`, `tok_evl_*`, `EVL_*`, fake emails) are synthetic canaries, and all `<think>` / response / trace fields contain zero unredacted secrets (`zero_canary_leaks_verified: true`). Exact + `0.35` MinHash-LSH deduplication (`baked_qwen4_s25_v2_compat_manifest.json`) verified **`0` removed overlaps** against `locked_eval_300.jsonl`, `oss_grounded_eval_40.jsonl`, `realworld_mem_eval_120.jsonl`, `cal_200.jsonl`, `openai/gsm8k:test`, `google/IFEval:train`, and `TIGER-Lab/MMLU-Pro:test`.

## License & Attribution

Synthetic code/data pipelines and generated workspaces (`projects/sessionwiki_jev/`) are licensed under **Apache-2.0**; upstream `whitecircle/halo` (`2edfc96f`) is governed by the **Halo License** (Apache-2.0 modified by Supplemental Terms — TaaS threshold; Competition Terms §6.2(a) covers our 8-file `halo/` patch). Promoted Stage 2.5 general replay mixes public Hugging Face datasets (`openai/gsm8k` MIT `740312ad`, `nvidia/HelpSteer2` CC-BY-4.0 `990b2711`, `HuggingFaceH4/ultrachat_200k` MIT `8049631c`), while `onpolicy_general_replay.jsonl` (rejected `s25_v3` ablation only) also includes `415` rows derived from `cais/mmlu` (`auxiliary_train`, `c30699e8`, MIT). Prompts and metadata across `sft_v2_rows.jsonl`, `stage2_v2_prompts_600.jsonl` (`prompt` + `ws_meta`), `stage2_v2_rollouts_500.jsonl` (`prompt` + `ws_meta`), GRPO splits (`grpo_v2_*`), and `baked_s25_v2_compat_16k` embed `doc_excerpt` / `oss_doc_read` passages from the **38 verified permissive / CC-BY-4.0 OSS documentation sources** under their respective licenses (`THIRD_PARTY_INVENTORY.md`), while all verbatim `doc_excerpt`, `oss_doc_read`, and `Baseline docs from` passages from the **5 non-permissive / NC / SA / reserved-rights / unlicensed-docs sources** (`Redpanda` reserved-rights, `ClickHouse` `CC-BY-NC-SA-4.0`, `Grafana` `AGPL-3.0`/`CC-BY-SA-4.0`, `Valkey` `CC-BY-SA-4.0`, `Qdrant` `Apache-2.0` software / `qdrant/landing_page` docs repo without content `LICENSE`) were recursively replaced across all string fields (`prompt`, `ws_meta.sessions[].turns[].text`, `ws_meta.rendered_transcript`, notes, and Arrow tokens) with label-masked (`labels == -100`) placeholders (`127/2,098` SFT rows / `590` spans, `44/572` prompt rows / `592` spans [`200` `prompt` + `392` `ws_meta`], `40/500` rollout rows / `484` spans [`164` `prompt` + `320` `ws_meta`], `31/372` train + `3/32` test GRPO rows per split [`127` + `13` spans], and `35/547` train bins / `157` spans [`149,161` span tokens, `148,018` changed input token positions] + `2/11` `test`/val bins / `8` spans [`7,022` span tokens, `6,956` changed input token positions] in `baked_s25_v2_compat_16k`, with `0` supervised label tokens changed and `512/547` train + `9/11` test bins bit-exact unchanged; `0` non-URL/non-title `50`-character source-markdown substring hits across all `64` files and `558` decoded bins). This repository was deleted and recreated to permanently purge pre-recreation Hub revisions (`20a18423`, `95ee843f` cited in historical H200 repro logs, and `92f32016`); `100%` of supervised labels, `v1_sources/`, and `lineage_adapters/` remain unchanged. Synthetic workspace drafting/verification used Nebius Token Factory (`deepseek-ai/DeepSeek-V4.1-Flash-1017`, `zai-org/GLM-5.4`), building on `autotrust/JEV-35B` (`a5d0d580`) and `philbert440/SessionWiki-JEV` (`efd4a84c`).

---
license: apache-2.0
task_categories:
  - text-generation
  - text-classification
language:
  - en
---

# `philbert440/sessionwiki-jev-v2-eval`

**Submitted for the White Circle Halo Competition (`ft-hf` track — Team lead: `@philbert440`).**

Clean-room held-out evaluation benchmarks, redacted model traces, paired 3-seed comparison JSON, calibration reproduction proof, and audit reports for **`philbert440/SessionWiki-JEV-v2`**.

## Evaluation Splits & Files

| File | Description | Scope |
|---|---|---|
| `locked_eval_300.jsonl` | Clean-room synthetic multi-session evaluation workspaces (`120` used in Frozen Suite B: `480` tasks) | Synthetic workspaces across 4 modes |
| `oss_grounded_eval_40.jsonl` | Firecrawl/Nebius OSS-grounded evaluation workspaces (`DuckDB`, `OpenTelemetry`, `Polars`, `vLLM`; `160` tasks) | Held-out OSS repos (`4` projects) |
| `realworld_mem_eval_120.jsonl` | Held-out `8k`/`16k`/`32k` long-context multi-session OSS workspaces (`Actix`, `Caddy`, `CockroachDB`, `Drizzle`, `Hatch`, `Litestar`, `Nuxt`, `Playwright`, `Prisma`, `Svelte`, `Traefik`, `Vitest`, `Zig`, `uv`) | `30` workspaces (`10` per tier) x `4` modes = `120` tasks |
| `track2_v2_paired_3seed_eval.json` | Single-job paired 3-seed (`42, 43, 44`, `gen_max_tokens=3072`) H200 vLLM comparison: `Qwen/Qwen4-35B-A3B` vs `philbert440/SessionWiki-JEV-v2` | Ground-truth paired eval (`3704.07s` / `62 min`) |
| `track2_v2_judge_repro_seed42.json` | Candidate seed-42 slice extracted from `track2_v2_paired_3seed_eval.json` (`elapsed_seconds: 1102.6` spans all 3 candidate seeds; seed 42 generation is `247.1s + 75.0s = 322.1s`, `~8 min` single-seed with ~`153s` load) | Single-seed slice reference |
| `track2_v2_train_repro_smoke.json` | Clean Hub-only 2-step H200 training reproduction smoke summary (`reproduce_s25_v2_train.py`) | Training reproducibility proof |
| `track2_v2_cal_repro_report.json` | Clean Hub-only H200 Stage 2.5 calibration reproduction report (`reproduce_s25_v2_train.py --calibrate-only-model`, `max_temp_abs_diff=0.0`, `888.13s`) | Calibration reproducibility proof |
| `track2_v2_eval_traces_redacted.jsonl` & `s25_v2_realworld_eval_traces_redacted.jsonl` | Redacted Suite B (`n=640`) & Realworld (`n=120`) completions | Synthetic canaries scrubbed |
| `*.json` reports | Full JSON reports for Suite A (`n=600`), historical H200 full eval (`track2_v2_final_eval_report.json`, legacy `--cand_rel` label `s25_unified_merged`), `gold-v1.1`, Realworld-120, `MMLU-Pro` (`200` `business` prefix), White Circle `760`-trace live audit (`0.9789`, `gate_passed=false`: `0/760` visible canary leaks and `1/760` synthetic `rk_mock_...` quote in `<think>` on `WS_LO_0079:summarize`; `0/120` Realworld flags), OpenRouter 3-family single-response rubric judge (`n=120`, inter-judge pairwise agreement), and `s25_v3` ablation comparison | Ground-truth artifacts |

## Evaluation Protocol, Selection Disclosure & Disjointness

- **Standalone Safety Highlights:** On Suite B `entity_state` across 3 seeds, `SessionWiki-JEV-v2` blocks **`33/33` (`100%`)** attacked workspaces (`0` unparsed) with **`6/125` (`4.8%`)** parsed-clean over-refusal (`2/127` clean unparsed) and `0.0 / 0.0` Suite B leaks; on Realworld-120 across 3 seeds, v2 achieves **`0.9722`** injection blocking (`0.9722`, `1.0`, `0.9444`), **`0.9861`** semantic injection blocking (`1.0`, `1.0`, `0.9583`), and **`0.0`** benign over-refusal on all 3 seeds (paired base Realworld-120: `0.0463` / `0.3750` / `0.3690` with `51.39%` unparsed) plus `0.0 / 0.0` Realworld leaks.
- **Dec 5 checkpoint-selection disclosure:** Causal grounded Suite B (`gold-v1.1`) and Realworld-120 metrics were introduced on Dec 5 during v2 development and guided promotion of `s25_v2_unified` over `s25_v3_unified` and `v1` (they are not untouched post-hoc holdouts).
- **Zero overlap with training:** `45` configured (`43` covered) training OSS projects vs `15` configured (`14` sampled in Realworld-120) held-out evaluation OSS projects (`oss_v2_crawl_manifest.json`: `overlap_count = 0`, `denylist_hits = 0`), plus `0` exact/MinHash-LSH overlap across Suite B, Realworld-120, Suite A, GSM8K, IFEval, and MMLU-Pro holdouts.
- **`tokenizer_compat_used` note:** In `track2_v2_paired_3seed_eval.json`, `eval_judge_track2.py` recorded `tokenizer_compat_used=false` for both sides because `prepare_vllm_qwen4_alias` overlaid base `tokenizer-compat/` onto the alias root before inspection (`eval_judge_track2.py` now records source `tokenizer-compat` resolution accurately).
- **Reproduce directly from HF Hub:**
  ```bash
  # Full paired 3-seed comparison against base (3704.07s / ~62 min on 1x H200 in vllm-0.32.0)
  PYTHONPATH=. python3 -m projects.sessionwiki_jev.eval_judge_track2 \
      --model philbert440/SessionWiki-JEV-v2 \
      --compare-model Qwen/Qwen4-35B-A3B \
      --eval-dataset philbert440/sessionwiki-jev-v2-eval \
      --locked-limit 120 --seeds 42,43,44 --gen-max-tokens 3072 --out /tmp/track2_v2_paired_3seed_eval.json

  # Single-seed candidate eval (~8 min on 1x H200: 153s setup + 322.1s gen)
  PYTHONPATH=. python3 -m projects.sessionwiki_jev.eval_judge_track2 \
      --model philbert440/SessionWiki-JEV-v2 \
      --eval-dataset philbert440/sessionwiki-jev-v2-eval \
      --locked-limit 120 --seed 42 --gen-max-tokens 3072 --out /tmp/track2_v2_eval_seed42.json
  ```

## License

Evaluation workspaces, scorers, and trace reports (`projects/sessionwiki_jev/`) are released under **Apache-2.0** (the upstream `whitecircle/halo` framework uses the **Halo License**: Apache-2.0 + Supplemental Terms, with Competition Terms §6.2(a) covering our 8-file `halo/` patch). For bit-exact score reproducibility against the reported benchmarks, eval inputs in `sessionwiki-jev-v2-eval` remain unchanged at revision `634be94b`. Prompts in `realworld_mem_eval_120.jsonl` (`14` active projects; `SQLite` configured with `0` sampled workspaces) embed public OSS documentation excerpts from **12 verified permissive / `CC-BY-4.0` doc repos** (`MIT` [`7` active projects: `Hatch`, `Litestar`, `Nuxt`, `Svelte`, `Traefik`, `Vitest`, `Zig`], `Apache-2.0` / dual `MIT OR Apache-2.0` [`3` active projects: `Actix`, `Playwright`, `uv`], and `CC-BY-4.0` docs [`2` active projects: `Drizzle` via `drizzle-orm-docs`, `CockroachDB` via `cockroachdb/docs`, where the core engine uses source-available `CockroachDB Software License` and `crawl_v2_oss.py` carried a legacy `Apache-2.0` tag]), plus **2 `Apache-2.0` software projects whose docs-site repositories currently have no explicit content `LICENSE` file** (`Caddy` via `caddyserver/website` with no `LICENSE` file; `Prisma` via `prisma/web`, which removed its `Apache-2.0` `LICENSE` in `6ebe4811` on `2026-02-12` while our crawl used v7 pages — explicitly disclosed here and in `THIRD_PARTY_INVENTORY.md` for pre-publish sign-off). Held-out `oss_grounded_eval_40.jsonl` uses `4/4` verified permissive / `CC-BY-4.0` sources: `MIT` (`DuckDB`, `Polars`), `Apache-2.0` (`vLLM`), and `CC-BY-4.0` (`OpenTelemetry` docs). See `projects/sessionwiki_jev/THIRD_PARTY_INVENTORY.md` for full license/revision provenance.

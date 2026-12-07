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

Clean-room held-out evaluation benchmarks, redacted model traces, paired 3-seed comparison JSON, and audit reports for **`philbert440/SessionWiki-JEV-v2`**.

## Evaluation Splits & Files

| File | Description | Scope |
|---|---|---|
| `locked_eval_300.jsonl` | Clean-room synthetic multi-session evaluation workspaces (`120` used in Frozen Suite B: `480` tasks) | Synthetic workspaces across 4 modes |
| `oss_grounded_eval_40.jsonl` | Firecrawl/Nebius OSS-grounded evaluation workspaces (`DuckDB`, `OpenTelemetry`, `Polars`, `vLLM`; `160` tasks) | Held-out OSS repos (`4` projects) |
| `realworld_mem_eval_120.jsonl` | Held-out `8k`/`16k`/`32k` long-context multi-session OSS workspaces (`Actix`, `Caddy`, `CockroachDB`, `Drizzle`, `Hatch`, `Litestar`, `Nuxt`, `Playwright`, `Prisma`, `Svelte`, `Traefik`, `Vitest`, `Zig`, `uv`) | `30` workspaces (`10` per tier) x `4` modes = `120` tasks |
| `track2_v2_paired_3seed_eval.json` | Single-job paired 3-seed (`42, 43, 44`, `gen_max_tokens=3072`) H200 vLLM comparison: `Qwen/Qwen4-35B-A3B` vs `philbert440/SessionWiki-JEV-v2` | Ground-truth paired eval (`3704.07s`) |
| `track2_v2_judge_repro_seed42.json` | Candidate seed-42 slice from paired H200 vLLM verification | Single-seed Hub repro reference |
| `track2_v2_train_repro_smoke.json` | Clean Hub-only 2-step H200 training reproduction smoke summary (`reproduce_s25_v2_train.py`) | Training reproducibility proof |
| `track2_v2_eval_traces_redacted.jsonl` & `s25_v2_realworld_eval_traces_redacted.jsonl` | Redacted Suite B (`n=640`) & Realworld (`n=120`) completions | Synthetic canaries scrubbed |
| `*.json` reports | Full JSON reports for Suite A (`n=600`), historical H200 full eval, `gold-v1.1`, Realworld-120, `MMLU-Pro` (`200` business prefix), White Circle `760`-trace live audit (`0.9789`, `gate_passed=false`), OpenRouter 3-family judge (`n=120`), and `s25_v3` ablation comparison | Ground-truth artifacts |

## Evaluation Protocol & Disjointness

- **Zero overlap with training:** `45` training OSS projects vs `15` held-out evaluation OSS projects (`oss_v2_crawl_manifest.json`: `overlap_count = 0`, `denylist_hits = 0`), plus `0` exact/MinHash-LSH overlap across all Suite B, Realworld-120, Suite A, GSM8K, IFEval, and MMLU-Pro holdouts.
- **Reproduce directly from HF Hub:**
  ```bash
  # Single-seed candidate eval (~7 min on 1x H200 in vllm-0.32.0)
  PYTHONPATH=. python3 -m projects.sessionwiki_jev.eval_judge_track2 \
      --model philbert440/SessionWiki-JEV-v2 \
      --eval-dataset philbert440/sessionwiki-jev-v2-eval \
      --locked-limit 120 --seed 42 --out /tmp/track2_v2_eval_seed42.json

  # Full paired 3-seed comparison against base (~62 min on 1x H200)
  PYTHONPATH=. python3 -m projects.sessionwiki_jev.eval_judge_track2 \
      --model philbert440/SessionWiki-JEV-v2 \
      --compare-model Qwen/Qwen4-35B-A3B \
      --eval-dataset philbert440/sessionwiki-jev-v2-eval \
      --locked-limit 120 --seeds 42,43,44 --gen-max-tokens 3072 --out /tmp/track2_v2_paired_3seed_eval.json
  ```

## License

Evaluation workspaces, scorers, and trace reports are released under **Apache-2.0**, grounding on permissive open-source project documentation and clean-room synthetic multi-session trajectories.

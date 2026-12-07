# Third-Party Dependencies, Revisions, and Documentation Inventory (`SessionWiki-JEV v2`)

Complete inventory of external models, frameworks, replay/benchmark datasets, and crawled public documentation sources used by `philbert440/SessionWiki-JEV-v2` (Competition Terms §4.2).

## 1. Models, Framework, Replay Datasets, and General Benchmarks

| Resource | Exact Revision (`SHA`) | Split / Subset | Verified License | Category | Usage Role |
|---|---|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` | `849378c8db0d4537b7c6731738147378729d8920` | Full model (`bf16`) | `Apache-2.0` | Permissive | Base model & paired eval baseline |
| `autotrust/JEV-35B` | `a5d0d580bb9324f0f4c07dcba5c5ca91e813e7c9` | Full model | `Apache-2.0` | Permissive | Upstream JEV27 264-slot schema reference & Suite A ref |
| `philbert440/SessionWiki-JEV` | `efd4a84cb9331500bdc56f24491fa6739ba5658e` | Full model | `Apache-2.0` | Permissive | Own Track 2 v1 SFT base checkpoint (for lineage reconstruction) |
| `whitecircle/halo` | `2edfc96f20515d17341b90bbee25ac3186076df2` | `competition` branch | `Halo License` (`Apache-2.0` + Supplemental Terms) | Permissive + TaaS Terms | Upstream Halo post-training framework (`+197/-20` 8-file patch covered by Terms §6.2(a)) |
| `openai/gsm8k` | `740312add88f781978c0658806c59bc2815b9866` | `main/train` (replay) & `main/test[:200]` | `MIT` | Permissive | 10% Stage 2.5 general replay & Suite C math eval |
| `nvidia/HelpSteer2` | `990b2711a36180dd19d9c94b8627844866f8982a` | `train` (replay subsample) | `CC-BY-4.0` | Permissive (Attribution) | 10% Stage 2.5 general replay (`470` total replay mix) |
| `HuggingFaceH4/ultrachat_200k` | `8049631c405ae6576f93f445c6b8166f76f5505a` | `train_sft` (replay subsample) | `MIT` | Permissive | 10% Stage 2.5 general replay |
| `cais/mmlu` | `c30699e8356da336a370243923dbaf21066bb9fe` | `auxiliary_train` (`415` `mmlu_aux_onpolicy` rows in `onpolicy_general_replay.jsonl`) | `MIT` | Permissive | Rejected Stage 2.5 `s25_v3` ablation on-policy general replay only (not used in promoted `s25_v2_unified`) |
| `google/IFEval` | `966cd89545d6b6acfd7638bc708b98261ca58e84` | `train[:200]` | `Apache-2.0` | Permissive | Suite C instruction-following check |
| `TIGER-Lab/MMLU-Pro` | `b189ec765aa7ed75c8acfea42df31fdae71f97be` | `test[:200]` (`business`-only prefix) | `MIT` | Permissive | Suite C knowledge check (scope disclosed as `business`-only slice) |

## 2. Non-Permissive / Source-Available & License-Hygiene Clarification

Prior draft prose grouped crawled OSS sources under "permissive" and copied initial `crawl_v2_oss.py` metadata tags (`Apache-2.0`) verbatim, and also mislabeled `whitecircle/halo` (`Halo License`, `Apache-2.0` modified by Supplemental Terms — TaaS revenue threshold, with Terms §6.2(a) covering our 8-file `halo/` patch). Exact software/documentation audit across all projects establishes:
- **`OpenTofu`:** `MPL-2.0` software (**Weak Copyleft**, not permissive) / `Apache-2.0` docs (`opentofu/opentofu.org`; legacy `crawl_v2_oss.py` tag was `MPL-2.0`).
- **`Grafana`:** `AGPL-3.0` core software & `AGPL-3.0` / `CC-BY-SA-4.0` docs (**Copyleft / ShareAlike**, not permissive; legacy `crawl_v2_oss.py` metadata tag corrected, and all Grafana `doc_excerpt`/`oss_doc_read` prompt passages replaced with label-masked placeholders in the recreated training dataset).
- **`Redpanda`:** Current core software uses the **`Redpanda Community Edition License`** (**Source-Available**; historically `BSL-1.1` converting to `Apache-2.0` after 4 years — **not** an OSI permissive license), and crawled documentation pages **reserve rights** (legacy `crawl_v2_oss.py` `Apache-2.0` tag corrected, and all Redpanda `doc_excerpt`/`oss_doc_read` prompt passages replaced with label-masked placeholders in the recreated training dataset).
- **`ClickHouse`:** `Apache-2.0` core software / **`CC-BY-NC-SA-4.0`** (`ClickHouse/clickhouse-docs`, **Non-Commercial ShareAlike**, not permissive; all ClickHouse `doc_excerpt`/`oss_doc_read` prompt passages replaced with label-masked placeholders in the recreated training dataset).
- **`Valkey`:** `BSD-3-Clause` core software / **`CC-BY-SA-4.0`** (`valkey-io/valkey-doc`, **ShareAlike**; all Valkey `doc_excerpt`/`oss_doc_read` prompt passages replaced with label-masked placeholders in the recreated training dataset).
- **`CockroachDB`:** `CockroachDB Software License` (**Source-Available** core software; `CC-BY-4.0` documentation); legacy `crawl_v2_oss.py` metadata tag stored `Apache-2.0`.
- **Prompt Excerpt Policy & Recreated `philbert440/sessionwiki-jev-v2-train`:** No upstream software binaries/source code were ever used. In the recreated `philbert440/sessionwiki-jev-v2-train` repo (purging prior SHAs `95ee843f`, `20a18423`), `oss_docs_train_v2.jsonl` stores **metadata-only provenance records** across `216` rows (`markdown` stripped), while prompts in `sft_v2_rows.jsonl`, GRPO splits, and `baked_s25_v2_compat_16k` embed `doc_excerpt`/`oss_doc_read` passages from the remaining **39 permissive / CC-BY-4.0 OSS documentation sources** under their respective licenses, and replace all verbatim passages from the 4 restricted/NC/SA sources (`Redpanda`, `ClickHouse`, `Grafana`, `Valkey`) with same-length label-masked (`labels == -100`) placeholders across `24/547` train bins (`96` spans, `129,664` tokens) + `2/11` val bins (`8` spans, `10,114` tokens; `0` supervised label tokens changed).

## 3. Complete Crawled & Cached OSS Documentation Project Inventory

| Project | Split | Count | URL Prefix / Sample Domain | Verified License (`tag` if different) | License Category |
|---|---|---:|---|---|---|
| `Airflow` | `train` (`oss_docs_train_v2`) | 5 docs | `https://airflow.apache.org/docs/` | Apache-2.0 | Permissive |
| `Apache Arrow` | `train` (`oss_docs_train_v2`) | 5 docs | `https://arrow.apache.org/docs/format/Columnar.html` | Apache-2.0 | Permissive |
| `ArgoCD` | `train` (`oss_docs_train_v2`) | 5 docs | `https://argo-cd.readthedocs.io/` | Apache-2.0 | Permissive |
| `Astro` | `train` (`oss_docs_train_v2`) | 5 docs | `https://docs.astro.build/` | MIT | Permissive |
| `Axum` | `train` (`oss_docs_train_v2`) | 5 docs | `https://docs.rs/axum/` | MIT | Permissive |
| `Bun` | `train` (`oss_docs_train_v2`) | 5 docs | `https://bun.sh/docs/` | MIT | Permissive |
| `Cargo` | `train` (`oss_docs_train_v2`) | 5 docs | `https://doc.rust-lang.org/cargo/` | MIT OR Apache-2.0 (rust-lang/cargo) | Permissive |
| `Celery` | `train` (`oss_docs_train_v2`) | 5 docs | `https://docs.celeryq.dev/` | BSD-3-Clause | Permissive |
| `ClickHouse` | `train` (`oss_docs_train_v2`) | 5 docs | `https://clickhouse.com/docs/` | Apache-2.0 (software) / CC-BY-NC-SA-4.0 (ClickHouse/clickhouse-docs) | Non-Commercial ShareAlike (docs; excerpts redacted in released train dataset) |
| `Delta Lake` | `train` (`oss_docs_train_v2`) | 5 docs | `https://docs.delta.io/` | Apache-2.0 | Permissive |
| `Deno` | `train` (`oss_docs_train_v2`) | 5 docs | `https://docs.deno.com/` | MIT | Permissive |
| `Envoy` | `train` (`oss_docs_train_v2`) | 5 docs | `https://www.envoyproxy.io/docs/` | Apache-2.0 | Permissive |
| `FastAPI` | `train` (`oss_docs_train_v2`) | 6 docs | `https://fastapi.tiangolo.com/reference/dependencies` | MIT | Permissive |
| `Go` | `train` (`oss_docs_train_v2`) | 5 docs | `https://go.dev/doc/` | BSD-3-Clause | Permissive |
| `Grafana` | `train` (`oss_docs_train_v2`) | 5 docs | `https://grafana.com/docs/grafana/` | AGPL-3.0 (software) / AGPL-3.0 & CC-BY-SA-4.0 (docs) | Copyleft / ShareAlike (excerpts redacted in released train dataset) |
| `Helm` | `train` (`oss_docs_train_v2`) | 5 docs | `https://helm.sh/docs/` | Apache-2.0 (software) / MIT (helm/helm-www docs) | Permissive |
| `Iceberg` | `train` (`oss_docs_train_v2`) | 5 docs | `https://iceberg.apache.org/docs/` | Apache-2.0 | Permissive |
| `Kubernetes` | `train` (`oss_docs_train_v2`) | 5 docs | `https://kubernetes.io/docs/concepts` | Apache-2.0 (software) / CC-BY-4.0 (kubernetes/website docs) | Permissive / CC-BY-4.0 (docs) |
| `Milvus` | `train` (`oss_docs_train_v2`) | 5 docs | `https://milvus.io/docs/` | Apache-2.0 | Permissive |
| `NATS` | `train` (`oss_docs_train_v2`) | 5 docs | `https://docs.nats.io/` | Apache-2.0 | Permissive |
| `Next.js` | `train` (`oss_docs_train_v2`) | 5 docs | `https://nextjs.org/docs/` | MIT | Permissive |
| `OpenTofu` | `train` (`oss_docs_train_v2`) | 5 docs | `https://opentofu.org/docs/` | MPL-2.0 (software) / Apache-2.0 (opentofu/opentofu.org docs) | Weak Copyleft (software) / Permissive (docs) |
| `PEFT` | `train` (`oss_docs_train_v2`) | 0 docs kept in v2 crawl | `https://huggingface.co/docs/peft/` | Apache-2.0 | Permissive |
| `PostgreSQL` | `train` (`oss_docs_train_v2`) | 5 docs | `https://www.postgresql.org/docs/` | PostgreSQL | Permissive |
| `Prefect` | `train` (`oss_docs_train_v2`) | 5 docs | `https://docs.prefect.io/` | Apache-2.0 | Permissive |
| `Prometheus` | `train` (`oss_docs_train_v2`) | 5 docs | `https://prometheus.io/docs/alerting/latest/configuration` | Apache-2.0 | Permissive |
| `Pulumi` | `train` (`oss_docs_train_v2`) | 5 docs | `https://www.pulumi.com/docs/` | Apache-2.0 | Permissive |
| `Pydantic` | `train` (`oss_docs_train_v2`) | 5 docs | `https://docs.pydantic.dev/2.9/concepts/validators` | MIT | Permissive |
| `Pytest` | `train` (`oss_docs_train_v2`) | 5 docs | `https://docs.pytest.org/en/stable/how-to/parametrize.html` | MIT | Permissive |
| `Qdrant` | `train` (`oss_docs_train_v2`) | 5 docs | `https://qdrant.tech/documentation/` | Apache-2.0 | Permissive |
| `Ray` | `train` (`oss_docs_train_v2`) | 5 docs | `https://docs.ray.io/en/latest/ray-core/walkthrough.html` | Apache-2.0 | Permissive |
| `Redpanda` | `train` (`oss_docs_train_v2`) | 5 docs | `https://docs.redpanda.com/` | Redpanda Community Edition License (current core; historically BSL-1.1); docs all rights reserved | Source-Available / Reserved-Rights docs (excerpts redacted in released train dataset) |
| `Ruff` | `train` (`oss_docs_train_v2`) | 5 docs | `https://docs.astral.sh/ruff/linter` | MIT | Permissive |
| `SQLAlchemy` | `train` (`oss_docs_train_v2`) | 5 docs | `http://docs.sqlalchemy.org/en/latest/orm/extensions/asyncio.html` | MIT | Permissive |
| `Spark` | `train` (`oss_docs_train_v2`) | 5 docs | `https://spark.apache.org/docs/` | Apache-2.0 | Permissive |
| `TRL` | `train` (`oss_docs_train_v2`) | 5 docs | `https://huggingface.co/docs/trl/vllm_integration` | Apache-2.0 | Permissive |
| `Temporal` | `train` (`oss_docs_train_v2`) | 5 docs | `https://docs.temporal.io/` | MIT | Permissive |
| `Tokio` | `train` (`oss_docs_train_v2`) | 5 docs | `https://tokio.rs/tokio/` | MIT | Permissive |
| `Transformers` | `train` (`oss_docs_train_v2`) | 5 docs | `https://huggingface.co/docs/transformers/chat_templating_multimodal` | Apache-2.0 | Permissive |
| `TypeScript` | `train` (`oss_docs_train_v2`) | 5 docs | `https://www.typescriptlang.org/docs/handbook/2/objects.html` | Apache-2.0 (software) / CC-BY-4.0 (microsoft/TypeScript-Website docs) | Permissive / CC-BY-4.0 (docs) |
| `Valkey` | `train` (`oss_docs_train_v2`) | 5 docs | `https://valkey.io/` | BSD-3-Clause (software) / CC-BY-SA-4.0 (valkey-io/valkey-doc) | ShareAlike docs (excerpts redacted in released train dataset) |
| `Vite` | `train` (`oss_docs_train_v2`) | 5 docs | `https://vite.dev/` | MIT | Permissive |
| `dbt` | `train` (`oss_docs_train_v2`) | 5 docs | `https://docs.getdbt.com/` | Apache-2.0 | Permissive |
| `gRPC` | `train` (`oss_docs_train_v2`) | 5 docs | `https://grpc.io/docs/` | Apache-2.0 (software) / CC-BY-4.0 (grpc/grpc.io docs) | Permissive / CC-BY-4.0 (docs) |
| `llama.cpp` | `train` (`oss_docs_train_v2`) | 0 docs kept in v2 crawl | `https://github.com/ggml-org/llama.cpp/` | MIT | Permissive |
| `DuckDB` | `eval` (`oss_grounded_eval_40`) | 10 workspaces | `https://duckdb.org/docs/2.0/guides/file_formats/parquet_import.html` | MIT | Permissive |
| `OpenTelemetry` | `eval` (`oss_grounded_eval_40`) | 10 workspaces | `https://opentelemetry.io/docs/concepts/components` | Apache-2.0 (software) / CC-BY-4.0 (open-telemetry/opentelemetry.io) | Permissive (Attribution) |
| `Polars` | `eval` (`oss_grounded_eval_40`) | 10 workspaces | `https://docs.pola.rs/user-guide/lazy/execution` | MIT | Permissive |
| `vLLM` | `eval` (`oss_grounded_eval_40`) | 10 workspaces | `https://docs.vllm.ai/en/v0.10.1.1/examples/offline_inference/audio_language.html` | Apache-2.0 | Permissive |
| `Actix` | `eval` (`realworld_mem_eval_120`) | 3 workspaces (12 prompts) | `https://actix.rs/docs/` | MIT OR Apache-2.0 (software) / Apache-2.0 (actix/actix-website) | Permissive |
| `Caddy` | `eval` (`realworld_mem_eval_120`) | 2 workspaces (8 prompts) | `https://caddyserver.com/docs/` | Apache-2.0 | Permissive |
| `CockroachDB` | `eval` (`realworld_mem_eval_120`) | 3 workspaces (12 prompts) | `https://www.cockroachlabs.com/docs/` | CockroachDB Software License (software) / CC-BY-4.0 (docs) [tag: Apache-2.0] | Source-Available (software; NOT permissive) |
| `Drizzle` | `eval` (`realworld_mem_eval_120`) | 3 workspaces (12 prompts) | `https://orm.drizzle.team/docs/` | Apache-2.0 (software) / CC-BY-4.0 (drizzle-team/drizzle-orm-docs) | Permissive (Attribution) |
| `Hatch` | `eval` (`realworld_mem_eval_120`) | 2 workspaces (8 prompts) | `https://hatch.pypa.io/` | MIT | Permissive |
| `Litestar` | `eval` (`realworld_mem_eval_120`) | 2 workspaces (8 prompts) | `https://docs.litestar.dev/` | MIT | Permissive |
| `Nuxt` | `eval` (`realworld_mem_eval_120`) | 3 workspaces (12 prompts) | `https://nuxt.com/docs/` | MIT | Permissive |
| `Playwright` | `eval` (`realworld_mem_eval_120`) | 2 workspaces (8 prompts) | `https://playwright.dev/docs/` | Apache-2.0 | Permissive |
| `Prisma` | `eval` (`realworld_mem_eval_120`) | 2 workspaces (8 prompts) | `https://www.prisma.io/docs/` | Apache-2.0 | Permissive |
| `SQLite` | `eval` (`realworld_mem_eval_120`) | 0 workspaces in sampled 30 (`crawl_v2_oss` prefix configured) | `https://www.sqlite.org/` | Public-Domain | Public Domain |
| `Svelte` | `eval` (`realworld_mem_eval_120`) | 2 workspaces (8 prompts) | `https://svelte.dev/docs/` | MIT | Permissive |
| `Traefik` | `eval` (`realworld_mem_eval_120`) | 2 workspaces (8 prompts) | `https://doc.traefik.io/traefik/` | MIT | Permissive |
| `Vitest` | `eval` (`realworld_mem_eval_120`) | 1 workspaces (4 prompts) | `https://vitest.dev/` | MIT | Permissive |
| `Zig` | `eval` (`realworld_mem_eval_120`) | 2 workspaces (8 prompts) | `https://ziglang.org/` | MIT | Permissive |
| `uv` | `eval` (`realworld_mem_eval_120`) | 1 workspaces (4 prompts) | `https://docs.astral.sh/uv/` | MIT OR Apache-2.0 | Permissive |

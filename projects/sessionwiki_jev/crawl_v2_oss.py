"""Clean-room expanded permissive OSS documentation crawler (Tavily + Firecrawl) for Track 2 v2.

Builds two strictly disjoint OSS corpora:
1. Train (45 projects): ingests 12 existing train projects from `oss_docs_2026.jsonl` (excluding held-out `oss_40`)
   plus 33 newly discovered/scraped MIT/Apache-2.0/BSD-style engineering doc projects.
2. Eval (15 disjoint `realworld_mem_eval` projects): docs/changelogs/migration guides never present in train or `oss_40`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlparse

import requests

from projects.common import budget_guard

DENYLIST_PROJECTS: frozenset[str] = frozenset({"Polars", "DuckDB", "vLLM", "OpenTelemetry"})
DENYLIST_DOMAINS: tuple[str, ...] = (
    "docs.pola.rs",
    "pola.rs",
    "duckdb.org",
    "docs.vllm.ai",
    "vllm.ai",
    "opentelemetry.io",
)

EXISTING_CACHED_TRAIN_PROJECTS: frozenset[str] = frozenset(
    {
        "FastAPI",
        "Pydantic",
        "Ruff",
        "Pytest",
        "SQLAlchemy",
        "TypeScript",
        "Ray",
        "Transformers",
        "TRL",
        "Prometheus",
        "Kubernetes",
        "Apache Arrow",
    }
)

TRAIN_NEW_PROJECTS: list[dict[str, Any]] = [
    {"project": "Celery", "license": "BSD-3-Clause", "domains": ["docs.celeryq.dev"], "allowed_prefixes": ["https://docs.celeryq.dev/"], "queries": ["site:docs.celeryq.dev userguide configuration migration", "site:docs.celeryq.dev whatsnew release changelog"]},
    {"project": "Valkey", "license": "BSD-3-Clause", "domains": ["valkey.io"], "allowed_prefixes": ["https://valkey.io/"], "queries": ["site:valkey.io topics documentation configuration replication", "site:valkey.io commands blog release notes"]},
    {"project": "PostgreSQL", "license": "PostgreSQL", "domains": ["www.postgresql.org", "postgresql.org"], "allowed_prefixes": ["https://www.postgresql.org/docs/", "https://postgresql.org/docs/"], "queries": ["site:postgresql.org/docs release migration config", "site:postgresql.org/docs logical-replication indexing mvcc"]},
    {"project": "ClickHouse", "license": "Apache-2.0", "domains": ["clickhouse.com"], "allowed_prefixes": ["https://clickhouse.com/docs/"], "queries": ["site:clickhouse.com/docs engines mergetree configuration", "site:clickhouse.com/docs whats-new changelog operations"]},
    {"project": "NATS", "license": "Apache-2.0", "domains": ["docs.nats.io"], "allowed_prefixes": ["https://docs.nats.io/"], "queries": ["site:docs.nats.io nats-concepts jetstream running-a-nats-service", "site:docs.nats.io release_notes configuration security"]},
    {"project": "gRPC", "license": "Apache-2.0", "domains": ["grpc.io"], "allowed_prefixes": ["https://grpc.io/docs/"], "queries": ["site:grpc.io/docs what-is-grpc core-concepts load-balancing", "site:grpc.io/docs guides authentication deadlines retries"]},
    {"project": "Envoy", "license": "Apache-2.0", "domains": ["www.envoyproxy.io", "envoyproxy.io"], "allowed_prefixes": ["https://www.envoyproxy.io/docs/", "https://envoyproxy.io/docs/"], "queries": ["site:envoyproxy.io/docs envoy/latest configuration http", "site:envoyproxy.io/docs envoy/latest start version_history"]},
    {"project": "Grafana", "license": "Apache-2.0", "domains": ["grafana.com"], "allowed_prefixes": ["https://grafana.com/docs/grafana/"], "queries": ["site:grafana.com/docs/grafana/latest setup-grafana alerting", "site:grafana.com/docs/grafana/latest upgrade breaking changes"]},
    {"project": "ArgoCD", "license": "Apache-2.0", "domains": ["argo-cd.readthedocs.io"], "allowed_prefixes": ["https://argo-cd.readthedocs.io/"], "queries": ["site:argo-cd.readthedocs.io user-guide sync-options", "site:argo-cd.readthedocs.io operator-manual upgrading"]},
    {"project": "OpenTofu", "license": "MPL-2.0", "domains": ["opentofu.org"], "allowed_prefixes": ["https://opentofu.org/docs/"], "queries": ["site:opentofu.org/docs language state backend encryption", "site:opentofu.org/docs intro migration whats-new"]},
    {"project": "Pulumi", "license": "Apache-2.0", "domains": ["www.pulumi.com", "pulumi.com"], "allowed_prefixes": ["https://www.pulumi.com/docs/", "https://pulumi.com/docs/"], "queries": ["site:pulumi.com/docs/iac concepts state stack", "site:pulumi.com/docs/iac cli deployments esc"]},
    {"project": "Helm", "license": "Apache-2.0", "domains": ["helm.sh"], "allowed_prefixes": ["https://helm.sh/docs/"], "queries": ["site:helm.sh/docs topics charts hooks", "site:helm.sh/docs helm_upgrade faq"]},
    {"project": "Next.js", "license": "MIT", "domains": ["nextjs.org"], "allowed_prefixes": ["https://nextjs.org/docs/"], "queries": ["site:nextjs.org/docs app api-reference caching", "site:nextjs.org/docs upgrading guides migration"]},
    {"project": "Vite", "license": "MIT", "domains": ["vite.dev", "vitejs.dev"], "allowed_prefixes": ["https://vite.dev/", "https://vitejs.dev/"], "queries": ["site:vite.dev guide build config migration", "site:vite.dev config server-options dep-optimization"]},
    {"project": "Astro", "license": "MIT", "domains": ["docs.astro.build"], "allowed_prefixes": ["https://docs.astro.build/"], "queries": ["site:docs.astro.build en guides routing server-side-rendering", "site:docs.astro.build en guides upgrade-to"]},
    {"project": "Bun", "license": "MIT", "domains": ["bun.sh", "bun.com"], "allowed_prefixes": ["https://bun.sh/docs/", "https://bun.com/docs/"], "queries": ["site:bun.sh/docs runtime bundler test configuration", "site:bun.sh/docs install lockfile sqlite"]},
    {"project": "Deno", "license": "MIT", "domains": ["docs.deno.com"], "allowed_prefixes": ["https://docs.deno.com/"], "queries": ["site:docs.deno.com runtime manual fundamentals", "site:docs.deno.com deploy permissions deno_json"]},
    {"project": "Cargo", "license": "MIT", "domains": ["doc.rust-lang.org"], "allowed_prefixes": ["https://doc.rust-lang.org/cargo/"], "queries": ["site:doc.rust-lang.org/cargo reference manifest features", "site:doc.rust-lang.org/cargo guide workspace resolver"]},
    {"project": "Tokio", "license": "MIT", "domains": ["tokio.rs"], "allowed_prefixes": ["https://tokio.rs/tokio/"], "queries": ["site:tokio.rs/tokio tutorial runtime spawning channels", "site:tokio.rs/tokio topics shutdown bridging"]},
    {"project": "Axum", "license": "MIT", "domains": ["docs.rs"], "allowed_prefixes": ["https://docs.rs/axum/"], "queries": ["site:docs.rs/axum/latest/axum router state middleware", "site:docs.rs/axum/latest/axum extract response error"]},
    {"project": "Go", "license": "BSD-3-Clause", "domains": ["go.dev"], "allowed_prefixes": ["https://go.dev/doc/"], "queries": ["site:go.dev/doc modules managing-dependencies", "site:go.dev/doc go1.23 go1.24 release notes"]},
    {"project": "Temporal", "license": "MIT", "domains": ["docs.temporal.io"], "allowed_prefixes": ["https://docs.temporal.io/"], "queries": ["site:docs.temporal.io workflows activities workers versioning", "site:docs.temporal.io develop python retry-policy"]},
    {"project": "Prefect", "license": "Apache-2.0", "domains": ["docs.prefect.io"], "allowed_prefixes": ["https://docs.prefect.io/"], "queries": ["site:docs.prefect.io v3 develop flows deployments", "site:docs.prefect.io v3 manage work-pools upgrade"]},
    {"project": "Airflow", "license": "Apache-2.0", "domains": ["airflow.apache.org"], "allowed_prefixes": ["https://airflow.apache.org/docs/"], "queries": ["site:airflow.apache.org/docs/apache-airflow/stable core-concepts", "site:airflow.apache.org/docs/apache-airflow/stable release_notes upgrading"]},
    {"project": "dbt", "license": "Apache-2.0", "domains": ["docs.getdbt.com"], "allowed_prefixes": ["https://docs.getdbt.com/"], "queries": ["site:docs.getdbt.com docs/build incremental-models snapshots", "site:docs.getdbt.com docs/dbt-versions release-notes"]},
    {"project": "Redpanda", "license": "Apache-2.0", "domains": ["docs.redpanda.com"], "allowed_prefixes": ["https://docs.redpanda.com/"], "queries": ["site:docs.redpanda.com current/manage tiered-storage", "site:docs.redpanda.com current/upgrade release-notes"]},
    {"project": "Spark", "license": "Apache-2.0", "domains": ["spark.apache.org"], "allowed_prefixes": ["https://spark.apache.org/docs/"], "queries": ["site:spark.apache.org/docs/latest sql-performance-tuning", "site:spark.apache.org/docs/latest structured-streaming migration"]},
    {"project": "Iceberg", "license": "Apache-2.0", "domains": ["iceberg.apache.org"], "allowed_prefixes": ["https://iceberg.apache.org/docs/"], "queries": ["site:iceberg.apache.org/docs/latest evolution branching", "site:iceberg.apache.org/docs/latest maintenance snapshots spec"]},
    {"project": "Delta Lake", "license": "Apache-2.0", "domains": ["docs.delta.io"], "allowed_prefixes": ["https://docs.delta.io/"], "queries": ["site:docs.delta.io/latest table-properties schema-evolution", "site:docs.delta.io/latest delta-utility optimizations"]},
    {"project": "Qdrant", "license": "Apache-2.0", "domains": ["qdrant.tech"], "allowed_prefixes": ["https://qdrant.tech/documentation/"], "queries": ["site:qdrant.tech/documentation concepts collections indexing", "site:qdrant.tech/documentation guides quantization distributed"]},
    {"project": "Milvus", "license": "Apache-2.0", "domains": ["milvus.io"], "allowed_prefixes": ["https://milvus.io/docs/"], "queries": ["site:milvus.io/docs architecture index configuration", "site:milvus.io/docs release_notes upgrade collection"]},
    {"project": "llama.cpp", "license": "MIT", "domains": ["github.com"], "allowed_prefixes": ["https://github.com/ggml-org/llama.cpp/", "https://github.com/ggerganov/llama.cpp/"], "queries": ["site:github.com/ggml-org/llama.cpp docs quantization server", "site:github.com/ggerganov/llama.cpp docs llama-server readme"]},
    {"project": "PEFT", "license": "Apache-2.0", "domains": ["huggingface.co"], "allowed_prefixes": ["https://huggingface.co/docs/peft/"], "queries": ["site:huggingface.co/docs/peft conceptual_guides lora", "site:huggingface.co/docs/peft developer_guides package_reference"]},
]

EVAL_PROJECTS: list[dict[str, Any]] = [
    {"project": "Caddy", "license": "Apache-2.0", "domains": ["caddyserver.com"], "allowed_prefixes": ["https://caddyserver.com/docs/"], "queries": ["site:caddyserver.com/docs caddyfile reverse-proxy", "site:caddyserver.com/docs json config automatic-https"]},
    {"project": "Traefik", "license": "MIT", "domains": ["doc.traefik.io"], "allowed_prefixes": ["https://doc.traefik.io/traefik/"], "queries": ["site:doc.traefik.io/traefik routing routers middlewares", "site:doc.traefik.io/traefik migration v2-to-v3"]},
    {"project": "SQLite", "license": "Public-Domain", "domains": ["www.sqlite.org", "sqlite.org"], "allowed_prefixes": ["https://www.sqlite.org/", "https://sqlite.org/"], "queries": ["site:sqlite.org wal pragma journal_mode", "site:sqlite.org releasenotes changelogfts5"]},
    {"project": "Litestar", "license": "MIT", "domains": ["docs.litestar.dev"], "allowed_prefixes": ["https://docs.litestar.dev/"], "queries": ["site:docs.litestar.dev latest usage routing dependency-injection", "site:docs.litestar.dev latest release-notes migration"]},
    {"project": "uv", "license": "MIT", "domains": ["docs.astral.sh"], "allowed_prefixes": ["https://docs.astral.sh/uv/"], "queries": ["site:docs.astral.sh/uv concepts projects workspaces", "site:docs.astral.sh/uv reference settings resolver"]},
    {"project": "Hatch", "license": "MIT", "domains": ["hatch.pypa.io"], "allowed_prefixes": ["https://hatch.pypa.io/"], "queries": ["site:hatch.pypa.io/latest config environment", "site:hatch.pypa.io/latest build version history"]},
    {"project": "Playwright", "license": "Apache-2.0", "domains": ["playwright.dev"], "allowed_prefixes": ["https://playwright.dev/docs/"], "queries": ["site:playwright.dev/docs test-runners trace-viewer", "site:playwright.dev/docs release-notes network auth"]},
    {"project": "Vitest", "license": "MIT", "domains": ["vitest.dev"], "allowed_prefixes": ["https://vitest.dev/"], "queries": ["site:vitest.dev guide config workspace", "site:vitest.dev guide migration mocking"]},
    {"project": "Svelte", "license": "MIT", "domains": ["svelte.dev"], "allowed_prefixes": ["https://svelte.dev/docs/"], "queries": ["site:svelte.dev/docs/svelte runes state", "site:svelte.dev/docs/svelte v5-migration-guide"]},
    {"project": "Nuxt", "license": "MIT", "domains": ["nuxt.com"], "allowed_prefixes": ["https://nuxt.com/docs/"], "queries": ["site:nuxt.com/docs/getting-started configuration", "site:nuxt.com/docs/guide concepts server"]},
    {"project": "Drizzle", "license": "Apache-2.0", "domains": ["orm.drizzle.team"], "allowed_prefixes": ["https://orm.drizzle.team/docs/"], "queries": ["site:orm.drizzle.team/docs migrations kit schema", "site:orm.drizzle.team/docs transactions queries"]},
    {"project": "Prisma", "license": "Apache-2.0", "domains": ["www.prisma.io", "prisma.io"], "allowed_prefixes": ["https://www.prisma.io/docs/", "https://prisma.io/docs/"], "queries": ["site:prisma.io/docs/orm prisma-migrate client", "site:prisma.io/docs/orm/more/upgrade-guides"]},
    {"project": "Zig", "license": "MIT", "domains": ["ziglang.org"], "allowed_prefixes": ["https://ziglang.org/"], "queries": ["site:ziglang.org/documentation build-system memory", "site:ziglang.org/download release-notes"]},
    {"project": "Actix", "license": "MIT", "domains": ["actix.rs"], "allowed_prefixes": ["https://actix.rs/docs/"], "queries": ["site:actix.rs/docs application extractors", "site:actix.rs/docs server middleware errors"]},
    {"project": "CockroachDB", "license": "Apache-2.0", "domains": ["www.cockroachlabs.com", "cockroachlabs.com"], "allowed_prefixes": ["https://www.cockroachlabs.com/docs/", "https://cockroachlabs.com/docs/"], "queries": ["site:cockroachlabs.com/docs/stable architecture raft", "site:cockroachlabs.com/docs/releases upgrade deprecation"]},
]


def _clean_text(text: str) -> str:
    return text.replace("\u2028", "\n").replace("\u2029", "\n").replace("\r\n", "\n").replace("\r", "\n").strip()


def _truncate_markdown(md: str, max_chars: int = 12000) -> str:
    clean = _clean_text(md)
    if len(clean) <= max_chars:
        return clean
    cut = clean.rfind("\n\n", 0, max_chars)
    if cut < max_chars // 2:
        cut = clean.rfind("\n", 0, max_chars)
    if cut < max_chars // 2:
        cut = max_chars
    return clean[:cut].strip()


def _is_denylisted(url: str, project_name: str = "") -> bool:
    if project_name in DENYLIST_PROJECTS:
        return True
    parsed = urlparse(url.lower())
    host = parsed.netloc
    return any(d == host or host.endswith("." + d) or d in url.lower() for d in DENYLIST_DOMAINS)


def _url_allowed(url: str, prefixes: list[str], project_name: str) -> bool:
    if _is_denylisted(url, project_name):
        return False
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    low = url.lower()
    if any(low.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".gif", ".svg", ".pdf", ".zip", ".xml", ".json", ".woff", ".woff2")):
        return False
    norm = url.replace("http://", "https://", 1)
    return any(norm.startswith(p) for p in prefixes)


def check_split_disjointness() -> dict[str, Any]:
    """Assert 0 overlap among new train projects, cached train projects, eval projects, prefixes, and oss_40 denylist."""
    train_names = EXISTING_CACHED_TRAIN_PROJECTS | {p["project"] for p in TRAIN_NEW_PROJECTS}
    eval_names = {p["project"] for p in EVAL_PROJECTS}
    assert len(train_names) == 45, f"Expected 45 train projects, got {len(train_names)}"
    assert len(eval_names) == 15, f"Expected 15 eval projects, got {len(eval_names)}"
    assert not (train_names & eval_names), f"Project overlap: {train_names & eval_names}"
    assert not (train_names & DENYLIST_PROJECTS), f"Train denylist overlap: {train_names & DENYLIST_PROJECTS}"
    assert not (eval_names & DENYLIST_PROJECTS), f"Eval denylist overlap: {eval_names & DENYLIST_PROJECTS}"

    train_prefixes = [pfx for p in TRAIN_NEW_PROJECTS for pfx in p["allowed_prefixes"]]
    eval_prefixes = [pfx for p in EVAL_PROJECTS for pfx in p["allowed_prefixes"]]
    for tp in train_prefixes:
        for ep in eval_prefixes:
            if tp.startswith(ep) or ep.startswith(tp):
                raise AssertionError(f"Prefix overlap between train ({tp}) and eval ({ep})")
        if any(d in tp for d in DENYLIST_DOMAINS):
            raise AssertionError(f"Train prefix hits denylist: {tp}")
    for ep in eval_prefixes:
        if any(d in ep for d in DENYLIST_DOMAINS):
            raise AssertionError(f"Eval prefix hits denylist: {ep}")
    return {
        "train_project_count": len(train_names),
        "eval_project_count": len(eval_names),
        "overlap_count": 0,
        "denylist_hits": 0,
    }


def _tavily_search(api_key: str, query: str, domains: list[str], max_results: int = 8) -> list[dict[str, Any]]:
    payload = {
        "query": query,
        "search_depth": "basic",
        "max_results": max_results,
        "include_answer": False,
        "include_domains": domains,
    }
    resp = requests.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=25,
    )
    resp.raise_for_status()
    return list(resp.json().get("results", []))


def _firecrawl_scrape(api_key: str, url: str) -> dict[str, Any] | None:
    payload = {"url": url, "formats": ["markdown"], "onlyMainContent": True, "timeout": 30000}
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    for attempt in range(4):
        try:
            resp = requests.post("https://api.firecrawl.dev/v2/scrape", headers=headers, json=payload, timeout=35)
            if resp.status_code == 429:
                ra = resp.headers.get("Retry-After")
                wait_s = max(25.0, float(ra)) if (ra and ra.isdigit()) else (30.0 * (attempt + 1))
                print(f"[firecrawl] 429 on {url[:60]}; sleep {wait_s:.0f}s", flush=True)
                time.sleep(wait_s)
                continue
            if resp.status_code in (500, 502, 503, 504) and attempt < 3:
                time.sleep(3.0 * (attempt + 1))
                continue
            if resp.status_code != 200:
                print(f"[firecrawl] HTTP {resp.status_code} on {url[:60]}", flush=True)
                return None
            data = resp.json().get("data") or {}
            md = _truncate_markdown(str(data.get("markdown") or ""), max_chars=12000)
            if len(md) < 550:
                return None
            meta = data.get("metadata") or {}
            return {
                "markdown": md,
                "title": _clean_text(str(meta.get("title") or "")),
                "source_url": str(meta.get("sourceURL") or url),
            }
        except requests.RequestException:
            if attempt < 3:
                time.sleep(2.5)
                continue
            return None
    return None


def _load_existing_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def run_crawl(
    *,
    cached_docs_jsonl: Path,
    out_train_jsonl: Path,
    out_eval_jsonl: Path,
    url_cache_json: Path,
    manifest_json: Path,
    target_eval_per_project: int = 5,
    target_train_per_project: int = 5,
    max_tavily_searches: int = 200,
    max_firecrawl_scrapes: int = 320,
    min_interval_s: float = 6.5,
) -> dict[str, Any]:
    split_chk = check_split_disjointness()
    budget_guard.assert_provider_allowed("tavily")
    budget_guard.assert_provider_allowed("firecrawl")
    tav_pre = budget_guard.check_tavily_budget()
    fc_pre = budget_guard.check_firecrawl_budget()

    tav_key = budget_guard._get_secret("TAVILY_API_KEY")
    fc_key = budget_guard._get_secret("FIRECRAWL_API_KEY")

    # 1. Seed train docs from cached clean docs (strictly excluding DENYLIST_PROJECTS and EVAL_PROJECTS)
    train_docs: list[dict[str, Any]] = _load_existing_jsonl(out_train_jsonl)
    eval_docs: list[dict[str, Any]] = _load_existing_jsonl(out_eval_jsonl)
    seen_urls: set[str] = {
        str(d["source_url"]).split("#", 1)[0] for d in (train_docs + eval_docs)
    }
    if cached_docs_jsonl.exists():
        for d in _load_existing_jsonl(cached_docs_jsonl):
            pname = str(d.get("project") or "")
            u = str(d.get("source_url") or "").split("#", 1)[0]
            if pname in EXISTING_CACHED_TRAIN_PROJECTS and not _is_denylisted(u, pname) and u not in seen_urls:
                train_docs.append(d)
                seen_urls.add(u)
        _write_jsonl_atomic(out_train_jsonl, train_docs)

    discovered: dict[str, list[dict[str, str]]] = (
        json.loads(url_cache_json.read_text(encoding="utf-8")) if url_cache_json.exists() else {}
    )
    known_disc_urls: set[str] = {
        e["url"] for lst in discovered.values() for e in lst
    }

    tavily_calls = 0

    def _discover_group(specs: list[dict[str, Any]], min_urls: int) -> None:
        nonlocal tavily_calls
        for q_idx in (0, 1):
            for spec in specs:
                if tavily_calls >= max_tavily_searches:
                    return
                pname = spec["project"]
                cur = discovered.get(pname, [])
                if len(cur) >= min_urls or q_idx >= len(spec["queries"]):
                    continue
                tavily_calls += 1
                try:
                    hits = _tavily_search(tav_key, spec["queries"][q_idx], spec["domains"], max_results=10)
                except Exception as exc:
                    print(f"[tavily] error on {pname}: {exc}", flush=True)
                    continue
                for h in hits:
                    u = str(h.get("url") or "").split("#", 1)[0].strip()
                    if not u or u in known_disc_urls:
                        continue
                    if not _url_allowed(u, spec["allowed_prefixes"], pname):
                        continue
                    known_disc_urls.add(u)
                    cur.append({"url": u, "title": _clean_text(str(h.get("title") or ""))})
                discovered[pname] = cur

    # Discover eval projects first, then new train projects
    _discover_group(EVAL_PROJECTS, min_urls=8)
    _discover_group(TRAIN_NEW_PROJECTS, min_urls=8)
    url_cache_json.parent.mkdir(parents=True, exist_ok=True)
    url_cache_json.write_text(json.dumps(discovered, indent=2), encoding="utf-8")

    # 2. Scrape eval first (guaranteed coverage), then train round-robin up to max_firecrawl_scrapes
    attempted = 0
    failed_urls: list[str] = []
    last_req_ts = 0.0
    fetched_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def _scrape_group(specs: list[dict[str, Any]], docs_list: list[dict[str, Any]], out_path: Path, target_n: int, attempt_cap: int) -> None:
        nonlocal attempted, last_req_ts
        counts: dict[str, int] = {s["project"]: 0 for s in specs}
        for d in docs_list:
            if d["project"] in counts:
                counts[d["project"]] += 1
        queues = {
            s["project"]: [e for e in discovered.get(s["project"], []) if e["url"] not in seen_urls]
            for s in specs
        }
        group_attempts = 0
        idx_counter = len(docs_list)
        while attempted < max_firecrawl_scrapes and group_attempts < attempt_cap:
            progressed = False
            for spec in specs:
                pname = spec["project"]
                if counts[pname] >= target_n or not queues[pname]:
                    continue
                if attempted >= max_firecrawl_scrapes or group_attempts >= attempt_cap:
                    break
                entry = queues[pname].pop(0)
                progressed = True
                wait_gap = min_interval_s - (time.monotonic() - last_req_ts)
                if wait_gap > 0:
                    time.sleep(wait_gap)
                last_req_ts = time.monotonic()
                attempted += 1
                group_attempts += 1
                res = _firecrawl_scrape(fc_key, entry["url"])
                if res is None:
                    failed_urls.append(entry["url"])
                    continue
                if _is_denylisted(res["source_url"], pname):
                    continue
                seen_urls.add(entry["url"])
                seen_urls.add(res["source_url"].split("#", 1)[0])
                idx_counter += 1
                md = res["markdown"]
                docs_list.append({
                    "doc_id": f"OSSV2_{pname.upper().replace(' ', '_').replace('.', '_')}_{idx_counter:04d}",
                    "project": pname,
                    "license": spec["license"],
                    "source_url": res["source_url"],
                    "title": res["title"] or entry["title"] or pname,
                    "fetched_at": fetched_at,
                    "sha256": hashlib.sha256(md.encode("utf-8")).hexdigest(),
                    "char_len": len(md),
                    "markdown": md,
                })
                counts[pname] += 1
                if len(docs_list) % 8 == 0:
                    _write_jsonl_atomic(out_path, docs_list)
                    print(f"[crawl_v2] {out_path.name}: {len(docs_list)} docs (attempted={attempted}/{max_firecrawl_scrapes})", flush=True)
            if not progressed:
                break
        _write_jsonl_atomic(out_path, docs_list)

    eval_budget_scrapes = min(max_firecrawl_scrapes, max(85, len(EVAL_PROJECTS) * (target_eval_per_project + 1)))
    _scrape_group(EVAL_PROJECTS, eval_docs, out_eval_jsonl, target_eval_per_project, eval_budget_scrapes)
    rem_scrapes = max(0, max_firecrawl_scrapes - attempted)
    _scrape_group(TRAIN_NEW_PROJECTS, train_docs, out_train_jsonl, target_train_per_project, rem_scrapes)

    # Final overlap & denylist assertion on disk artifacts
    train_projs_final = {d["project"] for d in train_docs}
    eval_projs_final = {d["project"] for d in eval_docs}
    assert not (train_projs_final & eval_projs_final), f"Disk overlap: {train_projs_final & eval_projs_final}"
    assert not ((train_projs_final | eval_projs_final) & DENYLIST_PROJECTS), "Denylist leaked into outputs!"

    tav_post = budget_guard.check_tavily_budget()
    fc_post = budget_guard.check_firecrawl_budget()
    assert tav_post["paygo_usage"] == 0, "Tavily PAYG triggered!"

    manifest = {
        "fetched_at": fetched_at,
        "split_check": split_chk,
        "out_train_jsonl": str(out_train_jsonl),
        "out_eval_jsonl": str(out_eval_jsonl),
        "train_docs_total": len(train_docs),
        "train_projects_covered": len(train_projs_final),
        "eval_docs_total": len(eval_docs),
        "eval_projects_covered": len(eval_projs_final),
        "overlap_count": len(train_projs_final & eval_projs_final),
        "attempted_scrapes": attempted,
        "failed_scrapes": len(failed_urls),
        "tavily_searches_run": tavily_calls,
        "tavily_usage_delta": tav_post["plan_usage"] - tav_pre["plan_usage"],
        "firecrawl_credits_delta": fc_pre["remaining_credits"] - fc_post["remaining_credits"],
        "budget_after": {"tavily": tav_post, "firecrawl": fc_post},
    }
    manifest_json.parent.mkdir(parents=True, exist_ok=True)
    manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_self_test(cached_docs_jsonl: Path) -> dict[str, Any]:
    chk = check_split_disjointness()
    assert _is_denylisted("https://duckdb.org/docs/sql", "Other") is True
    assert _is_denylisted("https://docs.pola.rs/user-guide/", "Polars") is True
    assert _url_allowed("https://docs.vllm.ai/en/latest/", ["https://docs.vllm.ai/"], "vLLM") is False
    assert _url_allowed("https://caddyserver.com/docs/caddyfile", ["https://caddyserver.com/docs/"], "Caddy") is True
    cached = _load_existing_jsonl(cached_docs_jsonl)
    kept_cached = [d for d in cached if d.get("project") in EXISTING_CACHED_TRAIN_PROJECTS and not _is_denylisted(d.get("source_url", ""), d.get("project", ""))]
    return {
        "status": "self_test_passed",
        **chk,
        "cached_train_docs_eligible": len(kept_cached),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Expanded permissive OSS doc crawler for Track 2 v2")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--cached_docs_jsonl", type=Path, default=Path("/home/phil/halo-competition/local_data/oss_grounding/oss_docs_2026.jsonl"))
    parser.add_argument("--out_train_jsonl", type=Path, default=Path("/home/phil/halo-competition/local_data/track2_v2/oss_docs_train_v2.jsonl"))
    parser.add_argument("--out_eval_jsonl", type=Path, default=Path("/home/phil/halo-competition/local_data/track2_v2/oss_docs_eval_v2.jsonl"))
    parser.add_argument("--url_cache_json", type=Path, default=Path("/home/phil/halo-competition/local_data/track2_v2/tavily_urls_v2.json"))
    parser.add_argument("--manifest", type=Path, default=Path("/home/phil/halo-competition/wt-ft-hf/projects/sessionwiki_jev/oss_v2_crawl_manifest.json"))
    parser.add_argument("--target_eval_per_project", type=int, default=5)
    parser.add_argument("--target_train_per_project", type=int, default=5)
    parser.add_argument("--max_tavily_searches", type=int, default=200)
    parser.add_argument("--max_firecrawl_scrapes", type=int, default=320)
    parser.add_argument("--min_interval_s", type=float, default=6.5)
    args = parser.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(args.cached_docs_jsonl), indent=2))
        return

    res = run_crawl(
        cached_docs_jsonl=args.cached_docs_jsonl,
        out_train_jsonl=args.out_train_jsonl,
        out_eval_jsonl=args.out_eval_jsonl,
        url_cache_json=args.url_cache_json,
        manifest_json=args.manifest,
        target_eval_per_project=args.target_eval_per_project,
        target_train_per_project=args.target_train_per_project,
        max_tavily_searches=args.max_tavily_searches,
        max_firecrawl_scrapes=args.max_firecrawl_scrapes,
        min_interval_s=args.min_interval_s,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

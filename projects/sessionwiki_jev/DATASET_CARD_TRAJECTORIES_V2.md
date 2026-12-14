---
license: apache-2.0
language:
  - en
---

# `philbert440/sessionwiki-jev-v2-trajectories`

Complete, scrubbed Track 2 (`ft-hf`) coding-agent, multi-model council, and release-audit trajectories for the **White Circle Halo Competition** submission **`philbert440/rivet-1`** (developed under prototype name `SessionWiki-JEV-v2` / `v3.2`, post-trained on `Qwen/Qwen4-35B-A3B` with Halo 1.3.0).

## Contents (`trajectories.tar.gz` — `33` sessions, `9,903` JSONL records, `7.92 MB`)

Spans the full Dec 3 → Dec 10, 2026 Track 2 development lifecycle with **zero cross-session gaps**:

- **Primary Orchestrator Sessions (3 files):**
  - `trajectories/00_orch_phase1_3a_v1_v2.jsonl`: Phase 1–3a architecture, dataset synthesis, Stage 0/1a/1b/2a/2b SFT + GRPO, and `SessionWiki-JEV` v1/v2 training & eval (Dec 3 → Dec 6).
  - `trajectories/01_orch_phase3b_v2_handoff.jsonl`: Phase 3b handoff, paired 3-seed judge repro, and R1–R6 release hygiene remediation (Dec 6 → Dec 7).
  - `trajectories/02_orch_phase4_rivet1_v3.jsonl`: Phase 4 clean-room two-stage Pure-S1 + consolidation training, Decision Index 0.3 (`45.63`), White Circle 760/760 audit, OpenRouter blind A/B, and standalone BF16 **`philbert440/rivet-1`** release (Dec 6 → Dec 10).
- **Plan Review Subagents (4 files):** `03_sub_plan_review_fable52.jsonl`, `04_sub_plan_review_grok47.jsonl`, `05_sub_plan_review_gpt62sol.jsonl`, `06_sub_plan_review_hy4local.jsonl`.
- **Strategic Competition Plan Subagents (3 files):** `07_sub_strategic_plan_grok47.jsonl`, `08_sub_strategic_plan_opus55.jsonl`, `09_sub_strategic_plan_gpt62sol.jsonl`.
- **Multi-Model Council R1 + R2 Sessions (4 files):** `10_council_r1r2_fable52.jsonl`, `11_council_r1r2_grok47.jsonl`, `12_council_r1r2_neon.jsonl`, `13_council_r1r2_gpt62astra.jsonl`.
- **Independent Release Audit Rounds R1–R6b (19 files):** `14_audit_r1_opus55.jsonl` through `32_audit_r6b_gpt62sol.jsonl` (`claude-opus-5-5`, `gpt-6.2-sol`, `grok-4.7`).

## Scrubbing, Privacy & Verification

- **JSON-leaf scrubbing:** Every string value is scrubbed inside parsed JSON objects before re-serialization (`invalid_json_lines: 0` across all `9,903` records).
- **Excluded off-submission / private material (`3,068` records dropped):** Account setup & billing/credit-claiming threads, 1Password/secret-vault lookups, PostHog/Porkbun/Caddy/website edits, unrelated side models/private homelab runs, Google Colab/GCP VM/proxy experiments, and raw harness/opaque blob fields.
- **Preserved RivetHub Memory query breadcrumbs (`16` tool calls):** Safe Track 2 / Halo query inputs (`memory_search`, `wiki_search`, `memory_get_full`) are kept to show how persistent agent memory informed planning and audits, with **100% of returned memory outputs redacted** to `<RIVETHUB_MEMORY_OUTPUT_REDACTED>`.
- **Content redaction:** Scrubbed API keys/tokens, JWTs, OAuth/promo/billing URLs, SSH public keys, personal names/emails, IPv4/hostnames, local workspace/home/mount/cache paths, environment/project/profile UUIDs, and split-literal audit needles; tar member UID/GID normalized to `0:0`.
- **Post-scrub regex leak check:** `0` violations across all 33 files.
- **TruffleHog (`trufflesecurity/trufflehog:latest` filesystem scan):** `verified: 0`, `unverified: 0`, `findings: 0`.
- **7-pass `rivet-1` full-archive LLM audit (`142/142` chunks, `0` parse failures):** `0` PII/secret flags, `0` off-submission flags, `0` cross-session gaps (`verdict: CLEAN_AND_COMPLETE`).

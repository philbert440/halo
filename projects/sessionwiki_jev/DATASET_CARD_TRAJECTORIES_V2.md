---
license: apache-2.0
language:
  - en
---

# `philbert440/sessionwiki-jev-v2-trajectories`

Track 2 (`ft-hf`) coding-agent and multi-model review trajectories for **`philbert440/SessionWiki-JEV-v2`**.

## Contents (`trajectories.tar.gz`)

- `trajectories/00_orchestrator_track2_v2.jsonl`: Track 2 (`SessionWiki-JEV v2`) orchestrator session log (`1,214` records kept after infra/private-record filtering; `10` additional harness-catalog/budget/metadata records dropped in R5).
- `trajectories/01_claude_opus_r1.jsonl`: Round 1 independent review log by `claude-opus-5-5` (`199` records kept; `115` total infra/harness/private records dropped).
- `trajectories/02_gpt_sol_r1.jsonl`: Round 1 independent review log by `gpt-6.2-sol` (`215` records kept; `42` total harness/developer-prompt/infra records dropped).
- `trajectories/03_grok_r1.jsonl`: Round 1 independent review log by `grok-4.7` (`37` records kept; `2` records dropped).

## Scrubbing & Security Verification

- **Scrubber:** `projects/common/scrub_trajectories.py` (`--drop-infra-records`, private literals kept outside git in an untracked config)
- **Record-level & key-level stripping:** Removed harness dump events (`api-request-blob`, `api-request-shape`, `attachment`, `world_state`, `tools-used`, `data-flow-records`, `session_meta`, `session-owner`), Codex developer-role harness prompts, 1Password/vault lookups, memory/wiki/T3 thread/project/environment catalog dumps, homelab/infra records, scrubber rule dumps, and opaque uninspectable blob fields (`signature` `13` occurrences, `encrypted_content` `15` occurrences).
- **Content redaction:** Scrubbed API key/token prefixes (`sk-`, `hf_`, `ghp_`, `ak[-_]`, `tvly[-_]`, `fc[-_]`, `wc[-_]`), `.env` credential literals, personal & third-party emails (strict public/synthetic allowlist), private IPv4 ranges, absolute/tilde/relative workspace and harness paths, `t3-thread://` URIs, `environmentId`/`projectId` UUIDs, private repo slugs, cache slugs, internal hostnames, and host `ls` owner/group labels; archive member UID/GID headers normalized to `0:0` (`user/user`).
- **Cumulative & latest pass counts (`scrub_report.json`):** R5 pass `{"home_cache_slug_priv": 8, "ls_owner_cols": 566, "t3_thread_uri": 15, "env_or_project_uuid_json": 13, "env_or_project_uuid_kv": 4, "private_repo_slug": 106}`, followed by R6 opaque-blob key stripping (`{"signature": 13, "encrypted_content": 15}`).
- **Post-scrub regex violations:** `0`
- **TruffleHog scan (`trufflesecurity/trufflehog:latest` v`3.100.1` filesystem scan):** `verified_secrets: 0`, `unverified_secrets: 0`, `findings: 0` (archive size `1,172,994` bytes).
- **Clean Hub history:** Deleted and recreated this dataset repository after remediation so no prior archive revision (`f345b58f`) exists in Hub git history.

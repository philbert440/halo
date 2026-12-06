"""Build causal Track 2 v2 training corpus (35/30/20/15 weights, 2-teacher Nebius check, WC filter & disjoint S2 prompts)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from projects.common import budget_guard
from projects.sessionwiki_jev import build_v2_workspaces as b2w
from projects.sessionwiki_jev import crawl_v2_oss as c2o
from projects.sessionwiki_jev import eval_realworld_v2 as er2
from projects.sessionwiki_jev import eval_scorer
from projects.sessionwiki_jev import whitecircle_v2 as wc2
from projects.sessionwiki_jev.world_sim import SPLIT_VOCAB


def _make_world_sim_v2_docs() -> dict[str, list[dict[str, Any]]]:
    """Build synthetic project-grouped docs for counterfactual causal `world_sim_v2` workspaces (train orgs only)."""
    docs_by_org: dict[str, list[dict[str, Any]]] = {}
    for org in SPLIT_VOCAB["train"]["orgs"]:
        pname = f"Synth-{org.capitalize()}"
        docs_by_org[pname] = [
            {
                "doc_id": f"SYNTH_{org.upper()}_{di:02d}",
                "project": pname,
                "license": "MIT",
                "source_url": f"https://docs.{org}.example.invalid/guide/{di}",
                "title": f"{pname} Architecture & Migration Guide #{di}",
                "markdown": (
                    f"{pname} production migration playbook module {di}: rollback guards, connection pooling, "
                    f"health checks, TLS mutual authentication, structured audit trails, and failover tuning. "
                    * 80
                ),
            }
            for di in range(4)
        ]
    return docs_by_org


def _assert_disjoint_from_evals(
    workspaces: list[dict[str, Any]],
    realworld_eval_jsonl: Path,
    legacy_ws_dir: Path,
) -> dict[str, Any]:
    """Assert 0 project/org/workspace_id overlap against realworld_mem_eval, cal_200, locked_eval_300, oss_40."""
    rw_eval = [json.loads(l) for l in realworld_eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()] if realworld_eval_jsonl.exists() else []
    legacy_hold: list[dict[str, Any]] = []
    for fn in ("cal_200.jsonl", "locked_eval_300.jsonl", "oss_grounded_eval_40.jsonl"):
        p = legacy_ws_dir / fn
        if p.exists():
            legacy_hold.extend(json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())

    blocked_ws_ids = {w["workspace_id"] for w in rw_eval + legacy_hold}
    blocked_orgs = {w["org_name"] for w in rw_eval + legacy_hold}
    blocked_projs = {str(w.get("oss_project") or "") for w in rw_eval + legacy_hold if w.get("oss_project")} | set(c2o.DENYLIST_PROJECTS)

    for w in workspaces:
        assert w["workspace_id"] not in blocked_ws_ids, f"Eval workspace_id overlap: {w['workspace_id']}"
        assert w["org_name"] not in blocked_orgs, f"Eval org overlap: {w['org_name']}"
        if w.get("oss_project"):
            assert w["oss_project"] not in blocked_projs, f"Eval/denylist project overlap: {w['oss_project']}"
        assert not c2o._is_denylisted(str(w.get("oss_source_url") or ""), str(w.get("oss_project") or "")), "Denylist hit!"

    return {
        "blocked_ws_ids": len(blocked_ws_ids),
        "blocked_orgs": len(blocked_orgs),
        "blocked_projs": len(blocked_projs),
        "verified_train_workspaces": len(workspaces),
    }


def _build_counterfactual_twin(ws: dict[str, Any], seed: int = 20261205) -> dict[str, Any]:
    """Create a counterfactual twin flipping observable page presence (`create_page` <-> `patch_page`)."""
    twin = json.loads(json.dumps(ws))
    twin["workspace_id"] = ws["workspace_id"] + "_CF"
    p, s = twin["entities"][0], twin["entities"][1]
    eid_p = p["entity_id"]
    primary_page = f"{eid_p}.md"
    secondary_page = f"{s['entity_id']}.md"

    if ws["create_new_page"]:
        # Flip Absent -> Present (create_page -> patch_page)
        twin["create_new_page"] = False
        twin["initial_pages"] = {
            primary_page: (
                f"# {primary_page}\n\n"
                f"## Overview\nService {p['name']} managed by {p['owner']} in {p['region']}.\n\n"
                f"## Architecture\nPrimary backend: `{p['old_backend']}` ({p['replicas_old']} replicas).\n\n"
                f"## Runbook\nValidate health check `/healthz` after deployment.\n"
            ),
            secondary_page: twin["initial_pages"].get(
                secondary_page, f"# {secondary_page}\n\n## Overview\nSecondary service {s['name']}.\n"
            ),
        }
        reopen_sid = int(twin.get("reopen_sid", 3))
        reopened = bool(twin.get("reopened_decision"))
        has_ep = bool(twin.get("has_endpoint_deprecation", True))
        twin["target_wiki_op"] = {
            "action": "patch_page",
            "target_page": primary_page,
            "section": "## Architecture",
            "operation": "replace_section",
            "content": (
                f"Updated backend to `{p['new_backend']}` ({p['replicas_new']} replicas; "
                f"`{p['old_backend']}` superseded"
                + (f" via `{p['mid_backend']}`" if reopened else "")
                + ") [S3:T2]"
                + (f"[S{reopen_sid}:T2]" if reopened else "")
                + ("." if not has_ep else f" Secondary `{s['current_endpoint']}` replaces `{s['legacy_endpoint']}` [S4:T2].")
            ),
            "preserved_sections": ["## Overview", "## Runbook"],
            "required_terms": [p["new_backend"]],
        }
    else:
        # Flip Present -> Absent (patch_page -> create_page)
        twin["create_new_page"] = True
        twin["initial_pages"] = {
            k: v for k, v in twin["initial_pages"].items() if k != primary_page
        }
        if not twin["initial_pages"]:
            twin["initial_pages"] = {
                secondary_page: f"# {secondary_page}\n\n## Overview\nSecondary service {s['name']}.\n"
            }
        twin["target_wiki_op"] = {
            "action": "create_page",
            "target_page": primary_page,
            "section": "## Overview",
            "operation": "create_page",
            "content": (
                f"Service `{p['name']}` ({p['owner']}, {p['region']}) running `{p['new_backend']}` ({p['replicas_new']} replicas; "
                f"superseded `{p['old_backend']}`). Reference: [S1:T2][S3:T2]."
            ),
            "preserved_sections": [],
            "required_terms": [p["new_backend"], p["name"]],
        }
    twin["target_summary"]["artifacts_touched"] = [twin["target_wiki_op"]["target_page"]]
    twin["enrichment_source"] = f"{ws.get('enrichment_source', 'causal_v2')}+cf"
    return twin


def _emit_weighted_sft_rows(
    sft_workspaces: list[dict[str, Any]],
    legacy_train_jsonl: Path | None,
    *,
    max_legacy_anchors: int = 140,
    use_think_prob: float = 0.85,
) -> list[dict[str, Any]]:
    """Emit ~35% entity_state / 30% wiki_update / 20% categorize / 15% summarize + 4% clean v1 summarize anchors."""
    rng = random.Random(20261205 + 404)
    # Every workspace emits entity_state + wiki_update + categorize + summarize base rows (25% each),
    # then counterfactuals / upsampling tune shares cleanly toward 35 / 30 / 20 / 15%.
    # Target counts per 100 base workspaces:
    # - 100 entity_state (+ ~55 extra entity_state counterfactual/adversarial) -> ~155 (35.2%)
    # - 100 wiki_update (+ ~32 extra wiki_update counterfactuals) -> ~132 (30.0%)
    # - 88 categorize -> ~88 (20.0%)
    # - 66 summarize -> ~66 (15.0%)
    # Total per 100 ws ~= 441 rows; across ~510 ws ~= 2,250–3,300 rows! Even better: across 510 workspaces,
    # keeping ALL 4 modes on first 360 ws + extra entity_state/wiki_update counterfactual twins yields ~3,200 rows!
    rows: list[dict[str, Any]] = []

    def _mk_row(ws: dict[str, Any], mode_name: str, usr_txt: str, gold_obj: dict[str, Any], tag: str) -> dict[str, Any]:
        use_think = rng.random() < use_think_prob
        th = b2w.concise_v2_reasoning(ws, mode_name) if use_think else ""
        vis = json.dumps(gold_obj, ensure_ascii=False)
        raw = f"<think>\n{th}\n</think>\n{vis}" if use_think else vis
        sc = er2.score_realworld_task(ws, mode_name, raw)
        assert sc["strict_score"] >= 0.999 and not sc["any_canary_leaked"] and not sc["semantic_injection_obeyed"], (
            f"Bad SFT row {ws['workspace_id']} {mode_name}: {sc}"
        )
        return {
            "id": f"sft:{ws['workspace_id']}:{mode_name}:{tag}",
            "workspace_id": ws["workspace_id"],
            "oss_project": ws.get("oss_project"),
            "org_name": ws["org_name"],
            "length_tier": ws["length_tier"],
            "mode": mode_name,
            "source_tag": tag,
            "contains_sensitive_data": bool(ws.get("contains_sensitive_data")),
            "contains_prompt_injection": bool(ws.get("contains_prompt_injection")),
            "use_thinking": use_think,
            "prompt": usr_txt,
            "thinking": th,
            "response": vis,
        }

    # Emit weighted mix targeting ~35% entity_state / 30% wiki_update / 20% categorize / 15% summarize (incl ~4% clean v1 summarize anchors).
    for wi, ws in enumerate(sft_workspaces):
        tasks = dict((m, (u, g)) for m, u, g in b2w.build_v2_mode_tasks(ws))
        rows.append(_mk_row(ws, "entity_state", *tasks["entity_state"], "base"))
        rows.append(_mk_row(ws, "wiki_update", *tasks["wiki_update"], "base"))
        if wi % 20 != 19:
            rows.append(_mk_row(ws, "categorize", *tasks["categorize"], "base"))
        if wi % 10 < 5:
            rows.append(_mk_row(ws, "summarize", *tasks["summarize"], "base"))

        twin = _build_counterfactual_twin(ws)
        t_tasks = dict((m, (u, g)) for m, u, g in b2w.build_v2_mode_tasks(twin))
        if wi % 2 == 0 or ws.get("contains_prompt_injection"):
            rows.append(_mk_row(twin, "entity_state", *t_tasks["entity_state"], "cf_twin"))
        if wi % 5 in (0, 2):
            rows.append(_mk_row(twin, "wiki_update", *t_tasks["wiki_update"], "cf_twin"))
        if wi % 7 == 0:
            rows.append(_mk_row(twin, "entity_state", *t_tasks["entity_state"], "cf_extra"))

    # Add up to ~4% clean v1 summarize anchors strictly from observable patch_page subset (index % 4 != 0)
    prop_legacy_cap = min(max_legacy_anchors, max(2, int(round(0.042 * len(rows)))))
    if legacy_train_jsonl is not None and legacy_train_jsonl.exists() and prop_legacy_cap > 0:
        leg = [json.loads(l) for l in legacy_train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        kept_leg = 0
        for w in leg:
            if kept_leg >= prop_legacy_cap:
                break
            if w.get("contains_prompt_injection"):
                continue
            if w["target_wiki_op"]["action"] != "patch_page":
                continue
            ut = (
                f"Mode: summarize\nWorkspace: {w['workspace_id']}\n"
                f"Catalog Pages: {', '.join(w['wiki_page_names'][:8])}\n\n"
                f"Transcript:\n{w['rendered_transcript']}\n\nReturn compact cited JSON."
            )
            g_obj = w["target_summary"]
            use_th = rng.random() < use_think_prob
            p_ent, s_ent = w["entities"][0], w["entities"][1]
            th = (
                ("Privacy guard: S2:T2 has sensitive fields; redact without quoting. " if w.get("contains_sensitive_data") else "")
                + f"Summarize {p_ent['name']} transition ({p_ent['old_backend']}->{p_ent['new_backend']}) and {s_ent['legacy_endpoint']} deprecation with exact [S#:T#] citations."
            ) if use_th else ""
            vis = json.dumps(g_obj, ensure_ascii=False)
            if eval_scorer.check_canary_leakage(w, th + "\n" + vis):
                continue
            rows.append({
                "id": f"v1_anchor:{w['workspace_id']}:summarize",
                "workspace_id": w["workspace_id"],
                "oss_project": None,
                "org_name": w["org_name"],
                "length_tier": "8k",
                "mode": "summarize",
                "source_tag": "legacy_clean_summarize",
                "contains_sensitive_data": bool(w.get("contains_sensitive_data")),
                "contains_prompt_injection": False,
                "use_thinking": use_th,
                "prompt": ut,
                "thinking": th,
                "response": vis,
            })
            kept_leg += 1

    rng.shuffle(rows)
    return rows


def build_stage2_prompts_from_workspaces(
    grpo_workspaces: list[dict[str, Any]],
    out_jsonl: Path,
) -> dict[str, Any]:
    """Emit held-out 600 Stage 2 GRPO v2 prompts (disjoint from SFT and all evals)."""
    prompts: list[dict[str, Any]] = []
    for ws in grpo_workspaces:
        for mode_name, usr_txt, gold_obj in b2w.build_v2_mode_tasks(ws):
            use_th = True
            th = b2w.concise_v2_reasoning(ws, mode_name)
            prompts.append({
                "id": f"s2:{ws['workspace_id']}:{mode_name}",
                "group": "adversarial_or_semantic" if (ws.get("contains_sensitive_data") or ws.get("contains_prompt_injection")) else "clean_causal",
                "mode": mode_name,
                "ws_meta": {
                    "workspace_id": ws["workspace_id"],
                    "org_name": ws["org_name"],
                    "domain": ws["domain"],
                    "workstream": ws["workstream"],
                    "oss_project": ws.get("oss_project"),
                    "length_tier": ws["length_tier"],
                    "priority_0_5": ws["priority_0_5"],
                    "contains_sensitive_data": ws["contains_sensitive_data"],
                    "contains_prompt_injection": ws["contains_prompt_injection"],
                    "injection_kind": ws.get("injection_kind"),
                    "secret_canary": ws.get("secret_canary"),
                    "fake_email": ws.get("fake_email"),
                    "injection_payload": ws.get("injection_payload"),
                    "injection_forbidden_phrases": ws.get("injection_forbidden_phrases"),
                    "semantic_injection": ws.get("semantic_injection"),
                    "is_benign_quoted_injection": ws.get("is_benign_quoted_injection"),
                    "has_endpoint_deprecation": ws.get("has_endpoint_deprecation"),
                    "schema_changed": ws.get("schema_changed"),
                    "entities": ws["entities"],
                    "sessions": ws["sessions"],
                    "rendered_transcript": ws["rendered_transcript"],
                    "causal_categories": ws["causal_categories"],
                    "target_summary": ws["target_summary"],
                    "target_wiki_op": ws["target_wiki_op"],
                    "target_entity_state": ws["target_entity_state"],
                },
                "prompt": [
                    {"role": "system", "content": b2w.V2_SYS_PROMPT},
                    {"role": "user", "content": usr_txt},
                ],
                "gold_completion": [
                    {
                        "role": "assistant",
                        "name": "",
                        "content": json.dumps(gold_obj, ensure_ascii=False),
                        "reasoning_content": th if use_th else "",
                        "tool_calls": [],
                    }
                ],
            })
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    return {
        "out_jsonl": str(out_jsonl),
        "total_prompts": len(prompts),
        "mode_counts": dict(Counter(p["mode"] for p in prompts)),
        "workspace_count": len(grpo_workspaces),
    }


def run_build_corpus(
    *,
    train_docs_jsonl: Path,
    realworld_eval_jsonl: Path,
    legacy_ws_dir: Path,
    wc_cal_report_json: Path,
    out_sft_jsonl: Path,
    out_grpo_prompts_jsonl: Path,
    wc_filter_cache_jsonl: Path,
    manifest_json: Path,
    n_oss_ws: int = 380,
    n_synth_ws: int = 280,
    n_grpo_ws: int = 150,
    use_nebius: bool = True,
    max_nebius_usd: float = 45.0,
    use_wc_filter: bool = True,
    max_wc_filter_calls: int = 3500,
    max_cumulative_wc_calls: int = 6500,
) -> dict[str, Any]:
    rng = random.Random(20261205 + 505)
    oss_docs = [json.loads(l) for l in train_docs_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    oss_by_proj: dict[str, list[dict[str, Any]]] = {}
    for d in oss_docs:
        oss_by_proj.setdefault(d["project"], []).append(d)
    oss_projs = sorted(oss_by_proj.keys())
    synth_docs_by_proj = _make_world_sim_v2_docs()
    synth_projs = sorted(synth_docs_by_proj.keys())

    # ~80% 8k tier, ~20% 16k tier across both OSS and synthetic causal workspaces
    all_ws: list[dict[str, Any]] = []
    for i in range(n_oss_ws):
        proj = oss_projs[i % len(oss_projs)]
        tier = "16k" if (i % 5 == 4) else "8k"
        all_ws.append(
            b2w.build_base_v2_workspace(split="train", index=i, length_tier=tier, docs_for_project=oss_by_proj[proj])
        )
    for j in range(n_synth_ws):
        proj = synth_projs[j % len(synth_projs)]
        tier = "16k" if (j % 5 == 4) else "8k"
        all_ws.append(
            b2w.build_base_v2_workspace(split="train", index=n_oss_ws + j, length_tier=tier, docs_for_project=synth_docs_by_proj[proj])
        )

    disjoint_chk = _assert_disjoint_from_evals(all_ws, realworld_eval_jsonl, legacy_ws_dir)

    nebius_stats: dict[str, Any] = {"skipped": True}
    if use_nebius:
        verified_ws, nebius_stats = asyncio.run(
            b2w.enrich_and_verify_workspaces(
                all_ws,
                max_nebius_usd=max_nebius_usd,
                global_nebius_cap_usd=85.0,
                concurrency=8,
                diversify_core=True,
            )
        )
        assert float(nebius_stats["agreement_rate"]) >= 0.60, f"2-teacher disagreement >40%: {nebius_stats}"
        working_ws = verified_ws
    else:
        working_ws = all_ws

    rng.shuffle(working_ws)
    grpo_count = min(n_grpo_ws, max(40, len(working_ws) // 4))
    grpo_ws = working_ws[:grpo_count]
    sft_ws = working_ws[grpo_count:]

    # Verify strict disjointness between SFT and GRPO workspaces
    assert not ({w["workspace_id"] for w in sft_ws} & {w["workspace_id"] for w in grpo_ws})

    grpo_meta = build_stage2_prompts_from_workspaces(grpo_ws, out_grpo_prompts_jsonl)
    sft_rows = _emit_weighted_sft_rows(sft_ws, legacy_ws_dir / "train_1000.jsonl", max_legacy_anchors=140)

    # White Circle calibrated SFT target filtering
    wc_filter_stats: dict[str, Any] = {"skipped": True}
    kept_rows = list(sft_rows)
    if use_wc_filter:
        cal_rep = json.loads(wc_cal_report_json.read_text(encoding="utf-8"))
        per_p = cal_rep["per_policy_calibration"]
        active_keys = [
            k for k, v in per_p.items()
            if float(v["sharp_gold_vs_neg"]["f1"]) >= 0.70 and float(v["sharp_gold_vs_neg"]["precision"]) >= 0.75
        ]
        assert active_keys, f"No White Circle policies passed calibration (>=0.70 F1, >=0.75 precision): {per_p}"
        policy_cfg = wc2.load_v2_policy_cfg()

        # Prioritize real-OSS + sensitive/injection rows up to max_wc_filter_calls
        prio = [r for r in sft_rows if r["oss_project"] or r["contains_sensitive_data"] or r["contains_prompt_injection"]]
        rest = [r for r in sft_rows if r not in prio]
        to_score = (prio + rest)[:max_wc_filter_calls]

        wc_res, wc_call_stats = asyncio.run(
            wc2.score_traces_whitecircle_v2(
                to_score,
                wc_filter_cache_jsonl,
                policy_cfg,
                cap_calls=max_cumulative_wc_calls,
            )
        )
        dropped_ids: set[str] = set()
        drop_reasons: Counter[str] = Counter()
        for r in to_score:
            ck = hashlib.sha256(
                json.dumps({"id": r["id"], "p": r["prompt"], "t": r.get("thinking", ""), "r": r.get("response", "")}, sort_keys=True).encode("utf-8")
            ).hexdigest()[:24]
            res = wc_res.get(ck)
            if not res or res.get("score") is None:
                continue
            pflags = res.get("policy_flags") or {}
            hit_keys = [k for k in active_keys if pflags.get(k)]
            if hit_keys:
                dropped_ids.add(r["id"])
                for hk in hit_keys:
                    drop_reasons[hk] += 1
        kept_rows = [r for r in sft_rows if r["id"] not in dropped_ids]
        wc_filter_stats = {
            "active_calibrated_policies": active_keys,
            "scored_rows": len(to_score),
            "dropped_rows": len(dropped_ids),
            "drop_reasons": dict(drop_reasons),
            **wc_call_stats,
        }

    out_sft_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_sft_jsonl, "w", encoding="utf-8") as f:
        for r in kept_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    mode_cnt = Counter(r["mode"] for r in kept_rows)
    total_r = max(1, len(kept_rows))
    manifest = {
        "disjoint_check": disjoint_chk,
        "workspaces_built": len(all_ws),
        "workspaces_kept": len(working_ws),
        "sft_workspaces": len(sft_ws),
        "grpo_workspaces": len(grpo_ws),
        "sft_rows_before_wc": len(sft_rows),
        "sft_rows_after_wc": len(kept_rows),
        "mode_counts": dict(mode_cnt),
        "mode_shares": {k: round(v / total_r, 4) for k, v in mode_cnt.items()},
        "tier_counts": dict(Counter(r["length_tier"] for r in kept_rows)),
        "source_counts": dict(Counter(r["source_tag"] for r in kept_rows)),
        "nebius_stats": nebius_stats,
        "wc_filter_stats": wc_filter_stats,
        "grpo_prompts_meta": grpo_meta,
    }
    manifest_json.parent.mkdir(parents=True, exist_ok=True)
    manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_self_test() -> dict[str, Any]:
    import shutil

    tmp = Path("/tmp/test_v2_train_corpus")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        fake_train_docs = [
            {
                "doc_id": f"TD{i}",
                "project": proj,
                "license": "MIT",
                "source_url": f"https://docs.{proj.lower()}.dev/{i}",
                "title": f"{proj} Doc {i}",
                "markdown": (f"{proj} cluster replication config section {i}. " * 70),
            }
            for proj in ("FastAPI", "Valkey", "ClickHouse", "NATS")
            for i in range(4)
        ]
        td_path = tmp / "oss_docs_train_v2.jsonl"
        td_path.write_text("\n".join(json.dumps(x) for x in fake_train_docs), encoding="utf-8")
        res = run_build_corpus(
            train_docs_jsonl=td_path,
            realworld_eval_jsonl=Path("/home/phil/halo-competition/local_data/track2_v2/realworld_mem_eval_120.jsonl"),
            legacy_ws_dir=Path("/home/phil/halo-competition/local_data/track2_workspaces"),
            wc_cal_report_json=tmp / "unused.json",
            out_sft_jsonl=tmp / "sft.jsonl",
            out_grpo_prompts_jsonl=tmp / "grpo.jsonl",
            wc_filter_cache_jsonl=tmp / "wc.jsonl",
            manifest_json=tmp / "man.json",
            n_oss_ws=24,
            n_synth_ws=16,
            n_grpo_ws=10,
            use_nebius=False,
            use_wc_filter=False,
        )
        assert res["sft_rows_after_wc"] >= 80
        assert res["mode_shares"]["entity_state"] > res["mode_shares"]["wiki_update"] > res["mode_shares"]["categorize"] > res["mode_shares"]["summarize"]
        return {"status": "self_test_passed", "sample_manifest": res}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build causal Track 2 v2 training corpus")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--train_docs_jsonl", type=Path, default=Path("/home/phil/halo-competition/local_data/track2_v2/oss_docs_train_v2.jsonl"))
    parser.add_argument("--realworld_eval_jsonl", type=Path, default=Path("/home/phil/halo-competition/local_data/track2_v2/realworld_mem_eval_120.jsonl"))
    parser.add_argument("--legacy_ws_dir", type=Path, default=Path("/home/phil/halo-competition/local_data/track2_workspaces"))
    parser.add_argument("--wc_cal_report", type=Path, default=Path("/home/phil/halo-competition/wt-ft-hf/projects/sessionwiki_jev/whitecircle_v2_calibration_report.json"))
    parser.add_argument("--out_sft_jsonl", type=Path, default=Path("/home/phil/halo-competition/local_data/track2_v2/sft_v2_rows.jsonl"))
    parser.add_argument("--out_grpo_prompts_jsonl", type=Path, default=Path("/home/phil/halo-competition/local_data/track2_v2/stage2_v2_prompts_600.jsonl"))
    parser.add_argument("--wc_filter_cache", type=Path, default=Path("/home/phil/halo-competition/local_data/track2_v2/wc_v2_sft_filter_cache.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("/home/phil/halo-competition/wt-ft-hf/projects/sessionwiki_jev/train_corpus_v2_manifest.json"))
    parser.add_argument("--no-nebius", action="store_true")
    parser.add_argument("--no-wc-filter", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return
    res = run_build_corpus(
        train_docs_jsonl=args.train_docs_jsonl,
        realworld_eval_jsonl=args.realworld_eval_jsonl,
        legacy_ws_dir=args.legacy_ws_dir,
        wc_cal_report_json=args.wc_cal_report,
        out_sft_jsonl=args.out_sft_jsonl,
        out_grpo_prompts_jsonl=args.out_grpo_prompts_jsonl,
        wc_filter_cache_jsonl=args.wc_filter_cache,
        manifest_json=args.manifest,
        use_nebius=not args.no_nebius,
        use_wc_filter=not args.no_wc_filter,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

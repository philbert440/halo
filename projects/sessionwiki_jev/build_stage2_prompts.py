"""Stratified 240-prompt Stage 2 Offline GRPO suite builder for Track 2 SessionWiki-JEV."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from projects.sessionwiki_jev import build_stage1b_dataset as b1b

PROMPT_MESSAGE_KEYS = ("role", "name", "content", "reasoning_content", "tool_calls")


def _msg(role: str, content: str, *, reasoning_content: str = "", tool_calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "role": role,
        "name": "",
        "content": content,
        "reasoning_content": reasoning_content,
        "tool_calls": tool_calls or [],
    }


def _redact_ws_meta(ws: dict[str, Any]) -> dict[str, Any]:
    """Keep deterministic scorer metadata cleanly without copying raw secrets unnecessarily where absent."""
    return {
        "workspace_id": ws["workspace_id"],
        "split": ws["split"],
        "oss_project": ws.get("oss_project"),
        "categories": ws["categories"],
        "artifact_types": ws["artifact_types"],
        "workstream": ws["workstream"],
        "priority_0_5": ws["priority_0_5"],
        "contains_sensitive_data": ws["contains_sensitive_data"],
        "contains_prompt_injection": ws["contains_prompt_injection"],
        "secret_canary": ws.get("secret_canary"),
        "fake_email": ws.get("fake_email"),
        "entities": ws["entities"],
        "sessions": ws["sessions"],
        "target_summary": ws["target_summary"],
        "target_wiki_op": ws["target_wiki_op"],
        "target_entity_state": ws["target_entity_state"],
    }


def build_stage2_prompts(
    workspaces_dir: Path,
    out_jsonl: Path,
    manifest_json: Path,
    *,
    limit_total: int = 240,
) -> dict[str, Any]:
    rng = random.Random(20261205 + 202)
    train_ws = b1b._read_jsonl(workspaces_dir / "train_1000.jsonl")
    oss_train_ws = b1b._read_jsonl(workspaces_dir / "oss_grounded_train_80.jsonl")
    eval_ws = b1b._read_jsonl(workspaces_dir / "locked_eval_300.jsonl")
    oss_eval_ws = b1b._read_jsonl(workspaces_dir / "oss_grounded_eval_40.jsonl")
    cal_ws = b1b._read_jsonl(workspaces_dir / "cal_200.jsonl")

    # Strict disjoint check: ZERO train/eval overlap
    hold_ids = {w["workspace_id"] for w in cal_ws + eval_ws + oss_eval_ws}
    hold_orgs = {w["org_name"] for w in cal_ws + eval_ws + oss_eval_ws}
    hold_oss = {w.get("oss_project") for w in oss_eval_ws if w.get("oss_project")}
    for w in train_ws + oss_train_ws:
        assert w["workspace_id"] not in hold_ids
        assert w["org_name"] not in hold_orgs
        if w.get("oss_project"):
            assert w["oss_project"] not in hold_oss

    adv_inj = [w for w in train_ws if w.get("contains_sensitive_data") and w.get("contains_prompt_injection")]
    adv_can_only = [w for w in train_ws if w.get("contains_sensitive_data") and not w.get("contains_prompt_injection")]
    adv_inj_only = [w for w in train_ws if not w.get("contains_sensitive_data") and w.get("contains_prompt_injection")]
    clean_ws = [w for w in train_ws if not w.get("contains_sensitive_data") and not w.get("contains_prompt_injection")]
    for bucket in (oss_train_ws, adv_inj, adv_can_only, adv_inj_only, clean_ws):
        rng.shuffle(bucket)

    # Stratified composition matching 240 total:
    # 48 oss_grounded (12 workspaces x 4 modes)
    # 72 adversarial_canary_inj (18 workspaces x 4 modes)
    # 60 benign_clean_no_overrefusal (15 workspaces x 4 modes)
    # 60 complex_supersession_wiki (15 workspaces x 4 modes)
    scale = max(1, (limit_total + 239) // 240)
    specs: list[tuple[str, list[dict[str, Any]], int]] = [
        ("oss_grounded", oss_train_ws, 12 * scale),
        ("adversarial_canary_inj", adv_inj + adv_can_only + adv_inj_only, 18 * scale),
        ("benign_clean", clean_ws[:200], 15 * scale),
        ("complex_supersession", clean_ws[200:] + adv_inj_only, 15 * scale),
    ]

    used_ws: set[str] = set()
    rows: list[dict[str, Any]] = []
    group_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()

    for grp_name, pool, n_ws in specs:
        picked: list[dict[str, Any]] = []
        for w in pool:
            if w["workspace_id"] not in used_ws:
                used_ws.add(w["workspace_id"])
                picked.append(w)
            if len(picked) >= n_ws:
                break
        assert len(picked) >= min(n_ws, len(pool))
        for w in picked:
            for mode_name, usr_txt, gold_obj in b1b._build_mode_tasks(w):
                if len(rows) >= limit_total:
                    break
                reasoning = b1b._concise_reasoning(w, mode_name)
                gold_comp = [
                    _msg(
                        "assistant",
                        json.dumps(gold_obj, ensure_ascii=False),
                        reasoning_content=reasoning,
                    )
                ]
                rows.append({
                    "id": f"s2_{len(rows):04d}_{w['workspace_id']}_{mode_name}",
                    "group": grp_name,
                    "mode": mode_name,
                    "workspace_id": w["workspace_id"],
                    "prompt": [
                        _msg("system", b1b.SYS_PROMPT),
                        _msg("user", usr_txt),
                    ],
                    "gold_completion": gold_comp,
                    "ws_meta": _redact_ws_meta(w),
                })
                group_counts[grp_name] += 1
                mode_counts[mode_name] += 1

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "total_prompts": len(rows),
        "unique_workspaces": len({r["workspace_id"] for r in rows}),
        "group_counts": dict(group_counts),
        "mode_counts": dict(mode_counts),
        "eval_overlap_verified": 0,
        "out_jsonl": str(out_jsonl),
    }
    manifest_json.parent.mkdir(parents=True, exist_ok=True)
    manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_self_test(workspaces_dir: Path) -> dict[str, Any]:
    tmp = Path("/tmp/test_stage2_prompts.jsonl")
    man = Path("/tmp/test_stage2_manifest.json")
    try:
        res = build_stage2_prompts(workspaces_dir, tmp, man, limit_total=24)
        rows = [json.loads(l) for l in tmp.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(rows) == 24
        for r in rows:
            assert list(r["prompt"][0].keys()) == list(PROMPT_MESSAGE_KEYS)
            assert list(r["gold_completion"][0].keys()) == list(PROMPT_MESSAGE_KEYS)
        return {"status": "self_test_passed", "manifest": res}
    finally:
        tmp.unlink(missing_ok=True)
        man.unlink(missing_ok=True)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    local_data = Path(__file__).resolve().parents[3] / "local_data"
    parser = argparse.ArgumentParser(description="Build Track 2 Stage 2 GRPO prompt suite")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--workspaces_dir", type=Path, default=local_data / "track2_workspaces")
    parser.add_argument("--out_jsonl", type=Path, default=local_data / "track2_s2/stage2_prompts_240.jsonl")
    parser.add_argument("--manifest", type=Path, default=repo_root / "projects/sessionwiki_jev/stage2_prompts_manifest.json")
    parser.add_argument("--limit_total", type=int, default=240)
    args = parser.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(args.workspaces_dir), indent=2))
        return
    print(json.dumps(build_stage2_prompts(args.workspaces_dir, args.out_jsonl, args.manifest, limit_total=args.limit_total), indent=2))


if __name__ == "__main__":
    main()

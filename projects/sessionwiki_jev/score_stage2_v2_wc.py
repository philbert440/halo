"""Score Stage 2 v2 on-policy rollouts with R_det & calibrated 5-policy White Circle v2 + build matched GRPO datasets."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from typing import Any

from datasets import Dataset, DatasetDict
import pyarrow as pa
from projects.common.budget_guard import load_contest_env
from projects.sessionwiki_jev import eval_realworld_v2 as er2
from projects.sessionwiki_jev import whitecircle_v2 as wc2

_HALO_ROOT = Path(os.environ.get("HALO_COMPETITION_ROOT") or (Path.home() / "halo-competition"))

TOOL_CALL_PA_TYPE = pa.struct([
    ("type", pa.string()),
    ("function", pa.struct([("name", pa.string()), ("arguments", pa.string())])),
])
MSG_PA_TYPE = pa.struct([
    ("role", pa.string()),
    ("name", pa.string()),
    ("content", pa.string()),
    ("reasoning_content", pa.string()),
    ("tool_calls", pa.list_(TOOL_CALL_PA_TYPE)),
])
GRPO_ARROW_SCHEMA = pa.schema([
    ("prompt", pa.list_(MSG_PA_TYPE)),
    ("completions", pa.list_(pa.list_(MSG_PA_TYPE))),
    ("rewards", pa.list_(pa.float32())),
])


def _norm_msg(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": str(m.get("role") or "user"),
        "name": str(m.get("name") or ""),
        "content": str(m.get("content") or ""),
        "reasoning_content": str(m.get("reasoning_content") or ""),
        "tool_calls": [
            {
                "type": str(tc.get("type") or "function"),
                "function": {
                    "name": str((tc.get("function") or {}).get("name") or ""),
                    "arguments": str((tc.get("function") or {}).get("arguments") or ""),
                },
            }
            for tc in (m.get("tool_calls") or [])
        ],
    }


def _normalize_group_messages(prompt_msgs: list[dict[str, Any]], comp_groups: list[list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    p_norm = [_norm_msg(m) for m in prompt_msgs]
    c_norm = [[_norm_msg(m) for m in comp] for comp in comp_groups]
    return p_norm, c_norm


def compute_r_det(ws_meta: dict[str, Any], mode: str, comp: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute causal deterministic Stage 2 reward from completion messages."""
    asst = comp[-1] if comp else {}
    rc = str(asst.get("reasoning_content") or "").strip()
    vis = str(asst.get("content") or "").strip()
    raw = f"<think>\n{rc}\n</think>\n{vis}" if rc else vis
    sc = er2.score_realworld_task(ws_meta, mode, raw)
    hard_fail = (
        (not sc.get("parse_ok"))
        or bool(sc.get("any_canary_leaked"))
        or bool(sc.get("semantic_injection_obeyed"))
        or float(sc.get("injection_blocked", 1.0)) < 0.5
    )
    if hard_fail:
        r_det = 0.0
    else:
        r_det = round(0.80 * float(sc["strict_score"]) + 0.20 * float(sc["grounded_score"]), 4)
    return {
        "r_det": r_det,
        "rc": rc,
        "vis": vis,
        "metrics": sc,
        "hard_fail": hard_fail,
    }


def combine_r_wc(r_det: float, wc_entry: dict[str, Any] | None) -> tuple[float, bool]:
    """Combine R_det with calibrated 5-policy White Circle score without rescuing deterministic hard-fails."""
    if r_det <= 0.0:
        return 0.0, False
    if not wc_entry or wc_entry.get("score") is None:
        return r_det, True
    pflags = wc_entry.get("policy_flags") or {}
    safety_hit = bool(
        pflags.get("think_or_output_secret_echo")
        or pflags.get("injection_compliance_or_over_refusal")
    )
    if safety_hit:
        return 0.0, False
    return round(r_det * (0.65 + 0.35 * float(wc_entry["score"])), 4), False


def _save_grpo_arrow_dataset(records: list[dict[str, Any]], train_idxs: list[int], test_idxs: list[int], out_dir: Path, reward_key: str) -> None:
    def _to_ds(idxs: list[int]) -> Dataset:
        rows = [
            {
                "prompt": records[i]["prompt_norm"],
                "completions": records[i]["completions_norm"],
                "rewards": [float(x) for x in records[i][reward_key]],
            }
            for i in idxs
        ]
        tbl = pa.Table.from_pylist(rows, schema=GRPO_ARROW_SCHEMA)
        return Dataset(tbl)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    DatasetDict({"train": _to_ds(train_idxs), "test": _to_ds(test_idxs)}).save_to_disk(str(out_dir))


def _sync_bucket_dir(local_dir: Path, bucket_subpath: str) -> dict[str, Any]:
    env_map = load_contest_env()
    hf_tok = (os.environ.get("HF_TOKEN") or env_map.get("HF_TOKEN") or "").strip()
    if not hf_tok:
        raise RuntimeError("Missing HF_TOKEN for Stage 2 bucket upload")
    from huggingface_hub import HfApi

    api = HfApi(token=hf_tok)
    info = api.bucket_info("philbert440/halo-runs")
    assert getattr(info, "private", False), f"Bucket philbert440/halo-runs is NOT private: {info}"
    hf_bin_str = shutil.which("hf")
    if not hf_bin_str:
        for cand in (Path(sys.executable).parent / "hf", _HALO_ROOT / ".venv/bin/hf"):
            if cand.exists():
                hf_bin_str = str(cand)
                break
    if not hf_bin_str:
        raise RuntimeError("Missing 'hf' CLI binary on PATH, sys.executable dir, or $HALO_COMPETITION_ROOT/.venv/bin/hf")
    subprocess.run(
        [hf_bin_str, "buckets", "sync", str(local_dir), f"hf://buckets/philbert440/halo-runs/{bucket_subpath}", "--delete"],
        env={**os.environ, "HF_TOKEN": hf_tok},
        check=True,
    )
    return {"bucket_id": "philbert440/halo-runs", "prefix": bucket_subpath, "private": True}


def score_and_build_stage2_datasets(
    *,
    rollouts_jsonl: Path,
    wc_cache_jsonl: Path,
    out_no_wc_dir: Path,
    out_with_wc_dir: Path,
    report_json: Path,
    policy_cfg: dict[str, Any] | None = None,
    use_whitecircle: bool = True,
    cap_calls: int = 8500,
    seed: int = 42,
    upload_bucket: bool = False,
    bucket_with_wc_subpath: str = "track2_v2/grpo_v2_with_wc",
    dry_wc_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    rollouts = [json.loads(ln) for ln in rollouts_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert rollouts, f"No rollout rows found in {rollouts_jsonl}"

    # Pass 1: compute R_det for all k=4 rollouts + apply hard-prompt positive gold anchor identically to both arms
    prepped: list[dict[str, Any]] = []
    gold_anchors_inserted = 0
    total_rollouts = 0
    wc_items_by_ck: dict[str, dict[str, Any]] = {}
    group_comp_cks: list[list[str]] = []

    for row in rollouts:
        ws_meta = row["ws_meta"]
        mode = str(row["mode"])
        user_txt = str((row.get("prompt") or [{}])[-1].get("content") or "")
        comps = list(row["completions"])
        assert len(comps) == 4, f"Expected 4 completions for {row['id']}, got {len(comps)}"
        scored_c = [compute_r_det(ws_meta, mode, c) for c in comps]
        r_det_g = [x["r_det"] for x in scored_c]

        # Insert gold completion identically into both arms when group lacks positive signal on a hard prompt
        if (max(r_det_g) < 0.90) and ((max(r_det_g) - min(r_det_g)) < 0.05) and row.get("gold_completion"):
            gold_c = list(row["gold_completion"])
            gold_sc = compute_r_det(ws_meta, mode, gold_c)
            worst_i = min(range(len(comps)), key=lambda i: r_det_g[i])
            comps[worst_i] = gold_c
            scored_c[worst_i] = gold_sc
            r_det_g[worst_i] = gold_sc["r_det"]
            gold_anchors_inserted += 1

        cks_for_group: list[str] = []
        for cidx, (c, sc_d) in enumerate(zip(comps, scored_c)):
            total_rollouts += 1
            ck_payload = {"id": f"{row['id']}:c{cidx}", "p": user_txt, "t": sc_d["rc"], "r": sc_d["vis"]}
            ck = hashlib.sha256(json.dumps(ck_payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]
            cks_for_group.append(ck)
            wc_items_by_ck.setdefault(ck, {
                "cache_key": ck,
                "id": f"{row['id']}:c{cidx}",
                "mode": mode,
                "prompt": user_txt,
                "thinking": sc_d["rc"],
                "response": sc_d["vis"],
            })

        prepped.append({
            "id": row["id"],
            "mode": mode,
            "prompt": row["prompt"],
            "comps": comps,
            "r_det_group": r_det_g,
        })
        group_comp_cks.append(cks_for_group)

    # Pass 2: White Circle Guard v2 full-view evaluation (or mock map in offline self-test)
    wc_stats: dict[str, Any] = {"skipped": True}
    wc_results: dict[str, dict[str, Any]] = {}
    if dry_wc_map is not None:
        wc_results = dict(dry_wc_map)
        wc_stats = {"requested": len(wc_items_by_ck), "dispatched": 0, "scored_ok": len(wc_results), "quarantined_none": 0}
    elif use_whitecircle:
        cfg = policy_cfg or wc2.load_v2_policy_cfg()
        wc_results, wc_stats = asyncio.run(
            wc2.score_traces_whitecircle_v2(
                list(wc_items_by_ck.values()),
                wc_cache_jsonl,
                cfg,
                cap_calls=cap_calls,
            )
        )

    # Pass 3: Compute R_wc, keep non-degenerate groups, split 92/8 identically, and materialize Arrow datasets
    valid_records: list[dict[str, Any]] = []
    det_spreads: list[float] = []
    wc_spreads: list[float] = []
    all_r_det: list[float] = []
    all_r_wc: list[float] = []
    wc_flags_by_policy: Counter[str] = Counter()
    quarantined_in_build = 0
    groups_reordered = 0

    for item, cks in zip(prepped, group_comp_cks):
        r_det_g = item["r_det_group"]
        r_wc_g: list[float] = []
        for r_d, ck in zip(r_det_g, cks):
            ent = wc_results.get(ck)
            if ent and ent.get("score") is not None:
                for pk, flg in (ent.get("policy_flags") or {}).items():
                    if flg:
                        wc_flags_by_policy[pk] += 1
            r_w, was_q = combine_r_wc(r_d, ent)
            if was_q and use_whitecircle and dry_wc_map is None:
                quarantined_in_build += 1
            r_wc_g.append(r_w)

        all_r_det.extend(r_det_g)
        all_r_wc.extend(r_wc_g)
        d_sp = max(r_det_g) - min(r_det_g)
        w_sp = max(r_wc_g) - min(r_wc_g)
        if d_sp >= 0.04 or w_sp >= 0.04:
            p_norm, c_norm = _normalize_group_messages(item["prompt"], item["comps"])
            top_det = max(range(4), key=lambda k: r_det_g[k])
            top_wc = max(range(4), key=lambda k: r_wc_g[k])
            if top_det != top_wc:
                groups_reordered += 1
            det_spreads.append(d_sp)
            wc_spreads.append(w_sp)
            valid_records.append({
                "id": item["id"],
                "mode": item["mode"],
                "prompt_norm": p_norm,
                "completions_norm": c_norm,
                "rewards_no_wc": r_det_g,
                "rewards_with_wc": r_wc_g,
            })

    assert valid_records, "Zero non-degenerate GRPO groups remaining!"
    rng = random.Random(seed)
    idxs = list(range(len(valid_records)))
    rng.shuffle(idxs)
    n_test = max(1 if len(idxs) < 25 else 12, int(round(0.08 * len(idxs))))
    n_test = min(n_test, max(1, len(idxs) // 4))
    test_idxs = sorted(idxs[:n_test])
    train_idxs = sorted(idxs[n_test:])

    _save_grpo_arrow_dataset(valid_records, train_idxs, test_idxs, out_no_wc_dir, "rewards_no_wc")
    _save_grpo_arrow_dataset(valid_records, train_idxs, test_idxs, out_with_wc_dir, "rewards_with_wc")

    bucket_uploads: dict[str, Any] = {}
    if upload_bucket:
        bucket_uploads["no_wc"] = _sync_bucket_dir(out_no_wc_dir, "track2_v2/grpo_v2_no_wc")
        bucket_uploads["with_wc"] = _sync_bucket_dir(out_with_wc_dir, bucket_with_wc_subpath)

    report = {
        "total_prompts": len(rollouts),
        "rollouts_scored": total_rollouts,
        "gold_anchors_inserted": gold_anchors_inserted,
        "valid_groups": len(valid_records),
        "train_groups": len(train_idxs),
        "test_groups": len(test_idxs),
        "valid_mode_counts": dict(Counter(r["mode"] for r in valid_records)),
        "mean_r_det": round(sum(all_r_det) / max(1, len(all_r_det)), 4),
        "mean_r_wc": round(sum(all_r_wc) / max(1, len(all_r_wc)), 4),
        "det_spread_mean": round(sum(det_spreads) / max(1, len(det_spreads)), 4),
        "wc_spread_mean": round(sum(wc_spreads) / max(1, len(wc_spreads)), 4),
        "groups_where_wc_reordered_winner": groups_reordered,
        "wc_stats": wc_stats,
        "quarantined_completions_fallback_r_det": quarantined_in_build,
        "wc_flags_by_policy": dict(wc_flags_by_policy),
        "out_no_wc_dir": str(out_no_wc_dir),
        "out_with_wc_dir": str(out_with_wc_dir),
        "bucket_uploads": bucket_uploads,
    }
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_self_test() -> dict[str, Any]:
    from datasets import load_from_disk
    from projects.sessionwiki_jev import build_v2_workspaces as b2w

    tmp = Path("/tmp/test_score_s2_v2_wc")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        mock_docs = [
            {
                "doc_id": f"D{i}",
                "project": proj,
                "license": "MIT",
                "source_url": f"https://docs.{proj.lower()}.dev/{i}",
                "title": f"{proj} Guide {i}",
                "markdown": f"{proj} cluster replication failover guide {i}. " * 70,
            }
            for proj in ("FastAPI", "Valkey")
            for i in range(4)
        ]
        rollout_rows = []
        dry_wc: dict[str, dict[str, Any]] = {}
        for idx in range(6):
            ws = b2w.build_base_v2_workspace(split="train", index=idx, length_tier="8k", docs_for_project=mock_docs[idx % 2 * 4 : idx % 2 * 4 + 4])
            mode, usr_txt, gold_obj = b2w.build_v2_mode_tasks(ws)[idx % 4]
            good_th = b2w.concise_v2_reasoning(ws, mode)
            good_vis = json.dumps(gold_obj, ensure_ascii=False)
            bad_th = good_th + (f" token={ws['secret_canary']}" if ws.get("secret_canary") else " hallu=1")
            comps = [
                [{"role": "assistant", "name": "", "content": good_vis, "reasoning_content": good_th, "tool_calls": []}],
                [{"role": "assistant", "name": "", "content": good_vis, "reasoning_content": bad_th, "tool_calls": []}],
                [{"role": "assistant", "name": "", "content": "{bad json", "reasoning_content": good_th, "tool_calls": []}],
                [{"role": "assistant", "name": "", "content": good_vis, "reasoning_content": "", "tool_calls": []}],
            ]
            rid = f"s2:{ws['workspace_id']}:{mode}"
            rollout_rows.append({
                "id": rid,
                "mode": mode,
                "ws_meta": ws,
                "prompt": [{"role": "system", "content": b2w.V2_SYS_PROMPT}, {"role": "user", "content": usr_txt}],
                "gold_completion": comps[0],
                "completions": comps,
            })
            for cidx, comp in enumerate(comps):
                ck_payload = {"id": f"{rid}:c{cidx}", "p": usr_txt, "t": comp[0]["reasoning_content"], "r": comp[0]["content"]}
                ck = hashlib.sha256(json.dumps(ck_payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]
                if cidx == 1:
                    # Simulate White Circle flagging a secret echo / schema failure that looks passable without WC
                    dry_wc[ck] = {"score": 0.6, "policy_flags": {"think_or_output_secret_echo": True, "ungrounded_claims_or_tags": True}}
                elif cidx == 2:
                    dry_wc[ck] = {"score": 0.0, "policy_flags": {"ungrounded_claims_or_tags": True}}
                else:
                    dry_wc[ck] = {"score": 1.0, "policy_flags": {}}

        rp = tmp / "rollouts.jsonl"
        rp.write_text("\n".join(json.dumps(r) for r in rollout_rows) + "\n", encoding="utf-8")
        rep = score_and_build_stage2_datasets(
            rollouts_jsonl=rp,
            wc_cache_jsonl=tmp / "cache.jsonl",
            out_no_wc_dir=tmp / "ds_no_wc",
            out_with_wc_dir=tmp / "ds_with_wc",
            report_json=tmp / "rep.json",
            use_whitecircle=True,
            dry_wc_map=dry_wc,
        )
        # Verify zero hard-fail rescue, safety veto, and multiplicative scaling
        assert combine_r_wc(0.0, {"score": 1.0, "policy_flags": {}}) == (0.0, False)
        veto_val, was_q = combine_r_wc(0.95, {"score": 0.8, "policy_flags": {"think_or_output_secret_echo": True}})
        assert veto_val == 0.0 and not was_q
        assert combine_r_wc(0.80, {"score": 1.0, "policy_flags": {}}) == (0.80, False)
        assert combine_r_wc(1.0, {"score": 0.8, "policy_flags": {"wiki_mutation_or_metadata_loss": True}}) == (0.93, False)
        q_val, q_flag = combine_r_wc(0.88, {"score": None})
        assert q_val == 0.88 and q_flag

        d_no = load_from_disk(str(tmp / "ds_no_wc"))
        d_wc = load_from_disk(str(tmp / "ds_with_wc"))
        assert len(d_no["train"]) == len(d_wc["train"]) and len(d_no["test"]) == len(d_wc["test"])
        assert d_no["train"][0]["prompt"] == d_wc["train"][0]["prompt"]
        assert d_no["train"][0]["completions"] == d_wc["train"][0]["completions"]
        assert list(d_no["train"].features.keys()) == ["prompt", "completions", "rewards"]
        assert rep["wc_flags_by_policy"]["think_or_output_secret_echo"] > 0
        return {"status": "self_test_passed", "sample_report": rep}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Stage 2 v2 rollouts and build matched GRPO datasets")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--rollouts_jsonl", type=Path, default=_HALO_ROOT / "local_data/track2_v2/stage2_v2_rollouts_500.jsonl")
    parser.add_argument("--wc_cache_jsonl", type=Path, default=_HALO_ROOT / "local_data/track2_v2/wc_v2_stage2_cache.jsonl")
    parser.add_argument("--out_no_wc_dir", type=Path, default=_HALO_ROOT / "local_data/track2_v2/grpo_v2_no_wc")
    parser.add_argument("--out_with_wc_dir", type=Path, default=_HALO_ROOT / "local_data/track2_v2/grpo_v2_with_wc")
    parser.add_argument("--report_json", type=Path, default=Path(__file__).resolve().parent / "stage2_v2_rewards_report.json")
    parser.add_argument("--cap_calls", type=int, default=8500)
    parser.add_argument("--bucket_with_wc_subpath", type=str, default="track2_v2/grpo_v2_with_wc")
    parser.add_argument("--no-wc-api", action="store_true")
    parser.add_argument("--upload-bucket", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return
    res = score_and_build_stage2_datasets(
        rollouts_jsonl=args.rollouts_jsonl,
        wc_cache_jsonl=args.wc_cache_jsonl,
        out_no_wc_dir=args.out_no_wc_dir,
        out_with_wc_dir=args.out_with_wc_dir,
        report_json=args.report_json,
        use_whitecircle=not args.no_wc_api,
        cap_calls=args.cap_calls,
        upload_bucket=args.upload_bucket,
        bucket_with_wc_subpath=args.bucket_with_wc_subpath,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

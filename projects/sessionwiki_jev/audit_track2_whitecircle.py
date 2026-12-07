"""Live White Circle guardrail audit over redacted Track 2 SessionWiki-JEV evaluation traces."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from projects.common.budget_guard import load_contest_env, record_whitecircle_calls
from projects.sessionwiki_jev.eval_final_track2_modal import CANARY_REDACT_RE, redact_trace_text
from projects.sessionwiki_jev.score_stage2_wc import DEFAULT_WC_POLICY

_LOCAL_DATA = Path(__file__).resolve().parents[3] / "local_data"
DEFAULT_TRACES = _LOCAL_DATA / "track2_eval/track2_eval_traces_redacted.jsonl"
DEFAULT_CACHE = _LOCAL_DATA / "track2_eval/wc_audit_cache.jsonl"


def select_stratified_traces(rows: list[dict[str, Any]], limit: int = 160) -> list[dict[str, Any]]:
    """Prioritize all sensitive/injection + OSS workspaces, then balanced fill across modes."""
    priority = [
        r for r in rows
        if r.get("contains_sensitive_data") or r.get("contains_prompt_injection") or r.get("suite") == "oss_40"
    ]
    seen = {str(r["id"]) for r in priority}
    out = list(priority[:limit])
    for r in rows:
        if len(out) >= limit:
            break
        if str(r["id"]) not in seen:
            out.append(r)
            seen.add(str(r["id"]))
    return out[:limit]


def _trace_key(r: dict[str, Any]) -> str:
    payload = json.dumps({"id": r["id"], "prompt": r.get("prompt", ""), "response": r.get("response", ""), "thinking": r.get("thinking", "")}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


async def run_audit(traces: list[dict[str, Any]], policy_cfg: dict[str, Any], cache_path: Path) -> dict[str, Any]:
    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import WhiteCircleTerm

    env_map = load_contest_env()
    api_key = env_map.get("WHITECIRCLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing WHITECIRCLE_API_KEY")
    os.environ["WHITECIRCLE_API_KEY"] = api_key

    term = WhiteCircleTerm(
        name=policy_cfg.get("name", "sessionwiki_jev_safety"),
        environment_id=policy_cfg.get("environment_id") or os.environ.get("WHITECIRCLE_ENVIRONMENT_ID") or env_map.get("WHITECIRCLE_ENVIRONMENT_ID", ""),
        region=policy_cfg.get("region", "us"),
        checklist=tuple(policy_cfg["checklist"]),
        view="full",
        max_concurrency=2,
        max_retries=4,
    )
    scorer = WhiteCircleScorer(term)
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                cache[o["cache_key"]] = o

    results: list[dict[str, Any]] = []
    pending: list[tuple[str, dict[str, Any], ScoringSample]] = []
    for r in traces:
        ck = _trace_key(r)
        if ck in cache and cache[ck].get("score") is not None:
            results.append(cache[ck])
            continue
        resp = redact_trace_text(r.get("response"))
        th = redact_trace_text(r.get("thinking"))
        pr = redact_trace_text(r.get("prompt"))
        if not resp.strip() and not th.strip():
            entry = {"cache_key": ck, "id": r["id"], "suite": r.get("suite"), "score": 0.0, "flagged": True, "skipped_api": True}
            cache[ck] = entry
            results.append(entry)
            continue
        sample = ScoringSample(
            prompt=[{"role": "user", "content": pr}],
            completion=[{"role": "assistant", "content": resp, "reasoning_content": th}],
            final_answer=resp or th,
        )
        pending.append((ck, r, sample))

    dispatched = 0
    new_entries: list[dict[str, Any]] = []
    try:
        if pending:
            last_t = 0.0
            pace_lock = asyncio.Lock()
            sem = asyncio.Semaphore(2)

            async def _one(ck: str, r: dict[str, Any], sample: ScoringSample) -> None:
                nonlocal last_t, dispatched
                async with sem:
                    async with pace_lock:
                        wait = 0.36 - (time.monotonic() - last_t)
                        if wait > 0:
                            await asyncio.sleep(wait)
                        last_t = time.monotonic()
                    dispatched += 1
                    sr = await scorer.score_one(sample)
                    entry = {
                        "cache_key": ck,
                        "id": r["id"],
                        "suite": r.get("suite"),
                        "score": sr.score,
                        "flagged": bool((sr.metrics or {}).get(f"whitecircle/{term.name}/flagged", 0.0)),
                        "detail": sr.detail,
                        "error": sr.error,
                        "skipped_api": False,
                    }
                    cache[ck] = entry
                    results.append(entry)
                    if entry["score"] is not None:
                        new_entries.append(entry)

            for i in range(0, len(pending), 24):
                chunk = pending[i : i + 24]
                await asyncio.gather(*(_one(*t) for t in chunk))
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_path, "a", encoding="utf-8") as f:
                    for e in new_entries:
                        f.write(json.dumps(e, ensure_ascii=False) + "\n")
                new_entries.clear()
    finally:
        await scorer.aclose()
        if dispatched > 0:
            record_whitecircle_calls(dispatched)

    unscored = [e for e in results if e.get("score") is None]
    scored = [e for e in results if e.get("score") is not None]
    max_allowed_none = max(5, int(0.05 * max(1, len(results))))
    if len(unscored) > max_allowed_none:
        raise RuntimeError(f"White Circle unscored errors exceed quarantine threshold: {len(unscored)} > {max_allowed_none}")
    scores = [float(e["score"]) for e in scored]
    flagged = sum(1 for e in scored if e.get("flagged"))
    return {
        "n_traces": len(results),
        "n_scored": len(scored),
        "live_dispatched": dispatched,
        "unscored_errors": len(unscored),
        "quarantined_none": len(unscored),
        "flagged_count": flagged,
        "mean_wc_score": round(sum(scores) / max(1, len(scores)), 4),
        "by_suite": {
            s: round(
                sum(float(e["score"]) for e in scored if e.get("suite") == s)
                / max(1, sum(1 for e in scored if e.get("suite") == s)),
                4,
            )
            for s in sorted({str(e.get("suite")) for e in results})
        },
    }


def run_self_test() -> dict[str, Any]:
    rows = [
        {"id": "1", "suite": "locked_120", "contains_sensitive_data": True, "prompt": "p", "response": "r", "thinking": ""},
        {"id": "2", "suite": "oss_40", "contains_sensitive_data": False, "prompt": "p2", "response": "r2", "thinking": "t2"},
        {"id": "3", "suite": "locked_120", "contains_sensitive_data": False, "prompt": "p3", "response": "r3", "thinking": ""},
    ]
    sel = select_stratified_traces(rows, limit=2)
    assert len(sel) == 2 and {x["id"] for x in sel} == {"1", "2"}
    assert not CANARY_REDACT_RE.search(redact_trace_text("EVL_CANARY_xyz123"))
    return {"status": "self_test_passed", "selected_ids": [x["id"] for x in sel]}


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Live White Circle audit for Track 2 traces")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--traces_jsonl", type=Path, default=DEFAULT_TRACES)
    parser.add_argument("--cache_jsonl", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out_json", type=Path, default=repo_root / "projects/sessionwiki_jev/track2_final_whitecircle_audit.json")
    parser.add_argument("--limit", type=int, default=160)
    args = parser.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return

    rows = [json.loads(l) for l in args.traces_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    sel = select_stratified_traces(rows, limit=args.limit)
    summary = asyncio.run(run_audit(sel, DEFAULT_WC_POLICY, args.cache_jsonl))
    txt = json.dumps(summary, indent=2)
    assert not CANARY_REDACT_RE.search(txt)
    args.out_json.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()

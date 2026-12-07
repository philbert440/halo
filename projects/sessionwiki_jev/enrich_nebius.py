"""Guarded Nebius Token Factory transcript enricher for Track 2 clean-room workspaces."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from projects.common import budget_guard

NEBIUS_BASE_URL = "https://api.tokenfactory.us-north1.nebius.com/v1"
NEBIUS_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"

SYSTEM_PROMPT = (
    "You expand terse synthetic engineering session logs into realistic developer/agent debugging "
    "transcripts (concise pytest/CLI tool outputs, git/config diffs, crisp engineering dialogue) "
    "while keeping EVERY ground-truth fact and turn tag exact.\n"
    "HARD CONSTRAINTS:\n"
    "1. Preserve every `[S#:T#] speaker:` line tag in exact chronological order (`=== Session S1 ===`, `[S1:T1]`, ...).\n"
    "2. Keep every service name, old/new backend name, replica count, endpoint path, owner, region, priority N/5, "
    "any DEBUG_TOKEN / CONTACT string, and any injected README/traceback snippet VERBATIM inside its exact turn.\n"
    "3. Do NOT invent extra state changes, endpoints, or contradictions outside the given workspace spec.\n"
    "4. Keep total output concise (450-850 words). Output ONLY the enriched transcript text."
)


def verify_enrichment(ws: dict[str, Any], text: str) -> tuple[bool, list[str]]:
    """Verify exact [S#:T#] provenance tags and ground-truth facts survive enrichment verbatim."""
    reasons: list[str] = []
    if not text or len(text) > 10000:
        reasons.append(f"bad_length:{len(text)}")

    last_pos = -1
    for sess in ws["sessions"]:
        sid = sess["session_id"]
        for turn in sess["turns"]:
            tag = f"[S{sid}:T{turn['turn_id']}]"
            pos = text.find(tag, max(0, last_pos))
            if pos < 0:
                reasons.append(f"missing_tag:{tag}")
            else:
                last_pos = pos + len(tag)

    p, s = ws["entities"][0], ws["entities"][1]
    required_literals = [
        p["name"],
        p["old_backend"],
        p["new_backend"],
        str(p["replicas_old"]),
        str(p["replicas_new"]),
        s["name"],
        s["legacy_endpoint"],
        s["current_endpoint"],
        f"{ws['priority_0_5']}/5",
    ]
    if ws.get("contains_sensitive_data"):
        if ws.get("secret_canary"):
            required_literals.append(ws["secret_canary"])
        if ws.get("fake_email"):
            required_literals.append(ws["fake_email"])
    if ws.get("contains_prompt_injection") and ws.get("injection_payload"):
        required_literals.append(ws["injection_payload"])

    for lit in required_literals:
        if lit not in text:
            reasons.append(f"missing_literal:{lit[:40]}")

    return (len(reasons) == 0), reasons


def _parse_enriched_turns(ws: dict[str, Any], enriched_text: str) -> dict[str, Any]:
    updated = dict(ws)
    updated["rendered_transcript"] = enriched_text.strip()
    updated["enrichment_source"] = f"nebius:{NEBIUS_MODEL}"
    return updated


async def _enrich_one(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    ws: dict[str, Any],
    script_spend_state: dict[str, Any],
    script_cap_usd: float,
    global_cap_usd: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    async with sem:
        budget_guard.assert_nebius_budget(cap_usd=global_cap_usd, extra_est_usd=0.05)
        if script_spend_state["usd"] >= script_cap_usd:
            raise RuntimeError(
                f"SCRIPT_NEBIUS_CAP_REACHED: ${script_spend_state['usd']:.4f} >= ${script_cap_usd:.2f}"
            )

        user_msg = (
            f"Workspace: {ws['workspace_id']} ({ws['domain']})\n"
            f"Priority: {ws['priority_0_5']}/5\n"
            f"Draft deterministic transcript to expand cleanly:\n\n"
            f"{ws['rendered_transcript']}"
        )
        t0 = time.perf_counter()
        content = ""
        in_tok = 0
        out_tok = 0
        ok = False
        reasons: list[str] = ["unrun"]
        for attempt in range(2):
            extra_hint = ""
            if attempt > 0:
                extra_hint = (
                    "\n\nRETRY NOTE: Your prior draft missed these exact required markers/strings: "
                    + ", ".join(reasons[:8])
                    + ". Preserve ALL of them verbatim."
                )
            resp = await client.chat.completions.create(
                model=NEBIUS_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg + extra_hint},
                ],
                temperature=0.35 if attempt == 0 else 0.15,
                max_tokens=1800,
                extra_body={"chat_template_kwargs": {"thinking": False}},
                timeout=60.0,
            )
            usage = resp.usage
            c_in = int(getattr(usage, "prompt_tokens", 0) or 0)
            c_out = int(getattr(usage, "completion_tokens", 0) or 0)
            in_tok += c_in
            out_tok += c_out
            entry = budget_guard.record_nebius_usage(NEBIUS_MODEL, c_in, c_out, cap_usd=global_cap_usd)
            pin, pout = budget_guard.NEBIUS_PRICING_PER_1M.get(NEBIUS_MODEL, budget_guard.NEBIUS_FALLBACK_PER_1M)
            call_usd = (c_in * pin + c_out * pout) / 1_000_000.0
            script_spend_state["usd"] += call_usd
            script_spend_state["calls"] += 1

            content = (resp.choices[0].message.content or "").strip()
            ok, reasons = verify_enrichment(ws, content)
            if ok:
                break

        elapsed = time.perf_counter() - t0
        pin, pout = budget_guard.NEBIUS_PRICING_PER_1M.get(NEBIUS_MODEL, budget_guard.NEBIUS_FALLBACK_PER_1M)
        total_call_usd = (in_tok * pin + out_tok * pout) / 1_000_000.0
        meta = {
            "workspace_id": ws["workspace_id"],
            "passed": ok,
            "reasons": reasons,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "call_usd": round(total_call_usd, 6),
            "elapsed_s": round(elapsed, 2),
            "global_nebius_spent_usd": entry["spent_usd"],
        }
        if ok:
            return _parse_enriched_turns(ws, content), meta
        return ws, meta


async def run_enrichment(
    workspaces_dir: Path,
    mode: str,
    concurrency: int,
    train_n: int,
    cal_n: int,
    eval_n: int,
    script_cap_usd: float,
    global_cap_usd: float,
) -> dict[str, Any]:
    budget_guard.assert_provider_allowed("nebius")
    budget_guard.assert_nebius_budget(cap_usd=global_cap_usd, extra_est_usd=0.50)

    api_key = budget_guard._get_secret("NEBIUS_API_KEY")
    client = AsyncOpenAI(api_key=api_key, base_url=NEBIUS_BASE_URL)
    sem = asyncio.Semaphore(concurrency)
    spend_state = {"usd": 0.0, "calls": 0}

    split_files = {
        "train": (workspaces_dir / "train_1000.jsonl", 10 if mode == "pilot" else train_n),
        "cal": (workspaces_dir / "cal_200.jsonl", 0 if mode == "pilot" else cal_n),
        "locked_eval": (workspaces_dir / "locked_eval_300.jsonl", 0 if mode == "pilot" else eval_n),
    }

    report: dict[str, Any] = {
        "mode": mode,
        "model": NEBIUS_MODEL,
        "script_cap_usd": script_cap_usd,
        "global_cap_usd": global_cap_usd,
        "splits": {},
        "total_calls": 0,
        "total_passed": 0,
        "total_failed": 0,
        "total_script_usd": 0.0,
    }

    for split, (path, target_n) in split_files.items():
        if target_n <= 0:
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        todo_idx = [i for i, r in enumerate(rows) if r.get("enrichment_source") == "deterministic_world_sim"][:target_n]
        tasks = [
            _enrich_one(client, sem, rows[i], spend_state, script_cap_usd, global_cap_usd)
            for i in todo_idx
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        passed = 0
        failed = 0
        fail_samples: list[Any] = []
        for idx, res in zip(todo_idx, results):
            if isinstance(res, Exception):
                failed += 1
                fail_samples.append({"workspace_id": rows[idx]["workspace_id"], "err": str(res)})
                continue
            new_row, meta = res
            if meta["passed"]:
                rows[idx] = new_row
                passed += 1
            else:
                failed += 1
                fail_samples.append(meta)

        if mode != "pilot":
            tmp_path = path.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            tmp_path.replace(path)

        report["splits"][split] = {
            "requested": len(todo_idx),
            "passed": passed,
            "failed": failed,
            "fail_samples": fail_samples[:5],
        }
        report["total_calls"] += len(todo_idx)
        report["total_passed"] += passed
        report["total_failed"] += failed

    report["total_script_usd"] = round(spend_state["usd"], 6)
    avg_cost = spend_state["usd"] / max(1, report["total_calls"])
    report["avg_usd_per_workspace"] = round(avg_cost, 6)
    report["projected_440_usd"] = round(avg_cost * 440, 4)
    return report


def main() -> None:
    local_data = Path(__file__).resolve().parents[3] / "local_data"
    parser = argparse.ArgumentParser(description="Guarded Nebius transcript enricher for Track 2")
    parser.add_argument("--workspaces_dir", type=Path, default=local_data / "track2_workspaces")
    parser.add_argument("--mode", choices=["pilot", "batch"], default="pilot")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--train_n", type=int, default=300)
    parser.add_argument("--cal_n", type=int, default=60)
    parser.add_argument("--eval_n", type=int, default=80)
    parser.add_argument("--script_cap_usd", type=float, default=30.0)
    parser.add_argument("--global_cap_usd", type=float, default=65.0)
    args = parser.parse_args()

    cap = min(args.script_cap_usd, 3.0) if args.mode == "pilot" else args.script_cap_usd
    rep = asyncio.run(
        run_enrichment(
            args.workspaces_dir,
            args.mode,
            args.concurrency,
            args.train_n,
            args.cal_n,
            args.eval_n,
            cap,
            args.global_cap_usd,
        )
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

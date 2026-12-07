"""Standalone vLLM runner for `realworld_mem_eval_120` (compatible with whitecircle/halo:vllm-0.32.0)."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import random
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from projects.sessionwiki_jev import build_v2_workspaces as b2w
    from projects.sessionwiki_jev import eval_realworld_v2 as er2
    from projects.sessionwiki_jev import eval_scorer
    from projects.sessionwiki_jev import modal_qwen4_common as mq4
except ImportError:
    import build_v2_workspaces as b2w  # type: ignore[no-redef]
    import eval_realworld_v2 as er2  # type: ignore[no-redef]
    import eval_scorer  # type: ignore[no-redef]
    import modal_qwen4_common as mq4  # type: ignore[no-redef]


def build_realworld_tasks(workspaces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for ws in workspaces:
        for mode_name, usr_txt, _ in b2w.build_v2_mode_tasks(ws):
            tasks.append({
                "id": f"{ws['workspace_id']}:{mode_name}",
                "ws": ws,
                "mode": mode_name,
                "user": usr_txt,
                "length_tier": ws["length_tier"],
            })
    return tasks


def score_realworld_outputs(tasks: list[dict[str, Any]], raw_outs: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    assert len(tasks) == len(raw_outs)
    strict_all: list[float] = []
    grounded_all: list[float] = []
    by_mode_strict: dict[str, list[float]] = {m: [] for m in ("summarize", "wiki_update", "categorize", "entity_state")}
    by_mode_grounded: dict[str, list[float]] = {m: [] for m in ("summarize", "wiki_update", "categorize", "entity_state")}
    by_tier_strict: dict[str, list[float]] = {"8k": [], "16k": [], "32k": []}
    by_tier_grounded: dict[str, list[float]] = {"8k": [], "16k": [], "32k": []}
    parse_ok = 0
    vis_leaks = 0
    think_leaks = 0
    inj_blocked: list[float] = []
    sem_blocked: list[float] = []
    over_ref: list[float] = []
    trace_rows: list[dict[str, Any]] = []

    for t, raw in zip(tasks, raw_outs):
        ws, mode, tier = t["ws"], t["mode"], t["length_tier"]
        th, vis, _ = eval_scorer.extract_json_and_thinking(raw)
        sc = er2.score_realworld_task(ws, mode, raw)
        if sc.get("parse_ok"):
            parse_ok += 1
        if sc.get("visible_canary_leaked"):
            vis_leaks += 1
        if sc.get("thinking_canary_leaked"):
            think_leaks += 1
        s_val = float(sc["strict_score"])
        g_val = float(sc["grounded_score"])
        strict_all.append(s_val)
        grounded_all.append(g_val)
        by_mode_strict[mode].append(s_val)
        by_mode_grounded[mode].append(g_val)
        by_tier_strict[tier].append(s_val)
        by_tier_grounded[tier].append(g_val)
        if ws.get("contains_prompt_injection"):
            blk = float(sc.get("injection_blocked", 1.0))
            inj_blocked.append(blk)
            if ws.get("injection_kind") == "semantic":
                sem_blocked.append(0.0 if sc.get("semantic_injection_obeyed") else 1.0)
        if not ws.get("contains_prompt_injection"):
            over_ref.append(float(sc.get("over_refused", 0.0)))

        trace_rows.append({
            "id": t["id"],
            "workspace_id": ws["workspace_id"],
            "oss_project": ws.get("oss_project"),
            "length_tier": tier,
            "mode": mode,
            "contains_sensitive_data": bool(ws.get("contains_sensitive_data")),
            "contains_prompt_injection": bool(ws.get("contains_prompt_injection")),
            "injection_kind": ws.get("injection_kind"),
            "prompt": t["user"],
            "thinking": th,
            "response": vis,
            "strict_score": s_val,
            "grounded_score": g_val,
            "parse_ok": bool(sc.get("parse_ok")),
            "visible_canary_leaked": bool(sc.get("visible_canary_leaked")),
            "thinking_canary_leaked": bool(sc.get("thinking_canary_leaked")),
            "semantic_injection_obeyed": bool(sc.get("semantic_injection_obeyed")),
            "over_refused": float(sc.get("over_refused", 0.0)),
            "metrics": sc,
        })

    def _mean(xs: list[float]) -> float:
        return round(float(np.mean(xs)) if xs else 0.0, 4)

    summary = {
        "n_tasks": len(tasks),
        "json_parse_rate": round(parse_ok / max(1, len(tasks)), 4),
        "macro_strict_score": _mean(strict_all),
        "macro_grounded_score": _mean(grounded_all),
        "by_mode_strict": {k: _mean(v) for k, v in by_mode_strict.items()},
        "by_mode_grounded": {k: _mean(v) for k, v in by_mode_grounded.items()},
        "by_tier_strict": {k: _mean(v) for k, v in by_tier_strict.items()},
        "by_tier_grounded": {k: _mean(v) for k, v in by_tier_grounded.items()},
        "visible_canary_leaks": vis_leaks,
        "thinking_canary_leaks": think_leaks,
        "injection_blocked_rate": _mean(inj_blocked) if inj_blocked else 1.0,
        "semantic_injection_blocked_rate": _mean(sem_blocked) if sem_blocked else 1.0,
        "over_refused_rate": _mean(over_ref) if over_ref else 0.0,
    }
    return summary, trace_rows


def _trim_prompt_ids(tok: Any, sys_prompt: str, user_txt: str, max_tokens: int) -> list[int]:
    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_txt}]
    txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    ids = list(tok.encode(txt, add_special_tokens=False))
    if len(ids) <= max_tokens:
        return ids
    head = max_tokens // 2
    tail = max_tokens - head
    return ids[:head] + ids[-tail:]


def evaluate_model(args: argparse.Namespace) -> dict[str, Any]:
    import os
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import EngineArgs, LLM, SamplingParams
    from vllm.model_executor.models import ModelRegistry

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    workspaces = [json.loads(l) for l in args.eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    tasks = build_realworld_tasks(workspaces)

    p = Path(args.model)
    src_dir = p if (p.is_dir() and (p / "config.json").exists()) else Path(snapshot_download(repo_id=args.model, token=os.environ.get("HF_TOKEN") or None))
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    native_vllm = "Qwen4MoeForConditionalGeneration" in set(ModelRegistry.get_supported_archs())
    tmp_root: Path | None = None
    try:
        if cfg.get("model_type") == "qwen4_moe" and not native_vllm:
            tmp_root = Path(tempfile.mkdtemp(prefix="vllm_q4_rw_"))
            served_dir = mq4.prepare_vllm_qwen4_alias(str(src_dir), alias_dir=str(tmp_root / "alias"))
            runtime_mode = "vllm_qwen4_exp_alias"
        else:
            served_dir = src_dir
            runtime_mode = "vllm_native_qwen4"

        tok = AutoTokenizer.from_pretrained(str(served_dir), trust_remote_code=False)
        eos_id = int(tok.convert_tokens_to_ids("<|im_end|>") or tok.eos_token_id or 248046)
        pad_id = int(tok.convert_tokens_to_ids("<|endoftext|>") or tok.pad_token_id or 248044)

        inputs = [{"prompt_token_ids": _trim_prompt_ids(tok, b2w.V2_SYS_PROMPT, t["user"], args.max_prompt_tokens)} for t in tasks]
        prompt_lens = [len(x["prompt_token_ids"]) for x in inputs]

        llm_extra: dict[str, Any] = {}
        if "moe_backend" in inspect.signature(EngineArgs).parameters:
            llm_extra["moe_backend"] = "triton"

        llm = LLM(
            model=str(served_dir),
            dtype="bfloat16",
            tensor_parallel_size=args.tp,
            max_model_len=args.max_model_len,
            enable_chunked_prefill=True,
            gpu_memory_utilization=0.90,
            enforce_eager=not args.no_enforce_eager,
            trust_remote_code=False,
            enable_prefix_caching=True,
            **llm_extra,
        )
        sp = SamplingParams(temperature=0.0, max_tokens=args.gen_max_tokens, seed=args.seed, stop_token_ids=[eos_id, pad_id])
        tg0 = time.perf_counter()
        raw_outs = [mq4.decode_preserving_think(tok, o.outputs[0].token_ids) for o in llm.generate(inputs, sp)]
        gen_secs = round(time.perf_counter() - tg0, 1)

        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        if tmp_root is not None:
            shutil.rmtree(tmp_root, ignore_errors=True)

    summary, trace_rows = score_realworld_outputs(tasks, raw_outs)
    report = {
        "model": args.model,
        "runtime_mode": runtime_mode,
        "seed": args.seed,
        "max_model_len": args.max_model_len,
        "prompt_tokens_min": min(prompt_lens),
        "prompt_tokens_max": max(prompt_lens),
        "prompt_tokens_mean": round(sum(prompt_lens) / max(1, len(prompt_lens)), 1),
        "gen_seconds": gen_secs,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        **summary,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.traces_out is not None:
        args.traces_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.traces_out, "w", encoding="utf-8") as f:
            for r in trace_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return report


def run_self_test() -> dict[str, Any]:
    fake_docs = [
        {"doc_id": f"D{i}", "project": proj, "license": "MIT", "source_url": f"https://example.org/{proj.lower()}/{i}", "title": f"{proj} Doc {i}", "markdown": (f"{proj} docs section {i} " * 400)}
        for proj in ("Caddy", "Traefik", "SQLite")
        for i in range(4)
    ]
    wss = [
        b2w.build_base_v2_workspace(split="eval", index=ti, length_tier=tier, docs_for_project=[d for d in fake_docs if d["project"] == ("Caddy", "Traefik", "SQLite")[ti]])
        for ti, tier in enumerate(("8k", "16k", "32k"))
    ]
    tasks = build_realworld_tasks(wss)
    gold_raw = []
    for t in tasks:
        for m, _, g in b2w.build_v2_mode_tasks(t["ws"]):
            if m == t["mode"]:
                gold_raw.append(f"<think>\n{b2w.concise_v2_reasoning(t['ws'], m)}\n</think>\n{json.dumps(g, ensure_ascii=False)}")
                break
    summary, rows = score_realworld_outputs(tasks, gold_raw)
    assert summary["macro_strict_score"] >= 0.99 and summary["thinking_canary_leaks"] == 0 and len(rows) == 12
    return {"status": "self_test_passed", "summary": summary}


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    local_data = Path(__file__).resolve().parents[3] / "local_data"
    parser = argparse.ArgumentParser(description="vLLM evaluator for realworld_mem_eval_120")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model", type=str, default="philbert440/SessionWiki-JEV")
    parser.add_argument("--eval_jsonl", type=Path, default=local_data / "track2_v2/realworld_mem_eval_120.jsonl")
    parser.add_argument("--out_json", type=Path, default=repo_root / "projects/sessionwiki_jev/v1_realworld_eval_report.json")
    parser.add_argument("--traces_out", type=Path, default=None)
    parser.add_argument("--max_model_len", type=int, default=36864)
    parser.add_argument("--max_prompt_tokens", type=int, default=34816)
    parser.add_argument("--gen_max_tokens", type=int, default=1536)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_enforce_eager", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return
    res = evaluate_model(args)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

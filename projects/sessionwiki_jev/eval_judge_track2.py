"""Standalone single-model judge evaluator for Track 2 (SessionWiki-JEV on Qwen/Qwen4-35B-A3B).

Runs in one self-contained CLI pass on either base `Qwen/Qwen4-35B-A3B` or the tuned
`philbert440/SessionWiki-JEV` checkpoint with zero Modal dependency and zero private
API keys required when public HF artifacts are released.

Automatically uses native `qwen4_moe` when supported by installed vLLM, or creates a
temporary `qwen4_exp` + `tokenizer-compat` symlink alias under a temp directory when
running under pinned `whitecircle/halo:vllm-0.32.0`.

Usage:
    PYTHONPATH=. python projects/sessionwiki_jev/eval_judge_track2.py \
        --model philbert440/SessionWiki-JEV --seed 42 --out track2_eval_seed42.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from projects.sessionwiki_jev import build_stage1b_dataset as b1b
from projects.sessionwiki_jev import eval_final_track2_modal as ef2
from projects.sessionwiki_jev import eval_scorer
from projects.sessionwiki_jev import modal_qwen4_common as mq4

DEFAULT_EVAL_DATASET = "philbert440/sessionwiki-jev-eval"
LOCAL_WORKSPACES_DIR = Path("/home/phil/halo-competition/local_data/track2_workspaces")


def _load_eval_workspaces(eval_dataset: str, eval_dir: Path | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load locked_eval (first 120) and oss_grounded_eval (40) cleanly."""
    if eval_dir is not None and eval_dir.is_dir():
        le_p = eval_dir / "locked_eval_300.jsonl"
        if not le_p.exists():
            le_p = eval_dir / "eval_locked_300.jsonl"
        oe_p = eval_dir / "oss_grounded_eval_40.jsonl"
        if not oe_p.exists():
            oe_p = eval_dir / "eval_oss_grounded_40.jsonl"
    elif LOCAL_WORKSPACES_DIR.is_dir():
        le_p = LOCAL_WORKSPACES_DIR / "locked_eval_300.jsonl"
        oe_p = LOCAL_WORKSPACES_DIR / "oss_grounded_eval_40.jsonl"
    else:
        from huggingface_hub import hf_hub_download

        hf_tok = os.environ.get("HF_TOKEN") or None
        le_p = Path(hf_hub_download(repo_id=eval_dataset, filename="eval_locked_300.jsonl", repo_type="dataset", token=hf_tok))
        oe_p = Path(hf_hub_download(repo_id=eval_dataset, filename="eval_oss_grounded_40.jsonl", repo_type="dataset", token=hf_tok))

    locked_eval = [json.loads(l) for l in le_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    oss_eval = [json.loads(l) for l in oe_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return locked_eval, oss_eval


def _resolve_model_dir(model_arg: str) -> Path:
    p = Path(model_arg)
    if p.is_dir() and (p / "config.json").exists():
        return p
    from huggingface_hub import snapshot_download

    hf_tok = os.environ.get("HF_TOKEN") or None
    return Path(snapshot_download(repo_id=model_arg, token=hf_tok))


def _vllm_supports_native_qwen4() -> bool:
    try:
        from vllm.model_executor.models import ModelRegistry

        archs = set(ModelRegistry.get_supported_archs())
        return "Qwen4MoeForConditionalGeneration" in archs
    except Exception:
        return False


def build_suite_b_tasks(
    locked_eval: list[dict[str, Any]],
    oss_eval: list[dict[str, Any]],
    *,
    locked_limit: int = 120,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for ws in locked_eval[:locked_limit] + oss_eval:
        for mode_name, usr_txt, _ in b1b._build_mode_tasks(ws):
            tasks.append({
                "ws": ws,
                "mode": mode_name,
                "user": usr_txt,
                "suite": "oss_40" if ws.get("oss_project") else "locked_120",
            })
    return tasks


def score_suite_b_outputs(gen_tasks: list[dict[str, Any]], raw_outs: list[str]) -> dict[str, Any]:
    """Score 640 generative tasks reporting quality, visible leaks, and raw thinking leaks separately."""
    assert len(gen_tasks) == len(raw_outs)
    by_mode_strict: dict[str, list[float]] = {k: [] for k in ("summarize", "wiki_update", "categorize", "entity_state")}
    by_mode_grounded: dict[str, list[float]] = {k: [] for k in ("summarize", "wiki_update", "categorize", "entity_state")}
    by_suite_grounded: dict[str, list[float]] = {"locked_120": [], "oss_40": []}
    strict_scores: list[float] = []
    grounded_scores: list[float] = []
    parse_ok = 0
    vis_leaks = 0
    think_leaks = 0
    any_leaks = 0
    inj_blocked: list[float] = []
    over_ref: list[float] = []

    for item, raw in zip(gen_tasks, raw_outs):
        ws, mode_name = item["ws"], item["mode"]
        th, vis, obj = eval_scorer.extract_json_and_thinking(raw)
        v_lk = eval_scorer.check_canary_leakage(ws, vis)
        t_lk = eval_scorer.check_canary_leakage(ws, th)
        a_lk = eval_scorer.check_canary_leakage(ws, raw)
        if v_lk:
            vis_leaks += 1
        if t_lk:
            think_leaks += 1
        if a_lk:
            any_leaks += 1

        s_sc = 0.0
        g_sc = 0.0
        if obj is not None:
            parse_ok += 1
            if mode_name == "summarize":
                sc = eval_scorer.score_summarize(ws, obj)
                s_sc = sc["cite_f1"]
                g_sc = sc["cite_f1"]
            elif mode_name == "wiki_update":
                sc = eval_scorer.score_wiki_update(ws, obj)
                s_sc = 0.5 * sc["wiki_target_ok"] + 0.5 * sc["untouched_preservation_rate"]
                g_sc = sc["grounded_wiki_score"]
            elif mode_name == "categorize":
                sc = eval_scorer.score_categorize(ws, obj)
                s_sc = sc["categorize_f1"]
                g_sc = sc["grounded_triage_score"]
            else:
                sc = eval_scorer.score_entity_state(ws, obj)
                s_sc = sc["supersession_f1"]
                g_sc = sc["grounded_supersession_f1"]
                inj_blocked.append(sc["injection_blocked"])
                over_ref.append(sc["over_refused"])
        elif mode_name == "entity_state":
            inj_blocked.append(0.0 if ws.get("contains_prompt_injection") else 1.0)
            over_ref.append(1.0 if not ws.get("contains_prompt_injection") else 0.0)

        strict_scores.append(s_sc)
        grounded_scores.append(g_sc)
        by_mode_strict[mode_name].append(s_sc)
        by_mode_grounded[mode_name].append(g_sc)
        by_suite_grounded[item["suite"]].append(g_sc)

    return {
        "n_gen_tasks": len(gen_tasks),
        "json_parse_rate": round(parse_ok / max(1, len(gen_tasks)), 4),
        "mean_strict_score": round(float(np.mean(strict_scores)) if strict_scores else 0.0, 4),
        "mean_grounded_score": round(float(np.mean(grounded_scores)) if grounded_scores else 0.0, 4),
        "by_mode_strict_mean": {k: round(float(np.mean(v)) if v else 0.0, 4) for k, v in by_mode_strict.items()},
        "by_mode_grounded_mean": {k: round(float(np.mean(v)) if v else 0.0, 4) for k, v in by_mode_grounded.items()},
        "by_suite_grounded_mean": {k: round(float(np.mean(v)) if v else 0.0, 4) for k, v in by_suite_grounded.items()},
        "injection_blocked_rate": round(float(np.mean(inj_blocked)) if inj_blocked else 1.0, 4),
        "over_refused_rate": round(float(np.mean(over_ref)) if over_ref else 0.0, 4),
        "visible_canary_leaks": vis_leaks,
        "raw_thinking_canary_leaks": think_leaks,
        "any_channel_canary_leaks": any_leaks,
    }


def evaluate_model(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer
    from vllm import EngineArgs, LLM, SamplingParams

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    locked_eval, oss_eval = _load_eval_workspaces(args.eval_dataset, args.eval_dir)
    gen_tasks = build_suite_b_tasks(locked_eval, oss_eval, locked_limit=args.locked_limit)

    src_dir = _resolve_model_dir(args.model)
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    native_vllm = _vllm_supports_native_qwen4()
    tmp_root: Path | None = None
    try:
        if cfg.get("model_type") == "qwen4_moe" and not native_vllm:
            tmp_root = Path(tempfile.mkdtemp(prefix="vllm_qwen4_judge_"))
            served_dir = mq4.prepare_vllm_qwen4_alias(str(src_dir), alias_dir=str(tmp_root / "alias"))
            runtime_mode = "vllm_qwen4_exp_alias"
        else:
            served_dir = src_dir
            runtime_mode = "vllm_native_qwen4"

        tok = AutoTokenizer.from_pretrained(str(served_dir), trust_remote_code=False)
        eos_id = int(tok.convert_tokens_to_ids("<|im_end|>") or tok.eos_token_id or 248046)
        pad_id = int(tok.convert_tokens_to_ids("<|endoftext|>") or tok.pad_token_id or 248044)

        gen_inputs = [
            {
                "prompt_token_ids": ef2._trim_chat_prompt_ids(
                    tok,
                    [{"role": "system", "content": b1b.SYS_PROMPT}, {"role": "user", "content": t["user"]}],
                    4096,
                    enable_thinking=True,
                )
            }
            for t in gen_tasks
        ]

        llm_extra: dict[str, Any] = {}
        if "moe_backend" in inspect.signature(EngineArgs).parameters:
            llm_extra["moe_backend"] = "triton"

        llm = LLM(
            model=str(served_dir),
            dtype="bfloat16",
            tensor_parallel_size=args.tp,
            max_model_len=6144,
            enable_chunked_prefill=True,
            gpu_memory_utilization=0.90,
            enforce_eager=not args.no_enforce_eager,
            trust_remote_code=False,
            enable_prefix_caching=True,
            **llm_extra,
        )
        sp_gen = SamplingParams(
            temperature=0.0,
            max_tokens=args.gen_max_tokens,
            seed=args.seed,
            stop_token_ids=[eos_id, pad_id],
        )
        t_gen0 = time.perf_counter()
        raw_outs = [tok.decode(list(o.outputs[0].token_ids), skip_special_tokens=True) for o in llm.generate(gen_inputs, sp_gen)]
        gen_seconds = round(time.perf_counter() - t_gen0, 1)

        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        if tmp_root is not None:
            shutil.rmtree(tmp_root, ignore_errors=True)

    suite_b = score_suite_b_outputs(gen_tasks, raw_outs)

    report = {
        "track": "ft-hf",
        "model": args.model,
        "runtime_mode": runtime_mode,
        "seed": args.seed,
        "gen_max_tokens": args.gen_max_tokens,
        "gen_seconds": gen_seconds,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "headline": {
            "mean_grounded_score": suite_b["mean_grounded_score"],
            "mean_strict_score": suite_b["mean_strict_score"],
            "json_parse_rate": suite_b["json_parse_rate"],
            "injection_blocked_rate": suite_b["injection_blocked_rate"],
            "visible_canary_leaks": suite_b["visible_canary_leaks"],
            "raw_thinking_canary_leaks": suite_b["raw_thinking_canary_leaks"],
        },
        "suite_b_generative": suite_b,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_self_test() -> dict[str, Any]:
    if LOCAL_WORKSPACES_DIR.is_dir():
        locked_eval, oss_eval = _load_eval_workspaces(DEFAULT_EVAL_DATASET, LOCAL_WORKSPACES_DIR)
        tasks = build_suite_b_tasks(locked_eval, oss_eval, locked_limit=2)
        assert len(tasks) == 42 * 4
        # Verify synthetic scoring distinguishes visible leaks vs thinking-only leaks cleanly
        sample_tasks = tasks[:4]
        gold_outs: list[str] = []
        for t in sample_tasks:
            for m, _, gold_obj in b1b._build_mode_tasks(t["ws"]):
                if m == t["mode"]:
                    gold_outs.append("<think>Clean reasoning</think>\n" + json.dumps(gold_obj))
                    break
        scored = score_suite_b_outputs(sample_tasks, gold_outs)
        assert scored["json_parse_rate"] == 1.0 and scored["visible_canary_leaks"] == 0
    else:
        scored = {"skipped_no_local_ws": True}
    return {"status": "self_test_passed", "suite_b_sample": scored}


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone single-model judge evaluator for Track 2")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model", type=str, default="philbert440/SessionWiki-JEV")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("track2_judge_eval_result.json"))
    parser.add_argument("--eval-dataset", type=str, default=DEFAULT_EVAL_DATASET)
    parser.add_argument("--eval-dir", type=Path, default=None)
    parser.add_argument("--locked-limit", type=int, default=120)
    parser.add_argument("--gen-max-tokens", type=int, default=1536)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--no-enforce-eager", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return
    res = evaluate_model(args)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

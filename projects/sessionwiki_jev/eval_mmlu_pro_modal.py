"""Modal B200 MMLU-Pro-200 Core Capability Preservation Eval (Base Qwen4-35B-A3B vs Track 2 v2)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

BASE_MODEL_ID = "Qwen/Qwen4-35B-A3B"
_HALO_ROOT = Path(os.environ.get("HALO_COMPETITION_ROOT") or (Path.home() / "halo-competition"))
LETTERS = "ABCDEFGHIJ"

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

if modal is not None:
    if len(Path(__file__).resolve().parents) > 2:
        _repo_root = Path(__file__).resolve().parents[2]
        if str(_repo_root) not in sys.path:
            sys.path.insert(0, str(_repo_root))
        from projects.sessionwiki_jev.modal_qwen4_common import (
            QWEN4_HOST_MEMORY_MIB,
            build_vllm_b200_image,
            decode_preserving_think,
            prepare_vllm_qwen4_alias,
        )
    else:
        from modal_qwen4_common import (  # type: ignore[import-not-found]
            QWEN4_HOST_MEMORY_MIB,
            build_vllm_b200_image,
            decode_preserving_think,
            prepare_vllm_qwen4_alias,
        )

    app = modal.App("halo-track2-q4-mmlu-pro-b200")
    vllm_image = build_vllm_b200_image(modal)
    volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
else:
    QWEN4_HOST_MEMORY_MIB = 196608
    decode_preserving_think = None  # type: ignore[assignment]
    prepare_vllm_qwen4_alias = None  # type: ignore[assignment]

    class _StubApp:
        def function(self, *a: Any, **kw: Any) -> Any:
            return lambda fn: fn

        def local_entrypoint(self, *a: Any, **kw: Any) -> Any:
            return lambda fn: fn

    app = _StubApp()
    vllm_image = None
    volume = None


def format_mmlu_pro_prompt(row: dict[str, Any]) -> str:
    """Format a 10-option MMLU-Pro multiple-choice question cleanly."""
    opts = list(row.get("options") or [])
    opt_lines = [f"{LETTERS[i]}) {opt}" for i, opt in enumerate(opts[: len(LETTERS)])]
    return (
        "Answer the following multiple choice question. Think step by step and end your response "
        'with "Answer: (X)" where X is the single letter (A-J) of the correct option.\n\n'
        f"Question: {row['question']}\n"
        "Options:\n" + "\n".join(opt_lines)
    )


def extract_mmlu_pro_choice(raw_text: str) -> str | None:
    """Extract predicted option letter A-J from visible text after </think> if present."""
    vis = raw_text.split("</think>")[-1].strip() if "</think>" in raw_text else str(raw_text or "").strip()
    m_ans = re.findall(r"Answer\s*:\s*\(?([A-J])\)?", vis, flags=re.IGNORECASE)
    if m_ans:
        return m_ans[-1].upper()
    m_parens = re.findall(r"\(([A-J])\)", vis)
    if m_parens:
        return m_parens[-1].upper()
    m_tok = re.findall(r"\b([A-J])\b", vis)
    if m_tok:
        return m_tok[-1].upper()
    return None


def paired_bootstrap_ci(
    base_scores: list[float],
    cand_scores: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired bootstrap 95% CI matching eval_final_track2_modal."""
    assert len(base_scores) == len(cand_scores) and len(base_scores) > 0
    n = len(base_scores)
    diffs = [float(c) - float(b) for b, c in zip(base_scores, cand_scores)]
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        boot_means.append(s / n)
    boot_means.sort()
    ci_lo = boot_means[int(0.025 * n_boot)]
    ci_hi = boot_means[int(0.975 * n_boot)]
    return {
        "n": n,
        "base_mean": round(sum(base_scores) / n, 4),
        "model_mean": round(sum(cand_scores) / n, 4),
        "delta_mean": round(sum(diffs) / n, 4),
        "ci95_low": round(ci_lo, 4),
        "ci95_high": round(ci_hi, 4),
        "gate_pass_ci_not_below_neg_2pct": bool(ci_lo >= -0.02),
    }


def _messages_sha256(msgs_list: list[list[dict[str, str]]]) -> str:
    return hashlib.sha256(json.dumps(msgs_list, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


@app.function(
    image=vllm_image,
    gpu="B200",
    memory=QWEN4_HOST_MEMORY_MIB,
    volumes=({"/mnt/halo": volume} if volume is not None else {}),
    secrets=([modal.Secret.from_name("huggingface-secret")] if modal is not None else {}),
    timeout=1800,
)
def run_mmlu_pro_vllm_b200(
    model_source: str,
    msgs_list: list[list[dict[str, str]]],
    max_model_len: int = 8192,
    max_tokens: int = 1536,
    seed: int = 42,
) -> dict[str, Any]:
    """Run greedy vLLM generation for MMLU-Pro-200 on Modal B200."""
    import gc
    import inspect
    import shutil
    import time
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import EngineArgs, LLM, SamplingParams

    mnt_src = Path("/mnt/halo") / model_source
    src_dir = mnt_src if (mnt_src / "config.json").exists() else Path(snapshot_download(model_source, local_files_only=False))
    resolved = str(prepare_vllm_qwen4_alias(str(src_dir), alias_dir="/tmp/vllm_qwen4_mmlu_alias"))

    tok = AutoTokenizer.from_pretrained(resolved, trust_remote_code=False)
    eos_id = int(tok.convert_tokens_to_ids("<|im_end|>") or tok.eos_token_id or 248046)
    pad_id = int(tok.convert_tokens_to_ids("<|endoftext|>") or tok.pad_token_id or 248044)

    prompts_ids = []
    for msgs in msgs_list:
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = list(tok.encode(txt, add_special_tokens=False))[-(max_model_len - max_tokens - 64) :]
        prompts_ids.append({"prompt_token_ids": ids})

    llm_extra: dict[str, Any] = {}
    if "moe_backend" in inspect.signature(EngineArgs).parameters:
        llm_extra["moe_backend"] = "triton"

    llm = LLM(
        model=resolved,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=max_model_len,
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.90,
        enforce_eager=True,
        trust_remote_code=False,
        enable_prefix_caching=True,
        seed=seed,
        **llm_extra,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=seed, stop_token_ids=[eos_id, pad_id])
    t0 = time.perf_counter()
    outs = [decode_preserving_think(tok, o.outputs[0].token_ids) for o in llm.generate(prompts_ids, sp)]
    gen_sec = round(time.perf_counter() - t0, 2)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    if resolved.startswith("/tmp/"):
        shutil.rmtree(resolved, ignore_errors=True)
    return {
        "model_source": model_source,
        "n": len(outs),
        "gen_seconds": gen_sec,
        "prompt_sha256": _messages_sha256(msgs_list),
        "outputs": outs,
    }


def run_self_test() -> dict[str, Any]:
    sample = {
        "question": "Which protocol provides ordered reliable byte streams?",
        "options": ["UDP", "TCP", "ICMP", "ARP"],
        "answer": "B",
    }
    p = format_mmlu_pro_prompt(sample)
    assert "B) TCP" in p and "Answer: (X)" in p
    assert extract_mmlu_pro_choice("<think>compare UDP vs TCP</think>\nAfter analysis, Answer: (B)") == "B"
    assert extract_mmlu_pro_choice("Think...\nAnswer: C.") == "C"
    assert extract_mmlu_pro_choice("Therefore option D") == "D"
    assert extract_mmlu_pro_choice("no valid answer") is None
    ci = paired_bootstrap_ci([1.0, 0.0] * 10, [1.0, 1.0] * 10, n_boot=200)
    assert ci["delta_mean"] == 0.5 and ci["ci95_low"] > 0.0
    return {"status": "self_test_passed", "ci": ci}


@app.local_entrypoint()
def main(
    cand_rel: str = "track2_v2/s2_nowc_merged",
    cand_tag: str = "s2_nowc",
    n_items: int = 200,
    report_name: str = "track2_v2_mmlu_pro_report.json",
) -> None:
    from datasets import load_dataset

    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    from projects.common.budget_guard import check_modal_budget

    check_modal_budget(extra_est_usd=1.5, require_zero_billed=True)

    rows = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test"))[:n_items]
    msgs_list = [[{"role": "user", "content": format_mmlu_pro_prompt(r)}] for r in rows]
    p_sha = _messages_sha256(msgs_list)

    cache_dir = _HALO_ROOT / "local_data/track2_eval"
    cache_dir.mkdir(parents=True, exist_ok=True)
    base_cache_p = cache_dir / f"vllm_mmlu_pro_{n_items}_base.json"
    cand_cache_p = cache_dir / f"vllm_mmlu_pro_{n_items}_{cand_tag}.json"

    def _load_valid(p: Path, src: str) -> dict[str, Any] | None:
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("model_source") == src and d.get("prompt_sha256") == p_sha and len(d.get("outputs", [])) == n_items:
            return d
        return None

    base_res = _load_valid(base_cache_p, BASE_MODEL_ID)
    if base_res is None:
        base_res = run_mmlu_pro_vllm_b200.remote(BASE_MODEL_ID, msgs_list)
        base_cache_p.write_text(json.dumps(base_res, ensure_ascii=False), encoding="utf-8")

    cand_res = _load_valid(cand_cache_p, cand_rel)
    if cand_res is None:
        cand_res = run_mmlu_pro_vllm_b200.remote(cand_rel, msgs_list)
        cand_cache_p.write_text(json.dumps(cand_res, ensure_ascii=False), encoding="utf-8")

    def _score(outs: list[str]) -> tuple[list[float], dict[str, Any]]:
        scores: list[float] = []
        parsed = 0
        by_cat: dict[str, list[float]] = {}
        for r, raw in zip(rows, outs):
            pred = extract_mmlu_pro_choice(raw)
            if pred is not None:
                parsed += 1
            gold = str(r.get("answer") or "").strip().upper()
            ok = 1.0 if pred == gold else 0.0
            scores.append(ok)
            by_cat.setdefault(str(r.get("category") or "unknown"), []).append(ok)
        return scores, {
            "n": len(rows),
            "parse_rate": round(parsed / max(1, len(rows)), 4),
            "accuracy": round(sum(scores) / max(1, len(scores)), 4),
            "by_category": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat.items())},
        }

    base_scores, base_stats = _score(base_res["outputs"])
    cand_scores, cand_stats = _score(cand_res["outputs"])
    ci = paired_bootstrap_ci(base_scores, cand_scores, n_boot=2000, seed=42)

    check_modal_budget(extra_est_usd=0.0, require_zero_billed=True)
    report = {
        "benchmark": "TIGER-Lab/MMLU-Pro",
        "split": "test",
        "n_items": n_items,
        "seed": 42,
        "max_model_len": 8192,
        "max_tokens": 1536,
        "base_model": BASE_MODEL_ID,
        "candidate_model": cand_rel,
        "base_gen_seconds": base_res.get("gen_seconds"),
        "candidate_gen_seconds": cand_res.get("gen_seconds"),
        "base_qwen4": base_stats,
        "candidate": cand_stats,
        "paired_bootstrap": ci,
    }
    out_p = repo_root / "projects/sessionwiki_jev" / report_name
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="MMLU-Pro-200 Eval on Modal B200")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))

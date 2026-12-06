#!/usr/bin/env python3
"""Build decontaminated user-only prompts and self-distill on-policy Qwen4 replay on HF Jobs."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.sessionwiki_jev import eval_final_track2_modal as ef
from projects.sessionwiki_jev import eval_mmlu_pro_modal as mp

_HALO_ROOT = Path.home() / "halo-competition"
_DEFAULT_RAW_DIR = _HALO_ROOT / "local_data/track2_raw_s1a"
_DEFAULT_WS_DIR = _HALO_ROOT / "local_data/track2_workspaces"
_DEFAULT_V2_DIR = _HALO_ROOT / "local_data/track2_v2"
_DEFAULT_PROMPTS_JSON = _DEFAULT_V2_DIR / "s25_v3_self_distill_prompts.json"

TARGET_COUNTS = {
    "gsm8k_onpolicy": 350,
    "mmlu_aux_onpolicy": 450,
    "general_chat_onpolicy": 250,
}


def format_gsm8k_user_prompt(question: str) -> str:
    return f"{question.strip()}\nSolve step by step and end with #### <number>."


def format_mmlu_aux_user_prompt(question: str, choices: list[str]) -> str:
    opts = "\n".join(f"{chr(65 + i)}) {str(c).strip()}" for i, c in enumerate(choices))
    return (
        "Answer the following multiple choice question. Think step by step and end your response "
        'with "Answer: (X)" where X is the single letter (A-D) of the correct option.\n\n'
        f"Question: {question.strip()}\nOptions:\n{opts}"
    )


def keep_distilled_output(pool: str, out: str, meta: dict[str, Any]) -> bool:
    txt = str(out or "").strip()
    if pool == "gsm8k_onpolicy":
        gold_num = str(meta.get("gold_num") or "")
        return (
            bool(gold_num)
            and ef._extract_gsm8k_num(txt) == gold_num
            and "####" in txt
            and "$$" not in txt
            and len(txt) >= 40
        )
    if pool == "mmlu_aux_onpolicy":
        gold_letter = str(meta.get("gold_letter") or "")
        return (
            bool(gold_letter)
            and mp.extract_mmlu_pro_choice(txt) == gold_letter
            and len(txt) >= 200
            and "</think>" not in txt
        )
    if pool == "general_chat_onpolicy":
        return 80 <= len(txt) <= 2200 and "$$" not in txt and "</think>" not in txt
    raise ValueError(f"Unknown pool: {pool!r}")


def _extract_holdout_strings(jsonl_path: Path) -> list[str]:
    texts: list[str] = []
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Missing holdout file: {jsonl_path}")
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        parts: list[str] = []
        for k in ("rendered_transcript", "transcript", "prompt", "question"):
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                parts.append(v.strip())
        if isinstance(row.get("sessions"), list):
            for s in row["sessions"]:
                if isinstance(s, dict):
                    for turn in s.get("turns") or []:
                        if isinstance(turn, dict) and turn.get("content"):
                            parts.append(str(turn["content"]))
                elif isinstance(s, str):
                    parts.append(s)
        if not parts:
            parts.append(json.dumps(row, ensure_ascii=False))
        texts.append("\n".join(parts))
    return texts


def _load_prompt_decontaminator(ws_dir: Path, v2_dir: Path) -> tuple[Any, dict[str, int], dict[str, int]]:
    from projects.common.decontaminate import Decontaminator

    dec = Decontaminator(lsh_threshold=0.35, num_perm=128)
    core_counts = dec.load_core_eval_benchmarks()
    extra_files = {
        "realworld_mem_eval_120.jsonl": v2_dir / "realworld_mem_eval_120.jsonl",
        "locked_eval_300.jsonl": ws_dir / "locked_eval_300.jsonl",
        "oss_grounded_eval_40.jsonl": ws_dir / "oss_grounded_eval_40.jsonl",
        "cal_200.jsonl": ws_dir / "cal_200.jsonl",
    }
    extra_counts: dict[str, int] = {}
    for name, path in extra_files.items():
        texts = _extract_holdout_strings(path)
        dec.add_holdout_texts(name, texts)
        extra_counts[name] = len(texts)
    return dec, core_counts, extra_counts


def build_prompts(
    *,
    out_json: Path,
    ws_dir: Path = _DEFAULT_WS_DIR,
    v2_dir: Path = _DEFAULT_V2_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    from datasets import load_dataset

    dec, core_counts, extra_counts = _load_prompt_decontaminator(ws_dir, v2_dir)
    removed_counts: Counter[str] = Counter()
    seen_prompts: set[str] = set()
    items: list[dict[str, Any]] = []

    def _can_keep(pool_name: str, prompt_txt: str) -> bool:
        if prompt_txt in seen_prompts:
            return False
        hit = dec.check_text(prompt_txt)
        if hit is not None:
            removed_counts[pool_name] += 1
            return False
        seen_prompts.add(prompt_txt)
        return True

    # 1. GSM8K train (350)
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_idxs = list(range(len(ds_gsm)))
    random.Random(seed).shuffle(gsm_idxs)
    gsm_kept = 0
    for idx in gsm_idxs:
        if gsm_kept >= TARGET_COUNTS["gsm8k_onpolicy"]:
            break
        row = ds_gsm[idx]
        q = str(row.get("question") or "").strip()
        ans = str(row.get("answer") or "").strip()
        gold_num = ef._extract_gsm8k_num(ans)
        if not q or not gold_num:
            continue
        prompt = format_gsm8k_user_prompt(q)
        if not _can_keep("gsm8k_onpolicy", prompt):
            continue
        items.append({
            "id": f"gsm8k_onpolicy:{idx}",
            "pool": "gsm8k_onpolicy",
            "prompt": prompt,
            "meta": {"gold_num": gold_num, "source": "openai/gsm8k:train", "idx": int(idx)},
        })
        gsm_kept += 1
    assert gsm_kept == TARGET_COUNTS["gsm8k_onpolicy"], f"Only kept {gsm_kept} gsm8k prompts"

    # 2. cais/mmlu auxiliary_train (450)
    ds_mmlu = load_dataset("cais/mmlu", "auxiliary_train", split="train")
    mmlu_idxs = list(range(len(ds_mmlu)))
    random.Random(seed + 1).shuffle(mmlu_idxs)
    mmlu_kept = 0
    for idx in mmlu_idxs:
        if mmlu_kept >= TARGET_COUNTS["mmlu_aux_onpolicy"]:
            break
        raw = ds_mmlu[idx]
        row = raw.get("train", raw) if isinstance(raw, dict) else raw
        q = str(row.get("question") or "").strip()
        choices = row.get("choices") or []
        ans = row.get("answer")
        if not q or not isinstance(choices, list) or len(choices) != 4 or ans is None:
            continue
        ans_idx = int(ans)
        if not (0 <= ans_idx < 4):
            continue
        prompt = format_mmlu_aux_user_prompt(q, [str(c) for c in choices])
        if not (20 <= len(prompt) <= 4000):
            continue
        if not _can_keep("mmlu_aux_onpolicy", prompt):
            continue
        items.append({
            "id": f"mmlu_aux_onpolicy:{idx}",
            "pool": "mmlu_aux_onpolicy",
            "prompt": prompt,
            "meta": {
                "gold_letter": chr(65 + ans_idx),
                "source": "cais/mmlu:auxiliary_train",
                "idx": int(idx),
            },
        })
        mmlu_kept += 1
    assert mmlu_kept == TARGET_COUNTS["mmlu_aux_onpolicy"], f"Only kept {mmlu_kept} mmlu_aux prompts"

    # 3. general_chat_onpolicy (125 HelpSteer2 + 125 UltraChat)
    ds_hs = load_dataset("nvidia/HelpSteer2", split="train")
    hs_idxs = list(range(len(ds_hs)))
    random.Random(seed + 2).shuffle(hs_idxs)
    hs_kept = 0
    for idx in hs_idxs:
        if hs_kept >= 125:
            break
        row = ds_hs[idx]
        if int(row.get("helpfulness") or 0) < 3 or int(row.get("correctness") or 0) < 3:
            continue
        prompt = str(row.get("prompt") or "").strip()
        if not (20 <= len(prompt) <= 1200):
            continue
        if not _can_keep("general_chat_onpolicy", prompt):
            continue
        items.append({
            "id": f"general_chat_hs2:{idx}",
            "pool": "general_chat_onpolicy",
            "prompt": prompt,
            "meta": {"source": "nvidia/HelpSteer2:train", "idx": int(idx)},
        })
        hs_kept += 1
    assert hs_kept == 125, f"Only kept {hs_kept} HelpSteer2 prompts"

    ds_uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
    uc_idxs = list(range(len(ds_uc)))
    random.Random(seed + 3).shuffle(uc_idxs)
    uc_kept = 0
    for idx in uc_idxs:
        if uc_kept >= 125:
            break
        row = ds_uc[idx]
        msgs = row.get("messages") or []
        if not msgs or msgs[0].get("role") != "user":
            continue
        prompt = str(msgs[0].get("content") or "").strip()
        if not (20 <= len(prompt) <= 1200):
            continue
        if not _can_keep("general_chat_onpolicy", prompt):
            continue
        items.append({
            "id": f"general_chat_uc:{idx}",
            "pool": "general_chat_onpolicy",
            "prompt": prompt,
            "meta": {"source": "HuggingFaceH4/ultrachat_200k:train_sft", "idx": int(idx)},
        })
        uc_kept += 1
    assert uc_kept == 125, f"Only kept {uc_kept} UltraChat prompts"

    pool_counts = dict(Counter(it["pool"] for it in items))
    payload = {
        "seed": seed,
        "base_model": "Qwen/Qwen4-35B-A3B",
        "counts": pool_counts,
        "total_prompts": len(items),
        "decontamination": {
            "core_holdout_counts": core_counts,
            "extra_holdout_counts": extra_counts,
            "removed_during_sampling": dict(removed_counts),
        },
        "items": items,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {k: v for k, v in payload.items() if k != "items"}


def run_vllm_job(args: argparse.Namespace) -> dict[str, Any]:
    repo_dir = Path(args.repo_dir)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from vllm import EngineArgs, LLM, SamplingParams
    from vllm.model_executor.models import ModelRegistry

    from projects.sessionwiki_jev import modal_qwen4_common as mq4

    prompts_path = Path(args.prompts_json)
    payload = json.loads(prompts_path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = payload["items"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    work_dir = Path("/tmp/s25_self_distill_work")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    hf_tok = os.environ.get("HF_TOKEN") or None
    t0 = time.perf_counter()
    local_base = work_dir / "base_model"
    snapshot_download(args.base_model, local_dir=str(local_base), token=hf_tok)
    dl_sec = round(time.perf_counter() - t0, 2)
    print(f"[s25-distill] downloaded {args.base_model} in {dl_sec}s", flush=True)

    native_vllm = "Qwen4MoeForConditionalGeneration" in set(ModelRegistry.get_supported_archs())
    cfg = json.loads((local_base / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") == "qwen4_moe" and not native_vllm:
        served_model = str(mq4.prepare_vllm_qwen4_alias(str(local_base), alias_dir=str(work_dir / "base_alias")))
    else:
        served_model = str(local_base)

    tok = AutoTokenizer.from_pretrained(served_model, trust_remote_code=False)
    eos_id = int(tok.convert_tokens_to_ids("<|im_end|>") or tok.eos_token_id or 248046)
    pad_id = int(tok.convert_tokens_to_ids("<|endoftext|>") or tok.pad_token_id or 248044)

    llm_extra: dict[str, Any] = {}
    if "moe_backend" in inspect.signature(EngineArgs).parameters:
        llm_extra["moe_backend"] = "triton"

    llm = LLM(
        model=served_model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=8192,
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.90,
        enforce_eager=True,
        enable_prefix_caching=True,
        **llm_extra,
    )

    pool_max_tokens = {
        "gsm8k_onpolicy": 384,
        "mmlu_aux_onpolicy": 1536,
        "general_chat_onpolicy": 768,
    }

    kept_rows: list[dict[str, Any]] = []
    pool_stats: dict[str, dict[str, Any]] = {}
    t_gen0 = time.perf_counter()

    for pool_name in ("gsm8k_onpolicy", "mmlu_aux_onpolicy", "general_chat_onpolicy"):
        pool_items = [it for it in items if it["pool"] == pool_name]
        rendered = [
            tok.apply_chat_template(
                [{"role": "user", "content": it["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for it in pool_items
        ]
        sp = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=pool_max_tokens[pool_name],
            seed=42,
            stop_token_ids=[eos_id, pad_id],
        )
        t_p0 = time.perf_counter()
        outs = llm.generate(rendered, sp)
        gen_texts = [o.outputs[0].text if o.outputs else "" for o in outs]
        kept_cnt = 0
        for it, raw_out in zip(pool_items, gen_texts):
            if keep_distilled_output(pool_name, raw_out, it["meta"]):
                kept_rows.append({
                    "id": it["id"],
                    "pool": pool_name,
                    "prompt": it["prompt"],
                    "response": raw_out.strip(),
                    "meta": it["meta"],
                })
                kept_cnt += 1
        pool_stats[pool_name] = {
            "total": len(pool_items),
            "kept": kept_cnt,
            "keep_rate": round(kept_cnt / max(1, len(pool_items)), 4),
            "max_tokens": pool_max_tokens[pool_name],
            "gen_seconds": round(time.perf_counter() - t_p0, 2),
        }
        print(f"[s25-distill] {pool_name}: {pool_stats[pool_name]}", flush=True)

    jsonl_path = out_dir / "onpolicy_general_replay.jsonl"
    jsonl_tmp = out_dir / "onpolicy_general_replay.jsonl.tmp"
    with jsonl_tmp.open("w", encoding="utf-8") as fh:
        for row in kept_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    jsonl_tmp.replace(jsonl_path)

    report = {
        "status": "ok",
        "base_model": args.base_model,
        "download_seconds": dl_sec,
        "total_gen_seconds": round(time.perf_counter() - t_gen0, 2),
        "total_prompts": len(items),
        "total_kept": len(kept_rows),
        "by_pool": pool_stats,
        "out_jsonl": str(jsonl_path),
    }
    report_path = out_dir / "onpolicy_general_replay_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    shutil.rmtree(work_dir, ignore_errors=True)
    return report


def run_self_test() -> dict[str, Any]:
    p_gsm = format_gsm8k_user_prompt("Janet has 3 apples and buys 4 more.")
    assert p_gsm.endswith("Solve step by step and end with #### <number>.")
    p_mmlu = format_mmlu_aux_user_prompt("What is 2+2?", ["1", "2", "3", "4"])
    assert 'Answer: (X)' in p_mmlu and "D) 4" in p_mmlu

    assert keep_distilled_output(
        "gsm8k_onpolicy",
        "Janet starts with 3 apples and adds 4: 3 + 4 = 7 apples.\n\n#### 7",
        {"gold_num": "7"},
    )
    assert not keep_distilled_output("gsm8k_onpolicy", "3 + 4 = 7.\n#### 7.00", {"gold_num": "7"})
    assert not keep_distilled_output("gsm8k_onpolicy", "$$ 3 + 4 = 7 $$\n\n#### 7", {"gold_num": "7"})

    long_mmlu = ("Let us reason step by step across the four answer choices cleanly. " * 4) + "\n\nAnswer: (D)"
    assert keep_distilled_output("mmlu_aux_onpolicy", long_mmlu, {"gold_letter": "D"})
    assert not keep_distilled_output("mmlu_aux_onpolicy", "Answer: (D)", {"gold_letter": "D"})
    assert not keep_distilled_output("mmlu_aux_onpolicy", long_mmlu + "</think>", {"gold_letter": "D"})

    assert keep_distilled_output("general_chat_onpolicy", "Clean concise answer. " * 6, {})
    assert not keep_distilled_output("general_chat_onpolicy", "Short", {})
    assert not keep_distilled_output("general_chat_onpolicy", ("Math $$ x = 1 $$ ") * 8, {})
    return {"status": "self_test_passed", "target_counts": TARGET_COUNTS}


def main() -> None:
    p = argparse.ArgumentParser(description="Build & run Qwen4 on-policy self-distillation for s25_v3")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--build-prompts", action="store_true")
    p.add_argument("--run-vllm", action="store_true")
    p.add_argument("--out_prompts_json", type=Path, default=_DEFAULT_PROMPTS_JSON)
    p.add_argument("--ws_dir", type=Path, default=_DEFAULT_WS_DIR)
    p.add_argument("--v2_dir", type=Path, default=_DEFAULT_V2_DIR)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outputs_root", type=str, default="/outputs")
    p.add_argument("--repo_dir", type=str, default="/outputs/track2_v2/s25_hf_runner/repo")
    p.add_argument("--prompts_json", type=str, default="/outputs/track2_v2/s25_hf_runner/s25_v3_self_distill_prompts.json")
    p.add_argument("--out_dir", type=str, default="/outputs/track2_v2/s25_v3_self_distill")
    p.add_argument("--base_model", type=str, default="Qwen/Qwen4-35B-A3B")
    a = p.parse_args()

    if a.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return
    if a.build_prompts:
        res = build_prompts(out_json=a.out_prompts_json, ws_dir=a.ws_dir, v2_dir=a.v2_dir, seed=a.seed)
        print(json.dumps(res, indent=2))
        return
    if a.run_vllm:
        res = run_vllm_job(a)
        print(json.dumps(res, indent=2))
        return
    p.error("Pass one of --self-test, --build-prompts, or --run-vllm")


if __name__ == "__main__":
    main()

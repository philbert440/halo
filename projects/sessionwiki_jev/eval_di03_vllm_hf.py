"""Blazing-fast HF Jobs H200 vLLM evaluator for Decision Index 0.3/0.4 (2,221 rows, 36 benchmarks).

Outputs official decision_index predictions JSONL (compatible with decision_index.scoring.index02 & report)
for exact apples-to-apples leaderboard comparison on all 36 non-gated Decision Index 0.3 benchmarks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _state_text(state: Any) -> str:
    if isinstance(state, str):
        return state
    if isinstance(state, list):
        parts = []
        for item in state:
            if isinstance(item, dict) and "role" in item and "content" in item:
                parts.append(f"{item['role']}: {item['content']}")
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(parts)
    if isinstance(state, dict):
        return json.dumps(state, ensure_ascii=False)
    return str(state)


def _render_question_prompt(
    qtype: str,
    state_str: str,
    instructions: str,
    criteria: Any,
    verbalizers: list[str],
    prompt_tail: str,
) -> tuple[str, int, int, list[str]]:
    if qtype == "noul":
        if isinstance(criteria, dict):
            f_desc = criteria.get("false") or criteria.get("False") or "false"
            t_desc = criteria.get("true") or criteria.get("True") or "true"
            noul_lines = [f"false: {f_desc}", f"true: {t_desc}"]
        else:
            noul_lines = ["false: false", "true: true"]
        prompt = (
            f"[kind] noul\n"
            f"[state] {state_str}\n"
            f"[question] {instructions}\n"
            f"[options]\n"
            + "\n".join(noul_lines)
            + prompt_tail
        )
        return prompt, 0, 2, ["false", "true"]

    if qtype == "choice":
        assert isinstance(criteria, dict) and len(criteria) >= 2
        keys = list(criteria.keys())
        opt_lines: list[str] = []
        for idx, k in enumerate(keys):
            v = verbalizers[8 + idx]
            desc = criteria[k]
            if desc is None or str(desc) == str(k):
                opt_lines.append(f"{v}: {k}")
            elif isinstance(desc, str):
                opt_lines.append(f"{v}: {k}: {desc}")
            else:
                opt_lines.append(f"{v}: {k}: {json.dumps(desc, ensure_ascii=False)}")
        prompt = (
            f"[kind] choice\n"
            f"[state] {state_str}\n"
            f"[question] {instructions}\n"
            f"[options]\n"
            + "\n".join(opt_lines)
            + prompt_tail
        )
        return prompt, 8, 8 + len(keys), keys

    raise ValueError(f"Unsupported question type: {qtype}")


def _softmax_from_logprobs(
    lp_dict: dict[int, Any],
    slot_tids: list[int],
    temp: float,
) -> list[float]:
    raw_vals: list[float | None] = []
    present: list[float] = []
    for tid in slot_tids:
        entry = lp_dict.get(tid)
        if entry is None:
            raw_vals.append(None)
        else:
            val = float(entry.logprob if hasattr(entry, "logprob") else entry)
            raw_vals.append(val)
            present.append(val)
    floor = (min(present) - 10.0) if present else -30.0
    logits = [(v if v is not None else floor) / max(1e-4, temp) for v in raw_vals]
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps) or 1.0
    return [x / s for x in exps]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF model repo or local path")
    p.add_argument("--rows-jsonl", required=True, help="di03_s50_rows.jsonl path")
    p.add_argument("--decision-head", required=True, help="decision_head.json path")
    p.add_argument("--out-jsonl", required=True, help="Output predictions JSONL path")
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    args = p.parse_args()

    import inspect
    import tempfile
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.models import ModelRegistry
    from projects.sessionwiki_jev import modal_qwen4_common as mq4

    head = json.loads(Path(args.decision_head).read_text(encoding="utf-8"))
    verbalizers: list[str] = head["verbalizers"]
    verbalizer_ids: list[int] = [int(x) for x in head["verbalizer_ids"]]
    prompt_tail: str = str(head.get("prompt_tail") or "\n[decision]")
    temps = head.get("temperatures") or {}
    t_noul = float(temps.get("noul", 1.0))
    ch_a = float(temps.get("choice_log_a", 0.0))
    ch_b = float(temps.get("choice_log_b", 0.0))

    rows = [json.loads(l) for l in Path(args.rows_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[di03-vllm] loaded {len(rows)} benchmark rows, model={args.model}", flush=True)

    model_src = Path(args.model)
    served_model = args.model
    alias_tmp = None
    if not model_src.is_dir():
        from huggingface_hub import snapshot_download
        dl_tmp = tempfile.mkdtemp(prefix="di_model_")
        print(f"[di03-vllm] snapshot_download {args.model} -> {dl_tmp}", flush=True)
        t_dl = time.perf_counter()
        snapshot_download(args.model, local_dir=dl_tmp, token=os.environ.get("HF_TOKEN") or None)
        print(f"[di03-vllm] downloaded in {time.perf_counter() - t_dl:.1f}s", flush=True)
        model_src = Path(dl_tmp)
        served_model = dl_tmp
    native_vllm = "Qwen4MoeForConditionalGeneration" in set(ModelRegistry.get_supported_archs())
    if model_src.is_dir() and (model_src / "config.json").is_file():
        cfg = json.loads((model_src / "config.json").read_text(encoding="utf-8"))
        if cfg.get("model_type") == "qwen4_moe" and not native_vllm:
            alias_tmp = tempfile.mkdtemp(prefix="vllm_qwen4_alias_")
            served_model = str(mq4.prepare_vllm_qwen4_alias(str(model_src), alias_dir=alias_tmp))
            print(f"[di03-vllm] aliased qwen4_moe -> {served_model}", flush=True)

    tok = AutoTokenizer.from_pretrained(served_model, trust_remote_code=False)
    tail_ids = tok.encode(prompt_tail, add_special_tokens=False)
    max_prompt_toks = args.max_model_len - 16

    # Flatten all questions across all rows into one batched vLLM call
    flat_prompts: list[list[int]] = []
    flat_meta: list[tuple[int, str, str, int, int, list[str]]] = []
    for row_idx, r in enumerate(rows):
        state_str = _state_text(r.get("state", ""))
        questions = r.get("questions") or {}
        for qid, q in questions.items():
            qtype = str(q.get("type") or "")
            instr = str(q.get("instructions") or "")
            crit = q.get("criteria")
            prompt, lo, hi, keys = _render_question_prompt(qtype, state_str, instr, crit, verbalizers, prompt_tail)
            ids = tok.encode(prompt, add_special_tokens=False)
            if len(ids) > max_prompt_toks:
                keep_body = max_prompt_toks - len(tail_ids)
                ids = ids[:keep_body] + tail_ids
            flat_prompts.append(ids)
            flat_meta.append((row_idx, qid, qtype, lo, hi, keys))

    print(f"[di03-vllm] total flattened System-1 prompts: {len(flat_prompts)}", flush=True)

    llm_extra: dict[str, Any] = {}
    if "moe_backend" in inspect.signature(EngineArgs).parameters:
        llm_extra["moe_backend"] = "triton"

    t0 = time.perf_counter()
    llm = LLM(
        model=served_model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        max_logprobs=264,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        enforce_eager=True,
        trust_remote_code=False,
        **llm_extra,
    )
    load_sec = time.perf_counter() - t0
    print(f"[di03-vllm] vLLM loaded in {load_sec:.1f}s", flush=True)

    t1 = time.perf_counter()
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=256)
    prompt_inputs = [{"prompt_token_ids": ids} for ids in flat_prompts]
    outputs = llm.generate(prompt_inputs, sampling_params=sp, use_tqdm=True)
    gen_sec = time.perf_counter() - t1
    print(f"[di03-vllm] scored {len(outputs)} prompts in {gen_sec:.1f}s ({len(outputs)/max(1e-3, gen_sec):.1f} req/s)", flush=True)

    answers_by_row: list[dict[str, Any]] = [{} for _ in range(len(rows))]
    for out, (row_idx, qid, qtype, lo, hi, keys) in zip(outputs, flat_meta):
        lp_dict = out.outputs[0].logprobs[0] if (out.outputs and out.outputs[0].logprobs) else {}
        slot_tids = verbalizer_ids[lo:hi]
        if qtype == "noul":
            probs = _softmax_from_logprobs(lp_dict, slot_tids, t_noul)
            answers_by_row[row_idx][qid] = {"type": "noul", "noul": float(probs[1])}
        else:
            ar = hi - lo
            t_ch = math.exp(max(-6.0, min(6.0, ch_a + ch_b * math.log(max(2, ar)))))
            probs = _softmax_from_logprobs(lp_dict, slot_tids, t_ch)
            best_i = max(range(len(probs)), key=lambda i: probs[i])
            answers_by_row[row_idx][qid] = {
                "type": "choice",
                "choice": keys[best_i],
                "probabilities": {k: float(pr) for k, pr in zip(keys, probs)},
            }

    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat()
    with out_p.open("w", encoding="utf-8") as fh:
        for r, ans in zip(rows, answers_by_row):
            e = r["_evaluation"]
            rec = {
                "run_id": e["run_id"],
                "catalog_id": e["catalog_id"],
                "benchmark": e.get("benchmark"),
                "group_id": e["group_id"],
                "status": "ok",
                "total_wall_ms": round(1000.0 * gen_sec / max(1, len(rows)), 2),
                "response": {"model": args.model, "answers": ans},
                "timestamp": stamp,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[di03-vllm] wrote {len(rows)} predictions to {out_p}", flush=True)


if __name__ == "__main__":
    main()

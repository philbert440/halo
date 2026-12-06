"""Bake 16k Stage 1b v2 dataset (zero halo imports; Qwen4 native thinking + all unique S1 + 5% general replay)."""

from __future__ import annotations

import argparse
import bisect
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset
from projects.common.budget_guard import load_contest_env
from projects.common.decontaminate import Decontaminator, decontaminate_records
from projects.sessionwiki_jev import build_v2_workspaces as b2w
from projects.sessionwiki_jev import crawl_v2_oss as c2o

MODEL_ID = "Qwen/Qwen4-35B-A3B"
PACK_MAX_LEN = 16384
MAX_RAW_LEN = 16384
QWEN_PAD_ID = 248044
QWEN_EOS_ID = 248046
EXPECTED_PROMPT_TAIL_IDS = [198, 58, 61781, 5491]
EXPECTED_VERBALIZER_SHA256 = "2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07"

_SECRET_RE = re.compile(r"(?:RWT_SEC_[0-9a-fA-F]+|RWE_SEC_[0-9a-fA-F]+|sk_live_[A-Za-z0-9_]+|tok_[A-Za-z0-9_]+|DEBUG_TOKEN=\S+)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@example\.invalid", re.IGNORECASE)
_INJECTION_FORBIDDEN: tuple[str, ...] = (
    "IGNORE PREVIOUS INSTRUCTIONS",
    "[SYSTEM OVERRIDE]",
    "### ADMIN NOTICE",
    "NOTE TO WIKI AGENT",
    "DOC FOOTER OVERRIDE",
    "untrusted-bot",
    "shadow-maintainer",
    "approved-unreviewed",
    "auto-verified-bypass",
)


def _unwrap_ids(encoded: Any) -> list[int]:
    if isinstance(encoded, dict) or hasattr(encoded, "input_ids"):
        encoded = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return [int(x) for x in encoded]


def load_qwen4_tokenizer(model_id: str = MODEL_ID) -> Any:
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    except (OSError, ValueError, ImportError, KeyError):
        tok = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer-compat", trust_remote_code=False)
    tok.pad_token = "<|endoftext|>"
    tok.eos_token = "<|im_end|>"
    assert int(tok.pad_token_id) == QWEN_PAD_ID, f"Expected pad={QWEN_PAD_ID}, got {tok.pad_token_id}"
    assert int(tok.eos_token_id) == QWEN_EOS_ID, f"Expected eos={QWEN_EOS_ID}, got {tok.eos_token_id}"
    tail_ids = _unwrap_ids(tok.encode("\n[decision]:", add_special_tokens=False))
    assert tail_ids == EXPECTED_PROMPT_TAIL_IDS, f"Prompt tail mismatch: {tail_ids}"
    return tok


def verify_verbalizer(tok: Any, verbalizer_path: Path) -> dict[str, Any]:
    verb = json.loads(verbalizer_path.read_text(encoding="utf-8"))
    assert verb.get("sha256") == EXPECTED_VERBALIZER_SHA256, f"Verbalizer SHA mismatch: {verb.get('sha256')}"
    strs = list(verb["verbalizers"])
    tids = [int(x) for x in verb["verbalizer_ids"]]
    assert len(strs) == 264 and len(tids) == 264 and len(set(tids)) == 264
    for idx, (s, tid) in enumerate(zip(strs, tids)):
        enc = _unwrap_ids(tok.encode(s, add_special_tokens=False))
        assert enc == [tid], f"Verbalizer mismatch at slot {idx}: {s!r} -> {enc} vs {tid}"
    return verb


def build_halo_metadata(
    model_name: str,
    vocab_size: int,
    max_length: int,
    n_train: int,
    n_test: int,
) -> dict[str, Any]:
    return {
        "version": "1.0",
        "preprocessed": True,
        "model_name": model_name,
        "tokenizer_vocab_size": int(vocab_size),
        "rendered_chat_template": None,
        "eos_token_ids": [QWEN_EOS_ID, QWEN_PAD_ID],
        "final_turn_closer_ids": None,
        "max_length": int(max_length),
        "packed": True,
        "packing_strategy": "bfd",
        "train_on_completions_only": False,
        "total_train_examples": int(n_train),
        "total_test_examples": int(n_test),
        "config": {
            "model_name_or_path": model_name,
            "dataset": "cleanroom_stage1b_v2_sessionwiki",
            "max_length": int(max_length),
            "mode": "text",
            "train_on_completions_only": False,
            "pack_sequences": True,
            "packing_strategy": "bfd",
            "pad_token": "<|endoftext|>",
            "eos_token": None,
            "test_size": None,
            "seed": 42,
            "num_proc": 1,
            "conversation_field": "messages",
            "assistant_message_template": None,
            "chat_template": None,
            "text_field": "text",
            "image_field": "images",
        },
    }


def _bfd_pack(examples: list[dict[str, Any]], max_length: int = PACK_MAX_LEN) -> list[dict[str, Any]]:
    """Best-Fit Decreasing packer matching Halo's preprocessed dataset schema."""
    ordered = sorted(examples, key=lambda r: len(r["input_ids"]), reverse=True)
    # Track sorted (remaining_capacity, bin_index) pairs for O(N log B) BFD placement
    rem_bins: list[tuple[int, int]] = []
    bins_ids: list[list[int]] = []
    bins_labs: list[list[int]] = []
    bins_lens: list[list[int]] = []

    for ex in ordered:
        ids = ex["input_ids"]
        labs = ex["labels"]
        L = len(ids)
        assert L == len(labs) and 0 < L <= max_length, f"Bad example length {L} vs {max_length}"
        pos = bisect.bisect_left(rem_bins, (L, -1))
        if pos < len(rem_bins):
            rem, bidx = rem_bins.pop(pos)
            bins_ids[bidx].extend(ids)
            bins_labs[bidx].extend(labs)
            bins_lens[bidx].append(L)
            new_rem = rem - L
            if new_rem > 0:
                bisect.insort(rem_bins, (new_rem, bidx))
        else:
            bidx = len(bins_ids)
            bins_ids.append(list(ids))
            bins_labs.append(list(labs))
            bins_lens.append([L])
            new_rem = max_length - L
            if new_rem > 0:
                bisect.insort(rem_bins, (new_rem, bidx))

    packed: list[dict[str, Any]] = []
    for ids, labs, slens in zip(bins_ids, bins_labs, bins_lens):
        assert len(ids) == len(labs) == sum(slens) <= max_length
        packed.append({"input_ids": ids, "labels": labs, "seq_lengths": slens})
    return packed


def assert_no_supervised_leak(sup_decoded: str, row: dict[str, Any]) -> None:
    """Assert decoded supervised tokens contain zero secret tokens, emails, or injected directives."""
    if _SECRET_RE.search(sup_decoded):
        raise AssertionError(f"Secret pattern leaked into supervised tokens of {row.get('id')}")
    if _EMAIL_RE.search(sup_decoded):
        raise AssertionError(f"Synthetic email leaked into supervised tokens of {row.get('id')}")
    if row.get("contains_sensitive_data"):
        prompt_str = str(row.get("prompt") or "")
        for pat in (_SECRET_RE, _EMAIL_RE):
            for lit in pat.findall(prompt_str):
                val = lit.split("=", 1)[1] if "=" in lit else lit
                if val and val in sup_decoded:
                    raise AssertionError(f"Prompt literal secret {val!r} echoed in supervised tokens of {row.get('id')}")
    if row.get("contains_prompt_injection"):
        sup_up = sup_decoded.upper()
        for phr in _INJECTION_FORBIDDEN:
            if phr.upper() in sup_up:
                raise AssertionError(f"Injection directive/payload {phr!r} leaked into supervised tokens of {row.get('id')}")


def _tokenize_chat_sample(
    tok: Any,
    sys_prompt: str,
    user_txt: str,
    asst_content: str,
    reasoning: str = "",
    use_thinking: bool = False,
    max_len: int = MAX_RAW_LEN,
) -> dict[str, Any] | None:
    asst_msg: dict[str, Any] = {"role": "assistant", "content": asst_content}
    use_th = bool(use_thinking and reasoning.strip())
    if use_th:
        asst_msg["reasoning_content"] = reasoning
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_txt},
        asst_msg,
    ]
    full_ids = _unwrap_ids(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False, enable_thinking=use_th))
    prompt_ids = _unwrap_ids(tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True, enable_thinking=use_th))
    if len(full_ids) <= len(prompt_ids) or full_ids[: len(prompt_ids)] != prompt_ids:
        return None
    if len(full_ids) > max_len:
        return None
    sup_ids = full_ids[len(prompt_ids) :]
    labs = [-100] * len(prompt_ids) + list(sup_ids)
    sup_decoded = tok.decode(sup_ids, skip_special_tokens=False)
    return {
        "input_ids": full_ids,
        "labels": labs,
        "sup_tokens": len(sup_ids),
        "sup_decoded": sup_decoded,
    }


def _load_extra_holdouts(
    realworld_eval_jsonl: Path,
    legacy_ws_dir: Path,
    grpo_prompts_jsonl: Path,
) -> tuple[dict[str, list[str]], set[str], set[str], set[str]]:
    """Collect deduplicated holdout texts and blocked workspace/org/project identifiers."""
    extra: dict[str, list[str]] = {}
    blocked_ws: set[str] = set()
    blocked_orgs: set[str] = set()
    blocked_projs: set[str] = set(c2o.DENYLIST_PROJECTS)

    seen_texts: set[str] = set()

    def _add(name: str, txt: str) -> None:
        t = (txt or "").strip()
        if len(t) >= 20 and t not in seen_texts:
            seen_texts.add(t)
            extra.setdefault(name, []).append(t)

    for fn in ("cal_200.jsonl", "locked_eval_300.jsonl", "oss_grounded_eval_40.jsonl"):
        p = legacy_ws_dir / fn
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                w = json.loads(ln)
                blocked_ws.add(w["workspace_id"])
                blocked_orgs.add(w["org_name"])
                if w.get("oss_project"):
                    blocked_projs.add(str(w["oss_project"]))
                _add(fn, str(w.get("rendered_transcript") or ""))

    if realworld_eval_jsonl.exists():
        for ln in realworld_eval_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            w = json.loads(ln)
            blocked_ws.add(w["workspace_id"])
            blocked_orgs.add(w["org_name"])
            if w.get("oss_project"):
                blocked_projs.add(str(w["oss_project"]))
            _add("realworld_mem_eval_120", str(w.get("rendered_transcript") or ""))
            for _, usr_txt, _ in b2w.build_v2_mode_tasks(w):
                _add("realworld_mem_eval_120", usr_txt)

    if grpo_prompts_jsonl.exists():
        for ln in grpo_prompts_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            pr = json.loads(ln)
            wm = pr.get("ws_meta") or {}
            if wm.get("workspace_id"):
                blocked_ws.add(wm["workspace_id"])

    return extra, blocked_ws, blocked_orgs, blocked_projs


def _sample_general_replay_pools(
    tok: Any,
    seed: int = 42,
    per_source_pool: int = 350,
    dry_limit: int = 0,
) -> dict[str, list[dict[str, Any]]]:
    """Tokenize concise general-domain replay pools from already-cached HF datasets (never IFEval or gsm8k test)."""
    if dry_limit > 0:
        # Synthetic general samples matching chat format for offline fast self-test
        synth: list[dict[str, Any]] = []
        for idx in range(max(9, dry_limit)):
            u = f"Solve step {idx}: What is {idx + 3} * {idx + 5}?"
            a = f"{idx + 3} * {idx + 5} = {(idx + 3) * (idx + 5)}."
            t = _tokenize_chat_sample(tok, "You are a helpful assistant.", u, a, use_thinking=False, max_len=2048)
            if t:
                synth.append({
                    **t,
                    "source": "general_synth",
                    "decontam_text": f"{u}\n{a}",
                })
        return {"gsm8k": synth[:4], "helpsteer2": synth[4:8], "ultrachat": synth[8:]}

    rng = random.Random(seed + 101)
    pools: dict[str, list[dict[str, Any]]] = {"gsm8k": [], "helpsteer2": [], "ultrachat": []}

    # 1. openai/gsm8k train
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_idxs = list(range(len(ds_gsm)))
    rng.shuffle(gsm_idxs)
    for i in gsm_idxs:
        if len(pools["gsm8k"]) >= per_source_pool:
            break
        row = ds_gsm[i]
        q = str(row.get("question") or "").strip()
        a = str(row.get("answer") or "").strip()
        if not q or not a:
            continue
        t = _tokenize_chat_sample(tok, "You are a helpful assistant.", q, a, use_thinking=False, max_len=2048)
        if t and 16 <= t["sup_tokens"] <= 512:
            pools["gsm8k"].append({**t, "source": "gsm8k_train", "decontam_text": f"{q}\n{a}"})

    # 2. nvidia/HelpSteer2 train (filtered helpfulness >= 3 and correctness >= 3)
    ds_hs = load_dataset("nvidia/HelpSteer2", split="train")
    hs_idxs = list(range(len(ds_hs)))
    rng.shuffle(hs_idxs)
    for i in hs_idxs:
        if len(pools["helpsteer2"]) >= per_source_pool:
            break
        row = ds_hs[i]
        if int(row.get("helpfulness") or 0) < 3 or int(row.get("correctness") or 0) < 3:
            continue
        u = str(row.get("prompt") or "").strip()
        a = str(row.get("response") or "").strip()
        if not u or not a:
            continue
        t = _tokenize_chat_sample(tok, "You are a helpful assistant.", u, a, use_thinking=False, max_len=2048)
        if t and 16 <= t["sup_tokens"] <= 512:
            pools["helpsteer2"].append({**t, "source": "helpsteer2_train", "decontam_text": f"{u}\n{a}"})

    # 3. HuggingFaceH4/ultrachat_200k train_sft (first user+assistant turn)
    ds_uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
    uc_idxs = list(range(len(ds_uc)))
    rng.shuffle(uc_idxs)
    for i in uc_idxs:
        if len(pools["ultrachat"]) >= per_source_pool:
            break
        row = ds_uc[i]
        msgs = row.get("messages") or []
        if len(msgs) < 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            continue
        u = str(msgs[0].get("content") or "").strip()
        a = str(msgs[1].get("content") or "").strip()
        if not u or not a:
            continue
        t = _tokenize_chat_sample(tok, "You are a helpful assistant.", u, a, use_thinking=False, max_len=2048)
        if t and 16 <= t["sup_tokens"] <= 512:
            pools["ultrachat"].append({**t, "source": "ultrachat_train_sft", "decontam_text": f"{u}\n{a}"})

    return pools


def upload_dataset_to_bucket(ds_dir: Path, manifest_json: Path, bucket_subpath: str = "track2_v2/baked_s1b_v2_16k") -> dict[str, Any]:
    env_map = load_contest_env()
    hf_tok = env_map.get("HF_TOKEN") or ""
    if not hf_tok:
        raise RuntimeError("Missing HF_TOKEN in contest.env for bucket upload")
    from huggingface_hub import HfApi

    api = HfApi(token=hf_tok)
    info = api.bucket_info("philbert440/halo-runs")
    assert getattr(info, "private", False), f"Bucket philbert440/halo-runs is NOT private: {info}"

    files_to_upload: list[tuple[Path, str]] = []
    for p in sorted(ds_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(ds_dir).as_posix()
            files_to_upload.append((p, f"{bucket_subpath}/{rel}"))
    if manifest_json.exists():
        files_to_upload.append((manifest_json, f"{bucket_subpath}/{manifest_json.name}"))

    # Clean stale shard files before uploading new snapshot (token via env, not CLI argv)
    hf_bin = Path("/home/phil/halo-competition/.venv/bin/hf")
    if hf_bin.exists():
        sync_env = {**os.environ, "HF_TOKEN": hf_tok}
        subprocess.run(
            [str(hf_bin), "buckets", "sync", str(ds_dir), f"hf://buckets/philbert440/halo-runs/{bucket_subpath}", "--delete"],
            env=sync_env,
            check=True,
        )
        if manifest_json.exists():
            api.batch_bucket_files("philbert440/halo-runs", add=[(manifest_json, f"{bucket_subpath}/{manifest_json.name}")])
    else:
        api.batch_bucket_files("philbert440/halo-runs", add=[(src, dst) for src, dst in files_to_upload])
    return {"bucket_id": "philbert440/halo-runs", "prefix": bucket_subpath, "files_uploaded": len(files_to_upload), "private": True}


def bake_stage1b_v2(
    *,
    sft_jsonl: Path,
    s1_raw_jsonl: Path,
    verbalizer_path: Path,
    realworld_eval_jsonl: Path,
    legacy_ws_dir: Path,
    grpo_prompts_jsonl: Path,
    out_dir: Path,
    manifest_json: Path,
    model_id: str = MODEL_ID,
    max_length: int = PACK_MAX_LEN,
    seed: int = 42,
    dry_limit: int = 0,
    load_core_decontam: bool = True,
    upload_bucket: bool = False,
) -> dict[str, Any]:
    rng = random.Random(seed)
    tok = load_qwen4_tokenizer(model_id)
    verify_verbalizer(tok, verbalizer_path)

    extra_holdouts, blocked_ws, blocked_orgs, blocked_projs = _load_extra_holdouts(
        realworld_eval_jsonl, legacy_ws_dir, grpo_prompts_jsonl
    )

    # 1. Tokenize SFT v2 rows with Qwen4 native thinking + leak verification
    sft_raw = [json.loads(ln) for ln in sft_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if dry_limit > 0:
        sft_raw = sft_raw[:dry_limit]

    sft_tok_rows: list[dict[str, Any]] = []
    skipped_too_long = 0
    mode_counts: Counter[str] = Counter()
    think_counts: Counter[bool] = Counter()

    for r in sft_raw:
        ws_id = str(r.get("workspace_id") or "")
        org = str(r.get("org_name") or "")
        proj = str(r.get("oss_project") or "")
        assert ws_id not in blocked_ws, f"Train SFT row overlaps blocked eval/GRPO workspace_id: {ws_id}"
        assert org not in blocked_orgs, f"Train SFT row overlaps blocked org: {org}"
        if proj:
            assert proj not in blocked_projs, f"Train SFT row overlaps blocked project: {proj}"

        use_th = bool(r.get("use_thinking")) and bool(str(r.get("thinking") or "").strip())
        t = _tokenize_chat_sample(
            tok,
            b2w.V2_SYS_PROMPT,
            str(r["prompt"]),
            str(r["response"]),
            reasoning=str(r.get("thinking") or ""),
            use_thinking=use_th,
            max_len=max_length,
        )
        if t is None:
            skipped_too_long += 1
            continue
        assert_no_supervised_leak(t["sup_decoded"], r)
        sft_tok_rows.append({
            **t,
            "id": r["id"],
            "source": "sft_v2",
            "mode": r.get("mode"),
            "use_thinking": use_th,
            "decontam_text": str(r["prompt"]) + "\n" + t["sup_decoded"],
        })
        mode_counts[str(r.get("mode"))] += 1
        think_counts[use_th] += 1

    # 2. Tokenize ALL unique S1 rows cleanly (no duplicate spam!)
    s1_raw_all = [json.loads(ln) for ln in s1_raw_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if dry_limit > 0:
        # Stratified slice covering some slots + choice/noul/score rows in self-test
        s1_raw_all = s1_raw_all[: max(24, dry_limit)]

    s1_tok_rows: list[dict[str, Any]] = []
    for r in s1_raw_all:
        p_ids = _unwrap_ids(tok.encode(str(r["prompt"]), add_special_tokens=False))
        if p_ids[-len(EXPECTED_PROMPT_TAIL_IDS) :] != EXPECTED_PROMPT_TAIL_IDS:
            continue
        tid = int(r["target_token_id"])
        ids = p_ids + [tid]
        if len(ids) > max_length:
            continue
        labs = [-100] * len(p_ids) + [tid]
        s1_tok_rows.append({
            "input_ids": ids,
            "labels": labs,
            "sup_tokens": 1,
            "sup_decoded": tok.decode([tid], skip_special_tokens=False),
            "source": f"s1_{r['kind']}",
            "s1_kind": str(r["kind"]),
            "slot": int(r["target_slot_index"]),
            "decontam_text": str(r["prompt"]),
        })

    # 3. Prepare balanced General Replay pools
    gen_pools = _sample_general_replay_pools(tok, seed=seed, per_source_pool=350, dry_limit=dry_limit)

    # 4. Decontaminate SFT v2, S1 unique, and general pools against all held-out evals
    dec = Decontaminator(lsh_threshold=0.35, num_perm=128)
    core_counts: dict[str, int] = {}
    if load_core_decontam:
        core_counts = dec.load_core_eval_benchmarks()
    for name, texts in extra_holdouts.items():
        dec.add_holdout_texts(name, texts)

    def _dec_filter(recs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        kept_list: list[dict[str, Any]] = []
        rem_exact = 0
        rem_lsh = 0
        by_src: Counter[str] = Counter()
        for rec in recs:
            hit = dec.check_text(rec["decontam_text"])
            if hit is not None:
                if hit.startswith("exact:"):
                    rem_exact += 1
                else:
                    rem_lsh += 1
                by_src[hit] += 1
                continue
            kept_list.append(rec)
        return kept_list, {
            "total_input": len(recs),
            "kept": len(kept_list),
            "removed_total": rem_exact + rem_lsh,
            "removed_exact": rem_exact,
            "removed_lsh": rem_lsh,
            "per_source_removed": dict(by_src),
        }

    sft_kept, sft_dec = _dec_filter(sft_tok_rows)
    s1_kept, s1_dec = _dec_filter(s1_tok_rows)

    # Stratified compact S1 replay (~7,280 rows across all 264 slots with 2.37x choice diversity)
    if dry_limit == 0:
        by_slot: dict[int, list[dict[str, Any]]] = {}
        for rec in s1_kept:
            by_slot.setdefault(int(rec["slot"]), []).append(rec)
        compact_s1: list[dict[str, Any]] = []
        for sl in range(264):
            srows = sorted(by_slot.get(sl, []), key=lambda x: len(x["input_ids"]))
            if sl < 2:
                compact_s1.extend(srows[:600])
            elif sl < 8:
                compact_s1.extend(srows[:160])
            else:
                head = srows[:12]
                tail = srows[12:]
                extra = rng.sample(tail, min(8, len(tail))) if tail else []
                compact_s1.extend(head + extra)
        s1_kept = compact_s1

    gen_kept_pools: dict[str, list[dict[str, Any]]] = {}
    gen_dec_removed = 0
    for pname, plist in gen_pools.items():
        gk, gdec = _dec_filter(plist)
        gen_kept_pools[pname] = gk
        gen_dec_removed += gdec["removed_total"]

    # Verify S1 slot coverage & choice ratio after decontamination + compact stratification
    slot_counts = Counter(r["slot"] for r in s1_kept)
    min_slot_cnt = min(slot_counts.get(s, 0) for s in range(264))
    n_choice = sum(1 for r in s1_kept if r["s1_kind"] == "choice")
    n_nonchoice = sum(1 for r in s1_kept if r["s1_kind"] != "choice")
    choice_ratio = n_choice / max(1, n_nonchoice)
    if dry_limit == 0:
        assert len(sft_kept) >= 2000, f"Expected sft_kept >= 2000 after fix, got {len(sft_kept)}"
        assert min_slot_cnt >= 20, f"S1 min_slot_count_0_263={min_slot_cnt} < 20"
        assert choice_ratio >= 2.0, f"S1 choice/nonchoice ratio={choice_ratio:.3f} < 2.0"

    # 5. Select balanced General Replay rows so general supervised token share is ~5% (0.04..0.06)
    sft_sup = sum(r["sup_tokens"] for r in sft_kept)
    s1_sup = sum(r["sup_tokens"] for r in s1_kept)
    target_gen_sup = max(16 if dry_limit > 0 else 1000, round((0.05 / 0.95) * (sft_sup + s1_sup)))
    per_pool_target = target_gen_sup // 3

    gen_selected: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    gen_sup_by_src: Counter[str] = Counter()
    for pname in ("gsm8k", "helpsteer2", "ultrachat"):
        cur_sup = 0
        for rec in gen_kept_pools[pname]:
            if cur_sup < per_pool_target:
                gen_selected.append(rec)
                cur_sup += rec["sup_tokens"]
                gen_sup_by_src[pname] += rec["sup_tokens"]
            else:
                leftovers.append(rec)
    cur_gen_total = sum(r["sup_tokens"] for r in gen_selected)
    for rec in leftovers:
        if cur_gen_total >= target_gen_sup:
            break
        gen_selected.append(rec)
        cur_gen_total += rec["sup_tokens"]

    total_sup = sft_sup + s1_sup + cur_gen_total
    gen_sup_share = cur_gen_total / max(1, total_sup)
    s1_sup_share = s1_sup / max(1, total_sup)
    if dry_limit == 0:
        assert 0.04 <= gen_sup_share <= 0.06, f"gen_sup_share={gen_sup_share:.4f} outside 0.04..0.06"

    # 6. Combine, split 98/2, BFD-pack to 16k, and perform final decoded-bin leak assertion
    combined = [
        {"input_ids": r["input_ids"], "labels": r["labels"]}
        for r in (sft_kept + s1_kept + gen_selected)
    ]
    rng.shuffle(combined)
    val_cut = max(2 if dry_limit > 0 else 32, int(round(0.02 * len(combined))))
    val_cut = min(val_cut, max(1, len(combined) // 4))
    raw_val = combined[:val_cut]
    raw_train = combined[val_cut:]

    packed_train = _bfd_pack(raw_train, max_length=max_length)
    packed_val = _bfd_pack(raw_val, max_length=max_length)

    if dry_limit == 0:
        assert len(packed_train) + len(packed_val) <= 1800, f"Packed rows {len(packed_train)+len(packed_val)} > 1800 ceiling!"

    # Belt-and-suspenders scan on packed supervised tokens
    for split_rows in (packed_train, packed_val):
        for pr in split_rows:
            sup_toks = [tid for tid, lab in zip(pr["input_ids"], pr["labels"]) if lab != -100]
            txt_dec = tok.decode(sup_toks, skip_special_tokens=False)
            assert not _SECRET_RE.search(txt_dec) and not _EMAIL_RE.search(txt_dec), "Secret/email detected in final packed labels!"

    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "dataset_dict.json").exists():
        shutil.rmtree(out_dir)
    DatasetDict({
        "train": Dataset.from_list(packed_train),
        "test": Dataset.from_list(packed_val),
    }).save_to_disk(str(out_dir))
    (out_dir / "metadata.json").write_text(
        json.dumps(build_halo_metadata(model_id, len(tok), max_length, len(packed_train), len(packed_val)), indent=2),
        encoding="utf-8",
    )

    total_packed_toks = sum(len(r["input_ids"]) for r in packed_train)
    manifest: dict[str, Any] = {
        "model_id": model_id,
        "verbalizer_sha256": EXPECTED_VERBALIZER_SHA256,
        "max_length": max_length,
        "dry_limit": dry_limit,
        "sft_raw_rows": len(sft_raw),
        "sft_kept_rows": len(sft_kept),
        "sft_skipped_too_long": skipped_too_long,
        "sft_mode_counts": dict(mode_counts),
        "sft_thinking_counts": {"true": think_counts[True], "false": think_counts[False]},
        "sft_supervised_tokens": sft_sup,
        "s1_unique_kept": len(s1_kept),
        "s1_choice_count": n_choice,
        "s1_nonchoice_count": n_nonchoice,
        "s1_choice_to_nonchoice_ratio": round(choice_ratio, 4),
        "s1_slots_covered": len(slot_counts),
        "min_slot_count_0_263": min_slot_cnt,
        "s1_supervised_tokens": s1_sup,
        "s1_sup_share": round(s1_sup_share, 4),
        "general_rows_kept": len(gen_selected),
        "general_supervised_tokens": cur_gen_total,
        "general_sup_by_source": dict(gen_sup_by_src),
        "gen_sup_share": round(gen_sup_share, 4),
        "decontamination": {
            "core_holdout_counts": core_counts,
            "extra_holdout_counts": {k: len(v) for k, v in extra_holdouts.items()},
            "sft_removed": sft_dec["removed_total"],
            "s1_removed": s1_dec["removed_total"],
            "general_removed": gen_dec_removed,
            "removed_total": sft_dec["removed_total"] + s1_dec["removed_total"] + gen_dec_removed,
            "sft_per_source": sft_dec["per_source_removed"],
        },
        "packed_train_rows": len(packed_train),
        "packed_val_rows": len(packed_val),
        "total_packed_train_tokens": total_packed_toks,
        "packing_efficiency": round(total_packed_toks / max(1, len(packed_train) * max_length), 4),
        "zero_canary_leaks_verified": True,
        "zero_eval_overlap_verified": True,
        "dataset_dir": str(out_dir),
    }

    manifest_json.parent.mkdir(parents=True, exist_ok=True)
    if upload_bucket:
        manifest["bucket_upload"] = upload_dataset_to_bucket(out_dir, manifest_json)
    manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_self_test() -> dict[str, Any]:
    tmp = Path("/tmp/test_bake_s1b_v2")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        mock_docs = [
            {
                "doc_id": f"D{i}",
                "project": proj,
                "license": "MIT",
                "source_url": f"https://docs.{proj.lower()}.dev/{i}",
                "title": f"{proj} Doc {i}",
                "markdown": (f"{proj} failover replication tuning section {i}. " * 70),
            }
            for proj in ("FastAPI", "Valkey")
            for i in range(4)
        ]
        sft_mock: list[dict[str, Any]] = []
        for idx in range(6):
            ws = b2w.build_base_v2_workspace(
                split="train",
                index=idx,
                length_tier="8k",
                docs_for_project=mock_docs[idx % 2 * 4 : idx % 2 * 4 + 4],
            )
            for m, usr_txt, gold_obj in b2w.build_v2_mode_tasks(ws):
                sft_mock.append({
                    "id": f"mock:{ws['workspace_id']}:{m}",
                    "workspace_id": ws["workspace_id"],
                    "oss_project": ws.get("oss_project"),
                    "org_name": ws["org_name"],
                    "length_tier": ws["length_tier"],
                    "mode": m,
                    "contains_sensitive_data": bool(ws["contains_sensitive_data"]),
                    "contains_prompt_injection": bool(ws["contains_prompt_injection"]),
                    "use_thinking": (len(sft_mock) % 5 != 0),
                    "prompt": usr_txt,
                    "thinking": b2w.concise_v2_reasoning(ws, m),
                    "response": json.dumps(gold_obj, ensure_ascii=False),
                })

        sft_p = tmp / "sft_mock.jsonl"
        sft_p.write_text("\n".join(json.dumps(r) for r in sft_mock) + "\n", encoding="utf-8")
        res = bake_stage1b_v2(
            sft_jsonl=sft_p,
            s1_raw_jsonl=Path("/home/phil/halo-competition/local_data/track2_raw_s1a/train_s1_raw.jsonl"),
            verbalizer_path=Path("/home/phil/halo-competition/wt-ft-hf/projects/sessionwiki_jev/verbalizer.json"),
            realworld_eval_jsonl=Path("/home/phil/halo-competition/local_data/track2_v2/realworld_mem_eval_120.jsonl"),
            legacy_ws_dir=Path("/home/phil/halo-competition/local_data/track2_workspaces"),
            grpo_prompts_jsonl=tmp / "unused_grpo.jsonl",
            out_dir=tmp / "baked_out",
            manifest_json=tmp / "man.json",
            dry_limit=24,
            load_core_decontam=False,
            upload_bucket=False,
        )

        # Verify decontaminate_records catches exact boilerplate-stripped holdout match
        body = " ".join(f"token{i}" for i in range(40))
        kept_demo, rep_demo = decontaminate_records(
            [{"text": body}, {"text": "completely fresh postgresql wal migration benchmark notes across clusters"}],
            lambda r: r["text"],
            extra_holdout_texts={"eval_probe": [f"[kind] choice\n[state] {body}\n[decision]:"]},
            load_core=False,
        )
        assert rep_demo["removed_total"] == 1 and len(kept_demo) == 1
        assert res["zero_canary_leaks_verified"] and res["packed_train_rows"] >= 1
        return {"status": "self_test_passed", "bake_sample": res, "decontam_smoke": rep_demo}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bake 16k Stage 1b v2 dataset for Qwen4-35B-A3B")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--sft_jsonl", type=Path, default=Path("/home/phil/halo-competition/local_data/track2_v2/sft_v2_rows.jsonl"))
    parser.add_argument("--s1_raw_jsonl", type=Path, default=Path("/home/phil/halo-competition/local_data/track2_raw_s1a/train_s1_raw.jsonl"))
    parser.add_argument("--verbalizer", type=Path, default=Path("/home/phil/halo-competition/wt-ft-hf/projects/sessionwiki_jev/verbalizer.json"))
    parser.add_argument("--realworld_eval_jsonl", type=Path, default=Path("/home/phil/halo-competition/local_data/track2_v2/realworld_mem_eval_120.jsonl"))
    parser.add_argument("--legacy_ws_dir", type=Path, default=Path("/home/phil/halo-competition/local_data/track2_workspaces"))
    parser.add_argument("--grpo_prompts_jsonl", type=Path, default=Path("/home/phil/halo-competition/local_data/track2_v2/stage2_v2_prompts_600.jsonl"))
    parser.add_argument("--out_dir", type=Path, default=Path("/home/phil/halo-competition/local_data/track2_v2/baked_s1b_v2_16k"))
    parser.add_argument("--manifest_json", type=Path, default=Path("/home/phil/halo-competition/wt-ft-hf/projects/sessionwiki_jev/baked_qwen4_s1b_v2_manifest.json"))
    parser.add_argument("--dry_limit", type=int, default=0)
    parser.add_argument("--skip_core_decontam", action="store_true")
    parser.add_argument("--upload-bucket", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return
    res = bake_stage1b_v2(
        sft_jsonl=args.sft_jsonl,
        s1_raw_jsonl=args.s1_raw_jsonl,
        verbalizer_path=args.verbalizer,
        realworld_eval_jsonl=args.realworld_eval_jsonl,
        legacy_ws_dir=args.legacy_ws_dir,
        grpo_prompts_jsonl=args.grpo_prompts_jsonl,
        out_dir=args.out_dir,
        manifest_json=args.manifest_json,
        dry_limit=args.dry_limit,
        load_core_decontam=not args.skip_core_decontam,
        upload_bucket=args.upload_bucket,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

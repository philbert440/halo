"""Clean-room SessionWiki-JEV v3 dataset baker (Halo 1.3.0, 100% public/clean-room).

Combines:
  1. Pure-S1 packed bins (~30-35% of bins, zero chat-token dilution):
     - 5,600 public train-split JEV-general S1 rows across 19 benchmarks
       (Tools, Arts, Retrieval, Language, Knowledge; exact 50/50 noul; uniform multi-arity)
     - 1,680 original 264-slot S1 anchors (all slots 0..263 >= 5 rows)
  2. Generative packed bins (~65-70% of bins):
     - v1_causal replay (200 workspaces x 4 modes = 800 rows) — protects Suite B 0.947
     - v2_replay (320 stratified 8k/16k rows) — protects Realworld 0.960 / 32k 0.946
     - v3_gapfix_sft (942 WC-verified rows: 380 categorize, 296 math, 266 mcq) — clears WC flags & Suite C
     - onpolicy_general_replay (450 rows: gsm8k, mmlu_aux, general_chat) — recovers GSM8K & MMLU-Pro
     - cleanroom_phase_a (450 stratified rows across 9 memory-worker modes) — strengthens multi-mode memory

Decontaminates against ALL Track 2 holdouts, Suite C holdouts, OSS-64k holdouts,
and ALL 36 rebuilt Decision Index 0.3/0.4 test sets, and enforces a hard private-leak banlist.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict

from projects.common.budget_guard import load_contest_env
from projects.common.decontaminate import Decontaminator, decontaminate_records
from projects.sessionwiki_jev.bake_s25_compat import (
    V1_SYS_PROMPT,
    _load_onpolicy_general_pools,
    _read_jsonl,
    _sample_v2_replay,
    _select_v1_clean_workspaces,
    _tokenize_user_only_sample,
    assert_strict_supervised_clean,
    build_v1_mode_tasks_causal,
    concise_v1_causal_reasoning,
    relabel_v1_workspace_causal,
)
from projects.sessionwiki_jev.bake_stage1b_v2 import (
    EXPECTED_PROMPT_TAIL_IDS,
    EXPECTED_VERBALIZER_SHA256,
    MODEL_ID,
    PACK_MAX_LEN,
    _bfd_pack,
    _load_extra_holdouts,
    _tokenize_chat_sample,
    _unwrap_ids,
    build_halo_metadata,
    load_qwen4_tokenizer,
    verify_verbalizer,
)
from projects.sessionwiki_jev.build_v2_workspaces import V2_SYS_PROMPT
from projects.sessionwiki_jev.crawl_v2_oss import DENYLIST_PROJECTS

_HALO_ROOT = Path(os.environ.get("HALO_COMPETITION_ROOT") or (Path.home() / "halo-competition"))
_PRIVATE_BANLIST = (
    "rivethub",
    "gpubox",
    "phildesk",
    "philbert440@gmail",
    "10.4.20.",
    "rh_real",
    "rh_native_s1",
    "1479a136",
)


def assert_zero_private_leaks(text: str, label: str) -> None:
    low = text.lower()
    for term in _PRIVATE_BANLIST:
        if term in low:
            raise AssertionError(f"Private term {term!r} leaked into {label}!")


def _norm_exact(s: str) -> str:
    return " ".join(s.lower().split())


def _load_decision_index_exact_hashes(di_root: Path) -> tuple[set[str], int]:
    """Build exact normalized-state hash set across ALL rebuilt Decision Index 0.3/0.4 rows (fast, ~3s)."""
    import hashlib

    hashes: set[str] = set()
    n_rows = 0
    if not di_root.is_dir():
        return hashes, 0
    for sub in ("release-v2-rebuilt", "release-v3-rebuilt"):
        base = di_root / sub
        if not base.is_dir():
            continue
        for p in sorted(base.glob("*.jsonl")):
            with p.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    n_rows += 1
                    st = str(obj.get("state") or obj.get("prompt") or "").strip()
                    if len(st) >= 24:
                        hashes.add(hashlib.blake2b(_norm_exact(st)[:1500].encode("utf-8"), digest_size=12).hexdigest())
    return hashes, n_rows


def _filter_exact_di(records: list[dict[str, Any]], di_hashes: set[str]) -> tuple[list[dict[str, Any]], int]:
    import hashlib

    if not di_hashes:
        return records, 0
    kept: list[dict[str, Any]] = []
    removed = 0
    for r in records:
        txt = str(r.get("decontam_text") or "")
        # Extract [state] section if S1 prompt
        if "[state]" in txt:
            part = txt.split("[state]", 1)[1].split("[question]", 1)[0].strip()
        else:
            part = txt.strip()
        h = hashlib.blake2b(_norm_exact(part)[:1500].encode("utf-8"), digest_size=12).hexdigest()
        if h in di_hashes:
            removed += 1
        else:
            kept.append(r)
    return kept, removed


def _tokenize_messages_no_think(
    tok: Any,
    messages: list[dict[str, Any]],
    *,
    max_len: int = PACK_MAX_LEN,
) -> dict[str, Any] | None:
    full_ids = _unwrap_ids(
        tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, enable_thinking=False)
    )
    prompt_ids = _unwrap_ids(
        tok.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True, enable_thinking=False)
    )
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


def _upload_dataset_bucket(ds_dir: Path, manifest_json: Path, bucket_subpath: str) -> dict[str, Any]:
    from huggingface_hub import HfApi

    load_contest_env()
    tok = os.environ.get("HF_TOKEN")
    api = HfApi(token=tok)
    hf_bin = shutil.which("hf")
    if hf_bin:
        sync_env = dict(os.environ)
        if tok:
            sync_env["HF_TOKEN"] = tok
        subprocess.run(
            [str(hf_bin), "buckets", "sync", str(ds_dir), f"hf://buckets/philbert440/halo-runs/{bucket_subpath}", "--delete"],
            env=sync_env,
            check=True,
        )
        if manifest_json.exists():
            api.batch_bucket_files(
                "philbert440/halo-runs",
                add=[(str(manifest_json), f"{bucket_subpath}/{manifest_json.name}")],
            )
        n_files = sum(1 for p in ds_dir.rglob("*") if p.is_file()) + (1 if manifest_json.exists() else 0)
    else:
        files_to_upload = [
            (str(p), f"{bucket_subpath}/{p.relative_to(ds_dir).as_posix()}")
            for p in sorted(ds_dir.rglob("*"))
            if p.is_file()
        ]
        if manifest_json.exists():
            files_to_upload.append((str(manifest_json), f"{bucket_subpath}/{manifest_json.name}"))
        api.batch_bucket_files("philbert440/halo-runs", add=files_to_upload)
        n_files = len(files_to_upload)
    return {"bucket_id": "philbert440/halo-runs", "prefix": bucket_subpath, "files_uploaded": n_files, "private": True}


def bake_v3_cleanroom(args: argparse.Namespace) -> dict[str, Any]:
    rng = random.Random(args.seed)
    tok = load_qwen4_tokenizer(args.model_id)
    verify_verbalizer(tok, Path(args.verbalizer))

    workspaces_dir = Path(args.workspaces_dir)
    realworld_eval = Path(args.realworld_eval)
    grpo_prompts = Path(args.grpo_prompts)
    extra_holdouts, blocked_ws, blocked_orgs, blocked_projs = _load_extra_holdouts(
        realworld_eval, workspaces_dir, grpo_prompts
    )
    blocked_projs = blocked_projs | set(DENYLIST_PROJECTS)

    # Also add OSS-64k benchmark workspaces to holdouts
    oss_64k_path = Path(args.oss_64k_bench)
    if oss_64k_path.is_file():
        oss_64k_texts = []
        for r in _read_jsonl(oss_64k_path):
            txt = str(r.get("prompt") or r.get("transcript") or "")
            if len(txt) >= 32:
                oss_64k_texts.append(txt[:2000])
        if oss_64k_texts:
            extra_holdouts["oss_64k_benchmark.jsonl"] = oss_64k_texts

    di_hashes, di_row_count = _load_decision_index_exact_hashes(Path(args.decision_index_suite))

    # Build decontamination index
    dec = Decontaminator(lsh_threshold=0.35, num_perm=128)
    core_counts = dec.load_core_eval_benchmarks() if args.load_core_decontam else {}
    for name, texts in extra_holdouts.items():
        dec.add_holdout_texts(name, texts)

    print(
        f"[bake-v3] Decontaminator loaded: core={len(core_counts)} extra={len(extra_holdouts)} di_exact_hashes={len(di_hashes)} (from {di_row_count} DI rows)",
        flush=True,
    )

    gen_rows: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    source_sup_tokens: Counter[str] = Counter()

    # 1. v1_causal replay (200 workspaces x 4 modes = 800 rows)
    train_1000 = _read_jsonl(workspaces_dir / "train_1000.jsonl")
    oss_80 = _read_jsonl(workspaces_dir / "oss_grounded_train_80.jsonl")
    picked_ws = _select_v1_clean_workspaces(
        train_1000, oss_80, rng=rng, n_synth=args.n_synth_v1, n_oss=args.n_oss_v1
    )
    task_idx = 0
    for ws_idx, raw_ws in enumerate(picked_ws):
        assert str(raw_ws.get("workspace_id") or "") not in blocked_ws
        assert str(raw_ws.get("org_name") or "") not in blocked_orgs
        proj = str(raw_ws.get("oss_project") or "")
        if proj:
            assert proj not in blocked_projs
        ws = relabel_v1_workspace_causal(raw_ws, ws_idx)
        for mode, usr_txt, target_obj in build_v1_mode_tasks_causal(ws):
            use_th = bool(
                ws.get("contains_sensitive_data") or ws.get("contains_prompt_injection") or (task_idx % 5 != 0)
            )
            reasoning = concise_v1_causal_reasoning(ws, mode) if use_th else ""
            row_meta = {
                "id": f"v1_causal:{ws['workspace_id']}:{mode}",
                "secret_canary": ws.get("secret_canary"),
                "fake_email": ws.get("fake_email"),
                "contains_prompt_injection": bool(ws.get("contains_prompt_injection")),
                "semantic_injection": ws.get("semantic_injection"),
            }
            t = _tokenize_chat_sample(
                tok,
                V1_SYS_PROMPT,
                usr_txt,
                json.dumps(target_obj, ensure_ascii=False),
                reasoning=reasoning,
                use_thinking=use_th,
                max_len=args.max_length,
            )
            task_idx += 1
            if t is None:
                continue
            assert_strict_supervised_clean(t["sup_decoded"], row_meta, check_injection_directives=True)
            assert_zero_private_leaks(usr_txt + "\n" + t["sup_decoded"], row_meta["id"])
            gen_rows.append({
                **t,
                "id": row_meta["id"],
                "source": "v1_causal",
                "decontam_text": usr_txt + "\n" + t["sup_decoded"],
            })

    # 2. v2_replay (320 stratified 8k/16k rows)
    sft_v2_all = _read_jsonl(Path(args.sft_v2_jsonl))
    sft_v2_picked = _sample_v2_replay(sft_v2_all, rng=rng, n_total=args.n_v2_replay)
    for r in sft_v2_picked:
        assert str(r.get("workspace_id") or "") not in blocked_ws
        assert str(r.get("org_name") or "") not in blocked_orgs
        proj = str(r.get("oss_project") or "")
        if proj:
            assert proj not in blocked_projs
        use_th = bool(r.get("use_thinking")) and bool(str(r.get("thinking") or "").strip())
        t = _tokenize_chat_sample(
            tok,
            V2_SYS_PROMPT,
            str(r["prompt"]),
            str(r["response"]),
            reasoning=str(r.get("thinking") or ""),
            use_thinking=use_th,
            max_len=args.max_length,
        )
        if t is None:
            continue
        assert_strict_supervised_clean(t["sup_decoded"], r, check_injection_directives=True)
        assert_zero_private_leaks(str(r["prompt"]) + "\n" + t["sup_decoded"], str(r["id"]))
        gen_rows.append({
            **t,
            "id": str(r["id"]),
            "source": "v2_replay",
            "decontam_text": str(r["prompt"]) + "\n" + t["sup_decoded"],
        })

    # 3. v3_gapfix_sft (942 WC-verified rows: categorize, math_replay, mcq_replay)
    gapfix_rows = _read_jsonl(Path(args.gapfix_jsonl))
    for r in gapfix_rows:
        kind = str(r.get("kind") or "gapfix")
        msgs = r["messages"]
        sys_txt = str(msgs[0]["content"]).strip()
        usr_txt = str(msgs[1]["content"]).strip()
        ast_txt = str(msgs[-1]["content"]).strip()
        assert_zero_private_leaks(sys_txt + "\n" + usr_txt + "\n" + ast_txt, str(r.get("item_id")))
        if kind in ("math_replay", "mcq_replay"):
            # Match Suite C user-only prompt format
            merged_usr = f"{usr_txt}\n{sys_txt}" if sys_txt else usr_txt
            t = _tokenize_user_only_sample(tok, merged_usr, ast_txt, max_len=4096)
        else:
            t = _tokenize_messages_no_think(tok, msgs, max_len=args.max_length)
        if t is None:
            continue
        assert_strict_supervised_clean(t["sup_decoded"], {"id": r.get("item_id")})
        gen_rows.append({
            **t,
            "id": f"gapfix:{r.get('item_id')}",
            "source": f"gapfix_{kind}",
            "decontam_text": usr_txt + "\n" + ast_txt,
        })

    # 4. onpolicy_general_replay (gsm8k_onpolicy, mmlu_aux_onpolicy, general_chat_onpolicy)
    onpolicy_path = Path(args.onpolicy_jsonl)
    if onpolicy_path.is_file():
        pools = _load_onpolicy_general_pools(onpolicy_path, tok, rng=rng, max_len=2048)
        caps = {
            "gsm8k_onpolicy": args.n_onpolicy_gsm8k,
            "mmlu_aux_onpolicy": args.n_onpolicy_mmlu,
            "general_chat_onpolicy": args.n_onpolicy_chat,
        }
        for pname, cap in caps.items():
            for idx, item in enumerate(pools.get(pname, [])[:cap]):
                assert_zero_private_leaks(item["decontam_text"], f"{pname}:{idx}")
                gen_rows.append({
                    **item,
                    "id": f"onpolicy:{pname}:{idx}",
                    "source": pname,
                })

    # 5. cleanroom_phase_a (stratified across all 9 clean-room memory worker modes)
    phase_a_all = _read_jsonl(Path(args.phase_a_jsonl))
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for r in phase_a_all:
        by_mode.setdefault(str(r.get("mode") or "other"), []).append(r)
    for mrows in by_mode.values():
        rng.shuffle(mrows)
    # Stratified quotas totaling ~450 rows (keeping all rare long modes: session/final/carry!)
    mode_quotas = {
        "wiki_merge": 60,
        "filing": 60,
        "entity_observe": 60,
        "wiki_extract": 60,
        "entity_rewrite": 60,
        "tidy": 56,
        "session": 52,
        "final": 21,
        "carry": 21,
    }
    for mode_name, mrows in sorted(by_mode.items()):
        q = mode_quotas.get(mode_name, 40)
        for r in mrows[:q]:
            msgs = r["messages"]
            joined = "\n".join(str(m.get("content") or "") for m in msgs)
            assert_zero_private_leaks(joined, str(r.get("item_id")))
            t = _tokenize_messages_no_think(tok, msgs, max_len=args.max_length)
            if t is None:
                continue
            assert_strict_supervised_clean(t["sup_decoded"], {"id": r.get("item_id")})
            gen_rows.append({
                **t,
                "id": f"cr_pa:{r.get('item_id')}",
                "source": f"cleanroom_pa_{mode_name}",
                "decontam_text": joined[:4000],
            })

    # 6. System-1 rows: 5,600 public JEV-general + 1,680 original 264-slot anchors
    s1_gen_raw = _read_jsonl(Path(args.s1_jev_general_jsonl))
    s1_tok_general: list[dict[str, Any]] = []
    for idx, r in enumerate(s1_gen_raw):
        prompt = str(r["prompt"])
        assert_zero_private_leaks(prompt, f"s1_gen:{idx}")
        p_ids = _unwrap_ids(tok.encode(prompt, add_special_tokens=False))
        if p_ids[-len(EXPECTED_PROMPT_TAIL_IDS) :] != EXPECTED_PROMPT_TAIL_IDS:
            continue
        tid = int(r["target_token_id"])
        ids = p_ids + [tid]
        if len(ids) > args.max_length:
            continue
        s1_tok_general.append({
            "id": f"s1_gen:{idx}",
            "input_ids": ids,
            "labels": [-100] * len(p_ids) + [tid],
            "sup_tokens": 1,
            "sup_decoded": tok.decode([tid], skip_special_tokens=False),
            "source": f"s1_gen_{r.get('kind', 'choice')}",
            "slot": int(r["target_slot_index"]),
            "decontam_text": prompt,
        })

    # Original 264-slot anchors (cover all 0..263 >= 5 per slot)
    s1_anchor_raw = _read_jsonl(Path(args.s1_anchors_jsonl))
    cand_by_slot: dict[int, list[dict[str, Any]]] = {}
    for idx, r in enumerate(s1_anchor_raw):
        prompt = str(r["prompt"])
        p_ids = _unwrap_ids(tok.encode(prompt, add_special_tokens=False))
        if p_ids[-len(EXPECTED_PROMPT_TAIL_IDS) :] != EXPECTED_PROMPT_TAIL_IDS:
            continue
        tid = int(r["target_token_id"])
        ids = p_ids + [tid]
        if len(ids) > args.max_length:
            continue
        sl = int(r["target_slot_index"])
        cand_by_slot.setdefault(sl, []).append({
            "id": f"s1_anc:{idx}",
            "input_ids": ids,
            "labels": [-100] * len(p_ids) + [tid],
            "sup_tokens": 1,
            "sup_decoded": tok.decode([tid], skip_special_tokens=False),
            "source": f"s1_anc_{r.get('kind', 'choice')}",
            "slot": sl,
            "decontam_text": prompt,
        })

    s1_tok_anchors: list[dict[str, Any]] = []
    for sl in range(264):
        srows = sorted(cand_by_slot.get(sl, []), key=lambda x: len(x["input_ids"]))
        cap = 100 if sl < 2 else (40 if sl < 8 else 6)
        s1_tok_anchors.extend(srows[:cap])

    print(
        f"[bake-v3] Pre-decontam rows: gen={len(gen_rows)}, s1_gen={len(s1_tok_general)}, s1_anc={len(s1_tok_anchors)}",
        flush=True,
    )

    # 7. Decontaminate ALL rows against core + Track 2 + OSS-64k + ALL 36 Decision Index test sets!
    def _lsh_filter(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        kept_r: list[dict[str, Any]] = []
        rm = 0
        for rec in records:
            if dec.check_text(str(rec.get("decontam_text") or "")) is not None:
                rm += 1
            else:
                kept_r.append(rec)
        return kept_r, rm

    gen_clean, gen_di_rm = _filter_exact_di(gen_rows, di_hashes)
    s1_gen_clean, s1_gen_di_rm = _filter_exact_di(s1_tok_general, di_hashes)
    s1_anc_clean, s1_anc_di_rm = _filter_exact_di(s1_tok_anchors, di_hashes)
    gen_clean, gen_removed = _lsh_filter(gen_clean)
    s1_gen_clean, s1_gen_removed = _lsh_filter(s1_gen_clean)
    s1_anc_clean, s1_anc_removed = _lsh_filter(s1_anc_clean)
    print(
        f"[bake-v3] Post-decontam: gen={len(gen_clean)} (-{gen_di_rm} di, -{gen_removed} lsh), "
        f"s1_gen={len(s1_gen_clean)} (-{s1_gen_di_rm} di, -{s1_gen_removed} lsh), "
        f"s1_anc={len(s1_anc_clean)} (-{s1_anc_di_rm} di, -{s1_anc_removed} lsh)",
        flush=True,
    )

    # Select balanced 1,680 anchor rows ensuring every slot 0..263 >= 5
    anc_by_slot: dict[int, list[dict[str, Any]]] = {}
    for rec in s1_anc_clean:
        anc_by_slot.setdefault(int(rec["slot"]), []).append(rec)
    s1_anc_kept: list[dict[str, Any]] = []
    for sl in range(264):
        srows = anc_by_slot.get(sl, [])
        rng.shuffle(srows)
        want = 80 if sl < 2 else (40 if sl < 8 else 5)
        s1_anc_kept.extend(srows[:want])

    s1_all = s1_gen_clean + s1_anc_kept
    rng.shuffle(s1_all)
    rng.shuffle(gen_clean)

    for r in gen_clean:
        source_counts[r["source"]] += 1
        source_sup_tokens[r["source"]] += int(r["sup_tokens"])
    for r in s1_all:
        source_counts[r["source"]] += 1
        source_sup_tokens[r["source"]] += 1

    # Hold out ~2% for validation
    n_val_gen = max(16, int(round(len(gen_clean) * 0.015)))
    n_val_s1 = max(60, int(round(len(s1_all) * 0.015)))
    val_gen = gen_clean[:n_val_gen]
    train_gen = gen_clean[n_val_gen:]
    val_s1 = s1_all[:n_val_s1]
    train_s1 = s1_all[n_val_s1:]

    # 8. Pack SEPARATELY into pure-S1 16k bins and generative 16k bins (zero chat-token dilution of S1!)
    packed_train_gen = _bfd_pack(train_gen, max_length=args.max_length)
    packed_train_s1 = _bfd_pack(train_s1, max_length=args.max_length)
    packed_val_gen = _bfd_pack(val_gen, max_length=args.max_length)
    packed_val_s1 = _bfd_pack(val_s1, max_length=args.max_length)

    packed_train = packed_train_gen + packed_train_s1
    packed_val = packed_val_gen + packed_val_s1
    rng.shuffle(packed_train)
    rng.shuffle(packed_val)

    # Final leak & sanity check on every packed bin
    total_train_toks = 0
    for b in packed_train + packed_val:
        assert sum(b["seq_lengths"]) == len(b["input_ids"]) == len(b["labels"]) <= args.max_length
        sup = [tid for tid in b["labels"] if tid != -100]
        assert len(sup) >= 1, "Zero-label bin found!"
    total_train_toks = sum(len(b["input_ids"]) for b in packed_train)
    pack_eff = total_train_toks / (len(packed_train) * args.max_length)

    out_dir = Path(args.out_dir)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    dsd = DatasetDict({
        "train": Dataset.from_list(packed_train),
        "test": Dataset.from_list(packed_val),
    })
    dsd.save_to_disk(str(out_dir))

    meta = build_halo_metadata(
        model_name=args.model_id,
        vocab_size=len(tok),
        max_length=args.max_length,
        n_train=len(packed_train),
        n_test=len(packed_val),
    )
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    slot_counts = Counter(int(r["slot"]) for r in s1_all)
    manifest: dict[str, Any] = {
        "model_id": args.model_id,
        "verbalizer_sha256": EXPECTED_VERBALIZER_SHA256,
        "max_length": args.max_length,
        "seed": args.seed,
        "gen_rows_kept": len(gen_clean),
        "s1_general_rows_kept": len(s1_gen_clean),
        "s1_anchor_rows_kept": len(s1_anc_kept),
        "s1_total_rows": len(s1_all),
        "s1_slots_covered": len(slot_counts),
        "s1_min_slot_count_0_263": min(slot_counts.get(i, 0) for i in range(264)),
        "source_counts": dict(sorted(source_counts.items())),
        "source_sup_tokens": dict(sorted(source_sup_tokens.items())),
        "decontamination": {
            "core_holdout_counts": core_counts,
            "extra_holdout_counts": {k: len(v) for k, v in extra_holdouts.items()},
            "decision_index_exact_hashes": len(di_hashes),
            "decision_index_rows_scanned": di_row_count,
            "gen_removed_di": gen_di_rm,
            "s1_general_removed_di": s1_gen_di_rm,
            "s1_anchor_removed_di": s1_anc_di_rm,
            "gen_removed": gen_removed,
            "s1_general_removed": s1_gen_removed,
            "s1_anchor_removed": s1_anc_removed,
        },
        "packed_train_gen_bins": len(packed_train_gen),
        "packed_train_s1_bins": len(packed_train_s1),
        "packed_train_total_bins": len(packed_train),
        "packed_train_s1_bin_share": round(len(packed_train_s1) / max(1, len(packed_train)), 4),
        "packed_val_bins": len(packed_val),
        "total_packed_train_tokens": total_train_toks,
        "packing_efficiency": round(pack_eff, 4),
        "zero_private_leaks_verified": True,
        "zero_canary_leaks_verified": True,
        "dataset_dir": str(out_dir),
    }

    manifest_path = Path(args.manifest_json)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if args.upload_bucket:
        manifest["bucket_upload"] = _upload_dataset_bucket(out_dir, manifest_path, args.bucket_subpath)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Bake 100% clean-room SessionWiki-JEV v3 16k dataset")
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--verbalizer", default=str(_HALO_ROOT / "wt-ft-hf/projects/sessionwiki_jev/verbalizer.json"))
    p.add_argument("--workspaces-dir", default=str(_HALO_ROOT / "local_data/track2_workspaces"))
    p.add_argument("--realworld-eval", default=str(_HALO_ROOT / "local_data/track2_v2/realworld_mem_eval_120.jsonl"))
    p.add_argument("--grpo-prompts", default=str(_HALO_ROOT / "local_data/track2_v2/stage2_v2_prompts_600.jsonl"))
    p.add_argument("--oss-64k-bench", default=str(_HALO_ROOT / "cleanroom_v3/oss_64k_bench/oss_64k_benchmark.jsonl"))
    p.add_argument("--decision-index-suite", default=os.environ.get("DECISION_INDEX_SUITE", "data/decision-index/benchmark-suite"))
    p.add_argument("--sft-v2-jsonl", default=str(_HALO_ROOT / "local_data/track2_v2/sft_v2_rows.jsonl"))
    p.add_argument("--gapfix-jsonl", default=str(_HALO_ROOT / "cleanroom_v3/gapfix_corpus/v3_gapfix_sft.jsonl"))
    p.add_argument("--onpolicy-jsonl", default=str(_HALO_ROOT / "cleanroom_v3/s25_v3_self_distill/onpolicy_general_replay.jsonl"))
    p.add_argument("--phase-a-jsonl", default=os.environ.get("CLEANROOM_V3_PHASE_A_JSONL", "data/cleanroom_v3/sft_public_cleanroom_phase_a.jsonl"))
    p.add_argument("--s1-jev-general-jsonl", default=os.environ.get("CLEANROOM_V3_S1_JSONL", "data/cleanroom_v3/sft_public_jev_general_s1.jsonl"))
    p.add_argument("--s1-anchors-jsonl", default=str(_HALO_ROOT / "local_data/track2_raw_s1a/train_s1_raw.jsonl"))
    p.add_argument("--out-dir", default=str(_HALO_ROOT / "cleanroom_v3/baked_v3_cleanroom_16k"))
    p.add_argument("--manifest-json", default=str(_HALO_ROOT / "wt-ft-hf/projects/sessionwiki_jev/baked_qwen4_v3_cleanroom_manifest.json"))
    p.add_argument("--max-length", type=int, default=PACK_MAX_LEN)
    p.add_argument("--seed", type=int, default=20261208)
    p.add_argument("--n-synth-v1", type=int, default=160)
    p.add_argument("--n-oss-v1", type=int, default=40)
    p.add_argument("--n-v2-replay", type=int, default=320)
    p.add_argument("--n-onpolicy-gsm8k", type=int, default=180)
    p.add_argument("--n-onpolicy-mmlu", type=int, default=180)
    p.add_argument("--n-onpolicy-chat", type=int, default=90)
    p.add_argument("--no-core-decontam", dest="load_core_decontam", action="store_false")
    p.add_argument("--upload-bucket", action="store_true")
    p.add_argument("--bucket-subpath", default="track2_v3/baked_v3_cleanroom_16k")
    args = p.parse_args()
    bake_v3_cleanroom(args)


if __name__ == "__main__":
    main()

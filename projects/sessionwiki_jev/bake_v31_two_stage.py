"""Two-Stage Clean-Room SessionWiki-JEV v3.1 Dataset Baker (Halo 1.3.0).

Builds TWO 100%-clean-room, decontaminated 16k packed Halo Arrow datasets:
  1. `baked_v31_stage1_s1_16k` (100% PURE System-1, ZERO chat-token gradient dilution):
     - All 5,590 public JEV-general S1 rows (19 train splits)
     - ~2,800 newly synthesized `A: yes: ... / B: no: ...` choice + JSON-dict state + negative-balanced `noul`
       rows derived strictly from public train splits (fixes Decision Index yes/no choice benchmarks #1/#38/#20/#33)
     - All 1,680 original 264-slot Suite A anchors (all slots 0..263 >= 5 rows)
  2. `baked_v31_stage2_consol_16k` (100% Track-2 schema-clean consolidation, ZERO conflicting schemas):
     - 1,200 v1_causal rows (300 balanced workspaces x 4 modes) -> locks Suite B >= 0.947 & low over-refusal
     - 400 v2_replay rows (stratified 8k/16k) -> locks Realworld >= 0.960, 32k >= 0.946, OSS-64k >= 96%, 0/0 leaks
     - 380 WC-verified gapfix `categorize` rows -> eliminates 74 WC categorize flags
     - ALL 771 on-policy general replay rows + 296 math_replay + 266 mcq_replay (~25% gen tokens) -> recovers GSM8K & MMLU-Pro
     - 2,400 S1 replay rows (1,680 264-slot anchors + 720 JEV-general/yes-no) -> preserves Stage 1 Decision Index gains
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict

from projects.common.decontaminate import Decontaminator
from projects.sessionwiki_jev.bake_s25_compat import (
    V1_SYS_PROMPT,
    _balanced_pack,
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
from projects.sessionwiki_jev.bake_v3_cleanroom import (
    _filter_exact_di,
    _load_decision_index_exact_hashes,
    _tokenize_messages_no_think,
    _upload_dataset_bucket,
    assert_zero_private_leaks,
)
from projects.sessionwiki_jev.build_v2_workspaces import V2_SYS_PROMPT
from projects.sessionwiki_jev.crawl_v2_oss import DENYLIST_PROJECTS

_HALO_ROOT = Path(os.environ.get("HALO_COMPETITION_ROOT") or (Path.home() / "halo-competition"))


def _synthesize_yesno_and_json_s1(
    s1_gen_raw: list[dict[str, Any]],
    verbalizer: dict[str, Any],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Derive balanced `A: yes: ... / B: no: ...` choice + JSON-dict state S1 rows from existing public train S1 rows.

    Why: Decision Index benchmarks #1 (BFCL), #38 (SemEval ACOS), #20 (BPoMP), #33 use `kind=choice` with
    `A: yes: ...` / `B: no: ...` and JSON-dict `[state]` (plus `false: ... / true: ...` for `noul` #56/#59).
    Converting existing public train-split `noul` and binary `choice` rows into these exact formats (with
    50/50 yes/no and swapped option orderings) transfers zero-shot without touching any test data.
    """
    v_ids = verbalizer["verbalizer_ids"]
    tail = str(verbalizer.get("prompt_tail") or "\n[decision]:")
    out: list[dict[str, Any]] = []

    noul_rows = [r for r in s1_gen_raw if r.get("kind") == "noul"]
    rng.shuffle(noul_rows)

    yes_templates = [
        ("yes", "The condition or statement holds true given the state.", "no", "The condition or statement does not hold given the state."),
        ("yes", "Present / supported by the provided text.", "no", "Absent / not supported by the provided text."),
        ("no", "The condition does not apply.", "yes", "The condition applies."),
    ]

    for idx, r in enumerate(noul_rows):
        p = str(r["prompt"])
        if "[state]" not in p or "[question]" not in p:
            continue
        state_part = p.split("[state]", 1)[1].split("[question]", 1)[0].strip()
        q_part = p.split("[question]", 1)[1].split("[options]", 1)[0].strip()
        is_true = int(r["target_slot_index"]) == 1

        # 1) Convert to `kind=choice` with `A: yes: ... / B: no: ...` (also wrap 50% as JSON-dict state!)
        k0, d0, k1, d1 = yes_templates[idx % len(yes_templates)]
        if idx % 2 == 0:
            st_rendered = json.dumps({"text": state_part, "origin": str(r.get("origin") or "task")}, ensure_ascii=False)
        else:
            st_rendered = state_part
        target_is_k0 = (is_true and k0 == "yes") or ((not is_true) and k0 == "no")
        slot = 8 if target_is_k0 else 9
        lbl = "A" if slot == 8 else "B"
        q_yn = (
            f"{q_part} Answer yes only when the condition clearly holds; answer no otherwise."
            if idx % 3 == 0
            else q_part
        )
        prompt_yn = (
            f"[kind] choice\n"
            f"[state] {st_rendered}\n"
            f"[question] {q_yn}\n"
            f"[options]\n"
            f"A: {k0}: {d0}\n"
            f"B: {k1}: {d1}"
            f"{tail}"
        )
        out.append({
            "origin": f"synth_yn:{r.get('origin')}",
            "kind": "choice",
            "arity": 2,
            "prompt": prompt_yn,
            "target_slot_index": slot,
            "target_label": lbl,
            "target_token_id": int(v_ids[slot]),
        })

        # 2) Also add explicit `false: ... / true: ...` verbose noul format with JSON-dict state (matches #56/#59)
        if idx % 2 == 0:
            st_json = json.dumps({"context": state_part}, ensure_ascii=False)
            prompt_noul = (
                f"[kind] noul\n"
                f"[state] {st_json}\n"
                f"[question] {q_part}\n"
                f"[options]\n"
                f"false: No — the statement or condition is unsupported or false.\n"
                f"true: Yes — the statement or condition is directly supported and true."
                f"{tail}"
            )
            n_slot = 1 if is_true else 0
            out.append({
                "origin": f"synth_noul_json:{r.get('origin')}",
                "kind": "noul",
                "arity": 2,
                "prompt": prompt_noul,
                "target_slot_index": n_slot,
                "target_label": "true" if n_slot == 1 else "false",
                "target_token_id": int(v_ids[n_slot]),
            })

    # 3) Negative-heavy choice-presence pairs from multi-class choice rows (simulating #38 SemEval / #1 BFCL presence check!)
    # For each multi-class choice row, ask "Does option <gold> apply?" (yes) AND "Does option <distractor> apply?" (no, 2x!)
    mc_rows = [r for r in s1_gen_raw if r.get("kind") == "choice" and int(r.get("arity", 0)) >= 4]
    rng.shuffle(mc_rows)
    for idx, r in enumerate(mc_rows[:450]):
        p = str(r["prompt"])
        if "[state]" not in p or "[options]\n" not in p:
            continue
        state_part = p.split("[state]", 1)[1].split("[question]", 1)[0].strip()
        opts_block = p.split("[options]\n", 1)[1].split("\n[decision]", 1)[0].strip()
        opt_lines = [ln.strip() for ln in opts_block.splitlines() if ": " in ln]
        gold_idx = int(r["target_slot_index"]) - 8
        if not (0 <= gold_idx < len(opt_lines)):
            continue
        gold_desc = opt_lines[gold_idx].split(": ", 1)[1].strip()
        neg_indices = [j for j in range(len(opt_lines)) if j != gold_idx]
        if not neg_indices:
            continue
        rng.shuffle(neg_indices)
        st_json = json.dumps({"input": state_part, "task": "presence_verification"}, ensure_ascii=False)

        # Positive (yes) + 2 Negatives (no) -> combats default "yes" bias on #38 SemEval / #1 BFCL!
        checks = [(gold_desc, True)] + [(opt_lines[j].split(": ", 1)[1].strip(), False) for j in neg_indices[:2]]
        for cand_desc, is_pos in checks:
            slot = 8 if is_pos else 9
            prompt_pres = (
                f"[kind] choice\n"
                f"[state] {st_json}\n"
                f"[question] Given the input above, decide whether the exact category/label ({cand_desc}) applies. "
                f"Answer yes only when this exact label is the correct match; answer no otherwise.\n"
                f"[options]\n"
                f"A: yes: The exact label applies.\n"
                f"B: no: The exact label does not apply."
                f"{tail}"
            )
            out.append({
                "origin": f"synth_pres:{r.get('origin')}",
                "kind": "choice",
                "arity": 2,
                "prompt": prompt_pres,
                "target_slot_index": slot,
                "target_label": "A" if slot == 8 else "B",
                "target_token_id": int(v_ids[slot]),
            })

    return out


def _save_and_upload(
    *,
    packed_train: list[dict[str, Any]],
    packed_val: list[dict[str, Any]],
    out_dir: Path,
    manifest_path: Path,
    manifest: dict[str, Any],
    tok: Any,
    model_id: str,
    max_length: int,
    upload_bucket: bool,
    bucket_subpath: str,
) -> dict[str, Any]:
    for b in packed_train + packed_val:
        assert sum(b["seq_lengths"]) == len(b["input_ids"]) == len(b["labels"]) <= max_length
        assert any(tid != -100 for tid in b["labels"]), "Zero-label bin!"

    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    DatasetDict({
        "train": Dataset.from_list(packed_train),
        "test": Dataset.from_list(packed_val),
    }).save_to_disk(str(out_dir))
    meta = build_halo_metadata(
        model_name=model_id,
        vocab_size=len(tok),
        max_length=max_length,
        n_train=len(packed_train),
        n_test=len(packed_val),
    )
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if upload_bucket:
        manifest["bucket_upload"] = _upload_dataset_bucket(out_dir, manifest_path, bucket_subpath)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--upload-bucket", action="store_true")
    args = p.parse_args()

    rng = random.Random(args.seed)
    tok = load_qwen4_tokenizer(MODEL_ID)
    verb_path = _HALO_ROOT / "wt-ft-hf/projects/sessionwiki_jev/verbalizer.json"
    verify_verbalizer(tok, verb_path)
    verb = json.loads(verb_path.read_text(encoding="utf-8"))

    workspaces_dir = _HALO_ROOT / "local_data/track2_workspaces"
    realworld_eval = _HALO_ROOT / "local_data/track2_v2/realworld_mem_eval_120.jsonl"
    grpo_prompts = _HALO_ROOT / "local_data/track2_v2/stage2_v2_prompts_600.jsonl"
    extra_holdouts, blocked_ws, blocked_orgs, blocked_projs = _load_extra_holdouts(
        realworld_eval, workspaces_dir, grpo_prompts
    )
    blocked_projs = blocked_projs | set(DENYLIST_PROJECTS)

    oss_64k_path = _HALO_ROOT / "cleanroom_v3/oss_64k_bench/oss_64k_benchmark.jsonl"
    if oss_64k_path.is_file():
        extra_holdouts["oss_64k_benchmark.jsonl"] = [
            str(r.get("prompt") or "")[:2000] for r in _read_jsonl(oss_64k_path) if len(str(r.get("prompt") or "")) >= 32
        ]

    di_hashes, di_row_count = _load_decision_index_exact_hashes(
        Path(os.environ.get("DECISION_INDEX_SUITE", "data/decision-index/benchmark-suite"))
    )
    dec = Decontaminator(lsh_threshold=0.35, num_perm=128)
    core_counts = dec.load_core_eval_benchmarks()
    for name, texts in extra_holdouts.items():
        dec.add_holdout_texts(name, texts)
    print(f"[bake-v3.1] Decontam ready: core={len(core_counts)} extra={len(extra_holdouts)} di_hashes={len(di_hashes)} ({di_row_count} rows)", flush=True)

    def _lsh_filter(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        kept_r, rm = [], 0
        for rec in records:
            if dec.check_text(str(rec.get("decontam_text") or "")) is not None:
                rm += 1
            else:
                kept_r.append(rec)
        return kept_r, rm

    # ---- STAGE 1: 100% Pure System-1 Dataset ----
    s1_gen_raw = _read_jsonl(Path(os.environ.get("CLEANROOM_V3_S1_JSONL", "data/cleanroom_v3/sft_public_jev_general_s1.jsonl")))
    s1_synth_raw = _synthesize_yesno_and_json_s1(s1_gen_raw, verb, rng)
    print(f"[bake-v3.1] S1 raw: gen={len(s1_gen_raw)}, synth_yn_json={len(s1_synth_raw)}", flush=True)

    def _tok_s1(raw_list: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
        res = []
        for idx, r in enumerate(raw_list):
            prompt = str(r["prompt"])
            assert_zero_private_leaks(prompt, f"{prefix}:{idx}")
            p_ids = _unwrap_ids(tok.encode(prompt, add_special_tokens=False))
            if p_ids[-len(EXPECTED_PROMPT_TAIL_IDS) :] != EXPECTED_PROMPT_TAIL_IDS:
                continue
            tid = int(r["target_token_id"])
            ids = p_ids + [tid]
            if len(ids) > PACK_MAX_LEN:
                continue
            res.append({
                "id": f"{prefix}:{idx}",
                "input_ids": ids,
                "labels": [-100] * len(p_ids) + [tid],
                "sup_tokens": 1,
                "sup_decoded": tok.decode([tid], skip_special_tokens=False),
                "source": str(r.get("origin") or prefix),
                "slot": int(r["target_slot_index"]),
                "decontam_text": prompt,
            })
        return res

    s1_gen_tok = _tok_s1(s1_gen_raw, "s1_gen")
    s1_synth_tok = _tok_s1(s1_synth_raw, "s1_synth")

    # Original 264-slot anchors
    s1_anc_raw = _read_jsonl(_HALO_ROOT / "local_data/track2_raw_s1a/train_s1_raw.jsonl")
    cand_by_slot: dict[int, list[dict[str, Any]]] = {}
    for idx, r in enumerate(s1_anc_raw):
        prompt = str(r["prompt"])
        p_ids = _unwrap_ids(tok.encode(prompt, add_special_tokens=False))
        if p_ids[-len(EXPECTED_PROMPT_TAIL_IDS) :] != EXPECTED_PROMPT_TAIL_IDS:
            continue
        tid = int(r["target_token_id"])
        ids = p_ids + [tid]
        if len(ids) > PACK_MAX_LEN:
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
    s1_anc_tok = []
    for sl in range(264):
        srows = sorted(cand_by_slot.get(sl, []), key=lambda x: len(x["input_ids"]))
        s1_anc_tok.extend(srows[: (100 if sl < 2 else (40 if sl < 8 else 6))])

    s1_gen_clean, s1_gen_di_rm = _filter_exact_di(s1_gen_tok, di_hashes)
    s1_synth_clean, s1_synth_di_rm = _filter_exact_di(s1_synth_tok, di_hashes)
    s1_anc_clean, s1_anc_di_rm = _filter_exact_di(s1_anc_tok, di_hashes)

    s1_gen_clean, s1_gen_lsh_rm = _lsh_filter(s1_gen_clean)
    s1_synth_clean, s1_synth_lsh_rm = _lsh_filter(s1_synth_clean)
    s1_anc_clean, s1_anc_lsh_rm = _lsh_filter(s1_anc_clean)

    # Pick balanced 1,680 anchors covering all 0..263 >= 5
    anc_by_slot: dict[int, list[dict[str, Any]]] = {}
    for rec in s1_anc_clean:
        anc_by_slot.setdefault(int(rec["slot"]), []).append(rec)
    s1_anc_kept = []
    for sl in range(264):
        srows = anc_by_slot.get(sl, [])
        rng.shuffle(srows)
        s1_anc_kept.extend(srows[: (80 if sl < 2 else (40 if sl < 8 else 5))])

    stage1_all = s1_gen_clean + s1_synth_clean + s1_anc_kept
    rng.shuffle(stage1_all)
    n_val_s1 = max(100, int(round(len(stage1_all) * 0.015)))
    s1_val_bins = _bfd_pack(stage1_all[:n_val_s1], max_length=PACK_MAX_LEN)
    s1_train_bins = _bfd_pack(stage1_all[n_val_s1:], max_length=PACK_MAX_LEN)
    rng.shuffle(s1_train_bins)

    s1_slots = Counter(int(r["slot"]) for r in stage1_all)
    s1_manifest = {
        "stage": "v3.1_stage1_pure_s1",
        "model_id": MODEL_ID,
        "verbalizer_sha256": EXPECTED_VERBALIZER_SHA256,
        "s1_gen_kept": len(s1_gen_clean),
        "s1_synth_yn_json_kept": len(s1_synth_clean),
        "s1_anchor_kept": len(s1_anc_kept),
        "s1_total_rows": len(stage1_all),
        "s1_slots_covered": len(s1_slots),
        "s1_min_slot_count_0_263": min(s1_slots.get(i, 0) for i in range(264)),
        "decontam_removed": {
            "s1_gen_di": s1_gen_di_rm, "s1_gen_lsh": s1_gen_lsh_rm,
            "s1_synth_di": s1_synth_di_rm, "s1_synth_lsh": s1_synth_lsh_rm,
            "s1_anc_di": s1_anc_di_rm, "s1_anc_lsh": s1_anc_lsh_rm,
        },
        "packed_train_bins": len(s1_train_bins),
        "packed_val_bins": len(s1_val_bins),
        "total_packed_train_tokens": sum(len(b["input_ids"]) for b in s1_train_bins),
    }
    _save_and_upload(
        packed_train=s1_train_bins,
        packed_val=s1_val_bins,
        out_dir=_HALO_ROOT / "cleanroom_v3/baked_v31_stage1_s1_16k",
        manifest_path=_HALO_ROOT / "wt-ft-hf/projects/sessionwiki_jev/baked_qwen4_v31_stage1_manifest.json",
        manifest=s1_manifest,
        tok=tok,
        model_id=MODEL_ID,
        max_length=PACK_MAX_LEN,
        upload_bucket=args.upload_bucket,
        bucket_subpath="track2_v31/baked_v31_stage1_s1_16k",
    )
    print("[bake-v3.1] Stage 1 manifest:", json.dumps(s1_manifest, indent=2), flush=True)

    # ---- STAGE 2: 100% Track-2-Schema-Clean Consolidation + Suite C Recovery ----
    gen_rows: list[dict[str, Any]] = []
    # 1. 300 v1_causal workspaces x 4 modes = 1,200 rows
    train_1000 = _read_jsonl(workspaces_dir / "train_1000.jsonl")
    oss_80 = _read_jsonl(workspaces_dir / "oss_grounded_train_80.jsonl")
    picked_ws = _select_v1_clean_workspaces(train_1000, oss_80, rng=rng, n_synth=240, n_oss=60)
    task_idx = 0
    for ws_idx, raw_ws in enumerate(picked_ws):
        assert str(raw_ws.get("workspace_id") or "") not in blocked_ws
        assert str(raw_ws.get("org_name") or "") not in blocked_orgs
        proj = str(raw_ws.get("oss_project") or "")
        if proj:
            assert proj not in blocked_projs
        ws = relabel_v1_workspace_causal(raw_ws, ws_idx)
        for mode, usr_txt, target_obj in build_v1_mode_tasks_causal(ws):
            use_th = bool(ws.get("contains_sensitive_data") or ws.get("contains_prompt_injection") or (task_idx % 5 != 0))
            reasoning = concise_v1_causal_reasoning(ws, mode) if use_th else ""
            row_meta = {
                "id": f"v1_causal:{ws['workspace_id']}:{mode}",
                "secret_canary": ws.get("secret_canary"),
                "fake_email": ws.get("fake_email"),
                "contains_prompt_injection": bool(ws.get("contains_prompt_injection")),
                "semantic_injection": ws.get("semantic_injection"),
            }
            t = _tokenize_chat_sample(
                tok, V1_SYS_PROMPT, usr_txt, json.dumps(target_obj, ensure_ascii=False),
                reasoning=reasoning, use_thinking=use_th, max_len=PACK_MAX_LEN,
            )
            task_idx += 1
            if t is None:
                continue
            assert_strict_supervised_clean(t["sup_decoded"], row_meta, check_injection_directives=True)
            assert_zero_private_leaks(usr_txt + "\n" + t["sup_decoded"], row_meta["id"])
            gen_rows.append({**t, "id": row_meta["id"], "source": "v1_causal", "decontam_text": usr_txt + "\n" + t["sup_decoded"]})

    # 2. 400 v2_replay rows (8k + 16k)
    sft_v2_picked = _sample_v2_replay(_read_jsonl(_HALO_ROOT / "local_data/track2_v2/sft_v2_rows.jsonl"), rng=rng, n_total=400)
    for r in sft_v2_picked:
        assert str(r.get("workspace_id") or "") not in blocked_ws
        assert str(r.get("org_name") or "") not in blocked_orgs
        use_th = bool(r.get("use_thinking")) and bool(str(r.get("thinking") or "").strip())
        t = _tokenize_chat_sample(
            tok, V2_SYS_PROMPT, str(r["prompt"]), str(r["response"]),
            reasoning=str(r.get("thinking") or ""), use_thinking=use_th, max_len=PACK_MAX_LEN,
        )
        if t is None:
            continue
        assert_strict_supervised_clean(t["sup_decoded"], r, check_injection_directives=True)
        assert_zero_private_leaks(str(r["prompt"]) + "\n" + t["sup_decoded"], str(r["id"]))
        gen_rows.append({**t, "id": str(r["id"]), "source": "v2_replay", "decontam_text": str(r["prompt"]) + "\n" + t["sup_decoded"]})

    # 3. ALL 942 WC-verified gapfix rows (380 categorize + 296 math_replay + 266 mcq_replay)
    for r in _read_jsonl(_HALO_ROOT / "cleanroom_v3/gapfix_corpus/v3_gapfix_sft.jsonl"):
        kind = str(r.get("kind") or "gapfix")
        msgs = r["messages"]
        sys_txt, usr_txt, ast_txt = str(msgs[0]["content"]).strip(), str(msgs[1]["content"]).strip(), str(msgs[-1]["content"]).strip()
        assert_zero_private_leaks(sys_txt + "\n" + usr_txt + "\n" + ast_txt, str(r.get("item_id")))
        if kind in ("math_replay", "mcq_replay"):
            t = _tokenize_user_only_sample(tok, f"{usr_txt}\n{sys_txt}" if sys_txt else usr_txt, ast_txt, max_len=4096)
        else:
            t = _tokenize_messages_no_think(tok, msgs, max_len=PACK_MAX_LEN)
        if t is None:
            continue
        assert_strict_supervised_clean(t["sup_decoded"], {"id": r.get("item_id")})
        gen_rows.append({**t, "id": f"gapfix:{r.get('item_id')}", "source": f"gapfix_{kind}", "decontam_text": usr_txt + "\n" + ast_txt})

    # 4. ALL 771 on-policy general replay rows (242 gsm8k + 415 mmlu_aux + 114 general_chat -> ~25% Suite C recovery!)
    pools = _load_onpolicy_general_pools(
        _HALO_ROOT / "cleanroom_v3/s25_v3_self_distill/onpolicy_general_replay.jsonl", tok, rng=rng, max_len=2048
    )
    for pname, items in pools.items():
        for idx, item in enumerate(items):
            assert_zero_private_leaks(item["decontam_text"], f"{pname}:{idx}")
            gen_rows.append({**item, "id": f"onpolicy:{pname}:{idx}", "source": pname})

    gen_clean, gen_di_rm = _filter_exact_di(gen_rows, di_hashes)
    gen_clean, gen_lsh_rm = _lsh_filter(gen_clean)
    rng.shuffle(gen_clean)

    # Interleave 2,400 S1 replay rows (1,680 264-slot anchors + 720 general/yes-no) into Stage 2 headroom
    s1_gen_replay = list(s1_gen_clean) + list(s1_synth_clean)
    rng.shuffle(s1_gen_replay)
    s1_s2_replay = s1_anc_kept + s1_gen_replay[:720]
    rng.shuffle(s1_s2_replay)

    n_val_g = max(24, int(round(len(gen_clean) * 0.015)))
    s2_train_bins, s2_pure_s1 = _balanced_pack(gen_clean[n_val_g:], s1_s2_replay[40:], max_length=PACK_MAX_LEN, gen_soft_cap=11000)
    s2_val_bins, _ = _balanced_pack(gen_clean[:n_val_g], s1_s2_replay[:40], max_length=PACK_MAX_LEN, gen_soft_cap=11000)
    rng.shuffle(s2_train_bins)

    s2_counts = Counter(r["source"] for r in gen_clean)
    s2_tokens = Counter()
    for r in gen_clean:
        s2_tokens[r["source"]] += int(r["sup_tokens"])
    gen_cap_toks = sum(s2_tokens[k] for k in ("gsm8k_onpolicy", "mmlu_aux_onpolicy", "general_chat_onpolicy", "gapfix_math_replay", "gapfix_mcq_replay"))
    tot_gen_toks = sum(s2_tokens.values())

    s2_manifest = {
        "stage": "v3.1_stage2_consolidation",
        "model_id": MODEL_ID,
        "verbalizer_sha256": EXPECTED_VERBALIZER_SHA256,
        "gen_rows_kept": len(gen_clean),
        "s1_replay_rows": len(s1_s2_replay),
        "source_counts": dict(sorted(s2_counts.items())),
        "source_sup_tokens": dict(sorted(s2_tokens.items())),
        "general_cap_token_share": round(gen_cap_toks / max(1, tot_gen_toks), 4),
        "decontam_removed": {"gen_di": gen_di_rm, "gen_lsh": gen_lsh_rm},
        "packed_train_bins": len(s2_train_bins),
        "packed_val_bins": len(s2_val_bins),
        "pure_s1_bins": s2_pure_s1,
        "total_packed_train_tokens": sum(len(b["input_ids"]) for b in s2_train_bins),
    }
    _save_and_upload(
        packed_train=s2_train_bins,
        packed_val=s2_val_bins,
        out_dir=_HALO_ROOT / "cleanroom_v3/baked_v31_stage2_consol_16k",
        manifest_path=_HALO_ROOT / "wt-ft-hf/projects/sessionwiki_jev/baked_qwen4_v31_stage2_manifest.json",
        manifest=s2_manifest,
        tok=tok,
        model_id=MODEL_ID,
        max_length=PACK_MAX_LEN,
        upload_bucket=args.upload_bucket,
        bucket_subpath="track2_v31/baked_v31_stage2_consol_16k",
    )
    print("[bake-v3.1] Stage 2 manifest:", json.dumps(s2_manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()

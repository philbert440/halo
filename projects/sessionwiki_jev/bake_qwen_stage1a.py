"""Parameterized Stage 1a dataset baker for Track 2 SessionWiki-JEV (Qwen4-35B-A3B & Qwen3.6-35B-A3B)."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from bisect import bisect_left
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict
from halo.model_loading.tokenizer_setup import load_auto_tokenizer

EXPECTED_VERBALIZER_SHA256 = "2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07"
EXPECTED_PROMPT_TAIL_IDS = [198, 58, 61781, 5491]
QWEN_PAD_TOKEN = "<|endoftext|>"
QWEN_EOS_TOKEN = "<|im_end|>"
QWEN_PAD_ID = 248044
QWEN_EOS_ID = 248046
MAX_RAW_LEN = 6000
PACK_MAX_LEN = 8192


def build_halo_metadata(
    model_name: str,
    vocab_size: int,
    max_length: int,
    total_train_examples: int,
    total_test_examples: int,
) -> dict[str, Any]:
    prep_cfg = {
        "model_name_or_path": model_name,
        "dataset": "cleanroom_stage1a_sessionwiki",
        "max_length": max_length,
        "mode": "text",
        "train_on_completions_only": False,
        "pack_sequences": True,
        "packing_strategy": "bfd",
        "pad_token": QWEN_PAD_TOKEN,
        "eos_token": None,
        "test_size": None,
        "seed": 42,
        "num_proc": 1,
        "conversation_field": "messages",
        "assistant_message_template": None,
        "chat_template": None,
        "text_field": "text",
        "image_field": "images",
    }
    return {
        "version": "1.0",
        "preprocessed": True,
        "model_name": model_name,
        "tokenizer_vocab_size": vocab_size,
        "rendered_chat_template": None,
        "eos_token_ids": [QWEN_EOS_ID, QWEN_PAD_ID],
        "final_turn_closer_ids": None,
        "max_length": max_length,
        "packed": True,
        "packing_strategy": "bfd",
        "train_on_completions_only": False,
        "total_train_examples": total_train_examples,
        "total_test_examples": total_test_examples,
        "config": prep_cfg,
    }


def _bfd_pack(examples: list[dict[str, Any]], max_length: int) -> list[dict[str, Any]]:
    """Best-Fit-Decreasing bin packing preserving exact per-document seq_lengths."""
    sorted_ex = sorted(examples, key=lambda r: len(r["input_ids"]), reverse=True)
    cap_pairs: list[tuple[int, int]] = []
    bins_items: list[list[dict[str, Any]]] = []

    for ex in sorted_ex:
        l = len(ex["input_ids"])
        if l > max_length:
            continue
        pos = bisect_left(cap_pairs, (l, -1))
        if pos < len(cap_pairs):
            rem, bidx = cap_pairs.pop(pos)
            bins_items[bidx].append(ex)
            new_rem = rem - l
            if new_rem >= 16:
                ins = bisect_left(cap_pairs, (new_rem, bidx))
                cap_pairs.insert(ins, (new_rem, bidx))
        else:
            bidx = len(bins_items)
            bins_items.append([ex])
            new_rem = max_length - l
            if new_rem >= 16:
                ins = bisect_left(cap_pairs, (new_rem, bidx))
                cap_pairs.insert(ins, (new_rem, bidx))

    packed: list[dict[str, Any]] = []
    for chunk in bins_items:
        ids: list[int] = []
        labs: list[int] = []
        seq_lens: list[int] = []
        for ex in chunk:
            ids.extend(ex["input_ids"])
            labs.extend(ex["labels"])
            seq_lens.append(len(ex["input_ids"]))
        assert sum(seq_lens) == len(ids) == len(labs) <= max_length
        packed.append({"input_ids": ids, "labels": labs, "seq_lengths": seq_lens})
    return packed


def _unwrap_ids(tok_out: Any) -> list[int]:
    if isinstance(tok_out, list):
        return [int(x) for x in tok_out]
    if hasattr(tok_out, "get") or isinstance(tok_out, dict):
        return [int(x) for x in tok_out["input_ids"]]
    return [int(x) for x in list(tok_out)]


def bake_qwen_stage1a(
    model_id: str,
    raw_dir: Path,
    verbalizer_path: Path,
    out_dir: Path,
    report_dir: Path,
    dry_limit: int = 0,
    max_anchors_per_mode: int = 160,
    max_anchor_sup_tokens: int = 750,
) -> dict[str, Any]:
    rng = random.Random(20261204 + 202)
    verb = json.loads(verbalizer_path.read_text(encoding="utf-8"))
    if verb.get("sha256") != EXPECTED_VERBALIZER_SHA256:
        raise RuntimeError(f"Verbalizer sha256 mismatch: {verb.get('sha256')} != {EXPECTED_VERBALIZER_SHA256}")

    tok = load_auto_tokenizer(model_id, trust_remote_code=False)
    # Preserve exact Qwen special tokens (NEVER override eos/pad away from Qwen native)
    if tok.pad_token_id is None:
        tok.pad_token = QWEN_PAD_TOKEN
    if tok.eos_token_id is None:
        tok.eos_token = QWEN_EOS_TOKEN
    assert int(tok.pad_token_id) == QWEN_PAD_ID, f"Unexpected pad_token_id={tok.pad_token_id}"
    assert int(tok.eos_token_id) == QWEN_EOS_ID, f"Unexpected eos_token_id={tok.eos_token_id}"
    assert tok.encode("\n[decision]:", add_special_tokens=False) == EXPECTED_PROMPT_TAIL_IDS

    for slot_idx, (lab, tid) in enumerate(zip(verb["verbalizers"], verb["verbalizer_ids"])):
        enc = tok.encode(lab, add_special_tokens=False)
        assert enc == [int(tid)], f"Slot {slot_idx} ({lab!r}) mismatch: {enc} != [{tid}]"

    s1_raw = [json.loads(l) for l in (raw_dir / "train_s1_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    anc_raw = [json.loads(l) for l in (raw_dir / "train_anchors_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if dry_limit > 0:
        s1_raw = s1_raw[:dry_limit]
        anc_raw = anc_raw[: max(40, dry_limit // 6)]

    # 1. Tokenize System 1 bare-text rows
    s1_tok_rows: list[dict[str, Any]] = []
    slot_counts: Counter[int] = Counter()
    for r in s1_raw:
        p_ids = tok.encode(r["prompt"], add_special_tokens=False)
        if len(p_ids) + 1 > MAX_RAW_LEN:
            continue
        assert p_ids[-len(EXPECTED_PROMPT_TAIL_IDS) :] == EXPECTED_PROMPT_TAIL_IDS
        tid = int(r["target_token_id"])
        ids = p_ids + [tid]
        labs = [-100] * len(p_ids) + [tid]
        s1_tok_rows.append({"input_ids": ids, "labels": labs, "kind": r["kind"]})
        slot_counts[int(r["target_slot_index"])] += 1

    min_slot_cnt = min(slot_counts.get(s, 0) for s in range(264))
    if dry_limit == 0:
        assert min_slot_cnt >= 50, f"Slot coverage < 50: min={min_slot_cnt}"

    # 2. Tokenize structured SessionWiki schema-anchor rows with enable_thinking=False
    # Keep up to max_anchors_per_mode concise anchors per mode so S1 >= 25% without bloating packed bins.
    anchor_by_mode: dict[str, list[dict[str, Any]]] = {}
    for r in anc_raw:
        msgs = r["messages"]
        try:
            full_raw = tok.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=False, enable_thinking=False
            )
            prompt_raw = tok.apply_chat_template(
                msgs[:-1], tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            full_raw = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
            prompt_raw = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)

        full_ids = _unwrap_ids(full_raw)
        prompt_ids = _unwrap_ids(prompt_raw)
        if len(full_ids) <= len(prompt_ids) or full_ids[: len(prompt_ids)] != prompt_ids:
            continue
        if len(full_ids) > MAX_RAW_LEN:
            continue
        sup_len = len(full_ids) - len(prompt_ids)
        if sup_len > max_anchor_sup_tokens and dry_limit == 0:
            continue
        labs = [-100] * len(prompt_ids) + list(full_ids[len(prompt_ids) :])
        assert sum(1 for x in labs if x != -100) == sup_len
        mname = str(r.get("mode") or "unknown")
        anchor_by_mode.setdefault(mname, []).append({"input_ids": full_ids, "labels": labs, "sup_tokens": sup_len, "mode": mname})

    anchor_tok_rows: list[dict[str, Any]] = []
    mode_counts: Counter[str] = Counter()
    for mname, items in sorted(anchor_by_mode.items()):
        # Sort shortest-first (with tiny seeded tiebreak) so longer JSON modes like entity_state keep balanced representation
        items.sort(key=lambda x: (x["sup_tokens"], rng.random()))
        mode_cap = min(max_anchors_per_mode, 90) if mname == "entity_state" else max_anchors_per_mode
        take = items[:mode_cap]
        anchor_tok_rows.extend(take)
        mode_counts[mname] = len(take)

    # Also enforce packed row ceiling cleanly (~5,400 max) while preserving >= 25% S1 token share
    anchor_sup_tokens = sum(r["sup_tokens"] for r in anchor_tok_rows)

    need_s1_sup = math.ceil((0.26 / 0.74) * anchor_sup_tokens)
    short_pool = sorted([r for r in s1_tok_rows if len(r["input_ids"]) <= 750], key=lambda r: len(r["input_ids"]))
    if not short_pool:
        short_pool = sorted(s1_tok_rows, key=lambda r: len(r["input_ids"]))

    combined: list[dict[str, Any]] = []
    for r in s1_tok_rows:
        combined.append({"input_ids": r["input_ids"], "labels": r["labels"]})
    total_s1_sup = len(s1_tok_rows)
    short_mult = 1
    while total_s1_sup < need_s1_sup and short_mult < 10:
        for r in short_pool:
            combined.append({"input_ids": r["input_ids"], "labels": r["labels"]})
            total_s1_sup += 1
            if total_s1_sup >= need_s1_sup:
                break
        short_mult += 1
    for r in anchor_tok_rows:
        combined.append({"input_ids": r["input_ids"], "labels": r["labels"]})

    s1_token_share = total_s1_sup / max(1, total_s1_sup + anchor_sup_tokens)
    assert s1_token_share >= 0.25 or dry_limit > 0, f"S1 token share too low: {s1_token_share:.4f}"

    rng.shuffle(combined)
    split_cut = max(16, int(round(0.02 * len(combined))))
    raw_val = combined[:split_cut]
    raw_train = combined[split_cut:]

    packed_train = _bfd_pack(raw_train, PACK_MAX_LEN)
    packed_val = _bfd_pack(raw_val, PACK_MAX_LEN)

    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model_id.split("/")[-1].lower().replace("-", "_").replace(".", "")
    ds_dir = out_dir / f"data_{slug}_s1a"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    DatasetDict({
        "train": Dataset.from_list(packed_train),
        "test": Dataset.from_list(packed_val),
    }).save_to_disk(str(ds_dir))
    (ds_dir / "metadata.json").write_text(
        json.dumps(build_halo_metadata(model_id, len(tok), PACK_MAX_LEN, len(packed_train), len(packed_val)), indent=2),
        encoding="utf-8",
    )

    total_packed_tokens = sum(len(r["input_ids"]) for r in packed_train)
    manifest = {
        "model_id": model_id,
        "verbalizer_sha256": EXPECTED_VERBALIZER_SHA256,
        "eos_token_id": int(tok.eos_token_id),
        "pad_token_id": int(tok.pad_token_id),
        "raw_s1_tokenized": len(s1_tok_rows),
        "anchors_tokenized": len(anchor_tok_rows),
        "anchor_mode_counts": dict(mode_counts),
        "short_s1_upsample_factor": short_mult,
        "s1_supervised_tokens": total_s1_sup,
        "anchor_supervised_tokens": anchor_sup_tokens,
        "s1_token_share": round(s1_token_share, 4),
        "min_slot_count_0_263": min_slot_cnt,
        "packed_train_rows": len(packed_train),
        "packed_val_rows": len(packed_val),
        "total_packed_train_tokens": total_packed_tokens,
        "packing_efficiency": round(total_packed_tokens / max(1, len(packed_train) * PACK_MAX_LEN), 4),
        "dataset_dir": str(ds_dir),
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"baked_{slug}_s1a_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    local_data = Path(__file__).resolve().parents[3] / "local_data"
    parser = argparse.ArgumentParser(description="Bake Track 2 Stage 1a dataset for Qwen4 or Qwen3.6")
    parser.add_argument("--model_id", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--raw_dir", type=Path, default=local_data / "track2_raw_s1a")
    parser.add_argument("--verbalizer", type=Path, default=Path("projects/sessionwiki_jev/verbalizer.json"))
    parser.add_argument("--out_dir", type=Path, default=local_data / "track2_baked_qwen4")
    parser.add_argument("--report_dir", type=Path, default=Path("projects/sessionwiki_jev"))
    parser.add_argument("--dry_limit", type=int, default=0)
    args = parser.parse_args()
    manifest = bake_qwen_stage1a(
        model_id=args.model_id,
        raw_dir=args.raw_dir,
        verbalizer_path=args.verbalizer,
        out_dir=args.out_dir,
        report_dir=args.report_dir,
        dry_limit=args.dry_limit,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

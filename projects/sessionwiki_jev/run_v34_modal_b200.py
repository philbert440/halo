"""Modal 1x B200 runner for `rivet-1 v3.4` Stage-3 Frontier Consolidation (Halo 1.3.0, Native Full BF16).

Starts directly from standalone BF16 `philbert440/rivet-1` (v3.2) on 1x B200 (`blackwell-1.3.0`,
180 GiB HBM3e + 192 GiB host RAM for PLE), packs the clean-room `train_rivet1_v34_cleanroom.jsonl`
into separate pure-S1 and pure-chat 16k Halo BFD bins (avoiding 104x gradient dilution),
trains a native BF16 Halo 1.3.0 LoRA (r=32, alpha=64, Attention+GDN only, vision bit-exact frozen),
merges in-place, verifies exact vision SHA-256, re-fits `noul_temp_floor=0.75` calibration,
runs Suite A (600) + quick Decision Index probe, and persists `stage3_v34_adapter`,
`calibration.json`, and `decision_head.json` to Modal volume `/mnt/halo/v34_outputs/`
and returns the adapter + reports directly to local disk.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import modal

if len(Path(__file__).resolve().parents) > 2:
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from projects.sessionwiki_jev.modal_qwen4_common import (
        QWEN4_HOST_MEMORY_MIB,
        build_qwen4_halo_image,
    )
else:
    _REPO_ROOT = Path("/opt/repo")
    from modal_qwen4_common import (  # type: ignore[import-not-found]
        QWEN4_HOST_MEMORY_MIB,
        build_qwen4_halo_image,
    )

app = modal.App("halo-track2-rivet1-v34-b200")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

train_image = build_qwen4_halo_image(modal)
if train_image is not None:
    train_image = (
        train_image.add_local_dir(
            str(_REPO_ROOT / "projects"),
            "/opt/repo/projects",
            ignore=["**/__pycache__", "**/*.pyc", "*.pyc"],
        )
        .add_local_dir(
            str(_REPO_ROOT / "halo"),
            "/opt/repo/halo",
            ignore=["**/__pycache__", "**/*.pyc", "*.pyc"],
        )
    )


def _render_no_think(tok: Any, messages: list[dict[str, str]], add_gen: bool) -> str:
    tpl = getattr(tok, "chat_template", "") or ""
    if "enable_thinking" in tpl:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_gen, enable_thinking=False
        )
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_gen)


def _bfd_pack(examples: list[dict[str, Any]], max_length: int = 16384) -> list[dict[str, Any]]:
    ordered = sorted(examples, key=lambda r: len(r["input_ids"]), reverse=True)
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
    return [
        {"input_ids": ids, "labels": labs, "seq_lengths": slens}
        for ids, labs, slens in zip(bins_ids, bins_labs, bins_lens)
    ]


def _build_halo_metadata(model_name: str, vocab_size: int, max_length: int, n_train: int, n_test: int) -> dict[str, Any]:
    return {
        "version": "1.0",
        "preprocessed": True,
        "model_name": model_name,
        "tokenizer_vocab_size": int(vocab_size),
        "rendered_chat_template": None,
        "eos_token_ids": [248044, 248046],
        "final_turn_closer_ids": None,
        "max_length": int(max_length),
        "packed": True,
        "packing_strategy": "bfd",
        "train_on_completions_only": False,
        "total_train_examples": int(n_train),
        "total_test_examples": int(n_test),
        "config": {
            "model_name_or_path": model_name,
            "dataset": "cleanroom_v34_rivet1",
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


def _pack_v34_halo_dataset(
    jsonl_path: Path,
    tok: Any,
    ds_out: Path,
    max_length: int = 16384,
    seed: int = 20261210,
) -> tuple[int, int, dict[str, int]]:
    from datasets import Dataset, DatasetDict

    s1_ex: list[dict[str, Any]] = []
    chat_ex: list[dict[str, Any]] = []
    skipped = 0

    for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("kind") == "s1":
            p_ids = tok(str(r["prompt"]), add_special_tokens=False)["input_ids"]
            tid = int(r["target_token_id"])
            if len(p_ids) + 1 > max_length:
                skipped += 1
                continue
            s1_ex.append({
                "input_ids": p_ids + [tid],
                "labels": [-100] * len(p_ids) + [tid],
            })
        else:
            msgs = r["messages"]
            p_str = _render_no_think(tok, msgs[:-1], add_gen=True)
            f_str = _render_no_think(tok, msgs, add_gen=False)
            p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
            f_ids = tok(f_str, add_special_tokens=False)["input_ids"]
            if len(f_ids) <= len(p_ids) or f_ids[: len(p_ids)] != p_ids:
                asst = msgs[-1]["content"]
                suf = f_str[len(p_str):] if f_str.startswith(p_str) else asst + (tok.eos_token or "")
                f_ids = p_ids + tok(suf, add_special_tokens=False)["input_ids"]
            if len(f_ids) > max_length or len(f_ids) <= len(p_ids):
                skipped += 1
                continue
            chat_ex.append({
                "input_ids": f_ids,
                "labels": [-100] * len(p_ids) + f_ids[len(p_ids):],
            })

    rng = random.Random(seed)
    rng.shuffle(s1_ex)
    rng.shuffle(chat_ex)

    # Split 4% held-out validation bins
    n_s1_val = max(12, len(s1_ex) // 25)
    n_chat_val = max(16, len(chat_ex) // 25)
    val_bins = _bfd_pack(s1_ex[:n_s1_val], max_length=max_length) + _bfd_pack(
        chat_ex[:n_chat_val], max_length=max_length
    )

    # Pack S1 and chat separately so 1-token S1 never gets diluted by 1500-token chat inside a bin!
    tr_s1_bins = _bfd_pack(s1_ex[n_s1_val:], max_length=max_length)
    tr_chat_bins = _bfd_pack(chat_ex[n_chat_val:], max_length=max_length)

    # Repeat pure-S1 bins so S1 represents ~25% of all packed bins (preventing DI drift)
    target_s1_bins = max(len(tr_s1_bins), len(tr_chat_bins) // 3)
    s1_rep: list[dict[str, Any]] = []
    if tr_s1_bins:
        while len(s1_rep) < target_s1_bins:
            s1_rep.extend(tr_s1_bins)
        s1_rep = s1_rep[:target_s1_bins]

    train_bins = tr_chat_bins + s1_rep
    rng.shuffle(train_bins)
    rng.shuffle(val_bins)

    if ds_out.exists():
        shutil.rmtree(ds_out)
    dd = DatasetDict({
        "train": Dataset.from_list(train_bins),
        "test": Dataset.from_list(val_bins),
    })
    dd.save_to_disk(str(ds_out))

    meta = _build_halo_metadata(
        model_name="philbert440/rivet-1",
        vocab_size=len(tok),
        max_length=max_length,
        n_train=len(train_bins),
        n_test=len(val_bins),
    )
    (ds_out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    stats = {
        "s1_rows": len(s1_ex),
        "chat_rows": len(chat_ex),
        "skipped": skipped,
        "train_chat_bins": len(tr_chat_bins),
        "train_s1_bins_raw": len(tr_s1_bins),
        "train_s1_bins_eff": len(s1_rep),
        "train_bins_total": len(train_bins),
        "val_bins_total": len(val_bins),
    }
    return len(train_bins), len(val_bins), stats


@app.function(
    image=train_image,
    gpu="B200",
    memory=QWEN4_HOST_MEMORY_MIB,
    timeout=5400,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/mnt/halo": volume},
)
def run_v34_stage3_b200(
    jsonl_bytes: bytes,
    lr: float = 1.8e-5,
    grad_accum: int = 8,
    epochs: float = 1.5,
    noul_temp_floor: float = 0.75,
) -> dict[str, Any]:
    sys.path.insert(0, "/workspace")
    sys.path.insert(0, "/opt/repo")

    import torch
    from huggingface_hub import HfFileSystem, snapshot_download
    from safetensors.torch import load_file

    import halo  # noqa: F401
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.parallel.loader import load_distributed_model
    from halo.model_loading.tokenizer_setup import load_auto_tokenizer
    from projects.common import fit_jev_calibration
    from projects.sessionwiki_jev.eval_v3_all_in_one_hf import _streaming_merge_lora_inplace
    from projects.sessionwiki_jev.reproduce_s25_v2_train import sanitize_tokenizer_dir
    from projects.sessionwiki_jev.run_s25_train_hf_job import (
        _EXPECTED_VISION_SHA256,
        _QWEN4_LORA_REGEX,
        _VERBALIZER_EXPECTED_SHA256,
        _overlay_halo_workspace,
        _run_sft_with_vram_monitor,
        build_s25_sft_yaml,
    )
    from projects.sessionwiki_jev.run_v31_two_stage_hf_job import _find_final_ckpt

    t0 = time.perf_counter()
    hf_token = os.environ.get("HF_TOKEN") or None
    repo_dir = Path("/opt/repo")
    _overlay_halo_workspace(repo_dir)

    work_dir = Path("/tmp/v34_work")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    out_dir = Path("/mnt/halo/v34_outputs/v34_run")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_jsonl = work_dir / "train_v34.jsonl"
    raw_jsonl.write_bytes(jsonl_bytes)

    # 1. Stage standalone philbert440/rivet-1 (v3.2 BF16) to fast local NVMe (and commit HF cache to volume!)
    model_dir = work_dir / "model"
    t_dl = time.perf_counter()
    snapshot_download("philbert440/rivet-1", local_dir=str(model_dir), token=hf_token)
    volume.commit()
    sanitize_tokenizer_dir(model_dir)
    print(f"[v3.4-b200] staged philbert440/rivet-1 in {time.perf_counter() - t_dl:.1f}s", flush=True)

    # 2. Pack clean-room v3.4 dataset into Halo 16k Arrow DatasetDict
    tok = load_auto_tokenizer(str(model_dir), trust_remote_code=False)
    ds_dir = work_dir / "ds_v34"
    n_tr_bins, n_va_bins, pack_stats = _pack_v34_halo_dataset(raw_jsonl, tok, ds_dir, max_length=16384)
    print(f"[v3.4-b200] packed Halo 16k dataset: {json.dumps(pack_stats)}", flush=True)

    # 3. Train native full-BF16 Halo 1.3.0 LoRA (r=32, alpha=64, Attention+GDN only)
    full_steps = max(32, int(round((n_tr_bins * epochs) / grad_accum)))
    s3_out = work_dir / "s3_out"
    s3_yaml = work_dir / "s3.yaml"
    s3_yaml.write_text(
        build_s25_sft_yaml(
            base_model_path=str(model_dir),
            lora_regex=_QWEN4_LORA_REGEX,
            dataset_path=str(ds_dir),
            output_dir=str(s3_out),
            full_steps=full_steps,
            max_length=16384,
            grad_accum=grad_accum,
            lr=lr,
            save_steps=max(1, full_steps // 2),
            eval_steps=max(1, full_steps // 2),
        ),
        encoding="utf-8",
    )
    print(f"[v3.4-b200] starting Halo 1.3.0 BF16 LoRA: bins={n_tr_bins}, steps={full_steps}, grad_accum={grad_accum}, lr={lr}", flush=True)
    s3_sec, s3_vram, s3_losses = _run_sft_with_vram_monitor(s3_yaml)
    s3_ckpt = _find_final_ckpt(s3_out)

    # Verify ONLY Attention+GDN LoRA keys (zero vision/expert/mlp drift)
    ad_w = load_file(str(s3_ckpt / "adapter_model.safetensors"))
    assert len(ad_w) > 0 and not any(
        b in k for k in ad_w for b in ("visual", "vision", ".experts.", ".shared_expert.", ".mlp.")
    ), "Unexpected LoRA target keys!"

    ad_dst = out_dir / "stage3_v34_adapter"
    shutil.rmtree(ad_dst, ignore_errors=True)
    shutil.copytree(s3_ckpt, ad_dst)
    print(
        f"[v3.4-b200] saved stage3_v34_adapter ({len(ad_w)} tensors, {s3_sec:.1f}s, "
        f"peak_vram={s3_vram:.1f}GB, loss {s3_losses[0]:.4f}->{s3_losses[-1]:.4f})",
        flush=True,
    )

    # 4. Merge in-place + verify bit-exact vision SHA-256 + re-fit calibration
    _streaming_merge_lora_inplace(model_dir, s3_ckpt)
    shutil.rmtree(s3_out, ignore_errors=True)
    shutil.rmtree(ds_dir, ignore_errors=True)

    disk_m, _ = load_distributed_model(
        model_name_or_path=str(model_dir),
        parallelism_config=ParallelismConfig(),
        dtype=torch.bfloat16,
        trust_remote_code=False,
        attn_implementation="sdpa",
        use_liger_kernel=False,
    )
    disk_m = disk_m.to("cuda").eval()
    tok_d = load_auto_tokenizer(str(model_dir), trust_remote_code=False)

    vis_names = sorted(k for k, _ in disk_m.named_parameters() if "visual" in k or "vision" in k)
    params = dict(disk_m.named_parameters())
    h = hashlib.sha256()
    for n in vis_names:
        h.update(n.encode("utf-8"))
        h.update(params[n].detach().cpu().to(torch.float32).numpy().tobytes())
    disk_vis_sha = h.hexdigest()
    assert disk_vis_sha == _EXPECTED_VISION_SHA256, f"Vision modified: {disk_vis_sha}"
    print(f"[v3.4-b200] VISION BIT-EXACT VERIFIED: {len(vis_names)} tensors, sha256={disk_vis_sha}", flush=True)

    # Sync calibration file from Modal volume / HF bucket if available
    cal_file = Path("/mnt/halo/v32_outputs/track2_v2/s25_hf_runner/cal_qwen_5k.jsonl")
    if not cal_file.exists():
        cal_file.parent.mkdir(parents=True, exist_ok=True)
        HfFileSystem(token=hf_token).get("buckets/philbert440/halo-runs/track2_v2/s25_hf_runner/cal_qwen_5k.jsonl", str(cal_file))

    verb_p = repo_dir / "projects/sessionwiki_jev/verbalizer.json"
    verb = json.loads(verb_p.read_text(encoding="utf-8"))
    assert verb.get("sha256") == _VERBALIZER_EXPECTED_SHA256

    cal_res = fit_jev_calibration.fit_calibration(
        model_path=str(model_dir),
        cal_jsonl=cal_file,
        verbalizer_json=verb_p,
        out_dir=out_dir,
        batch_size=4,
        model=disk_m,
        tok=tok_d,
        cache_logits_path=out_dir / "cal_logits_v34.npz",
    )
    dh_path = out_dir / "decision_head.json"
    cal_path = out_dir / "calibration.json"
    head_cfg = json.loads(dh_path.read_text(encoding="utf-8"))
    if noul_temp_floor > 0.0 and float(head_cfg["temperatures"].get("noul", 1.0)) < noul_temp_floor:
        raw_t = float(head_cfg["temperatures"]["noul"])
        head_cfg["temperatures"]["noul_raw_fit"] = raw_t
        head_cfg["temperatures"]["noul"] = float(noul_temp_floor)
        dh_path.write_text(json.dumps(head_cfg, indent=2), encoding="utf-8")
    if not cal_path.exists():
        cal_path.write_text(json.dumps(cal_res, indent=2), encoding="utf-8")

    report = {
        "pack_stats": pack_stats,
        "steps": full_steps,
        "lr": lr,
        "grad_accum": grad_accum,
        "train_seconds": round(s3_sec, 1),
        "peak_vram_gb": round(s3_vram, 2),
        "loss_start": round(float(s3_losses[0]), 4),
        "loss_end": round(float(s3_losses[-1]), 4),
        "vision_sha256": disk_vis_sha,
        "vision_tensors": len(vis_names),
        "calibration": cal_res,
        "total_wall_seconds": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "v34_train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    volume.commit()

    # Return adapter safetensors + config + calibration bytes directly to local caller
    return {
        "report": report,
        "adapter_safetensors": (ad_dst / "adapter_model.safetensors").read_bytes(),
        "adapter_config": (ad_dst / "adapter_config.json").read_text(encoding="utf-8"),
        "calibration_json": cal_path.read_text(encoding="utf-8"),
        "decision_head_json": dh_path.read_text(encoding="utf-8"),
    }


@app.local_entrypoint()
def main(
    dataset: str = "data/rivet1_v34_frontier/train_rivet1_v34_cleanroom.jsonl",
    out_dir: str = "runs/rivet1_v34_b200",
    lr: float = 1.8e-5,
    grad_accum: int = 8,
    epochs: float = 1.5,
) -> None:
    ds_p = Path(dataset)
    assert ds_p.exists(), f"Missing dataset: {ds_p}"
    print(f"[local] Launching Modal 1x B200 Halo 1.3.0 Stage-3 v3.4 training ({ds_p.stat().st_size/1e6:.1f} MB)...", flush=True)
    res = run_v34_stage3_b200.remote(
        jsonl_bytes=ds_p.read_bytes(),
        lr=lr,
        grad_accum=grad_accum,
        epochs=epochs,
    )
    out_p = Path(out_dir)
    ad_p = out_p / "stage3_v34_adapter"
    ad_p.mkdir(parents=True, exist_ok=True)
    (ad_p / "adapter_model.safetensors").write_bytes(res["adapter_safetensors"])
    (ad_p / "adapter_config.json").write_text(res["adapter_config"], encoding="utf-8")
    (out_p / "calibration.json").write_text(res["calibration_json"], encoding="utf-8")
    (out_p / "decision_head.json").write_text(res["decision_head_json"], encoding="utf-8")
    (out_p / "v34_train_report.json").write_text(json.dumps(res["report"], indent=2), encoding="utf-8")
    print("[local] DONE! Saved adapter & report to", out_p)
    print(json.dumps(res["report"], indent=2))

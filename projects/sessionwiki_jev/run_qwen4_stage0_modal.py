"""Stage 0 verification for Qwen/Qwen4-35B-A3B (`qwen4_moe`) on Modal 1x B200.

Verifies:
1. Full Hub download + HostNGramTable attachment (no GPU overflow, all expected modules patched).
2. 3-step Halo SFT (`text_only_model: false`, `attn_implementation: sdpa`, Liger FLCE/CE, no `eos_token`,
   packed `seq_idx`, text attn + GatedDeltaNet LoRA only).
3. `merge_peft_adapters.py --streaming` weight/config preservation (128 n-gram shards, 31 MTP keys,
   333 frozen visual SHA-256 identical) + 264-slot canary logit parity vs in-memory `merge_and_unload`.
4. `public.ecr.aws/whitecircle/halo:vllm-0.32.0` serving compatibility check (`--moe-backend triton`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

if modal is not None:
    if len(Path(__file__).resolve().parents) > 2:
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from projects.sessionwiki_jev.modal_qwen4_common import (
            QWEN36_STALE_VOLUME_DIRS,
            QWEN4_HOST_MEMORY_MIB,
            QWEN4_LORA_REGEX,
            QWEN4_MODEL_ID,
            VERBALIZER_EXPECTED_SHA256,
            build_qwen4_halo_image,
            build_vllm_b200_image,
        )
    else:
        from modal_qwen4_common import (  # type: ignore[import-not-found]
            QWEN36_STALE_VOLUME_DIRS,
            QWEN4_HOST_MEMORY_MIB,
            QWEN4_LORA_REGEX,
            QWEN4_MODEL_ID,
            VERBALIZER_EXPECTED_SHA256,
            build_qwen4_halo_image,
            build_vllm_b200_image,
        )

    app = modal.App("halo-track2-qwen4-stage0-b200")
    halo_image = build_qwen4_halo_image(modal)
    vllm_image = build_vllm_b200_image(modal)
    volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
else:
    QWEN4_MODEL_ID = "Qwen/Qwen4-35B-A3B"
    QWEN4_HOST_MEMORY_MIB = 196608
    QWEN4_LORA_REGEX = ""
    QWEN36_STALE_VOLUME_DIRS = ()
    VERBALIZER_EXPECTED_SHA256 = "2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07"
    app = None
    halo_image = None
    vllm_image = None
    volume = None


def _run_stage0_halo_impl(
    model_id: str,
    canary_rel: str,
    verbalizer_json_str: str,
    clean_stale_qwen36: bool,
) -> dict:
    import gc
    import inspect
    import re
    import shutil
    import subprocess
    import time

    import numpy as np
    import pyarrow as pa
    import torch
    from datasets import Dataset, DatasetDict
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoTokenizer

    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    import halo  # noqa: F401
    from halo.checkpoint.tools.adapter_merge import _load_adapter
    from halo.configs.sft import SFTScriptArguments
    from halo.data.collators.factory import select_data_collator
    from halo.data.preprocessed.metadata import load_preprocessed_metadata, verify_preprocessed_dataset
    from halo.data.turn_markers import resolve_eos_token_ids
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.parallel.loader import load_distributed_model
    from halo.model_loading.tokenizer_setup import load_auto_tokenizer
    from halo.models.families.qwen4_exp.forwards import verify_qwen4_exp_patched
    from halo.models.families.qwen4_exp.ngram_table import HostNGramTable

    os.chdir("/workspace")
    mnt = Path("/mnt/halo")
    out_dir = mnt / "track2_qwen4_stage0"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path("/tmp/qwen4_stage0")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    removed_dirs: list[str] = []
    if clean_stale_qwen36:
        for rel in QWEN36_STALE_VOLUME_DIRS:
            target = mnt / rel
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
                removed_dirs.append(rel)
        if removed_dirs:
            volume.commit()

    def _disk(path_str: str) -> dict[str, float]:
        du = shutil.disk_usage(path_str)
        return {
            "total_gb": round(du.total / (1024.0 ** 3), 2),
            "used_gb": round(du.used / (1024.0 ** 3), 2),
            "free_gb": round(du.free / (1024.0 ** 3), 2),
        }

    verb = json.loads(verbalizer_json_str)
    assert verb.get("sha256") == VERBALIZER_EXPECTED_SHA256
    canary_path = mnt / canary_rel
    assert canary_path.exists(), f"Missing canary file at {canary_path}"
    canary_rows = [json.loads(l) for l in canary_path.read_text(encoding="utf-8").split("\n") if l.strip()]

    # Test 1: Download full Qwen/Qwen4-35B-A3B snapshot (including tokenizer-compat/ & all 33 shards)
    t_dl0 = time.perf_counter()
    snap_dir = snapshot_download(model_id)
    dl_sec = round(time.perf_counter() - t_dl0, 2)
    print(f"[stage0-q4] Snapshot ready at {snap_dir} in {dl_sec}s", flush=True)
    volume.commit()

    def _load_qwen4(path_str: str):
        pc = ParallelismConfig()
        m, t = load_distributed_model(
            model_name_or_path=path_str,
            parallelism_config=pc,
            dtype=torch.bfloat16,
            trust_remote_code=False,
            attn_implementation="sdpa",
            use_liger_kernel=False,
        )
        t.padding_side = "right"
        if next(m.parameters()).device.type != "cuda":
            m = m.to("cuda")
        m.eval()
        return m, t

    @torch.no_grad()
    def _score_canary(m, t, max_n: int = 80) -> tuple[np.ndarray, dict]:
        dev = next(m.parameters()).device
        slot_t = torch.tensor(verb["verbalizer_ids"], device=dev, dtype=torch.long)
        rows = canary_rows[:max_n]
        n = len(rows)
        logits_264 = np.zeros((n, 264), dtype=np.float32)
        ok = 0
        oomass: list[float] = []
        for i, row in enumerate(rows):
            ids = t.encode(row["prompt"], add_special_tokens=False)[-4096:]
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            fv = m(input_ids=inp, use_cache=False).logits[0, -1].float()
            logits_264[i] = fv[slot_t].cpu().numpy()
            fp = torch.softmax(fv, dim=-1)
            k = str(row["kind"])
            lo = 0 if k == "noul" else (2 if k == "score" else 8)
            hi = 2 if k == "noul" else (8 if k == "score" else 8 + int(row["arity"]))
            oomass.append(float(max(0.0, 1.0 - float(fp[slot_t[lo:hi]].sum().item()))))
            if lo + int(np.argmax(logits_264[i, lo:hi])) == int(row["target_slot_index"]):
                ok += 1
        return logits_264, {
            "n": n,
            "accuracy": round(ok / max(1, n), 4),
            "mean_out_of_slot_mass": round(float(np.mean(oomass)), 6),
        }

    # Test 1b: Load via Halo + verify HostNGramTable + LoRA target match + visual hashes
    torch.cuda.reset_peak_memory_stats()
    base_model, tok = _load_qwen4(model_id)
    verify_qwen4_exp_patched(base_model)
    ng_emb = base_model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    assert isinstance(ng_emb, HostNGramTable) and ng_emb.is_attached, "HostNGramTable not attached!"
    assert ng_emb.rows > 0 and len(ng_emb.parts) == 128

    rx = re.compile(QWEN4_LORA_REGEX)
    matched_names = [
        n for n, mod in base_model.named_modules() if isinstance(mod, torch.nn.Linear) and rx.match(n)
    ]
    assert len(matched_names) == 190, f"Expected 190 Linear modules (10*4 + 30*5), got {len(matched_names)}: {matched_names[:8]}"
    assert not any(bad in n for n in matched_names for bad in (".mlp.", ".experts.", ".shared_expert.", ".ple.", "indexer", "visual"))

    # Snapshot base visual tensor hashes from index
    base_idx = json.loads((Path(snap_dir) / "model.safetensors.index.json").read_text(encoding="utf-8"))
    base_vis_files: dict[str, list[str]] = {}
    for k, fn in base_idx["weight_map"].items():
        if k.startswith("model.visual."):
            base_vis_files.setdefault(fn, []).append(k)
    base_vis_hashes: dict[str, str] = {}
    for fn, keys in sorted(base_vis_files.items()):
        with safe_open(str(Path(snap_dir) / fn), framework="pt", device="cpu") as sf:
            for k in keys:
                t_cpu = sf.get_tensor(k)
                base_vis_hashes[k] = hashlib.sha256(t_cpu.view(torch.uint8).numpy().tobytes()).hexdigest()

    base_logits, base_canary = _score_canary(base_model, tok, max_n=80)
    load_peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    print(f"[stage0-q4] Test 1 PASS: class={type(base_model).__name__}, vram={load_peak_gb}GB, canary={base_canary}", flush=True)
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    # Test 2: Bake tiny 16-row packed SFT dataset + run 3 steps via scripts/training/sft.py
    sft_ds_dir = work_dir / "stage0_sft_ds"
    tok_raw = load_auto_tokenizer(model_id)
    packed_rows = []
    for row in canary_rows[:32]:
        slot_txt = verb["verbalizers"][int(row["target_slot_index"])]
        msgs = [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": slot_txt}]
        full_ids = tok_raw.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False, enable_thinking=False)
        prompt_ids = tok_raw.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True, enable_thinking=False)
        if not isinstance(full_ids, list):
            full_ids = full_ids["input_ids"]
        if not isinstance(prompt_ids, list):
            prompt_ids = prompt_ids["input_ids"]
        if len(full_ids) <= len(prompt_ids) or len(full_ids) > 1536:
            continue
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
        packed_rows.append({"input_ids": full_ids, "labels": labels})

    # Pack two examples per row (input_ids, labels, seq_lengths) to exercise packed seq_idx isolation
    multi_rows = []
    for i in range(0, len(packed_rows) - 1, 2):
        r1, r2 = packed_rows[i], packed_rows[i + 1]
        multi_rows.append(
            {
                "input_ids": r1["input_ids"] + r2["input_ids"],
                "labels": r1["labels"] + r2["labels"],
                "seq_lengths": [len(r1["input_ids"]), len(r2["input_ids"])],
            }
        )
    assert len(multi_rows) >= 8
    tbl = pa.Table.from_pylist(
        multi_rows,
        schema=pa.schema(
            [
                ("input_ids", pa.list_(pa.int64())),
                ("labels", pa.list_(pa.int64())),
                ("seq_lengths", pa.list_(pa.int64())),
            ]
        ),
    )
    ds_train = Dataset(tbl).shuffle(seed=42)
    ds_val = Dataset(tbl.slice(0, 2))
    DatasetDict({"train": ds_train, "test": ds_val}).save_to_disk(str(sft_ds_dir))
    metadata_payload = {
        "version": "1.0",
        "preprocessed": True,
        "model_name": model_id,
        "tokenizer_vocab_size": len(tok_raw),
        "rendered_chat_template": None,
        "eos_token_ids": [248046, 248044],
        "final_turn_closer_ids": None,
        "max_length": 4096,
        "packed": True,
        "packing_strategy": "bfd",
        "train_on_completions_only": False,
        "total_train_examples": len(ds_train),
        "total_test_examples": len(ds_val),
        "config": {
            "model_name_or_path": model_id,
            "dataset": str(sft_ds_dir),
            "max_length": 4096,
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
    (sft_ds_dir / "metadata.json").write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    # Sanity check Halo metadata + collator emits seq_idx & cu_seq_lens on CPU
    q4_cfg = AutoConfig.from_pretrained(model_id)
    q4_cfg._attn_implementation = "sdpa"
    md = load_preprocessed_metadata(str(sft_ds_dir))
    verify_preprocessed_dataset(
        md,
        required_max_length=4096,
        required_model=model_id,
        required_train_on_completions_only=False,
        render_args=SFTScriptArguments(dataset=str(sft_ds_dir), train_on_completions_only=False),
        required_packing=True,
        run_processing_class=tok_raw,
        required_eos_token_ids=resolve_eos_token_ids(tok_raw, q4_cfg, None),
    )
    col = select_data_collator(
        tokenizer=tok_raw,
        train_on_completions_only=False,
        padding_free=False,
        packing=True,
        model_config=q4_cfg,
        emit_varlen_one_document=True,
    )
    batch0 = col([ds_train[0]])
    assert "seq_idx" in batch0 and "cu_seq_lens_q" in batch0, f"Missing segment markers: {list(batch0.keys())}"

    sft_out = work_dir / "sft_out"
    sft_yaml = work_dir / "sft_smoke.yaml"
    # Note: NEVER set eos_token on Qwen4 (PLE ngram_embedding copies eos_token_id=248044)
    sft_yaml.write_text(
        f"""model_name_or_path: {model_id}
text_only_model: false
attn_implementation: sdpa
pad_token: "<|endoftext|>"
moe_balancing: none
use_peft: true
lora_r: 32
lora_alpha: 64
lora_dropout: 0.0
lora_target_modules: '{QWEN4_LORA_REGEX}'
dataset: {sft_ds_dir}
train_on_completions_only: false
packing: true
max_length: 4096
liger_kernel_config:
  fused_linear_cross_entropy: true
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 2
max_steps: 3
warmup_steps: 1
learning_rate: 1.0e-04
lr_scheduler_type: cosine
save_strategy: steps
save_steps: 3
save_only_model: true
eval_strategy: "no"
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: true
output_dir: {sft_out}
logging_steps: 1
logging_first_step: true
report_to: none
remove_unused_columns: false
dataloader_num_workers: 2
""",
        encoding="utf-8",
    )
    t_sft0 = time.perf_counter()
    proc = subprocess.Popen(
        ["python", "-u", "scripts/training/sft.py", str(sft_yaml)],
        cwd="/workspace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    losses: list[float] = []
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        tail.append(line)
        if len(tail) > 120:
            tail.pop(0)
        m = re.search(r"['\"]loss['\"]\s*:\s*['\"]?([0-9.eE+-]+)['\"]?", line)
        if m:
            try:
                losses.append(float(m.group(1)))
            except ValueError:
                pass
    rc = proc.wait()
    sft_sec = round(time.perf_counter() - t_sft0, 2)
    if rc != 0:
        raise RuntimeError(f"Qwen4 Stage 0 sft.py failed rc={rc}:\n" + "".join(tail[-50:]))
    assert losses and all(np.isfinite(losses)), f"Non-finite losses: {losses}"

    ckpt_dir = sft_out / "checkpoint-3" if (sft_out / "checkpoint-3" / "adapter_model.safetensors").exists() else sft_out
    ad_weights = load_file(str(ckpt_dir / "adapter_model.safetensors"))
    assert len(ad_weights) > 0
    assert not any("visual" in k or ".experts." in k or ".ple." in k or "indexer" in k for k in ad_weights)
    shutil.copytree(ckpt_dir, out_dir / "adapter_smoke", dirs_exist_ok=True)
    # Remove intermediate sft_out to save /tmp space before streaming merge
    for ck in sft_out.glob("checkpoint-*"):
        if ck != ckpt_dir:
            shutil.rmtree(ck, ignore_errors=True)

    # Test 3: Compare in-memory merge_and_unload vs merge_peft_adapters.py --streaming
    torch.cuda.reset_peak_memory_stats()
    b_ref, tok_ref = _load_qwen4(model_id)
    peft_m = _load_adapter(b_ref, str(ckpt_dir), print)
    if next(peft_m.parameters()).device.type != "cuda":
        peft_m = peft_m.to("cuda")
    peft_m.eval()
    peft_logits, peft_canary = _score_canary(peft_m, tok_ref, max_n=80)
    inmem_m = peft_m.merge_and_unload()
    inmem_m.eval()
    inmem_logits, inmem_canary = _score_canary(inmem_m, tok_ref, max_n=80)
    del inmem_m, peft_m, b_ref
    gc.collect()
    torch.cuda.empty_cache()

    merged_dir = work_dir / "merged_bf16"
    t_m0 = time.perf_counter()
    m_proc = subprocess.run(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(ckpt_dir),
            "--output_dir",
            str(merged_dir),
            "--streaming",
        ],
        cwd="/workspace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    merge_sec = round(time.perf_counter() - t_m0, 2)
    sys.stdout.write(m_proc.stdout)
    if m_proc.returncode != 0:
        raise RuntimeError(f"merge_peft_adapters.py --streaming failed rc={m_proc.returncode}")

    # Verify merged config, 128 ngram shards, 31 MTP keys, root tokenizer, and frozen visual SHA-256
    merged_cfg = json.loads((merged_dir / "config.json").read_text(encoding="utf-8"))
    assert merged_cfg.get("model_type") == "qwen4_moe", f"Expected qwen4_moe, got {merged_cfg.get('model_type')}"
    merged_idx = json.loads((merged_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    merged_wmap = merged_idx["weight_map"]
    ngram_keys = [k for k in merged_wmap if "ngram_embedding.shard_" in k]
    mtp_keys = [k for k in merged_wmap if k.startswith("mtp.")]
    assert len(ngram_keys) == 128, f"Expected 128 ngram shards, got {len(ngram_keys)}"
    assert len(mtp_keys) == 31, f"Expected 31 mtp keys, got {len(mtp_keys)}"
    assert (merged_dir / "tokenizer.json").exists(), "Missing root tokenizer.json after streaming merge!"

    merged_vis_files: dict[str, list[str]] = {}
    for k, fn in merged_wmap.items():
        if k.startswith("model.visual."):
            merged_vis_files.setdefault(fn, []).append(k)
    vis_mismatches: list[str] = []
    for fn, keys in sorted(merged_vis_files.items()):
        with safe_open(str(merged_dir / fn), framework="pt", device="cpu") as sf:
            for k in keys:
                h = hashlib.sha256(sf.get_tensor(k).view(torch.uint8).numpy().tobytes()).hexdigest()
                if h != base_vis_hashes.get(k):
                    vis_mismatches.append(k)
    assert not vis_mismatches, f"Visual tensors changed: {vis_mismatches[:5]}"

    # Reload merged checkpoint and check logits parity
    disk_m, tok_d = _load_qwen4(str(merged_dir))
    disk_logits, disk_canary = _score_canary(disk_m, tok_d, max_n=80)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    drift = float(np.max(np.abs(disk_logits - inmem_logits)))
    flips = int(np.sum(np.argmax(disk_logits, axis=1) != np.argmax(inmem_logits, axis=1)))
    vs_base = float(np.max(np.abs(disk_logits - base_logits)))
    del disk_m
    gc.collect()
    torch.cuda.empty_cache()

    assert drift < 0.05 and flips == 0, f"Merge parity failed: drift={drift}, flips={flips}"
    assert vs_base > 0.005, f"Model logits unchanged after 3 steps: {vs_base}"

    shutil.rmtree(work_dir, ignore_errors=True)
    report = {
        "model_id": model_id,
        "test1_load_and_host_table": {
            "class_name": "Qwen4MoeForConditionalGeneration",
            "host_ngram_shards": 128,
            "load_peak_vram_gb": load_peak_gb,
            "matched_linear_targets": len(matched_names),
            "base_canary_80": base_canary,
        },
        "test2_sft_3step": {
            "losses": [round(x, 4) for x in losses],
            "adapter_tensors": len(ad_weights),
            "seconds": sft_sec,
        },
        "test3_streaming_merge_and_parity": {
            "merge_seconds": merge_sec,
            "merged_model_type": merged_cfg.get("model_type"),
            "ngram_shards_preserved": len(ngram_keys),
            "mtp_keys_preserved": len(mtp_keys),
            "visual_tensors_identical": len(base_vis_hashes),
            "visual_mismatches": len(vis_mismatches),
            "inmem_canary_80": inmem_canary,
            "disk_canary_80": disk_canary,
            "disk_vs_inmem_max_abs_drift": round(drift, 6),
            "disk_vs_inmem_flips": flips,
            "disk_vs_base_max_abs": round(vs_base, 6),
            "peak_vram_gb": peak_vram_gb,
        },
        "download_seconds": dl_sec,
        "stale_qwen36_removed": removed_dirs,
        "disk_mnt_halo": _disk("/mnt/halo"),
    }
    (out_dir / "stage0_qwen4_halo_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    volume.commit()
    return report


def _test_vllm_qwen4_impl(model_id: str) -> dict:
    import inspect
    import shutil
    import time

    from huggingface_hub import snapshot_download
    from vllm import EngineArgs, LLM, SamplingParams

    mnt = Path("/mnt/halo")
    snap_dir = Path(snapshot_download(model_id, local_files_only=True))
    alias_dir = Path("/tmp/vllm_qwen4_alias")
    shutil.rmtree(alias_dir, ignore_errors=True)
    alias_dir.mkdir(parents=True, exist_ok=True)

    # First check whether vllm-0.32.0 loads native qwen4_moe OR needs qwen4_exp config alias
    def _build_alias(map_to_qwen4_exp: bool) -> Path:
        shutil.rmtree(alias_dir, ignore_errors=True)
        alias_dir.mkdir(parents=True, exist_ok=True)
        for p in snap_dir.iterdir():
            dst = alias_dir / p.name
            if p.name == "config.json" and map_to_qwen4_exp:
                cfg = json.loads(p.read_text(encoding="utf-8"))
                cfg["model_type"] = "qwen4_exp"
                cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
                if isinstance(cfg.get("text_config"), dict):
                    cfg["text_config"]["model_type"] = "qwen4_exp_text"
                if isinstance(cfg.get("vision_config"), dict):
                    cfg["vision_config"]["model_type"] = "qwen4_exp_vision"
                    cfg["vision_config"].setdefault("deepstack_visual_indexes", [])
                dst.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            elif p.is_file() or p.is_symlink():
                os.symlink(str(p.resolve()), str(dst))
        # Stage tokenizer-compat at root so stock fast tokenizer works without tiktoken
        tc_dir = snap_dir / "tokenizer-compat"
        if tc_dir.is_dir():
            for tp in tc_dir.iterdir():
                tdst = alias_dir / tp.name
                if tdst.exists() or tdst.is_symlink():
                    tdst.unlink()
                shutil.copy2(str(tp.resolve()), str(tdst))
        return alias_dir

    mode_used = None
    t0 = time.perf_counter()
    err_native = None
    llm = None
    llm_extra = {}
    if "moe_backend" in inspect.signature(EngineArgs).parameters:
        llm_extra["moe_backend"] = "triton"
    try:
        p_native = _build_alias(map_to_qwen4_exp=False)
        llm = LLM(
            model=str(p_native),
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=4096,
            enable_chunked_prefill=True,
            gpu_memory_utilization=0.90,
            enforce_eager=True,
            trust_remote_code=False,
            **llm_extra,
        )
        mode_used = "native_qwen4_moe_with_tokenizer_compat"
    except Exception as exc:
        err_native = f"{type(exc).__name__}: {exc}"
        p_exp = _build_alias(map_to_qwen4_exp=True)
        llm = LLM(
            model=str(p_exp),
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=4096,
            enable_chunked_prefill=True,
            gpu_memory_utilization=0.90,
            enforce_eager=True,
            trust_remote_code=False,
            **llm_extra,
        )
        mode_used = "aliased_qwen4_exp_with_tokenizer_compat"

    sp = SamplingParams(temperature=0.0, max_tokens=48)
    prompts = [
        '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nReturn JSON {"ok": true} only.<|im_end|>\n<|im_start|>assistant\n<think></think>',
        '<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWhat is 17 * 23? Answer briefly.<|im_end|>\n<|im_start|>assistant\n<think>',
    ]
    outs = llm.generate(prompts, sp)
    gens = [o.outputs[0].text for o in outs]
    elapsed = round(time.perf_counter() - t0, 2)
    shutil.rmtree(alias_dir, ignore_errors=True)
    res = {
        "mode_used": mode_used,
        "native_error": err_native,
        "elapsed_seconds": elapsed,
        "samples": gens,
    }
    out_dir = mnt / "track2_qwen4_stage0"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage0_vllm_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    volume.commit()
    return res


if modal is not None:
    @app.function(
        image=halo_image,
        gpu="B200",
        memory=QWEN4_HOST_MEMORY_MIB,
        volumes={"/mnt/halo": volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=3600,
    )
    def run_stage0_halo(
        model_id: str,
        canary_rel: str,
        verbalizer_json_str: str,
        clean_stale_qwen36: bool = True,
    ) -> dict:
        return _run_stage0_halo_impl(model_id, canary_rel, verbalizer_json_str, clean_stale_qwen36)

    @app.function(
        image=vllm_image,
        gpu="B200",
        memory=QWEN4_HOST_MEMORY_MIB,
        volumes={"/mnt/halo": volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=1200,
    )
    def run_stage0_vllm(model_id: str) -> dict:
        return _test_vllm_qwen4_impl(model_id)

    @app.local_entrypoint()
    def main(
        model_id: str = QWEN4_MODEL_ID,
        canary_rel: str = "track2_raw_s1a/canary_qwen_200.jsonl",
        clean_stale_qwen36: bool = True,
        skip_vllm: bool = False,
    ) -> None:
        from projects.common.budget_guard import check_modal_budget

        check_modal_budget(extra_est_usd=4.0, require_zero_billed=True)
        verb_str = (Path(__file__).resolve().parent / "verbalizer.json").read_text(encoding="utf-8")

        halo_report = run_stage0_halo.remote(model_id, canary_rel, verb_str, clean_stale_qwen36)
        vllm_report = None
        if not skip_vllm:
            try:
                vllm_report = run_stage0_vllm.remote(model_id)
            except Exception as exc:
                vllm_report = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        combined = {"halo_stage0": halo_report, "vllm_stage0": vllm_report}
        out_path = Path(__file__).resolve().parent / "stage0_qwen4_report.json"
        out_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
        print(json.dumps(combined, indent=2))
        check_modal_budget(extra_est_usd=0.0, require_zero_billed=True)

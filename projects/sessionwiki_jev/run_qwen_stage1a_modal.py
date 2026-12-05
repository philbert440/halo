"""Modal B200 Stage 1a SFT + --streaming Merge + Frozen 5k Calibration runner for Qwen/Qwen4-35B-A3B."""

from __future__ import annotations

import argparse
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
        _repo_root = Path(__file__).resolve().parents[2]
        if str(_repo_root) not in sys.path:
            sys.path.insert(0, str(_repo_root))
        from projects.sessionwiki_jev.modal_qwen4_common import (
            QWEN4_HOST_MEMORY_MIB,
            QWEN4_LORA_REGEX,
            QWEN4_MODEL_ID,
            VERBALIZER_EXPECTED_SHA256,
            build_qwen4_halo_image,
        )
    else:
        from modal_qwen4_common import (  # type: ignore[import-not-found]
            QWEN4_HOST_MEMORY_MIB,
            QWEN4_LORA_REGEX,
            QWEN4_MODEL_ID,
            VERBALIZER_EXPECTED_SHA256,
            build_qwen4_halo_image,
        )

    app = modal.App("halo-track2-sessionwiki-q4-s1a-b200")
    image = build_qwen4_halo_image(modal)
    volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
else:
    QWEN4_MODEL_ID = "Qwen/Qwen4-35B-A3B"
    QWEN4_HOST_MEMORY_MIB = 196608
    QWEN4_LORA_REGEX = ""
    VERBALIZER_EXPECTED_SHA256 = "2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07"

    class _StubApp:
        def function(self, *a, **kw):
            return lambda fn: fn

        def local_entrypoint(self, *a, **kw):
            return lambda fn: fn

    app = _StubApp()
    image = None
    volume = None


@app.function(
    image=image,
    gpu="B200",
    memory=QWEN4_HOST_MEMORY_MIB,
    volumes=({"/mnt/halo": volume} if volume is not None else {}),
    secrets=([modal.Secret.from_name("huggingface-secret")] if modal is not None else {}),
    timeout=14400,
)
def run_stage1a_b200(
    model_id: str,
    dataset_rel: str,
    cal_rel: str,
    canary_rel: str,
    out_rel: str,
    verbalizer_json_str: str,
    fit_cal_src: str,
    bucket_dataset_path: str = "buckets/philbert440/halo-runs/track2_baked_qwen4/data_qwen4_35b_a3b_s1a",
    bucket_id: str = "philbert440/halo-runs",
    max_steps_override: int = 380,
    smoke_only: bool = False,
    merge_mode: str = "streaming",
    trust_remote_code: bool = False,
    grad_accum: int = 8,
    learning_rate: float = 1.0e-4,
) -> dict:
    import gc
    import math
    import re
    import shutil
    import subprocess
    import time

    import numpy as np
    import torch
    from datasets import load_from_disk
    from huggingface_hub import HfApi, HfFileSystem
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    import halo  # noqa: F401
    from halo.checkpoint.tools.adapter_merge import _load_adapter
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.parallel.loader import load_distributed_model
    from halo.model_loading.tokenizer_setup import load_auto_tokenizer

    assert merge_mode in ("streaming", "fp32_norms"), f"Unsupported merge_mode: {merge_mode}"

    def _disk_stats(path_str: str) -> dict[str, float]:
        du = shutil.disk_usage(path_str)
        return {
            "total_gb": round(du.total / (1024.0 ** 3), 2),
            "used_gb": round(du.used / (1024.0 ** 3), 2),
            "free_gb": round(du.free / (1024.0 ** 3), 2),
        }

    os.chdir("/workspace")
    mnt = Path("/mnt/halo")
    out_dir = mnt / out_rel
    work_dir = Path("/tmp/track2_s1a_work")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    disk_before = {"tmp": _disk_stats("/tmp"), "mnt_halo": _disk_stats("/mnt/halo")}

    verb = json.loads(verbalizer_json_str)
    expected_sha = "2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07"
    if verb.get("sha256") != expected_sha:
        raise RuntimeError(f"Verbalizer mismatch: {verb.get('sha256')} != {expected_sha}")

    verb_path = work_dir / "verbalizer.json"
    verb_path.write_text(verbalizer_json_str, encoding="utf-8")
    fit_cal_path = work_dir / "fit_jev_calibration.py"
    fit_cal_path.write_text(fit_cal_src, encoding="utf-8")

    hf_token = os.environ.get("HF_TOKEN")
    fs = HfFileSystem(token=hf_token)

    def _resolve_dataset_dir() -> tuple[Path, str]:
        vol_ds = mnt / dataset_rel
        if vol_ds.exists() and (vol_ds / "dataset_dict.json").exists():
            return vol_ds, f"modal_volume:{vol_ds}"
        local_ds = work_dir / "baked_ds"
        shutil.rmtree(local_ds, ignore_errors=True)
        local_ds.parent.mkdir(parents=True, exist_ok=True)
        print(f"[stage1a] Pulling baked dataset from {bucket_dataset_path} -> {local_ds}", flush=True)
        fs.get(bucket_dataset_path, str(local_ds), recursive=True)
        if (local_ds / "dataset_dict.json").exists():
            return local_ds, f"hf_bucket:{bucket_dataset_path}"
        for cand in local_ds.rglob("dataset_dict.json"):
            return cand.parent, f"hf_bucket:{bucket_dataset_path} (nested)"
        raise RuntimeError(f"Missing dataset_dict.json after pulling {bucket_dataset_path} into {local_ds}")

    ds_path, ds_source = _resolve_dataset_dir()
    cal_path = mnt / cal_rel
    canary_path = mnt / canary_rel
    assert ds_path.exists() and (ds_path / "dataset_dict.json").exists(), f"Invalid dataset dir: {ds_path}"
    assert cal_path.exists() and canary_path.exists(), f"Missing cal ({cal_path}) or canary ({canary_path}) on Modal volume"

    canary_rows = [json.loads(l) for l in canary_path.read_text(encoding="utf-8").split("\n") if l.strip()]

    def _load_model(path_str: str):
        pc = ParallelismConfig()
        m, t = load_distributed_model(
            model_name_or_path=path_str,
            parallelism_config=pc,
            dtype=torch.bfloat16,
            trust_remote_code=trust_remote_code,
            attn_implementation="sdpa",
            use_liger_kernel=False,
        )
        if t.pad_token_id is None:
            t.pad_token = "<|endoftext|>"
        if t.eos_token_id is None:
            t.eos_token = "<|im_end|>"
        t.padding_side = "right"
        if next(m.parameters()).device.type != "cuda":
            m = m.to("cuda")
        m.eval()
        return m, t

    @torch.no_grad()
    def _score_canary(m, t) -> tuple[np.ndarray, dict]:
        dev = next(m.parameters()).device
        slot_t = torch.tensor(verb["verbalizer_ids"], device=dev, dtype=torch.long)
        n = len(canary_rows)
        logits_264 = np.zeros((n, 264), dtype=np.float32)
        ok = 0
        oomass: list[float] = []
        for i, row in enumerate(canary_rows):
            ids = t.encode(row["prompt"], add_special_tokens=False)
            if len(ids) > 8192:
                ids = ids[-8192:]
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

    # Strict Qwen4 LoRA targets (attention + GatedDeltaNet ONLY; zero .mlp./.experts./shared_expert/.ple./indexer/vision)
    base_model, tok = _load_model(model_id)
    lora_regex = QWEN4_LORA_REGEX
    rx = re.compile(lora_regex)
    matched_names = [
        n for n, mod in base_model.named_modules()
        if isinstance(mod, torch.nn.Linear) and rx.match(n)
    ]
    assert len(matched_names) == 190, f"Expected 190 Linear targets, got {len(matched_names)}: {matched_names[:8]}"
    assert any(".self_attn." in n for n in matched_names), "lora_regex matched no self_attn modules"
    assert any(".linear_attn." in n for n in matched_names), "lora_regex matched no linear_attn modules"
    assert not any(
        bad in n for n in matched_names for bad in (".mlp.", ".shared_expert.", ".experts.", ".ple.", "indexer", "visual", "vision")
    ), "lora_regex matched forbidden modules"
    print(f"[stage1a-q4] Matched {len(matched_names)} Linear targets; regex={lora_regex}", flush=True)

    base_logits, base_metrics = _score_canary(base_model, tok)
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    ds_obj = load_from_disk(str(ds_path))
    n_train = len(ds_obj["train"])
    raw_steps = max(50, math.ceil(n_train / max(1, grad_accum)))
    full_steps = int(max_steps_override) if max_steps_override > 0 else int(min(400, math.ceil(raw_steps / 50.0) * 50))
    warmup_steps = min(16, max(1, full_steps // 10))
    save_steps = min(100, full_steps)
    eval_steps = min(100, full_steps)

    sft_out = work_dir / "sft_out"
    sft_yaml = work_dir / "sft.yaml"
    # Note: text_only_model=false, attn_implementation=sdpa, eos_token intentionally UNSET for Qwen4 HostNGramTable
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
lora_target_modules: '{lora_regex}'
dataset: {ds_path}
train_on_completions_only: false
packing: true
max_length: 8192
liger_kernel_config:
  fused_linear_cross_entropy: true
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: {grad_accum}
max_steps: {full_steps}
warmup_steps: {warmup_steps}
learning_rate: {learning_rate}
lr_scheduler_type: cosine
save_strategy: steps
save_steps: {save_steps}
save_only_model: true
save_total_limit: 2
eval_strategy: steps
eval_steps: {eval_steps}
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

    t0 = time.perf_counter()
    losses: list[float] = []
    proc = subprocess.Popen(
        ["python", "-u", "scripts/training/sft.py", str(sft_yaml)],
        cwd="/workspace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    tail: list[str] = []
    for line in proc.stdout:
        sys.stdout.write(line)
        tail.append(line)
        if len(tail) > 100:
            tail.pop(0)
        m = re.search(r"['\"]loss['\"]\s*:\s*['\"]?([0-9.eE+-]+)['\"]?", line)
        if m:
            try:
                losses.append(float(m.group(1)))
            except ValueError:
                pass
    rc = proc.wait()
    train_sec = time.perf_counter() - t0
    if rc != 0:
        raise RuntimeError(f"sft.py failed rc={rc}:\n" + "".join(tail[-40:]))

    ckpts = sorted(
        [(int(m.group(1)), p) for p in sft_out.glob("checkpoint-*") if (m := re.match(r"checkpoint-(\d+)$", p.name)) and (p / "adapter_model.safetensors").exists()],
        key=lambda x: x[0],
    )
    if (sft_out / "adapter_model.safetensors").exists():
        ckpt_dir = sft_out
    elif ckpts:
        ckpt_dir = ckpts[-1][1]
    else:
        ckpt_dir = sft_out
    ad_weights = load_file(str(ckpt_dir / "adapter_model.safetensors"))
    bad_vis = [k for k in ad_weights if "visual" in k or "vision" in k]
    bad_routed = [k for k in ad_weights if ".experts." in k or ".shared_expert." in k or ".mlp." in k]
    assert len(ad_weights) > 0, f"No adapter weights found in {ckpt_dir}"
    assert not bad_vis, f"Vision tower unexpectedly adapted: {bad_vis[:5]}"
    assert not bad_routed, f"MLP/expert layers unexpectedly adapted: {bad_routed[:5]}"

    adapter_dest_name = "adapter_smoke" if smoke_only else "adapter_full"
    shutil.copytree(ckpt_dir, out_dir / adapter_dest_name, dirs_exist_ok=True)

    # PEFT + In-mem parity -> Disk merge (--streaming or --fp32_norms)
    torch.cuda.reset_peak_memory_stats()
    b_ref, tok_ref = _load_model(model_id)
    peft_m = _load_adapter(b_ref, str(ckpt_dir), print)
    if next(peft_m.parameters()).device.type != "cuda":
        peft_m = peft_m.to("cuda")
    peft_m.eval()
    peft_logits, peft_metrics = _score_canary(peft_m, tok_ref)
    inmem_m = peft_m.merge_and_unload()
    inmem_m.eval()
    inmem_logits, inmem_metrics = _score_canary(inmem_m, tok_ref)
    del inmem_m, peft_m, b_ref
    gc.collect()
    torch.cuda.empty_cache()

    merged_local = work_dir / "merged_bf16"
    merge_flag = "--streaming" if merge_mode == "streaming" else "--fp32_norms"
    t_m0 = time.perf_counter()
    m_proc = subprocess.run(
        [
            "python", "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir", str(ckpt_dir),
            "--output_dir", str(merged_local),
            merge_flag,
        ],
        cwd="/workspace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    merge_sec = time.perf_counter() - t_m0
    sys.stdout.write(m_proc.stdout)
    if m_proc.returncode != 0:
        raise RuntimeError(f"merge_peft_adapters.py ({merge_flag}) failed rc={m_proc.returncode}")
    if not (merged_local / "tokenizer.json").exists() and not (merged_local / "tiktoken.model").exists():
        load_auto_tokenizer(model_id, trust_remote_code=trust_remote_code).save_pretrained(str(merged_local))

    disk_m, tok_d = _load_model(str(merged_local))
    disk_logits, disk_metrics = _score_canary(disk_m, tok_d)
    peak_cuda_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    drift = float(np.max(np.abs(disk_logits - inmem_logits)))
    flips = int(np.sum(np.argmax(disk_logits, axis=1) != np.argmax(inmem_logits, axis=1)))
    disk_vs_peft_drift = float(np.max(np.abs(disk_logits - peft_logits)))
    disk_vs_peft_flips = int(np.sum(np.argmax(disk_logits, axis=1) != np.argmax(peft_logits, axis=1)))
    disk_vs_base_max_abs = float(np.max(np.abs(disk_logits - base_logits)))
    assert drift < 0.05 and flips == 0, f"Merge parity failed: drift={drift}, flips={flips}"
    assert disk_vs_base_max_abs > 0.01, f"Merged model did not diverge from base: {disk_vs_base_max_abs}"

    cal_summary: dict | None = None
    rolling_merged_path: str | None = None
    if smoke_only:
        del disk_m
        gc.collect()
        torch.cuda.empty_cache()
        shutil.rmtree(merged_local, ignore_errors=True)
    else:
        torch.cuda.empty_cache()
        disk_m.eval()

        # Fit frozen 5k calibration reusing loaded distributed bf16 model & tokenizer
        sys.path.insert(0, str(work_dir))
        import fit_jev_calibration  # type: ignore

        cal_res = fit_jev_calibration.fit_calibration(
            model_path=str(merged_local),
            cal_jsonl=cal_path,
            verbalizer_json=verb_path,
            out_dir=out_dir,
            batch_size=4,
            model=disk_m,
            tok=tok_d,
            cache_logits_path=out_dir / "cal_logits_s1a.npz",
        )
        del disk_m
        gc.collect()
        torch.cuda.empty_cache()

        cal_summary = {
            "selected_mode": cal_res["selected_mode"],
            "temperatures": cal_res["temperatures"],
            "mean_out_of_slot_mass": cal_res["mean_out_of_slot_mass"],
            "val_selected": (
                cal_res["cal_val_temp_plus_bias_metrics"]["overall"]
                if cal_res["selected_mode"] == "temp_plus_l2_bias"
                else cal_res["cal_val_temp_only_metrics"]["overall"]
            ),
        }

        # Single rolling slot on Modal Volume for ~70 GB merged checkpoint (never duplicate!)
        rolling_dir = mnt / "track2_current_merged"
        rolling_tmp = mnt / "track2_current_merged_tmp"
        if rolling_tmp.exists():
            shutil.rmtree(rolling_tmp, ignore_errors=True)
        shutil.copytree(merged_local, rolling_tmp, dirs_exist_ok=True)
        if rolling_dir.exists():
            shutil.rmtree(rolling_dir, ignore_errors=True)
        rolling_tmp.rename(rolling_dir)
        rolling_merged_path = str(rolling_dir)

    disk_after = {"tmp": _disk_stats("/tmp"), "mnt_halo": _disk_stats("/mnt/halo")}
    report_name = "smoke_report.json" if smoke_only else "stage1a_report.json"
    report = {
        "model_id": model_id,
        "smoke_only": smoke_only,
        "merge_mode": merge_mode,
        "dataset_source": ds_source,
        "lora_regex": lora_regex,
        "matched_linear_modules": len(matched_names),
        "adapter_tensor_count": len(ad_weights),
        "bad_vis": bad_vis,
        "bad_routed": bad_routed,
        "n_train_packed_rows": n_train,
        "max_steps": full_steps,
        "logged_steps": len(losses),
        "first_loss": round(losses[0], 4) if losses else None,
        "last_loss": round(losses[-1], 4) if losses else None,
        "train_seconds": round(train_sec, 2),
        "sec_per_step": round(train_sec / max(1, full_steps), 3),
        "merge_seconds": round(merge_sec, 2),
        "peak_cuda_gb": peak_cuda_gb,
        "rolling_merged_path": rolling_merged_path,
        "disk_before": disk_before,
        "disk_after": disk_after,
        "parity": {
            "base_canary": base_metrics,
            "peft_canary": peft_metrics,
            "inmem_canary": inmem_metrics,
            "disk_canary": disk_metrics,
            "disk_vs_inmem_max_abs_drift": round(drift, 6),
            "disk_vs_inmem_264_flips": flips,
            "disk_vs_peft_max_abs_drift": round(disk_vs_peft_drift, 6),
            "disk_vs_peft_264_flips": disk_vs_peft_flips,
            "disk_vs_base_max_abs": round(disk_vs_base_max_abs, 6),
        },
        "calibration_summary": cal_summary,
        "bucket_uploaded": False,
    }
    report_path = out_dir / report_name
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    volume.commit()

    # Upload compact artifacts (never 70 GB bf16) to HF bucket cleanly
    try:
        api = HfApi(token=hf_token)
        add_pairs: list[tuple[Path, str]] = [(report_path, f"{out_rel}/{report_name}")]
        if not smoke_only:
            for fname in ("calibration.json", "decision_head.json"):
                fp = out_dir / fname
                if fp.exists():
                    add_pairs.append((fp, f"{out_rel}/{fname}"))
            ad_dir = out_dir / "adapter_full"
            if ad_dir.exists():
                for fp in sorted(ad_dir.rglob("*")):
                    if fp.is_file():
                        rel_f = fp.relative_to(ad_dir)
                        add_pairs.append((fp, f"{out_rel}/adapter_full/{rel_f}"))
        api.batch_bucket_files(bucket_id=bucket_id, add=[(str(src), dst) for src, dst in add_pairs])
        report["bucket_uploaded"] = True
        report["bucket_files_uploaded"] = len(add_pairs)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        volume.commit()
    except Exception as exc:
        report["bucket_upload_error"] = repr(exc)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        volume.commit()

    return report


@app.local_entrypoint()
def main(
    model_id: str = QWEN4_MODEL_ID,
    dataset_rel: str = "track2_baked_qwen4/data_qwen4_35b_a3b_s1a",
    bucket_dataset_path: str = "buckets/philbert440/halo-runs/track2_baked_qwen4/data_qwen4_35b_a3b_s1a",
    cal_rel: str = "track2_raw_s1a/cal_qwen_5k.jsonl",
    canary_rel: str = "track2_raw_s1a/canary_qwen_200.jsonl",
    out_rel: str = "track2_s1a_qwen4",
    max_steps_override: int = 380,
    smoke_only: bool = False,
    merge_mode: str = "streaming",
    trust_remote_code: bool = False,
    grad_accum: int = 8,
    learning_rate: float = 1.0e-4,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    from projects.common.budget_guard import check_modal_budget

    check_modal_budget(extra_est_usd=(2.0 if smoke_only else 10.0), require_zero_billed=True)

    verb_str = (repo_root / "projects" / "sessionwiki_jev" / "verbalizer.json").read_text(encoding="utf-8")
    fit_cal_src = (repo_root / "projects" / "common" / "fit_jev_calibration.py").read_text(encoding="utf-8")
    report = run_stage1a_b200.remote(
        model_id=model_id,
        dataset_rel=dataset_rel,
        cal_rel=cal_rel,
        canary_rel=canary_rel,
        out_rel=out_rel,
        verbalizer_json_str=verb_str,
        fit_cal_src=fit_cal_src,
        bucket_dataset_path=bucket_dataset_path,
        max_steps_override=max_steps_override,
        smoke_only=smoke_only,
        merge_mode=merge_mode,
        trust_remote_code=trust_remote_code,
        grad_accum=grad_accum,
        learning_rate=learning_rate,
    )
    check_modal_budget(extra_est_usd=0.0, require_zero_billed=True)
    rep_name = "smoke_qwen4_report.json" if smoke_only else "stage1a_qwen4_report.json"
    (repo_root / "projects" / "sessionwiki_jev" / rep_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

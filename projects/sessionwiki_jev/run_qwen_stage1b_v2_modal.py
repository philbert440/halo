"""Modal B200 Stage 1b v2 (16k SFT + Streaming Merge + S1/Calibration + vLLM Eval) for Qwen4-35B-A3B."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

_HALO_ROOT = Path(os.environ.get("HALO_COMPETITION_ROOT") or (Path.home() / "halo-competition"))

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
            build_vllm_b200_image,
        )
    else:
        from modal_qwen4_common import (  # type: ignore[import-not-found]
            QWEN4_HOST_MEMORY_MIB,
            QWEN4_LORA_REGEX,
            QWEN4_MODEL_ID,
            VERBALIZER_EXPECTED_SHA256,
            build_qwen4_halo_image,
            build_vllm_b200_image,
        )

    app = modal.App("halo-track2-sessionwiki-q4-s1b-v2-b200")
    image = build_qwen4_halo_image(modal)
    vllm_image = build_vllm_b200_image(modal)
    volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
else:
    QWEN4_MODEL_ID = "Qwen/Qwen4-35B-A3B"
    QWEN4_HOST_MEMORY_MIB = 196608
    QWEN4_LORA_REGEX = (
        r"^model\.language_model\.layers\.\d+\."
        r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
        r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj))$"
    )
    VERBALIZER_EXPECTED_SHA256 = "2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07"

    class _StubApp:
        def function(self, *a: Any, **kw: Any) -> Any:
            return lambda fn: fn

        def local_entrypoint(self, *a: Any, **kw: Any) -> Any:
            return lambda fn: fn

    app = _StubApp()
    image = None
    vllm_image = None
    volume = None


def build_stage1b_v2_sft_yaml(
    *,
    base_model_path: str,
    lora_regex: str,
    dataset_path: str,
    output_dir: str,
    full_steps: int,
    max_length: int = 16384,
    grad_accum: int = 12,
    lr: float = 2.0e-5,
    save_steps: int = 0,
    eval_steps: int = 0,
) -> str:
    warmup_steps = 1 if full_steps <= 10 else min(16, max(1, full_steps // 10))
    eff_save = save_steps if save_steps > 0 else min(80, full_steps)
    eff_eval = eval_steps if eval_steps > 0 else min(80, full_steps)
    return f"""model_name_or_path: {base_model_path}
text_only_model: false
attn_implementation: sdpa
pad_token: "<|endoftext|>"
moe_balancing: none
use_peft: true
lora_r: 32
lora_alpha: 64
lora_dropout: 0.0
lora_target_modules: '{lora_regex}'
dataset: {dataset_path}
train_on_completions_only: false
packing: true
max_length: {max_length}
liger_kernel_config:
  fused_linear_cross_entropy: true
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: {grad_accum}
max_steps: {full_steps}
warmup_steps: {warmup_steps}
learning_rate: {lr}
lr_scheduler_type: cosine
save_strategy: steps
save_steps: {eff_save}
save_only_model: true
save_total_limit: 2
eval_strategy: steps
eval_steps: {eff_eval}
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: true
output_dir: {output_dir}
logging_steps: 1
logging_first_step: true
report_to: none
remove_unused_columns: false
dataloader_num_workers: 2
"""


def _run_sft_with_vram_monitor(sft_yaml: Path) -> tuple[float, float, list[float]]:
    import re
    import subprocess
    import threading
    import time
    import torch

    vram_mib: list[int] = []
    stop_evt = threading.Event()

    def _poll_vram() -> None:
        while not stop_evt.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=3.0,
                )
                for ln in out.splitlines():
                    ln = ln.strip()
                    if ln.isdigit():
                        vram_mib.append(int(ln))
            except Exception:
                pass
            stop_evt.wait(0.5)

    mon = threading.Thread(target=_poll_vram, daemon=True)
    mon.start()

    losses: list[float] = []
    t0 = time.perf_counter()
    tail: list[str] = []
    try:
        proc = subprocess.Popen(
            ["python", "-u", "scripts/training/sft.py", str(sft_yaml)],
            cwd="/workspace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            tail.append(line)
            if len(tail) > 100:
                tail.pop(0)
            m_l = re.search(r"['\"]loss['\"]\s*:\s*['\"]?([0-9.eE+-]+)['\"]?", line)
            if m_l:
                try:
                    losses.append(float(m_l.group(1)))
                except ValueError:
                    pass
        rc = proc.wait()
    finally:
        stop_evt.set()
        mon.join(timeout=2.0)

    train_sec = time.perf_counter() - t0
    if rc != 0:
        raise RuntimeError(f"sft.py Stage 1b v2 failed rc={rc}:\n" + "".join(tail[-40:]))

    peak_gb = (max(vram_mib) / 1024.0) if vram_mib else (torch.cuda.max_memory_allocated() / (1024.0**3))
    return train_sec, round(float(peak_gb), 2), losses


_PROTECTED_MERGED_SLOTS = frozenset({
    "track2_current_merged",
    "track2_v2/s2_nowc_merged",
    "track2_v2/s2_wc_merged",
    "track2_v2/s2_wc_v2_merged",
})


def _assert_merged_slot_writable(base_rel: str, merged_out_rel: str) -> None:
    norm_merged = str(merged_out_rel).strip("/")
    norm_base = str(base_rel).strip("/")
    if norm_merged in _PROTECTED_MERGED_SLOTS:
        raise ValueError(f"Refusing to overwrite protected Modal merged slot: {norm_merged!r}")
    if norm_merged == "track2_v2/s1b_v2_merged" and norm_base != "track2_current_merged":
        raise ValueError(
            f"Refusing to overwrite track2_v2/s1b_v2_merged when base_rel={norm_base!r} != 'track2_current_merged'"
        )


@app.function(
    image=image,
    gpu="B200",
    memory=QWEN4_HOST_MEMORY_MIB,
    volumes=({"/mnt/halo": volume} if volume is not None else {}),
    secrets=([modal.Secret.from_name("huggingface-secret")] if modal is not None else {}),
    timeout=14400,
)
def run_stage1b_v2_b200(
    base_rel: str,
    bucket_dataset_path: str,
    cal_rel: str,
    canary_rel: str,
    out_rel: str,
    merged_out_rel: str,
    verbalizer_json_str: str,
    fit_cal_src: str,
    expected_train_rows: int,
    bucket_id: str = "philbert440/halo-runs",
    max_length: int = 16384,
    grad_accum: int = 12,
    learning_rate: float = 2.0e-5,
    max_steps_override: int = 0,
    merge_mode: str = "streaming",
    smoke_only: bool = False,
) -> dict[str, Any]:
    import gc
    import hashlib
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

    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    import halo  # noqa: F401
    from halo.checkpoint.tools.adapter_merge import _load_adapter
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.parallel.loader import load_distributed_model
    from halo.model_loading.tokenizer_setup import load_auto_tokenizer

    assert merge_mode in ("streaming", "fp32_norms"), f"Unsupported merge_mode: {merge_mode}"
    os.chdir("/workspace")
    mnt = Path("/mnt/halo")
    train_base_dir = mnt / base_rel
    assert (train_base_dir / "config.json").exists(), f"Missing read-only v1 base at {train_base_dir}"
    _assert_merged_slot_writable(base_rel, merged_out_rel)

    out_dir = mnt / out_rel
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path("/tmp/track2_s1b_v2_work")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    verb = json.loads(verbalizer_json_str)
    assert verb.get("sha256") == VERBALIZER_EXPECTED_SHA256, "Verbalizer SHA mismatch!"
    (work_dir / "verbalizer.json").write_text(verbalizer_json_str, encoding="utf-8")
    (work_dir / "fit_jev_calibration.py").write_text(fit_cal_src, encoding="utf-8")
    sys.path.insert(0, str(work_dir))
    import fit_jev_calibration  # type: ignore

    # Download fresh re-baked dataset from private HF bucket and assert exact row count match
    hf_token = os.environ.get("HF_TOKEN")
    fs = HfFileSystem(token=hf_token)
    ds_local = work_dir / "baked_s1b_v2_16k"
    ds_local.parent.mkdir(parents=True, exist_ok=True)
    fs.get(bucket_dataset_path, str(ds_local), recursive=True)
    if not (ds_local / "dataset_dict.json").exists():
        cands = list(ds_local.rglob("dataset_dict.json"))
        assert cands, f"Missing dataset_dict.json in {ds_local}"
        ds_local = cands[0].parent

    ds_obj = load_from_disk(str(ds_local))
    n_train = len(ds_obj["train"])
    n_val = len(ds_obj["test"])
    if expected_train_rows > 0:
        assert n_train == expected_train_rows, f"Bucket dataset row count {n_train} != expected {expected_train_rows}!"
    meta = json.loads((ds_local / "metadata.json").read_text(encoding="utf-8"))
    assert int(meta.get("max_length", 0)) == max_length, f"Metadata max_length {meta.get('max_length')} != {max_length}"

    def _load_model(path_str: str):
        pc = ParallelismConfig()
        m, t = load_distributed_model(
            model_name_or_path=path_str,
            parallelism_config=pc,
            dtype=torch.bfloat16,
            trust_remote_code=False,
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

    def _vision_sha(m: Any) -> str:
        vis_names = sorted(k for k, _ in m.named_parameters() if "visual" in k or "vision" in k)
        assert vis_names, "Expected non-empty vision parameters"
        params = dict(m.named_parameters())
        h = hashlib.sha256()
        for n in vis_names:
            h.update(n.encode("utf-8"))
            h.update(params[n].detach().cpu().to(torch.float32).numpy().tobytes())
        return h.hexdigest()

    canary_rows = [json.loads(l) for l in (mnt / canary_rel).read_text(encoding="utf-8").splitlines() if l.strip()]

    @torch.no_grad()
    def _score_canary(m, t) -> tuple[np.ndarray, dict[str, Any]]:
        dev = next(m.parameters()).device
        slot_t = torch.tensor(verb["verbalizer_ids"], device=dev, dtype=torch.long)
        n = len(canary_rows)
        logits_264 = np.zeros((n, 264), dtype=np.float32)
        ok = 0
        oomass: list[float] = []
        for i, row in enumerate(canary_rows):
            ids = t.encode(row["prompt"], add_special_tokens=False)[-max_length:]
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

    # Verify strict 190 Qwen4 LoRA modules & baseline canary before SFT
    base_m, base_tok = _load_model(str(train_base_dir))
    lora_regex = QWEN4_LORA_REGEX
    rx = re.compile(lora_regex)
    matched = [n for n, mod in base_m.named_modules() if isinstance(mod, torch.nn.Linear) and rx.match(n)]
    assert len(matched) == 190 and any(".self_attn." in n for n in matched) and any(".linear_attn." in n for n in matched)
    assert not any(
        bad in n for n in matched for bad in (".mlp.", ".shared_expert.", ".experts.", ".ple.", "indexer", "visual", "vision")
    )
    base_vis_sha = _vision_sha(base_m)
    base_logits, base_canary = _score_canary(base_m, base_tok)
    del base_m
    gc.collect()
    torch.cuda.empty_cache()

    planned_full_steps = min(150, max(120, math.ceil((1.30 * n_train) / grad_accum / 10.0) * 10))
    if max_steps_override > 0:
        full_steps = min(160, int(max_steps_override))
    else:
        full_steps = planned_full_steps

    sft_steps = 3 if smoke_only else full_steps
    sft_out = work_dir / "sft_v2_out"
    sft_yaml = work_dir / "sft_v2.yaml"
    sft_yaml.write_text(
        build_stage1b_v2_sft_yaml(
            base_model_path=str(train_base_dir),
            lora_regex=lora_regex,
            dataset_path=str(ds_local),
            output_dir=str(sft_out),
            full_steps=sft_steps,
            max_length=max_length,
            grad_accum=grad_accum,
            lr=learning_rate,
            save_steps=sft_steps if smoke_only else 75,
            eval_steps=sft_steps if smoke_only else 75,
        ),
        encoding="utf-8",
    )

    train_sec, peak_cuda_gb, losses = _run_sft_with_vram_monitor(sft_yaml)
    sec_per_step = train_sec / max(1, sft_steps)

    if smoke_only:
        projected_full_hours = round((planned_full_steps * sec_per_step) / 3600.0, 2)
        projected_modal_usd = round(projected_full_hours * 6.25, 2)
        smoke_rep = {
            "stage": "stage1b_v2_smoke",
            "smoke_only": True,
            "base_rel": base_rel,
            "base_canary": base_canary,
            "max_length": max_length,
            "grad_accum": grad_accum,
            "learning_rate": learning_rate,
            "n_train_packed_rows": n_train,
            "n_val_packed_rows": n_val,
            "smoke_steps": sft_steps,
            "planned_full_steps": planned_full_steps,
            "losses": [round(x, 4) for x in losses],
            "train_seconds": round(train_sec, 2),
            "sec_per_step": round(sec_per_step, 3),
            "peak_cuda_gb": peak_cuda_gb,
            "projected_full_hours": projected_full_hours,
            "projected_modal_usd": projected_modal_usd,
        }
        (out_dir / "stage1b_v2_smoke_report.json").write_text(json.dumps(smoke_rep, indent=2), encoding="utf-8")
        volume.commit()
        return smoke_rep

    # Locate final adapter checkpoint and verify vision/routed exclusion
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
    assert len(ad_weights) > 0 and not bad_vis and not bad_routed
    adapter_dst = out_dir / "adapter_full"
    shutil.rmtree(adapter_dst, ignore_errors=True)
    shutil.copytree(ckpt_dir, adapter_dst)

    # PEFT + In-mem parity -> Streaming merge -> Disk parity
    b_ref, tok_ref = _load_model(str(train_base_dir))
    peft_m = _load_adapter(b_ref, str(ckpt_dir), print)
    if next(peft_m.parameters()).device.type != "cuda":
        peft_m = peft_m.to("cuda")
    peft_m.eval()
    peft_logits, peft_canary = _score_canary(peft_m, tok_ref)
    inmem_m = peft_m.merge_and_unload()
    inmem_m.eval()
    inmem_logits, inmem_canary = _score_canary(inmem_m, tok_ref)
    del inmem_m, peft_m, b_ref
    gc.collect()
    torch.cuda.empty_cache()

    merged_local = work_dir / "merged_bf16"
    merge_flag = "--streaming" if merge_mode == "streaming" else "--fp32_norms"
    t_m0 = time.perf_counter()
    m_proc = subprocess.run(
        ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(ckpt_dir), "--output_dir", str(merged_local), merge_flag],
        cwd="/workspace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    merge_sec = time.perf_counter() - t_m0
    sys.stdout.write(m_proc.stdout)
    if m_proc.returncode != 0:
        raise RuntimeError(f"merge_peft_adapters.py failed rc={m_proc.returncode}")
    if not (merged_local / "tokenizer.json").exists():
        load_auto_tokenizer(str(train_base_dir), trust_remote_code=False).save_pretrained(str(merged_local))

    disk_m, tok_d = _load_model(str(merged_local))
    disk_vis_sha = _vision_sha(disk_m)
    assert base_vis_sha == disk_vis_sha, f"Vision weights altered: {base_vis_sha} != {disk_vis_sha}"
    disk_logits, disk_canary = _score_canary(disk_m, tok_d)
    drift = float(np.max(np.abs(disk_logits - inmem_logits)))
    flips = int(np.sum(np.argmax(disk_logits, axis=1) != np.argmax(inmem_logits, axis=1)))
    assert drift < 0.05 and flips == 0, f"Merge parity failed: drift={drift}, flips={flips}"

    cal_res = fit_jev_calibration.fit_calibration(
        model_path=str(merged_local),
        cal_jsonl=mnt / cal_rel,
        verbalizer_json=work_dir / "verbalizer.json",
        out_dir=out_dir,
        batch_size=4,
        model=disk_m,
        tok=tok_d,
        cache_logits_path=out_dir / "cal_logits_s1b_v2.npz",
    )
    del disk_m
    gc.collect()
    torch.cuda.empty_cache()

    merged_cfg = json.loads((merged_local / "config.json").read_text(encoding="utf-8"))
    has_root_tok = (merged_local / "tokenizer.json").exists()
    vision_frozen = base_vis_sha == disk_vis_sha
    assert merged_cfg.get("model_type") == "qwen4_moe" and has_root_tok and vision_frozen

    # Atomically promote to isolated v2 path (/mnt/halo/track2_v2/s1b_v2_merged)
    merged_dst = mnt / merged_out_rel
    merged_tmp = mnt / f"{merged_out_rel}_tmp"
    merged_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(merged_tmp, ignore_errors=True)
    shutil.copytree(merged_local, merged_tmp, dirs_exist_ok=True)
    shutil.rmtree(merged_dst, ignore_errors=True)
    merged_tmp.rename(merged_dst)

    val_sel = (
        cal_res["cal_val_temp_plus_bias_metrics"]["overall"]
        if cal_res["selected_mode"] == "temp_plus_l2_bias"
        else cal_res["cal_val_temp_only_metrics"]["overall"]
    )
    report: dict[str, Any] = {
        "stage": "stage1b_v2",
        "smoke_only": False,
        "base_rel": base_rel,
        "merged_out_rel": merged_out_rel,
        "merge_mode": merge_mode,
        "max_length": max_length,
        "grad_accum": grad_accum,
        "n_train_packed_rows": n_train,
        "n_val_packed_rows": n_val,
        "max_steps": full_steps,
        "learning_rate": learning_rate,
        "first_loss": round(losses[0], 4) if losses else None,
        "last_loss": round(losses[-1], 4) if losses else None,
        "train_seconds": round(train_sec, 2),
        "sec_per_step": round(sec_per_step, 3),
        "peak_cuda_gb": peak_cuda_gb,
        "merge_seconds": round(merge_sec, 2),
        "parity": {
            "v1_base_canary": base_canary,
            "peft_canary": peft_canary,
            "inmem_canary": inmem_canary,
            "disk_canary": disk_canary,
            "disk_vs_inmem_max_abs_drift": round(drift, 6),
            "disk_vs_inmem_264_flips": flips,
            "disk_vs_v1_max_abs": round(float(np.max(np.abs(disk_logits - base_logits))), 6),
        },
        "integrity": {
            "model_type": merged_cfg.get("model_type"),
            "has_root_tokenizer_json": has_root_tok,
            "vision_frozen_identical": vision_frozen,
            "vision_sha256": disk_vis_sha,
        },
        "calibration_summary": {
            "selected_mode": cal_res["selected_mode"],
            "temperatures": cal_res["temperatures"],
            "mean_out_of_slot_mass": cal_res["mean_out_of_slot_mass"],
            "val_selected": val_sel,
        },
        "bucket_uploaded": False,
    }
    rep_path = out_dir / "stage1b_v2_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    volume.commit()

    try:
        api = HfApi(token=hf_token)
        add_pairs: list[tuple[Path, str]] = [(rep_path, f"{out_rel}/stage1b_v2_report.json")]
        for fname in ("calibration.json", "decision_head.json"):
            fp = out_dir / fname
            if fp.exists():
                add_pairs.append((fp, f"{out_rel}/{fname}"))
        for fp in sorted(adapter_dst.rglob("*")):
            if fp.is_file():
                add_pairs.append((fp, f"{out_rel}/adapter_full/{fp.relative_to(adapter_dst)}"))
        api.batch_bucket_files(bucket_id=bucket_id, add=[(str(src), dst) for src, dst in add_pairs])
        report["bucket_uploaded"] = True
        rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        volume.commit()
    except Exception as exc:
        report["bucket_upload_error"] = repr(exc)
        rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        volume.commit()

    return report


@app.function(
    image=vllm_image,
    gpu="B200",
    memory=QWEN4_HOST_MEMORY_MIB,
    volumes=({"/mnt/halo": volume} if volume is not None else {}),
    secrets=([modal.Secret.from_name("huggingface-secret")] if modal is not None else {}),
    timeout=3600,
)
def eval_realworld_vllm_b200(
    merged_rel: str,
    realworld_eval_jsonl_str: str,
    repo_files: dict[str, str],
    max_model_len: int = 36864,
    max_prompt_tokens: int = 34816,
    gen_max_tokens: int = 1536,
    seed: int = 42,
) -> tuple[dict[str, Any], str]:
    import shutil
    import subprocess

    mnt = Path("/mnt/halo")
    model_dir = mnt / merged_rel
    assert (model_dir / "config.json").exists(), f"Missing merged model at {model_dir}"

    work = Path("/tmp/rw_eval_b200")
    shutil.rmtree(work, ignore_errors=True)
    repo_root = work / "repo"
    for rel_path, content in repo_files.items():
        dst = repo_root / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")

    eval_p = work / "realworld_mem_eval_120.jsonl"
    eval_p.write_text(realworld_eval_jsonl_str, encoding="utf-8")
    out_json = work / "report.json"
    traces_p = work / "traces.jsonl"

    env = {
        **os.environ,
        "PYTHONPATH": f"{repo_root}:{os.environ.get('PYTHONPATH', '')}",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    }
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(repo_root / "projects/sessionwiki_jev/run_eval_realworld_vllm.py"),
            "--model",
            str(model_dir),
            "--eval_jsonl",
            str(eval_p),
            "--out_json",
            str(out_json),
            "--traces_out",
            str(traces_p),
            "--max_model_len",
            str(max_model_len),
            "--max_prompt_tokens",
            str(max_prompt_tokens),
            "--gen_max_tokens",
            str(gen_max_tokens),
            "--tp",
            "1",
            "--seed",
            str(seed),
        ],
        env=env,
        check=True,
    )
    report = json.loads(out_json.read_text(encoding="utf-8"))
    traces_str = traces_p.read_text(encoding="utf-8")
    return report, traces_str


def run_self_test() -> dict[str, Any]:
    yml = build_stage1b_v2_sft_yaml(
        base_model_path="/mnt/halo/track2_current_merged",
        lora_regex=QWEN4_LORA_REGEX,
        dataset_path="/tmp/ds_v2",
        output_dir="/tmp/out_v2",
        full_steps=250,
    )
    assert "max_length: 16384" in yml
    assert "learning_rate: 2e-05" in yml
    assert "gradient_accumulation_steps: 12" in yml
    assert "packing: true" in yml
    assert "train_on_completions_only: false" in yml
    assert "moe_balancing: none" in yml
    assert "shared_expert" not in yml
    assert "max_steps: 250" in yml and "save_steps: 80" in yml and "eval_steps: 80" in yml

    yml_smoke = build_stage1b_v2_sft_yaml(
        base_model_path="/mnt/halo/track2_current_merged",
        lora_regex=QWEN4_LORA_REGEX,
        dataset_path="/tmp/ds_v2",
        output_dir="/tmp/out_v2",
        full_steps=3,
        save_steps=3,
        eval_steps=3,
    )
    assert "max_steps: 3" in yml_smoke and "warmup_steps: 1" in yml_smoke and "save_steps: 3" in yml_smoke
    _assert_merged_slot_writable("track2_v2/s2_nowc_merged", "track2_v2/s25_unified_merged")
    for bad_base, bad_dst in (
        ("track2_v2/s2_nowc_merged", "track2_current_merged"),
        ("track2_v2/s2_nowc_merged", "track2_v2/s2_nowc_merged"),
        ("track2_v2/s2_nowc_merged", "track2_v2/s2_wc_merged"),
        ("track2_v2/s2_nowc_merged", "track2_v2/s2_wc_v2_merged"),
        ("track2_v2/s2_nowc_merged", "track2_v2/s1b_v2_merged"),
    ):
        try:
            _assert_merged_slot_writable(bad_base, bad_dst)
            raise AssertionError(f"Expected slot guard to reject ({bad_base}, {bad_dst})")
        except ValueError:
            pass
    return {"status": "self_test_passed", "yaml_lines": len(yml.splitlines())}


@app.local_entrypoint()
def main(
    smoke_only: bool = False,
    eval_only: bool = False,
    base_rel: str = "track2_current_merged",
    merged_rel: str = "track2_v2/s1b_v2_merged",
    out_rel: str = "track2_v2/s1b_v2",
    bucket_dataset_path: str = "buckets/philbert440/halo-runs/track2_v2/baked_s1b_v2_16k",
    cal_rel: str = "track2_raw_s1a/cal_qwen_5k.jsonl",
    canary_rel: str = "track2_raw_s1a/canary_qwen_200.jsonl",
    max_length: int = 16384,
    grad_accum: int = 12,
    learning_rate: float = 2.0e-5,
    max_steps_override: int = 0,
    merge_mode: str = "streaming",
    report_name: str = "",
    manifest_name: str = "baked_qwen4_s1b_v2_manifest.json",
    est_usd_override: float = 0.0,
    eval_report_name: str = "s1b_v2_realworld_eval_report.json",
    eval_traces_path: str = str(_HALO_ROOT / "local_data/track2_v2/s1b_v2_realworld_eval_traces.jsonl"),
    realworld_eval_jsonl: str = "",
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    from projects.common.budget_guard import check_modal_budget

    if eval_only:
        check_modal_budget(extra_est_usd=1.0, require_zero_billed=True)
        rel_paths = [
            "projects/__init__.py",
            "projects/common/__init__.py",
            "projects/common/budget_guard.py",
            "projects/sessionwiki_jev/__init__.py",
            "projects/sessionwiki_jev/eval_scorer.py",
            "projects/sessionwiki_jev/eval_realworld_v2.py",
            "projects/sessionwiki_jev/modal_qwen4_common.py",
            "projects/sessionwiki_jev/build_v2_workspaces.py",
            "projects/sessionwiki_jev/run_eval_realworld_vllm.py",
        ]
        repo_files = {rp: (repo_root / rp).read_text(encoding="utf-8") for rp in rel_paths}
        rw_eval_p = Path(realworld_eval_jsonl) if realworld_eval_jsonl else (_HALO_ROOT / "local_data/track2_v2/realworld_mem_eval_120.jsonl")
        rw_jsonl_str = rw_eval_p.read_text(encoding="utf-8")
        report, traces_str = eval_realworld_vllm_b200.remote(
            merged_rel=merged_rel,
            realworld_eval_jsonl_str=rw_jsonl_str,
            repo_files=repo_files,
        )
        check_modal_budget(extra_est_usd=0.0, require_zero_billed=True)
        (repo_root / "projects/sessionwiki_jev" / eval_report_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
        tp = Path(eval_traces_path)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(traces_str, encoding="utf-8")
        n_traces = sum(1 for ln in traces_str.splitlines() if ln.strip())
        assert n_traces == 120, f"Expected 120 eval traces, got {n_traces}"
        print(json.dumps(report, indent=2))
        return

    _assert_merged_slot_writable(base_rel, merged_rel)
    est_usd = 1.0 if smoke_only else (est_usd_override if est_usd_override > 0.0 else 14.0)
    check_modal_budget(extra_est_usd=est_usd, require_zero_billed=True)

    man_path = repo_root / "projects/sessionwiki_jev" / manifest_name
    expected_train_rows = int(json.loads(man_path.read_text(encoding="utf-8"))["packed_train_rows"]) if man_path.exists() else 0
    verb_str = (repo_root / "projects/sessionwiki_jev/verbalizer.json").read_text(encoding="utf-8")
    fit_cal_src = (repo_root / "projects/common/fit_jev_calibration.py").read_text(encoding="utf-8")

    rep = run_stage1b_v2_b200.remote(
        base_rel=base_rel,
        bucket_dataset_path=bucket_dataset_path,
        cal_rel=cal_rel,
        canary_rel=canary_rel,
        out_rel=out_rel,
        merged_out_rel=merged_rel,
        verbalizer_json_str=verb_str,
        fit_cal_src=fit_cal_src,
        expected_train_rows=expected_train_rows,
        max_length=max_length,
        grad_accum=grad_accum,
        learning_rate=learning_rate,
        max_steps_override=max_steps_override,
        merge_mode=merge_mode,
        smoke_only=smoke_only,
    )
    check_modal_budget(extra_est_usd=0.0, require_zero_billed=True)
    out_rep_name = report_name or ("stage1b_v2_smoke_report.json" if smoke_only else "stage1b_v2_report.json")
    (repo_root / "projects/sessionwiki_jev" / out_rep_name).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Track 2 Stage 1b v2 Modal B200 Runner")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        print(json.dumps(run_self_test(), indent=2))

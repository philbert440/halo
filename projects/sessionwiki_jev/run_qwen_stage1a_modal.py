"""Modal B200 Stage 1a SFT + --fp32_norms Merge + Frozen 5k Calibration runner for Track 2 SessionWiki-JEV."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import modal

app = modal.App("halo-track2-sessionwiki-s1a-b200")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HALO_FLA_L2NORM_FIXED_NB": "1",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TRITON_CACHE_DIR": "/tmp/triton_cache",
            "TORCHINDUCTOR_CACHE_DIR": "/tmp/torchinductor_cache",
            "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": "/tmp/fa4_cute_cache",
            "TMPDIR": "/tmp",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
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
    max_steps_override: int = 0,
    trust_remote_code: bool = False,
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
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    import halo  # noqa: F401
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.parallel.loader import load_distributed_model

    os.chdir("/workspace")
    mnt = Path("/mnt/halo")
    out_dir = mnt / out_rel
    work_dir = Path("/tmp/track2_s1a_work")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    verb = json.loads(verbalizer_json_str)
    expected_sha = "2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07"
    if verb.get("sha256") != expected_sha:
        raise RuntimeError(f"Verbalizer mismatch: {verb.get('sha256')} != {expected_sha}")

    verb_path = work_dir / "verbalizer.json"
    verb_path.write_text(verbalizer_json_str, encoding="utf-8")
    fit_cal_path = work_dir / "fit_jev_calibration.py"
    fit_cal_path.write_text(fit_cal_src, encoding="utf-8")

    ds_path = mnt / dataset_rel
    cal_path = mnt / cal_rel
    canary_path = mnt / canary_rel
    assert ds_path.exists(), f"Missing dataset dir: {ds_path}"
    assert cal_path.exists() and canary_path.exists(), "Missing cal or canary jsonl on Modal volume"

    canary_rows = [json.loads(l) for l in canary_path.read_text(encoding="utf-8").split("\n") if l.strip()]

    def _load_model(path_str: str):
        pc = ParallelismConfig()
        m, t = load_distributed_model(
            model_name_or_path=path_str,
            parallelism_config=pc,
            dtype=torch.bfloat16,
            trust_remote_code=trust_remote_code,
            attn_implementation="flash_attention_2",
            use_liger_kernel=False,
        )
        t.pad_token = "<|endoftext|>"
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

    # Discover linear modules & score Base canary
    base_model, tok = _load_model(model_id)
    attn_names = sorted({
        n.split(".")[-1]
        for n, mod in base_model.named_modules()
        if isinstance(mod, torch.nn.Linear)
        and (".self_attn." in n or ".linear_attn." in n)
        and ("language_model.layers." in n or "model.layers." in n)
    })
    assert attn_names, "No attention linear leaf names discovered"
    lora_regex = rf".*(?:language_model|model)\.layers\.\d+\..*\.({'|'.join(attn_names)})$"
    base_logits, base_metrics = _score_canary(base_model, tok)
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    ds_obj = load_from_disk(str(ds_path))
    n_train = len(ds_obj["train"])
    grad_accum = 16
    raw_steps = max(50, math.ceil(n_train / grad_accum))
    full_steps = int(max_steps_override) if max_steps_override > 0 else int(math.ceil(raw_steps / 50.0) * 50)

    sft_out = work_dir / "sft_out"
    sft_yaml = work_dir / "sft.yaml"
    sft_yaml.write_text(
        f"""model_name_or_path: {model_id}
attn_implementation: flash_attention_2
pad_token: "<|endoftext|>"
eos_token: "<|im_end|>"
use_peft: true
lora_r: 32
lora_alpha: 64
lora_dropout: 0.0
lora_target_modules: '{lora_regex}'
dataset: {ds_path}
train_on_completions_only: false
packing: true
max_length: 8192
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: {grad_accum}
max_steps: {full_steps}
warmup_steps: 16
learning_rate: 8.0e-05
lr_scheduler_type: cosine
save_strategy: steps
save_steps: 50
save_only_model: true
save_total_limit: 2
eval_strategy: steps
eval_steps: 50
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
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
    ckpt_dir = ckpts[-1][1] if ckpts else sft_out
    ad_weights = load_file(str(ckpt_dir / "adapter_model.safetensors"))
    bad_vis = [k for k in ad_weights if "visual" in k or "vision" in k]
    assert not bad_vis, f"Vision tower unexpectedly adapted: {bad_vis[:5]}"

    shutil.copytree(ckpt_dir, out_dir / "adapter_full", dirs_exist_ok=True)

    # PEFT + In-mem parity -> Disk --fp32_norms merge
    b_ref, tok_ref = _load_model(model_id)
    peft_m = PeftModel.from_pretrained(b_ref, str(ckpt_dir))
    peft_m.eval()
    peft_logits, peft_metrics = _score_canary(peft_m, tok_ref)
    inmem_m = peft_m.merge_and_unload()
    inmem_m.eval()
    inmem_logits, inmem_metrics = _score_canary(inmem_m, tok_ref)
    del inmem_m, peft_m, b_ref
    gc.collect()
    torch.cuda.empty_cache()

    merged_local = work_dir / "merged_bf16"
    t_m0 = time.perf_counter()
    m_proc = subprocess.run(
        [
            "python", "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir", str(ckpt_dir),
            "--output_dir", str(merged_local),
            "--fp32_norms",
        ],
        cwd="/workspace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    merge_sec = time.perf_counter() - t_m0
    sys.stdout.write(m_proc.stdout)
    if m_proc.returncode != 0:
        raise RuntimeError(f"merge_peft_adapters.py failed rc={m_proc.returncode}")
    if not (merged_local / "tokenizer.json").exists() and not (merged_local / "tiktoken.model").exists():
        AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code).save_pretrained(str(merged_local))

    disk_m, tok_d = _load_model(str(merged_local))
    disk_logits, disk_metrics = _score_canary(disk_m, tok_d)

    drift = float(np.max(np.abs(disk_logits - inmem_logits)))
    flips = int(np.sum(np.argmax(disk_logits, axis=1) != np.argmax(inmem_logits, axis=1)))
    assert drift < 0.05 and flips == 0, f"Merge parity failed: drift={drift}, flips={flips}"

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
        batch_size=1,
        model=disk_m,
        tok=tok_d,
        cache_logits_path=out_dir / "cal_logits_s1a.npz",
    )
    del disk_m
    gc.collect()
    torch.cuda.empty_cache()

    shutil.copytree(merged_local, out_dir / "merged_bf16", dirs_exist_ok=True)
    report = {
        "model_id": model_id,
        "lora_regex": lora_regex,
        "n_train_packed_rows": n_train,
        "max_steps": full_steps,
        "logged_steps": len(losses),
        "first_loss": round(losses[0], 4) if losses else None,
        "last_loss": round(losses[-1], 4) if losses else None,
        "train_seconds": round(train_sec, 2),
        "merge_seconds": round(merge_sec, 2),
        "parity": {
            "base_canary": base_metrics,
            "peft_canary": peft_metrics,
            "inmem_canary": inmem_metrics,
            "disk_canary": disk_metrics,
            "disk_vs_inmem_max_abs_drift": round(drift, 6),
            "disk_vs_inmem_264_flips": flips,
        },
        "calibration_summary": {
            "selected_mode": cal_res["selected_mode"],
            "temperatures": cal_res["temperatures"],
            "mean_out_of_slot_mass": cal_res["mean_out_of_slot_mass"],
            "val_selected": (
                cal_res["cal_val_temp_plus_bias_metrics"]["overall"]
                if cal_res["selected_mode"] == "temp_plus_l2_bias"
                else cal_res["cal_val_temp_only_metrics"]["overall"]
            ),
        },
    }
    (out_dir / "stage1a_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    volume.commit()
    return report


@app.local_entrypoint()
def main(
    model_id: str = "Qwen/Qwen4-35B-A3B",
    dataset_rel: str = "track2_baked_qwen/data_qwen4_35b_a3b_s1a",
    cal_rel: str = "track2_raw_s1a/cal_qwen_5k.jsonl",
    canary_rel: str = "track2_raw_s1a/canary_qwen_200.jsonl",
    out_rel: str = "track2_s1a_qwen4",
    max_steps_override: int = 0,
    trust_remote_code: bool = False,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    from projects.common.budget_guard import check_modal_budget

    check_modal_budget(extra_est_usd=25.0, require_zero_billed=True)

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
        max_steps_override=max_steps_override,
        trust_remote_code=trust_remote_code,
    )
    check_modal_budget(extra_est_usd=0.0, require_zero_billed=True)
    print(json.dumps(report, indent=2))

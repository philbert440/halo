"""HF Jobs H200 runner for Stage 2.5 Dual-Prompt Consolidation (`s25_unified`) + Suite A (600)."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_EXPECTED_VISION_SHA256 = "92a82928213aaa1f0a0da4f6a8227c0759f8bca334f13ae5954df546b4c0206b"
_VERBALIZER_EXPECTED_SHA256 = "2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07"
_QWEN4_LORA_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj))$"
)
_PROTECTED_MERGED_SLOTS = frozenset({
    "track2_current_merged",
    "track2_v2/s1b_v2_merged",
    "track2_v2/s2_nowc_merged",
    "track2_v2/s2_wc_merged",
    "track2_v2/s2_wc_v2_merged",
    "track2_v2/s25_unified_merged",
    "track2_v2/s25_v2_unified_merged",
})


def _assert_safe_merged_rel(merged_out_rel: str) -> None:
    norm = str(merged_out_rel).strip("/")
    if norm in _PROTECTED_MERGED_SLOTS:
        raise ValueError(f"Refusing to overwrite protected slot: {norm!r}")


def build_s25_sft_yaml(
    *,
    base_model_path: str,
    lora_regex: str,
    dataset_path: str,
    output_dir: str,
    full_steps: int,
    max_length: int = 16384,
    grad_accum: int = 12,
    lr: float = 1.5e-5,
    save_steps: int = 22,
    eval_steps: int = 22,
) -> str:
    warmup_steps = 1 if full_steps <= 10 else min(16, max(1, full_steps // 10))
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
save_steps: {save_steps}
save_only_model: true
save_total_limit: 2
eval_strategy: steps
eval_steps: {eval_steps}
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


def _overlay_halo_workspace(repo_dir: Path) -> None:
    ws = Path("/workspace")
    for sub in ("halo", "scripts", "jinja-templates", "packages"):
        src = repo_dir / sub
        if src.is_dir():
            shutil.copytree(src, ws / sub, dirs_exist_ok=True)
    for p in (str(ws), str(repo_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(str(ws))


def _patch_adapter_and_merge(
    *,
    src_adapter: Path,
    staged_adapter: Path,
    base_dir: Path,
    merged_out: Path,
) -> None:
    assert (src_adapter / "adapter_config.json").exists(), f"Missing adapter_config.json in {src_adapter}"
    assert (src_adapter / "adapter_model.safetensors").exists(), f"Missing adapter_model.safetensors in {src_adapter}"
    shutil.rmtree(staged_adapter, ignore_errors=True)
    shutil.copytree(src_adapter, staged_adapter)
    cfg_p = staged_adapter / "adapter_config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["base_model_name_or_path"] = str(base_dir)
    cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    shutil.rmtree(merged_out, ignore_errors=True)
    cmd = [
        sys.executable,
        "-u",
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        str(staged_adapter),
        "--output_dir",
        str(merged_out),
        "--streaming",
    ]
    print(f"[s25-hf] running merge: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"merge_peft_adapters failed rc={proc.returncode}:\n{proc.stdout[-3000:]}")
    for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if not (merged_out / fname).exists():
            if (staged_adapter / fname).exists():
                shutil.copy2(staged_adapter / fname, merged_out / fname)
            elif (base_dir / fname).exists():
                shutil.copy2(base_dir / fname, merged_out / fname)
    assert (merged_out / "config.json").exists() and (merged_out / "tokenizer.json").exists(), (
        f"Incomplete merged dir at {merged_out}"
    )


def _run_sft_with_vram_monitor(sft_yaml: Path) -> tuple[float, float, list[float]]:
    import threading
    import torch

    vram_mib: list[int] = []
    stop_evt = threading.Event()

    def _poll() -> None:
        while not stop_evt.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=3.0,
                )
                for ln in out.splitlines():
                    if ln.strip().isdigit():
                        vram_mib.append(int(ln.strip()))
            except Exception:
                pass
            stop_evt.wait(2.0)

    mon = threading.Thread(target=_poll, daemon=True)
    mon.start()
    losses: list[float] = []
    tail: list[str] = []
    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(
            [sys.executable, "-u", "scripts/training/sft.py", str(sft_yaml)],
            cwd="/workspace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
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
        raise RuntimeError(f"sft.py failed rc={rc}:\n" + "".join(tail[-50:]))
    peak_gb = (max(vram_mib) / 1024.0) if vram_mib else (torch.cuda.max_memory_allocated() / (1024.0**3))
    return train_sec, round(float(peak_gb), 2), losses


def run_job(args: argparse.Namespace) -> dict[str, Any]:
    outputs_root = Path(args.outputs_root)
    repo_dir = Path(args.repo_dir)
    work_dir = Path(args.work_dir)
    runner_dir = outputs_root / "track2_v2/s25_hf_runner"
    out_dir = outputs_root / args.out_rel
    merged_dst = outputs_root / args.merged_rel
    _assert_safe_merged_rel(args.merged_rel)

    _overlay_halo_workspace(repo_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    du = shutil.disk_usage(work_dir)
    print(f"[s25-hf] work_dir={work_dir} free_gb={du.free / (1024**3):.1f}", flush=True)

    import numpy as np
    import torch
    from datasets import load_from_disk
    from huggingface_hub import HfFileSystem, snapshot_download
    from safetensors.torch import load_file

    import halo  # noqa: F401
    from halo.checkpoint.tools.adapter_merge import _load_adapter
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.parallel.loader import load_distributed_model
    from halo.model_loading.tokenizer_setup import load_auto_tokenizer
    from projects.common import fit_jev_calibration
    try:
        import datasketch  # noqa: F401
    except ImportError:
        import types

        mod_dec = types.ModuleType("projects.common.decontaminate")
        mod_dec.decontaminate_records = lambda r, *a, **kw: (r, {})  # type: ignore[attr-defined]
        sys.modules["projects.common.decontaminate"] = mod_dec
    from projects.sessionwiki_jev import build_raw_stage1a, eval_final_track2_modal

    hf_token = os.environ.get("HF_TOKEN") or None
    verb_p = repo_dir / "projects/sessionwiki_jev/verbalizer.json"
    verb = json.loads(verb_p.read_text(encoding="utf-8"))
    assert verb.get("sha256") == _VERBALIZER_EXPECTED_SHA256, "Verbalizer SHA mismatch!"

    # Step B: Reconstruct s2_nowc_merged bit-exact via streaming merge (v1 -> +s1b_v2 -> +s2_nowc)
    t_rec0 = time.perf_counter()
    v1_base = work_dir / "v1_base"
    snapshot_download("philbert440/SessionWiki-JEV", local_dir=str(v1_base), token=hf_token)

    s1b_v2_merged = work_dir / "s1b_v2_merged"
    _patch_adapter_and_merge(
        src_adapter=outputs_root / "track2_v2/s1b_v2/adapter_full",
        staged_adapter=work_dir / "ad_s1b_v2",
        base_dir=v1_base,
        merged_out=s1b_v2_merged,
    )
    shutil.rmtree(v1_base, ignore_errors=True)

    s2_nowc_merged = work_dir / "s2_nowc_merged"
    _patch_adapter_and_merge(
        src_adapter=outputs_root / "track2_v2/s2_nowc/adapter_full",
        staged_adapter=work_dir / "ad_s2_nowc",
        base_dir=s1b_v2_merged,
        merged_out=s2_nowc_merged,
    )
    shutil.rmtree(s1b_v2_merged, ignore_errors=True)
    reconstruct_sec = round(time.perf_counter() - t_rec0, 2)
    print(f"[s25-hf] reconstructed s2_nowc_merged in {reconstruct_sec}s", flush=True)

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

    canary_rows = [json.loads(l) for l in (runner_dir / "canary_qwen_200.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    @torch.no_grad()
    def _score_canary(m: Any, t: Any) -> tuple[np.ndarray, dict[str, Any]]:
        dev = next(m.parameters()).device
        slot_t = torch.tensor(verb["verbalizer_ids"], device=dev, dtype=torch.long)
        n = len(canary_rows)
        logits_264 = np.zeros((n, 264), dtype=np.float32)
        ok = 0
        oomass: list[float] = []
        for i, row in enumerate(canary_rows):
            ids = t.encode(row["prompt"], add_special_tokens=False)[-args.max_length :]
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

    # Step C: Verify reconstructed s2_nowc_merged (190 LoRA targets, vision SHA, canary accuracy >= 0.84)
    base_m, base_tok = _load_model(str(s2_nowc_merged))
    rx = re.compile(_QWEN4_LORA_REGEX)
    matched = [n for n, mod in base_m.named_modules() if isinstance(mod, torch.nn.Linear) and rx.match(n)]
    assert len(matched) == 190 and any(".self_attn." in n for n in matched) and any(".linear_attn." in n for n in matched)
    assert not any(bad in n for n in matched for bad in (".mlp.", ".shared_expert.", ".experts.", ".ple.", "indexer", "visual", "vision"))
    base_vis_sha = _vision_sha(base_m)
    assert base_vis_sha == _EXPECTED_VISION_SHA256, f"Reconstructed s2_nowc vision SHA mismatch: {base_vis_sha}"
    base_logits, base_canary = _score_canary(base_m, base_tok)
    print(f"[s25-hf] reconstructed s2_nowc canary={base_canary}", flush=True)
    assert base_canary["accuracy"] >= 0.84, f"Reconstructed s2_nowc canary too low: {base_canary}"
    del base_m
    gc.collect()
    torch.cuda.empty_cache()

    # Step D: Stage baked dataset locally & run Stage 2.5 SFT
    ds_local = work_dir / "ds_s25"
    bucket_ds = outputs_root / args.dataset_rel
    if (bucket_ds / "dataset_dict.json").exists():
        shutil.copytree(bucket_ds, ds_local, dirs_exist_ok=True)
    else:
        HfFileSystem(token=hf_token).get(f"buckets/philbert440/halo-runs/{args.dataset_rel}", str(ds_local), recursive=True)
    if not (ds_local / "dataset_dict.json").exists():
        cands = list(ds_local.rglob("dataset_dict.json"))
        assert cands, f"Missing dataset_dict.json in {ds_local}"
        ds_local = cands[0].parent
    ds_obj = load_from_disk(str(ds_local))
    n_train, n_val = len(ds_obj["train"]), len(ds_obj["test"])
    if args.expected_train_rows > 0:
        assert n_train == args.expected_train_rows, f"Expected {args.expected_train_rows} packed train rows, got {n_train}"

    sft_out = work_dir / "sft_out"
    sft_yaml = work_dir / "sft_s25.yaml"
    sft_yaml.write_text(
        build_s25_sft_yaml(
            base_model_path=str(s2_nowc_merged),
            lora_regex=_QWEN4_LORA_REGEX,
            dataset_path=str(ds_local),
            output_dir=str(sft_out),
            full_steps=args.max_steps,
            max_length=args.max_length,
            grad_accum=args.grad_accum,
            lr=args.learning_rate,
            save_steps=max(1, args.max_steps // 2),
            eval_steps=max(1, args.max_steps // 2),
        ),
        encoding="utf-8",
    )
    train_sec, peak_cuda_gb, losses = _run_sft_with_vram_monitor(sft_yaml)
    sec_per_step = train_sec / max(1, args.max_steps)

    # Step E: Adapter verification & immediate durable backup to /outputs/track2_v2/s25_unified/adapter_full
    ckpts = sorted(
        [(int(m.group(1)), p) for p in sft_out.glob("checkpoint-*") if (m := re.match(r"checkpoint-(\d+)$", p.name)) and (p / "adapter_model.safetensors").exists()],
        key=lambda x: x[0],
    )
    ckpt_dir = sft_out if (sft_out / "adapter_model.safetensors").exists() else ckpts[-1][1]
    ad_weights = load_file(str(ckpt_dir / "adapter_model.safetensors"))
    assert len(ad_weights) > 0
    assert not any(b in k for k in ad_weights for b in ("visual", "vision", ".experts.", ".shared_expert.", ".mlp."))
    adapter_dst = out_dir / "adapter_full"
    shutil.rmtree(adapter_dst, ignore_errors=True)
    shutil.copytree(ckpt_dir, adapter_dst)
    print(f"[s25-hf] durably saved adapter_full to {adapter_dst}", flush=True)

    # PEFT + in-mem merge parity
    b_ref, tok_ref = _load_model(str(s2_nowc_merged))
    peft_m = _load_adapter(b_ref, str(ckpt_dir), print)
    if next(peft_m.parameters()).device.type != "cuda":
        peft_m = peft_m.to("cuda")
    peft_m.eval()
    _, peft_canary = _score_canary(peft_m, tok_ref)
    inmem_m = peft_m.merge_and_unload()
    inmem_m.eval()
    inmem_logits, inmem_canary = _score_canary(inmem_m, tok_ref)
    del inmem_m, peft_m, b_ref
    gc.collect()
    torch.cuda.empty_cache()

    # Streaming merge -> s25_unified_merged
    merged_local = work_dir / "s25_unified_merged"
    t_m0 = time.perf_counter()
    _patch_adapter_and_merge(
        src_adapter=ckpt_dir,
        staged_adapter=work_dir / "ad_s25_final",
        base_dir=s2_nowc_merged,
        merged_out=merged_local,
    )
    merge_sec = round(time.perf_counter() - t_m0, 2)
    shutil.rmtree(s2_nowc_merged, ignore_errors=True)

    disk_m, _ = _load_model(str(merged_local))
    tok_d = load_auto_tokenizer(str(merged_local), trust_remote_code=False)
    disk_vis_sha = _vision_sha(disk_m)
    assert disk_vis_sha == base_vis_sha, f"Vision modified: {disk_vis_sha} != {base_vis_sha}"
    disk_logits, disk_canary = _score_canary(disk_m, tok_d)
    drift = float(np.max(np.abs(disk_logits - inmem_logits)))
    flips = int(np.sum(np.argmax(disk_logits, axis=1) != np.argmax(inmem_logits, axis=1)))
    assert drift < 0.05 and flips == 0, f"Merge parity failed: drift={drift}, flips={flips}"

    # Calibration on cal_qwen_5k.jsonl
    cal_res = fit_jev_calibration.fit_calibration(
        model_path=str(merged_local),
        cal_jsonl=runner_dir / "cal_qwen_5k.jsonl",
        verbalizer_json=verb_p,
        out_dir=out_dir,
        batch_size=4,
        model=disk_m,
        tok=tok_d,
        cache_logits_path=out_dir / "cal_logits_s25_unified.npz",
    )

    # Suite A (intrinsic_600) while disk_m is hot in VRAM
    locked_eval = [json.loads(l) for l in (runner_dir / "eval_locked_300.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    oss_eval = [json.loads(l) for l in (runner_dir / "eval_oss_grounded_40.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rng_s1 = random.Random(20261205 + 77)
    raw_pool: list[dict[str, Any]] = []
    for ws in locked_eval[:160] + oss_eval:
        raw_pool.extend(build_raw_stage1a._extract_s1_from_workspace(ws, rng_s1, verb["verbalizers"], verb["verbalizer_ids"]))
    noul_items = [r for r in raw_pool if r["kind"] == "noul"][:200]
    score_items = [r for r in raw_pool if r["kind"] == "score"][:120]
    ch_all = [r for r in raw_pool if r["kind"] == "choice"]
    intrinsic_rows = (
        noul_items
        + score_items
        + [r for r in ch_all if r["arity"] <= 8][:70]
        + [r for r in ch_all if 9 <= r["arity"] <= 32][:70]
        + [r for r in ch_all if 33 <= r["arity"] <= 128][:70]
        + [r for r in ch_all if 129 <= r["arity"] <= 256][:70]
    )
    assert len(intrinsic_rows) == 600, f"Expected 600 Suite A rows, got {len(intrinsic_rows)}"

    head_cfg = json.loads((out_dir / "decision_head.json").read_text(encoding="utf-8"))
    dev = next(disk_m.parameters()).device
    slot_t = torch.tensor(head_cfg["verbalizer_ids"], device=dev, dtype=torch.long)
    ranges = head_cfg["ranges"]
    temps = head_cfg["temperatures"]
    biases = np.asarray(head_cfg.get("slot_biases") or [0.0] * 264, dtype=np.float64)
    probs_all, tgts, kds, ars, oos = [], [], [], [], []
    with torch.no_grad():
        for r in intrinsic_rows:
            k = r["kind"]
            lo, hi = ranges[k]
            ar = int(r["arity"])
            if k == "choice":
                hi = lo + ar
            ids = tok_d.encode(r["prompt"], add_special_tokens=False)[-6000:]
            fv = disk_m(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False).logits[0, -1].float()
            fp = torch.softmax(fv, dim=-1)
            sl = fv[slot_t].cpu().numpy().astype(np.float64)
            oom = float(max(0.0, 1.0 - float(fp[slot_t[lo:hi]].sum().item())))
            sub = sl[lo:hi] + biases[lo:hi]
            if k == "noul":
                temp = float(temps["noul"])
            elif k == "score":
                temp = float(temps["score"])
            else:
                temp = float(np.exp(max(-6.0, min(6.0, float(temps["choice_log_a"]) + float(temps["choice_log_b"]) * float(np.log(max(2, hi - lo)))))))
            sc = sub / max(1e-4, temp)
            sc -= float(np.max(sc))
            ex = np.exp(sc)
            probs_all.append((ex / float(np.sum(ex))).tolist())
            tgts.append(int(r["target_slot_index"]) - lo)
            kds.append(k)
            ars.append(ar)
            oos.append(oom)
    suite_a_res = eval_final_track2_modal.compute_intrinsic_metrics(probs_all, tgts, kds, ars, oos)
    (out_dir / "s25_suite_a_600.json").write_text(json.dumps(suite_a_res, indent=2), encoding="utf-8")

    del disk_m
    gc.collect()
    torch.cuda.empty_cache()

    merged_cfg = json.loads((merged_local / "config.json").read_text(encoding="utf-8"))
    has_root_tok = (merged_local / "tokenizer.json").exists()
    assert merged_cfg.get("model_type") == "qwen4_moe" and has_root_tok and disk_vis_sha == base_vis_sha

    val_sel = (
        cal_res["cal_val_temp_plus_bias_metrics"]["overall"]
        if cal_res["selected_mode"] == "temp_plus_l2_bias"
        else cal_res["cal_val_temp_only_metrics"]["overall"]
    )
    report: dict[str, Any] = {
        "stage": "stage25_unified_hf_h200",
        "base_reconstructed_from": ["philbert440/SessionWiki-JEV", "track2_v2/s1b_v2/adapter_full", "track2_v2/s2_nowc/adapter_full"],
        "merged_out_rel": args.merged_rel,
        "reconstruct_seconds": reconstruct_sec,
        "max_length": args.max_length,
        "grad_accum": args.grad_accum,
        "n_train_packed_rows": n_train,
        "n_val_packed_rows": n_val,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "first_loss": round(losses[0], 4) if losses else None,
        "last_loss": round(losses[-1], 4) if losses else None,
        "train_seconds": round(train_sec, 2),
        "sec_per_step": round(sec_per_step, 3),
        "peak_cuda_gb": peak_cuda_gb,
        "merge_seconds": merge_sec,
        "parity": {
            "s2_nowc_canary": base_canary,
            "peft_canary": peft_canary,
            "inmem_canary": inmem_canary,
            "disk_canary": disk_canary,
            "disk_vs_inmem_max_abs_drift": round(drift, 6),
            "disk_vs_inmem_264_flips": flips,
            "disk_vs_s2_nowc_max_abs": round(float(np.max(np.abs(disk_logits - base_logits))), 6),
        },
        "integrity": {
            "model_type": merged_cfg.get("model_type"),
            "has_root_tokenizer_json": has_root_tok,
            "vision_frozen_identical": True,
            "vision_sha256": disk_vis_sha,
        },
        "calibration_summary": {
            "selected_mode": cal_res["selected_mode"],
            "temperatures": cal_res["temperatures"],
            "mean_out_of_slot_mass": cal_res["mean_out_of_slot_mass"],
            "val_selected": val_sel,
        },
        "suite_a_600": suite_a_res,
    }
    (out_dir / "stage25_unified_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Persist merged bf16 model to /outputs/track2_v2/s25_unified_merged
    t_cp0 = time.perf_counter()
    shutil.rmtree(merged_dst, ignore_errors=True)
    shutil.copytree(merged_local, merged_dst)
    assert (merged_dst / "config.json").exists() and (merged_dst / "tokenizer.json").exists()
    report["persist_merged_seconds"] = round(time.perf_counter() - t_cp0, 2)
    (out_dir / "stage25_unified_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    shutil.rmtree(work_dir, ignore_errors=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


def run_self_test() -> dict[str, Any]:
    yml = build_s25_sft_yaml(
        base_model_path="/tmp/s2_nowc_merged",
        lora_regex=_QWEN4_LORA_REGEX,
        dataset_path="/tmp/ds_s25",
        output_dir="/tmp/sft_out",
        full_steps=44,
        max_length=16384,
        grad_accum=12,
        lr=1.5e-5,
        save_steps=22,
        eval_steps=22,
    )
    assert "max_steps: 44" in yml and "save_steps: 22" in yml and "learning_rate: 1.5e-05" in yml
    assert "packing: true" in yml and "moe_balancing: none" in yml and "train_on_completions_only: false" in yml
    _assert_safe_merged_rel("track2_v2/s25_v3_unified_merged")
    for bad in _PROTECTED_MERGED_SLOTS:
        try:
            _assert_safe_merged_rel(bad)
            raise AssertionError(f"Expected guard to block {bad!r}")
        except ValueError:
            pass
    return {"status": "self_test_passed", "yaml_lines": len(yml.splitlines()), "protected_slots": sorted(_PROTECTED_MERGED_SLOTS)}


def main() -> None:
    p = argparse.ArgumentParser(description="HF Jobs H200 runner for s25_unified training + Suite A 600")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--outputs_root", type=str, default="/outputs")
    p.add_argument("--repo_dir", type=str, default="/outputs/track2_v2/s25_hf_runner/repo")
    p.add_argument("--work_dir", type=str, default="/tmp/s25_work")
    p.add_argument("--dataset_rel", type=str, default="track2_v2/baked_s25_compat_16k")
    p.add_argument("--expected_train_rows", type=int, default=0)
    p.add_argument("--out_rel", type=str, default="track2_v2/s25_unified")
    p.add_argument("--merged_rel", type=str, default="track2_v2/s25_unified_merged")
    p.add_argument("--max_steps", type=int, default=44)
    p.add_argument("--learning_rate", type=float, default=1.5e-5)
    p.add_argument("--grad_accum", type=int, default=12)
    p.add_argument("--max_length", type=int, default=16384)
    a = p.parse_args()
    if a.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return
    run_job(a)


if __name__ == "__main__":
    main()

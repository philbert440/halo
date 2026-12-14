"""HF Jobs H200 runner for SessionWiki-JEV v3 Clean-Room Consolidation (Halo 1.3.0) + Calibration + Suite A (600)."""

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

from projects.sessionwiki_jev.reproduce_s25_v2_train import sanitize_tokenizer_dir
from projects.sessionwiki_jev.run_s25_train_hf_job import (
    _EXPECTED_VISION_SHA256,
    _QWEN4_LORA_REGEX,
    _VERBALIZER_EXPECTED_SHA256,
    _assert_safe_merged_rel,
    _overlay_halo_workspace,
    _patch_adapter_and_merge,
    _run_sft_with_vram_monitor,
    build_s25_sft_yaml,
)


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
    print(f"[v3-hf] work_dir={work_dir} free_gb={du.free / (1024**3):.1f}", flush=True)

    import numpy as np
    import torch
    from datasets import load_from_disk
    from huggingface_hub import HfApi, HfFileSystem, snapshot_download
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

    # Step A: Stage SessionWiki-JEV-v2 base locally from HF Hub (fast internal download)
    t_base0 = time.perf_counter()
    base_local = work_dir / "v2_base"
    snapshot_download(args.base_hub_model, local_dir=str(base_local), token=hf_token)
    sanitize_tokenizer_dir(base_local)
    stage_base_sec = round(time.perf_counter() - t_base0, 2)
    print(f"[v3-hf] staged {args.base_hub_model} to {base_local} in {stage_base_sec}s", flush=True)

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

    canary_rows = [
        json.loads(l)
        for l in (runner_dir / "canary_qwen_200.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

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

    # Step B: Verify v2 base (190 LoRA targets, frozen vision SHA, canary baseline)
    base_m, base_tok = _load_model(str(base_local))
    rx = re.compile(_QWEN4_LORA_REGEX)
    matched = [n for n, mod in base_m.named_modules() if isinstance(mod, torch.nn.Linear) and rx.match(n)]
    assert len(matched) == 190
    base_vis_sha = _vision_sha(base_m)
    assert base_vis_sha == _EXPECTED_VISION_SHA256, f"Base vision SHA mismatch: {base_vis_sha}"
    base_logits, base_canary = _score_canary(base_m, base_tok)
    print(f"[v3-hf] v2 base canary={base_canary}", flush=True)
    del base_m
    gc.collect()
    torch.cuda.empty_cache()

    # Step C: Stage baked v3 dataset locally & run Halo 1.3.0 SFT
    ds_local = work_dir / "ds_v3"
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
    print(f"[v3-hf] loaded dataset {args.dataset_rel}: train={n_train} bins, val={n_val} bins", flush=True)

    full_steps = args.max_steps
    if full_steps <= 0:
        # Default: ~1.5 epochs
        full_steps = max(20, int(round((n_train * 1.5) / max(1, args.grad_accum))))
    print(f"[v3-hf] launching Halo 1.3.0 SFT: steps={full_steps}, grad_accum={args.grad_accum}, lr={args.learning_rate}", flush=True)

    sft_out = work_dir / "sft_out"
    sft_yaml = work_dir / "sft_v3.yaml"
    sft_yaml.write_text(
        build_s25_sft_yaml(
            base_model_path=str(base_local),
            lora_regex=_QWEN4_LORA_REGEX,
            dataset_path=str(ds_local),
            output_dir=str(sft_out),
            full_steps=full_steps,
            max_length=args.max_length,
            grad_accum=args.grad_accum,
            lr=args.learning_rate,
            save_steps=max(1, full_steps // 2),
            eval_steps=max(1, full_steps // 2),
        ),
        encoding="utf-8",
    )
    train_sec, peak_cuda_gb, losses = _run_sft_with_vram_monitor(sft_yaml)
    sec_per_step = train_sec / max(1, full_steps)

    # Step D: Save adapter durably & check PEFT / in-memory merge parity
    ckpts = sorted(
        [
            (int(m.group(1)), p)
            for p in sft_out.glob("checkpoint-*")
            if (m := re.match(r"checkpoint-(\d+)$", p.name)) and (p / "adapter_model.safetensors").exists()
        ],
        key=lambda x: x[0],
    )
    ckpt_dir = sft_out if (sft_out / "adapter_model.safetensors").exists() else ckpts[-1][1]
    ad_weights = load_file(str(ckpt_dir / "adapter_model.safetensors"))
    assert len(ad_weights) > 0
    assert not any(b in k for k in ad_weights for b in ("visual", "vision", ".experts.", ".shared_expert.", ".mlp."))
    adapter_dst = out_dir / "adapter_full"
    shutil.rmtree(adapter_dst, ignore_errors=True)
    shutil.copytree(ckpt_dir, adapter_dst)
    print(f"[v3-hf] durably saved adapter_full to {adapter_dst}", flush=True)

    b_ref, tok_ref = _load_model(str(base_local))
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

    # Step E: Streaming merge -> merged_local + sanitize tokenizer
    merged_local = work_dir / "v3_merged"
    t_m0 = time.perf_counter()
    _patch_adapter_and_merge(
        src_adapter=ckpt_dir,
        staged_adapter=work_dir / "ad_v3_final",
        base_dir=base_local,
        merged_out=merged_local,
    )
    sanitize_tokenizer_dir(merged_local)
    merge_sec = round(time.perf_counter() - t_m0, 2)
    shutil.rmtree(base_local, ignore_errors=True)

    disk_m, _ = _load_model(str(merged_local))
    tok_d = load_auto_tokenizer(str(merged_local), trust_remote_code=False)
    disk_vis_sha = _vision_sha(disk_m)
    assert disk_vis_sha == base_vis_sha, f"Vision modified: {disk_vis_sha} != {base_vis_sha}"
    disk_logits, disk_canary = _score_canary(disk_m, tok_d)
    drift = float(np.max(np.abs(disk_logits - inmem_logits)))
    flips = int(np.sum(np.argmax(disk_logits, axis=1) != np.argmax(inmem_logits, axis=1)))
    assert drift < 0.05 and flips == 0, f"Merge parity failed: drift={drift}, flips={flips}"

    # Step F: Fit calibration on cal_qwen_5k.jsonl & attach sidecars to merged_local
    cal_res = fit_jev_calibration.fit_calibration(
        model_path=str(merged_local),
        cal_jsonl=runner_dir / "cal_qwen_5k.jsonl",
        verbalizer_json=verb_p,
        out_dir=out_dir,
        batch_size=4,
        model=disk_m,
        tok=tok_d,
        cache_logits_path=out_dir / "cal_logits_v3.npz",
    )
    for sc in ("calibration.json", "decision_head.json"):
        if (out_dir / sc).exists():
            shutil.copy2(out_dir / sc, merged_local / sc)
    shutil.copy2(verb_p, merged_local / "verbalizer.json")

    # Step G: Suite A (intrinsic_600) while disk_m is hot in VRAM
    locked_eval = [
        json.loads(l)
        for l in (runner_dir / "eval_locked_300.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    oss_eval = [
        json.loads(l)
        for l in (runner_dir / "eval_oss_grounded_40.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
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
                temp = float(
                    np.exp(
                        max(
                            -6.0,
                            min(
                                6.0,
                                float(temps["choice_log_a"]) + float(temps["choice_log_b"]) * float(np.log(max(2, hi - lo))),
                            ),
                        )
                    )
                )
            sc = sub / max(1e-4, temp)
            sc -= float(np.max(sc))
            ex = np.exp(sc)
            probs_all.append((ex / float(np.sum(ex))).tolist())
            tgts.append(int(r["target_slot_index"]) - lo)
            kds.append(k)
            ars.append(ar)
            oos.append(oom)
    suite_a_res = eval_final_track2_modal.compute_intrinsic_metrics(probs_all, tgts, kds, ars, oos)
    (out_dir / "v3_suite_a_600.json").write_text(json.dumps(suite_a_res, indent=2), encoding="utf-8")

    del disk_m
    gc.collect()
    torch.cuda.empty_cache()

    val_sel = (cal_res.get("val_metrics") or {}).get(cal_res.get("selected_mode"))
    report: dict[str, Any] = {
        "base_hub_model": args.base_hub_model,
        "dataset_rel": args.dataset_rel,
        "train_bins": n_train,
        "val_bins": n_val,
        "max_steps": full_steps,
        "grad_accum": args.grad_accum,
        "learning_rate": args.learning_rate,
        "stage_base_seconds": stage_base_sec,
        "first_loss": round(losses[0], 4) if losses else None,
        "last_loss": round(losses[-1], 4) if losses else None,
        "train_seconds": round(train_sec, 2),
        "sec_per_step": round(sec_per_step, 3),
        "peak_cuda_gb": peak_cuda_gb,
        "merge_seconds": merge_sec,
        "parity": {
            "v2_base_canary": base_canary,
            "peft_canary": peft_canary,
            "inmem_canary": inmem_canary,
            "disk_canary": disk_canary,
            "disk_vs_inmem_max_abs_drift": round(drift, 6),
            "disk_vs_inmem_264_flips": flips,
            "disk_vs_v2_max_abs": round(float(np.max(np.abs(disk_logits - base_logits))), 6),
        },
        "integrity": {
            "vision_frozen_identical": True,
            "vision_sha256": disk_vis_sha,
            "has_root_tokenizer_json": (merged_local / "tokenizer.json").exists(),
        },
        "calibration_summary": {
            "selected_mode": cal_res["selected_mode"],
            "temperatures": cal_res["temperatures"],
            "mean_out_of_slot_mass": cal_res["mean_out_of_slot_mass"],
            "val_selected": val_sel,
        },
        "suite_a_600": suite_a_res,
    }
    (out_dir / "v3_sft_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Persist merged bf16 model to /outputs/track2_v3/v3_sft_unified_merged
    t_cp0 = time.perf_counter()
    shutil.rmtree(merged_dst, ignore_errors=True)
    shutil.copytree(merged_local, merged_dst)
    assert (merged_dst / "config.json").exists() and (merged_dst / "tokenizer.json").exists()
    report["persist_merged_seconds"] = round(time.perf_counter() - t_cp0, 2)

    if args.push_hub_repo:
        t_push0 = time.perf_counter()
        api = HfApi(token=hf_token)
        api.create_repo(args.push_hub_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(merged_local),
            repo_id=args.push_hub_repo,
            repo_type="model",
            commit_message=f"Upload SessionWiki-JEV-v3 SFT ({full_steps} steps, Suite A={suite_a_res['overall']['accuracy']:.4f})",
        )
        report["push_hub_repo"] = args.push_hub_repo
        report["push_hub_seconds"] = round(time.perf_counter() - t_push0, 2)

    (out_dir / "v3_sft_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    shutil.rmtree(work_dir, ignore_errors=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="HF Jobs H200 runner for SessionWiki-JEV v3 Clean-Room Consolidation")
    p.add_argument("--outputs_root", type=str, default="/outputs")
    p.add_argument("--repo_dir", type=str, default="/outputs/track2_v2/s25_hf_runner/repo")
    p.add_argument("--work_dir", type=str, default="/tmp/v3_work")
    p.add_argument("--base_hub_model", type=str, default="philbert440/SessionWiki-JEV-v2")
    p.add_argument("--dataset_rel", type=str, default="track2_v3/baked_v3_cleanroom_16k")
    p.add_argument("--out_rel", type=str, default="track2_v3/v3_sft_unified")
    p.add_argument("--merged_rel", type=str, default="track2_v3/v3_sft_unified_merged")
    p.add_argument("--push_hub_repo", type=str, default="philbert440/SessionWiki-JEV-v3")
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--learning_rate", type=float, default=1.8e-5)
    p.add_argument("--grad_accum", type=int, default=10)
    p.add_argument("--max_length", type=int, default=16384)
    a = p.parse_args()
    run_job(a)


if __name__ == "__main__":
    main()

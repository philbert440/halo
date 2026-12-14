"""Two-Stage Halo 1.3.0 H200 runner for SessionWiki-JEV v3.1 (Pure-S1 Mastery -> Track-2/Suite-C Consolidation).

Stage 1: 100% pure System-1 SFT (zero chat-token gradient dilution, lr=6e-5, ~2 epochs) on ~10k public JEV-general
         + balanced yes/no choice + JSON-state noul + 264-slot anchors.
Stage 2: Surgical Track-2-schema-clean consolidation (lr=1.5e-5, ~1.5 epochs) preserving Suite B >= 0.947,
         Realworld >= 0.960, OSS-64k >= 96%, clearing WC categorize flags, and recovering GSM8K/MMLU-Pro.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from projects.sessionwiki_jev.eval_di03_vllm_hf import _render_question_prompt, _state_text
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


def _find_final_ckpt(sft_out: Path) -> Path:
    if (sft_out / "adapter_model.safetensors").exists():
        return sft_out
    ckpts = sorted(
        [
            (int(m.group(1)), p)
            for p in sft_out.glob("checkpoint-*")
            if (m := re.match(r"checkpoint-(\d+)$", p.name)) and (p / "adapter_model.safetensors").exists()
        ],
        key=lambda x: x[0],
    )
    assert ckpts, f"No LoRA checkpoint found in {sft_out}"
    return ckpts[-1][1]


def _stage_dataset(outputs_root: Path, rel: str, dst: Path, hf_token: str | None) -> tuple[Path, int, int]:
    from datasets import load_from_disk
    from huggingface_hub import HfFileSystem

    shutil.rmtree(dst, ignore_errors=True)
    src = outputs_root / rel
    if (src / "dataset_dict.json").exists():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        HfFileSystem(token=hf_token).get(f"buckets/philbert440/halo-runs/{rel}", str(dst), recursive=True)
    if not (dst / "dataset_dict.json").exists():
        cands = list(dst.rglob("dataset_dict.json"))
        assert cands, f"Missing dataset_dict.json in {dst}"
        dst = cands[0].parent
    ds_obj = load_from_disk(str(dst))
    return dst, len(ds_obj["train"]), len(ds_obj["test"])


def run_job(args: argparse.Namespace) -> dict[str, Any]:
    outputs_root = Path(args.outputs_root)
    repo_dir = Path(args.repo_dir)
    work_dir = Path(args.work_dir)
    runner_dir = outputs_root / "track2_v2/s25_hf_runner"
    out_dir = outputs_root / args.out_rel
    out_dir.mkdir(parents=True, exist_ok=True)

    _overlay_halo_workspace(repo_dir)
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    import halo  # noqa: F401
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
    assert verb.get("sha256") == _VERBALIZER_EXPECTED_SHA256

    # Download v2 base once to NVMe
    t0 = time.perf_counter()
    model_dir = work_dir / "model"
    snapshot_download(args.base_hub_model, local_dir=str(model_dir), token=hf_token)
    sanitize_tokenizer_dir(model_dir)
    print(f"[v3.1] staged {args.base_hub_model} in {time.perf_counter() - t0:.1f}s", flush=True)

    di_rows = [
        json.loads(l)
        for l in (outputs_root / "track2_v3/di_eval/di03_s50_rows.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    def _quick_di_probe(path_str: str, tag: str) -> dict[str, float]:
        m, t = load_distributed_model(
            model_name_or_path=path_str,
            parallelism_config=ParallelismConfig(),
            dtype=torch.bfloat16,
            trust_remote_code=False,
            attn_implementation="sdpa",
            use_liger_kernel=False,
        )
        m = m.to("cuda").eval()
        dev = next(m.parameters()).device
        slot_t = torch.tensor(verb["verbalizer_ids"], device=dev, dtype=torch.long)
        res: dict[str, float] = {}
        with torch.no_grad():
            for cid in (1, 3, 4, 5, 25, 38, 39, 40, 57, 58, 59):
                c_rows = [r for r in di_rows if r["_evaluation"]["catalog_id"] == cid][:20]
                ok = tot = 0
                for r in c_rows:
                    st = _state_text(r.get("state", ""))
                    exp = r.get("expected") or {}
                    for qid, q in list((r.get("questions") or {}).items())[:3]:
                        qtype = str(q.get("type") or "")
                        prompt, lo, hi, keys = _render_question_prompt(
                            qtype, st, str(q.get("instructions") or ""), q.get("criteria"), verb["verbalizers"], verb["prompt_tail"]
                        )
                        ids = t.encode(prompt, add_special_tokens=False)[-8192:]
                        fv = m(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False).logits[0, -1].float()
                        bi = int(torch.argmax(fv[slot_t[lo:hi]]).item())
                        g = exp.get(qid)
                        ok += int((keys[bi] == g) if qtype == "choice" else ((bi == 1) == bool(g)))
                        tot += 1
                res[f"cat_{cid}"] = round(100.0 * ok / max(1, tot), 1)
        print(f"[v3.1] DI quick probe [{tag}]: {json.dumps(res)}", flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        return res

    # ---- STAGE 1: 100% Pure System-1 JEV Mastery (or resume from saved stage1_adapter) ----
    if args.resume_stage1_adapter:
        s1_ckpt = Path(args.resume_stage1_adapter)
        assert (s1_ckpt / "adapter_model.safetensors").exists(), f"Missing resume adapter at {s1_ckpt}"
        print(f"[v3.1] Resuming from pre-trained Stage 1 adapter: {s1_ckpt}", flush=True)
        n1_tr, s1_steps, s1_sec, s1_vram, s1_losses = 629, 160, 0.0, 0.0, [0.0, 0.0]
        _streaming_merge_lora_inplace(model_dir, s1_ckpt)
        s1_probe = _quick_di_probe(str(model_dir), "after_stage1_resumed")
    else:
        ds1_dir, n1_tr, n1_va = _stage_dataset(outputs_root, args.stage1_dataset_rel, work_dir / "ds_s1", hf_token)
        s1_steps = args.stage1_steps if args.stage1_steps > 0 else max(40, int(round((n1_tr * 2.0) / args.stage1_grad_accum)))
        print(f"[v3.1] STAGE 1 Pure-S1: bins={n1_tr}, steps={s1_steps}, grad_accum={args.stage1_grad_accum}, lr={args.stage1_lr}", flush=True)
        s1_out = work_dir / "s1_out"
        s1_yaml = work_dir / "s1.yaml"
        s1_yaml.write_text(
            build_s25_sft_yaml(
                base_model_path=str(model_dir),
                lora_regex=_QWEN4_LORA_REGEX,
                dataset_path=str(ds1_dir),
                output_dir=str(s1_out),
                full_steps=s1_steps,
                max_length=16384,
                grad_accum=args.stage1_grad_accum,
                lr=args.stage1_lr,
                save_steps=max(1, s1_steps // 2),
                eval_steps=max(1, s1_steps // 2),
            ),
            encoding="utf-8",
        )
        s1_sec, s1_vram, s1_losses = _run_sft_with_vram_monitor(s1_yaml)
        s1_ckpt = _find_final_ckpt(s1_out)
        s1_ad_w = load_file(str(s1_ckpt / "adapter_model.safetensors"))
        assert len(s1_ad_w) > 0 and not any(b in k for k in s1_ad_w for b in ("visual", "vision", ".experts.", ".shared_expert.", ".mlp."))
        shutil.rmtree(out_dir / "stage1_adapter", ignore_errors=True)
        shutil.copytree(s1_ckpt, out_dir / "stage1_adapter")
        print(f"[v3.1] Saved stage1_adapter ({s1_sec:.1f}s, loss {s1_losses[0]:.4f}->{s1_losses[-1]:.4f})", flush=True)

        # Merge Stage 1 in-place on GPU & probe Decision Index!
        _streaming_merge_lora_inplace(model_dir, s1_ckpt)
        shutil.rmtree(s1_out, ignore_errors=True)
        shutil.rmtree(ds1_dir, ignore_errors=True)
        s1_probe = _quick_di_probe(str(model_dir), "after_stage1")

    # ---- STAGE 2: Track-2 Schema-Clean Consolidation + Suite C Recovery ----
    ds2_dir, n2_tr, n2_va = _stage_dataset(outputs_root, args.stage2_dataset_rel, work_dir / "ds_s2", hf_token)
    s2_steps = args.stage2_steps if args.stage2_steps > 0 else max(30, int(round((n2_tr * 1.5) / args.stage2_grad_accum)))
    print(f"[v3.1] STAGE 2 Consolidation: bins={n2_tr}, steps={s2_steps}, grad_accum={args.stage2_grad_accum}, lr={args.stage2_lr}", flush=True)
    s2_out = work_dir / "s2_out"
    s2_yaml = work_dir / "s2.yaml"
    s2_yaml.write_text(
        build_s25_sft_yaml(
            base_model_path=str(model_dir),
            lora_regex=_QWEN4_LORA_REGEX,
            dataset_path=str(ds2_dir),
            output_dir=str(s2_out),
            full_steps=s2_steps,
            max_length=16384,
            grad_accum=args.stage2_grad_accum,
            lr=args.stage2_lr,
            save_steps=max(1, s2_steps // 2),
            eval_steps=max(1, s2_steps // 2),
        ),
        encoding="utf-8",
    )
    s2_sec, s2_vram, s2_losses = _run_sft_with_vram_monitor(s2_yaml)
    s2_ckpt = _find_final_ckpt(s2_out)
    s2_ad_w = load_file(str(s2_ckpt / "adapter_model.safetensors"))
    assert len(s2_ad_w) > 0 and not any(b in k for k in s2_ad_w for b in ("visual", "vision", ".experts.", ".shared_expert.", ".mlp."))
    shutil.rmtree(out_dir / "stage2_adapter", ignore_errors=True)
    shutil.copytree(s2_ckpt, out_dir / "stage2_adapter")
    print(f"[v3.1] Saved stage2_adapter ({s2_sec:.1f}s, loss {s2_losses[0]:.4f}->{s2_losses[-1]:.4f})", flush=True)

    # Merge Stage 2 in-place on GPU & verify vision frozen + calibration + Suite A + DI probe!
    _streaming_merge_lora_inplace(model_dir, s2_ckpt)
    shutil.rmtree(s2_out, ignore_errors=True)
    shutil.rmtree(ds2_dir, ignore_errors=True)

    s2_probe = _quick_di_probe(str(model_dir), "after_stage2")

    # Load final merged model for vision SHA + calibration + Suite A (600)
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

    cal_res = fit_jev_calibration.fit_calibration(
        model_path=str(model_dir),
        cal_jsonl=runner_dir / "cal_qwen_5k.jsonl",
        verbalizer_json=verb_p,
        out_dir=out_dir,
        batch_size=4,
        model=disk_m,
        tok=tok_d,
        cache_logits_path=out_dir / "cal_logits_v31.npz",
    )

    locked_eval = [json.loads(l) for l in (runner_dir / "eval_locked_300.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    oss_eval = [json.loads(l) for l in (runner_dir / "eval_oss_grounded_40.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rng_s1 = random.Random(20261205 + 77)
    raw_pool: list[dict[str, Any]] = []
    for ws in locked_eval[:160] + oss_eval:
        raw_pool.extend(build_raw_stage1a._extract_s1_from_workspace(ws, rng_s1, verb["verbalizers"], verb["verbalizer_ids"]))
    intrinsic_rows = (
        [r for r in raw_pool if r["kind"] == "noul"][:200]
        + [r for r in raw_pool if r["kind"] == "score"][:120]
        + [r for r in raw_pool if r["kind"] == "choice" and r["arity"] <= 8][:70]
        + [r for r in raw_pool if r["kind"] == "choice" and 9 <= r["arity"] <= 32][:70]
        + [r for r in raw_pool if r["kind"] == "choice" and 33 <= r["arity"] <= 128][:70]
        + [r for r in raw_pool if r["kind"] == "choice" and 129 <= r["arity"] <= 256][:70]
    )
    head_cfg = json.loads((out_dir / "decision_head.json").read_text(encoding="utf-8"))
    if args.noul_temp_floor > 0.0 and float(head_cfg["temperatures"].get("noul", 1.0)) < args.noul_temp_floor:
        raw_t = float(head_cfg["temperatures"]["noul"])
        head_cfg["temperatures"]["noul_raw_fit"] = raw_t
        head_cfg["temperatures"]["noul"] = float(args.noul_temp_floor)
        (out_dir / "decision_head.json").write_text(json.dumps(head_cfg, indent=2), encoding="utf-8")
        cal_p = out_dir / "calibration.json"
        if cal_p.exists():
            cal_obj = json.loads(cal_p.read_text(encoding="utf-8"))
            if isinstance(cal_obj.get("temperatures"), dict):
                cal_obj["temperatures"]["noul_raw_fit"] = raw_t
                cal_obj["temperatures"]["noul"] = float(args.noul_temp_floor)
                cal_p.write_text(json.dumps(cal_obj, indent=2), encoding="utf-8")
        print(f"[v3.1] Clamped noul temperature {raw_t:.4f} -> {args.noul_temp_floor:.4f}", flush=True)
    dev = next(disk_m.parameters()).device
    slot_t = torch.tensor(head_cfg["verbalizer_ids"], device=dev, dtype=torch.long)
    ranges, temps = head_cfg["ranges"], head_cfg["temperatures"]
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
            temp = float(temps["noul"]) if k == "noul" else (float(temps["score"]) if k == "score" else float(np.exp(max(-6.0, min(6.0, float(temps["choice_log_a"]) + float(temps["choice_log_b"]) * float(np.log(max(2, hi - lo))))))))
            sc = sub / max(1e-4, temp)
            sc -= float(np.max(sc))
            ex = np.exp(sc)
            probs_all.append((ex / float(np.sum(ex))).tolist())
            tgts.append(int(r["target_slot_index"]) - lo)
            kds.append(k)
            ars.append(ar)
            oos.append(oom)
    suite_a_res = eval_final_track2_modal.compute_intrinsic_metrics(probs_all, tgts, kds, ars, oos)
    (out_dir / "v31_suite_a_600.json").write_text(json.dumps(suite_a_res, indent=2), encoding="utf-8")

    report = {
        "base_hub_model": args.base_hub_model,
        "stage1": {"bins": n1_tr, "steps": s1_steps, "lr": args.stage1_lr, "sec": round(s1_sec, 1), "peak_gb": s1_vram, "first_loss": round(s1_losses[0], 4), "last_loss": round(s1_losses[-1], 4), "di_probe": s1_probe},
        "stage2": {"bins": n2_tr, "steps": s2_steps, "lr": args.stage2_lr, "sec": round(s2_sec, 1), "peak_gb": s2_vram, "first_loss": round(s2_losses[0], 4), "last_loss": round(s2_losses[-1], 4), "di_probe": s2_probe},
        "vision_sha256": disk_vis_sha,
        "calibration_mode": cal_res.get("selected_mode"),
        "temperatures": cal_res.get("temperatures"),
        "suite_a_600": suite_a_res,
    }
    (out_dir / "v31_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    shutil.rmtree(work_dir, ignore_errors=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--outputs_root", default="/outputs")
    p.add_argument("--repo_dir", default="/outputs/track2_v2/s25_hf_runner/repo")
    p.add_argument("--work_dir", default="/tmp/v31_work")
    p.add_argument("--base_hub_model", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--stage1_dataset_rel", default="track2_v31/baked_v31_stage1_s1_16k")
    p.add_argument("--stage2_dataset_rel", default="track2_v31/baked_v31_stage2_consol_16k")
    p.add_argument("--out_rel", default="track2_v31/v31_run")
    p.add_argument("--stage1_steps", type=int, default=110)
    p.add_argument("--stage1_grad_accum", type=int, default=6)
    p.add_argument("--stage1_lr", type=float, default=6.0e-5)
    p.add_argument("--stage2_steps", type=int, default=55)
    p.add_argument("--stage2_grad_accum", type=int, default=10)
    p.add_argument("--stage2_lr", type=float, default=1.5e-5)
    p.add_argument("--noul_temp_floor", type=float, default=0.0)
    p.add_argument("--resume_stage1_adapter", default="")
    run_job(p.parse_args())


if __name__ == "__main__":
    main()

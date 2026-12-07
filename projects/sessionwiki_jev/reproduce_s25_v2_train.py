"""Clean-checkout, HF-Hub-only reproduction launcher for Stage 2.5 (`philbert440/SessionWiki-JEV-v2`).

Downloads all inputs solely from Hugging Face Hub repositories (no private bucket, no local_data,
no `/outputs`), reconstructs `s2_nowc_merged` sequentially (`SessionWiki-JEV` -> `s1b_v2` -> `s2_nowc`),
runs Halo `scripts/training/sft.py` directly against `projects/sessionwiki_jev/recipes/stage25_v2_unified_sft.yaml`,
merges the resulting LoRA adapter, fits Stage 2.5 calibration (`decision_head.json`, `calibration.json`)
on `cal_qwen_5k.jsonl` by default, attaches `verbalizer.json`, and removes any `truncation` cap from
`tokenizer.json` / `tokenizer_config.json`. Also supports `--calibrate-only-model` to reproduce the
Stage 2.5 calibration sidecars standalone against a published checkpoint.

Usage (inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` or `:blackwell-1.3.0`):
    PYTHONPATH=. python3 -m projects.sessionwiki_jev.reproduce_s25_v2_train \
        --out-dir /tmp/sessionwiki_jev_v2_repro --seed 42
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

DEFAULT_TRAIN_DATASET = "philbert440/sessionwiki-jev-v2-train"
DEFAULT_V1_BASE_MODEL = "philbert440/SessionWiki-JEV"
DEFAULT_RECIPE = Path("projects/sessionwiki_jev/recipes/stage25_v2_unified_sft.yaml")
DEFAULT_OUT_DIR = Path("/tmp/sessionwiki_jev_v2_repro")
EXPECTED_VERBALIZER_SHA256 = "2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07"


def sanitize_tokenizer_dir(model_dir: Path) -> None:
    """Clear `truncation` caps from tokenizer.json / tokenizer_config.json for 32k context."""
    tj_path = model_dir / "tokenizer.json"
    if tj_path.is_file():
        tj = json.loads(tj_path.read_text(encoding="utf-8"))
        if tj.get("truncation") is not None:
            tj["truncation"] = None
            tj_path.write_text(json.dumps(tj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    tc_path = model_dir / "tokenizer_config.json"
    if tc_path.is_file():
        tc = json.loads(tc_path.read_text(encoding="utf-8"))
        changed = False
        for key in ("max_length", "stride", "truncation_side", "truncation_strategy"):
            if key in tc:
                tc.pop(key)
                changed = True
        if changed:
            tc_path.write_text(json.dumps(tc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _subprocess_env(repo_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}:{existing}" if existing else str(repo_root)
    env.setdefault("HALO_FLA_L2NORM_FIXED_NB", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def _merge_adapter_streaming(
    *,
    repo_root: Path,
    src_adapter: Path,
    staged_adapter: Path,
    base_dir: Path,
    merged_out: Path,
) -> None:
    assert (src_adapter / "adapter_config.json").is_file(), f"Missing adapter_config.json in {src_adapter}"
    assert (src_adapter / "adapter_model.safetensors").is_file(), f"Missing adapter_model.safetensors in {src_adapter}"

    shutil.rmtree(staged_adapter, ignore_errors=True)
    shutil.copytree(src_adapter, staged_adapter)
    cfg_path = staged_adapter / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["base_model_name_or_path"] = str(base_dir)
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    shutil.rmtree(merged_out, ignore_errors=True)
    cmd = [
        sys.executable,
        "-u",
        str(repo_root / "scripts/after_training/merge_peft_adapters.py"),
        "--adapter_dir",
        str(staged_adapter),
        "--output_dir",
        str(merged_out),
        "--streaming",
    ]
    print(f"[repro-train] merging {src_adapter.name} -> {merged_out}", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=_subprocess_env(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"merge_peft_adapters.py failed rc={proc.returncode}:\n{proc.stdout[-3000:]}")

    for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if not (merged_out / fname).exists():
            if (base_dir / fname).exists():
                shutil.copy2(base_dir / fname, merged_out / fname)
            elif (staged_adapter / fname).exists():
                shutil.copy2(staged_adapter / fname, merged_out / fname)
    sanitize_tokenizer_dir(merged_out)


def _find_final_adapter_dir(sft_out: Path) -> Path:
    if (sft_out / "adapter_model.safetensors").is_file():
        return sft_out
    ckpts = sorted(
        [
            (int(m.group(1)), p)
            for p in sft_out.glob("checkpoint-*")
            if (m := re.match(r"checkpoint-(\d+)$", p.name)) and (p / "adapter_model.safetensors").is_file()
        ],
        key=lambda x: x[0],
    )
    if not ckpts:
        raise FileNotFoundError(f"No adapter_model.safetensors found under {sft_out}")
    return ckpts[-1][1]


def _resolve_recipe_file(
    recipe_path: Path,
    work_dir: Path,
    *,
    base_model_dir: Path,
    dataset_dir: Path,
    sft_out: Path,
) -> Path:
    """Return `recipe_path` directly when paths match defaults, else a resolved copy in `work_dir`."""
    raw = recipe_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw) or {}
    if (
        str(parsed.get("model_name_or_path")) == str(base_model_dir)
        and str(parsed.get("dataset")) == str(dataset_dir)
        and str(parsed.get("output_dir")) == str(sft_out)
    ):
        return recipe_path
    out_lines: list[str] = []
    replacements = {
        "model_name_or_path": str(base_model_dir),
        "dataset": str(dataset_dir),
        "output_dir": str(sft_out),
    }
    seen: set[str] = set()
    for line in raw.splitlines():
        key = line.split(":", 1)[0].strip() if ":" in line and not line.lstrip().startswith("#") else ""
        if key in replacements:
            out_lines.append(f"{key}: {replacements[key]}")
            seen.add(key)
        else:
            out_lines.append(line)
    for k, v in replacements.items():
        if k not in seen:
            out_lines.append(f"{k}: {v}")
    resolved_path = work_dir / recipe_path.name
    resolved_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return resolved_path


def build_sft_cli_command(
    *,
    repo_root: Path,
    recipe_path: Path,
    max_steps: int,
    grad_accum: int,
    learning_rate: float,
    seed: int,
) -> list[str]:
    warmup_steps = 1 if max_steps <= 10 else min(16, max(1, max_steps // 10))
    save_steps = max(1, max_steps // 2)
    eval_steps = max(1, max_steps // 2)
    return [
        sys.executable,
        "-u",
        str(repo_root / "scripts/training/sft.py"),
        str(recipe_path),
        f"--max_steps={max_steps}",
        f"--gradient_accumulation_steps={grad_accum}",
        f"--learning_rate={learning_rate}",
        f"--warmup_steps={warmup_steps}",
        f"--save_steps={save_steps}",
        f"--eval_steps={eval_steps}",
        f"--seed={seed}",
        "--report_to=none",
    ]


def _repo_sha_or_unknown(api: Any, repo_id: str, repo_type: str) -> str:
    try:
        info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
        return str(getattr(info, "sha", "") or "")
    except Exception:
        return ""


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_s25_calibration(
    *,
    merged_dir: Path,
    cal_jsonl: Path,
    verb_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Load merged bf16 checkpoint with Halo loader (`trust_remote_code=False`) and fit Stage 2.5 calibration."""
    os.environ.setdefault("HALO_FLA_L2NORM_FIXED_NB", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    import halo  # noqa: F401
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.parallel.loader import load_distributed_model
    from halo.model_loading.tokenizer_setup import load_auto_tokenizer
    from projects.common import fit_jev_calibration

    disk_m, _ = load_distributed_model(
        model_name_or_path=str(merged_dir),
        parallelism_config=ParallelismConfig(),
        dtype=torch.bfloat16,
        trust_remote_code=False,
        attn_implementation="sdpa",
        use_liger_kernel=False,
    )
    tok_d = load_auto_tokenizer(str(merged_dir), trust_remote_code=False)
    if tok_d.pad_token_id is None:
        tok_d.pad_token = "<|endoftext|>"
    if tok_d.eos_token_id is None:
        tok_d.eos_token = "<|im_end|>"
    tok_d.padding_side = "right"
    if torch.cuda.is_available() and next(disk_m.parameters()).device.type != "cuda":
        disk_m = disk_m.to("cuda")
    disk_m.eval()
    try:
        return fit_jev_calibration.fit_calibration(
            model_path=str(merged_dir),
            cal_jsonl=cal_jsonl,
            verbalizer_json=verb_path,
            out_dir=out_dir,
            batch_size=4,
            model=disk_m,
            tok=tok_d,
        )
    finally:
        del disk_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_calibrate_only(args: argparse.Namespace) -> dict[str, Any]:
    """Reproduce Stage 2.5 calibration sidecars standalone against a published Hub or local checkpoint."""
    from huggingface_hub import HfApi, snapshot_download

    t0 = time.perf_counter()
    repo_root = _repo_root()
    out_dir = Path(args.out_dir).resolve()
    if out_dir == repo_root or repo_root in out_dir.parents:
        raise ValueError(f"--out-dir must be outside the repository tree ({repo_root}): got {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "work_cal"
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    verb_path = repo_root / "projects/sessionwiki_jev/verbalizer.json"
    verb_obj = json.loads(verb_path.read_text(encoding="utf-8"))
    if verb_obj.get("sha256") != EXPECTED_VERBALIZER_SHA256:
        raise AssertionError(f"Verbalizer SHA mismatch: {verb_obj.get('sha256')}")

    hf_token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=hf_token)
    model_arg = str(args.calibrate_only_model)
    local_cand = Path(model_arg)

    t_dl0 = time.perf_counter()
    if local_cand.is_dir() and (local_cand / "config.json").is_file():
        model_dir = local_cand
        model_sha = "local_dir"
    else:
        model_sha = _repo_sha_or_unknown(api, model_arg, "model")
        model_dir = Path(
            snapshot_download(
                repo_id=model_arg,
                local_dir=str(work_dir / "model"),
                token=hf_token,
            )
        )
    train_ds_sha = _repo_sha_or_unknown(api, args.train_dataset, "dataset")
    train_repo_dir = Path(
        snapshot_download(
            repo_id=args.train_dataset,
            repo_type="dataset",
            local_dir=str(work_dir / "train_cal"),
            allow_patterns=["v1_sources/cal_qwen_5k.jsonl"],
            token=hf_token,
        )
    )
    dl_sec = round(time.perf_counter() - t_dl0, 2)

    cal_jsonl = train_repo_dir / "v1_sources/cal_qwen_5k.jsonl"
    t_cal0 = time.perf_counter()
    cal_res = _run_s25_calibration(
        merged_dir=model_dir,
        cal_jsonl=cal_jsonl,
        verb_path=verb_path,
        out_dir=out_dir,
    )
    cal_sec = round(time.perf_counter() - t_cal0, 2)

    repro_cal_path = out_dir / "calibration.json"
    repro_head_path = out_dir / "decision_head.json"
    repro_temps = {k: round(float(v), 6) for k, v in cal_res["temperatures"].items()}

    pub_cal_path = model_dir / "calibration.json"
    pub_head_path = model_dir / "decision_head.json"
    pub_cal = json.loads(pub_cal_path.read_text(encoding="utf-8")) if pub_cal_path.is_file() else {}
    pub_temps = {k: round(float(v), 6) for k, v in (pub_cal.get("temperatures") or {}).items()}
    temp_abs_diffs = {
        k: round(abs(float(repro_temps[k]) - float(pub_temps[k])), 6)
        for k in repro_temps
        if k in pub_temps
    }
    pub_cal_sha = _file_sha256(pub_cal_path) if pub_cal_path.is_file() else None
    pub_head_sha = _file_sha256(pub_head_path) if pub_head_path.is_file() else None
    max_temp_abs_diff = max(temp_abs_diffs.values()) if temp_abs_diffs else None

    shutil.rmtree(work_dir, ignore_errors=True)
    summary = {
        "status": "completed",
        "mode": "calibrate_only_repro",
        "model": model_arg,
        "model_sha": model_sha,
        "train_dataset": args.train_dataset,
        "train_dataset_sha": train_ds_sha,
        "cal_jsonl": "v1_sources/cal_qwen_5k.jsonl",
        "calibration_size": int(cal_res["calibration_size"]),
        "selected_mode": cal_res["selected_mode"],
        "selected_mode_match": (cal_res["selected_mode"] == pub_cal.get("selected_mode")) if pub_cal else None,
        "reproduced_temperatures": repro_temps,
        "published_temperatures": pub_temps or None,
        "temp_abs_diffs": temp_abs_diffs or None,
        "max_temp_abs_diff": max_temp_abs_diff,
        "mean_out_of_slot_mass": cal_res["mean_out_of_slot_mass"],
        "cal_val_temp_only_metrics": cal_res["cal_val_temp_only_metrics"]["overall"],
        "final_full_cal_metrics": cal_res["final_full_cal_metrics"]["overall"],
        "reproduced_calibration_sha256": _file_sha256(repro_cal_path),
        "published_calibration_sha256": pub_cal_sha,
        "reproduced_decision_head_sha256": _file_sha256(repro_head_path),
        "published_decision_head_sha256": pub_head_sha,
        "download_seconds": dl_sec,
        "calibration_seconds": cal_sec,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "cal_repro_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run_reproduction(args: argparse.Namespace) -> dict[str, Any]:
    from datasets import load_from_disk
    from huggingface_hub import HfApi, snapshot_download

    t0 = time.perf_counter()
    os.environ.setdefault("HALO_FLA_L2NORM_FIXED_NB", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    repo_root = _repo_root()
    recipe_path = args.recipe if args.recipe.is_absolute() else (repo_root / args.recipe)
    assert recipe_path.is_file(), f"Missing recipe YAML: {recipe_path}"

    out_dir = Path(args.out_dir).resolve()
    if out_dir == repo_root or repo_root in out_dir.parents:
        raise ValueError(f"--out-dir must be outside the repository tree ({repo_root}): got {out_dir}")

    work_dir = out_dir / "work"
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sft_out").mkdir(parents=True, exist_ok=True)

    verb_path = repo_root / "projects/sessionwiki_jev/verbalizer.json"
    verb_obj = json.loads(verb_path.read_text(encoding="utf-8"))
    if verb_obj.get("sha256") != EXPECTED_VERBALIZER_SHA256:
        raise AssertionError(f"Verbalizer SHA mismatch: {verb_obj.get('sha256')}")

    hf_token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=hf_token)
    v1_sha = _repo_sha_or_unknown(api, args.v1_base_model, "model")
    train_ds_sha = _repo_sha_or_unknown(api, args.train_dataset, "dataset")

    t_dl0 = time.perf_counter()
    v1_dir = Path(
        snapshot_download(
            repo_id=args.v1_base_model,
            local_dir=str(work_dir / "v1_base"),
            token=hf_token,
        )
    )
    sanitize_tokenizer_dir(v1_dir)

    train_repo_dir = Path(
        snapshot_download(
            repo_id=args.train_dataset,
            repo_type="dataset",
            local_dir=str(work_dir / "train_repo"),
            allow_patterns=[
                "lineage_adapters/**",
                "baked_s25_v2_compat_16k/**",
                "v1_sources/cal_qwen_5k.jsonl",
                "baked_qwen4_s25_v2_compat_manifest.json",
            ],
            token=hf_token,
        )
    )
    dl_sec = round(time.perf_counter() - t_dl0, 2)

    s1b_ad = train_repo_dir / "lineage_adapters/s1b_v2"
    s2_ad = train_repo_dir / "lineage_adapters/s2_nowc"
    ds_dir = train_repo_dir / "baked_s25_v2_compat_16k"
    ds_obj = load_from_disk(str(ds_dir))
    n_train = len(ds_obj["train"])
    n_val = len(ds_obj["test"])

    # Reconstruct s2_nowc_merged: v1 -> +s1b_v2 -> +s2_nowc
    t_rec0 = time.perf_counter()
    v1_sidecars_dir = work_dir / "v1_sidecars"
    v1_sidecars_dir.mkdir(parents=True, exist_ok=True)
    for sidecar in ("decision_head.json", "calibration.json"):
        if (v1_dir / sidecar).is_file():
            shutil.copy2(v1_dir / sidecar, v1_sidecars_dir / sidecar)

    s1b_merged = work_dir / "s1b_v2_merged"
    _merge_adapter_streaming(
        repo_root=repo_root,
        src_adapter=s1b_ad,
        staged_adapter=work_dir / "ad_s1b_v2",
        base_dir=v1_dir,
        merged_out=s1b_merged,
    )
    shutil.rmtree(v1_dir, ignore_errors=True)

    s2_nowc_merged = work_dir / "s2_nowc_merged"
    _merge_adapter_streaming(
        repo_root=repo_root,
        src_adapter=s2_ad,
        staged_adapter=work_dir / "ad_s2_nowc",
        base_dir=s1b_merged,
        merged_out=s2_nowc_merged,
    )
    shutil.rmtree(s1b_merged, ignore_errors=True)
    reconstruct_sec = round(time.perf_counter() - t_rec0, 2)

    # Train using Halo's SFT script directly on the checked-in YAML recipe
    sft_out = out_dir / "sft_out"
    resolved_recipe = _resolve_recipe_file(
        recipe_path,
        work_dir,
        base_model_dir=s2_nowc_merged,
        dataset_dir=ds_dir,
        sft_out=sft_out,
    )
    cmd = build_sft_cli_command(
        repo_root=repo_root,
        recipe_path=resolved_recipe,
        max_steps=args.max_steps,
        grad_accum=args.grad_accum,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    print(f"[repro-train] launching Halo sft.py: {' '.join(cmd)}", flush=True)

    losses: list[float] = []
    tail: list[str] = []
    t_tr0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(repo_root),
        env=_subprocess_env(repo_root),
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
        if len(tail) > 120:
            tail.pop(0)
        m_l = re.search(r"['\"]loss['\"]\s*:\s*['\"]?([0-9.eE+-]+)['\"]?", line)
        if m_l:
            try:
                losses.append(float(m_l.group(1)))
            except ValueError:
                pass
    rc = proc.wait()
    train_sec = round(time.perf_counter() - t_tr0, 2)
    if rc != 0:
        raise RuntimeError(f"scripts/training/sft.py failed rc={rc}:\n" + "".join(tail[-60:]))

    ckpt_dir = _find_final_adapter_dir(sft_out)
    merged_sec = 0.0
    merged_dir = out_dir / "merged_model"
    tok_check_len = None
    cal_sec = 0.0
    cal_mode: str | None = None
    cal_temps: dict[str, Any] | None = None
    cal_sha256: str | None = None
    head_sha256: str | None = None

    if not args.skip_merge:
        t_m0 = time.perf_counter()
        _merge_adapter_streaming(
            repo_root=repo_root,
            src_adapter=ckpt_dir,
            staged_adapter=work_dir / "ad_s25_v2",
            base_dir=s2_nowc_merged,
            merged_out=merged_dir,
        )
        merged_sec = round(time.perf_counter() - t_m0, 2)

        # Attach JEV artifacts cleanly & fit Stage 2.5 calibration by default
        shutil.copy2(verb_path, merged_dir / "verbalizer.json")
        if args.fit_calibration:
            t_c0 = time.perf_counter()
            cal_jsonl = train_repo_dir / "v1_sources/cal_qwen_5k.jsonl"
            cal_res = _run_s25_calibration(
                merged_dir=merged_dir,
                cal_jsonl=cal_jsonl,
                verb_path=verb_path,
                out_dir=merged_dir,
            )
            cal_sec = round(time.perf_counter() - t_c0, 2)
            cal_mode = cal_res["selected_mode"]
            cal_temps = cal_res["temperatures"]
        else:
            for sidecar in ("decision_head.json", "calibration.json"):
                src_sc = train_repo_dir / "lineage_adapters/s1b_v2" / sidecar
                if not src_sc.is_file():
                    src_sc = v1_sidecars_dir / sidecar
                if src_sc.is_file():
                    shutil.copy2(src_sc, merged_dir / sidecar)

        if (merged_dir / "calibration.json").is_file():
            cal_sha256 = _file_sha256(merged_dir / "calibration.json")
        if (merged_dir / "decision_head.json").is_file():
            head_sha256 = _file_sha256(merged_dir / "decision_head.json")

        from tokenizers import Tokenizer

        tok_obj = Tokenizer.from_file(str(merged_dir / "tokenizer.json"))
        tok_check_len = len(tok_obj.encode("hello " * 3000).ids)
        assert tok_check_len > 2500, f"Tokenizer unexpectedly truncated: {tok_check_len}"

    shutil.rmtree(work_dir, ignore_errors=True)
    summary = {
        "status": "completed",
        "v1_base_model": args.v1_base_model,
        "v1_base_model_sha": v1_sha,
        "train_dataset": args.train_dataset,
        "train_dataset_sha": train_ds_sha,
        "recipe": str(args.recipe),
        "seed": args.seed,
        "max_steps": args.max_steps,
        "grad_accum": args.grad_accum,
        "learning_rate": args.learning_rate,
        "fit_calibration": bool(args.fit_calibration),
        "calibration_selected_mode": cal_mode,
        "calibration_temperatures": cal_temps,
        "calibration_sha256": cal_sha256,
        "decision_head_sha256": head_sha256,
        "n_train_packed_rows": n_train,
        "n_val_packed_rows": n_val,
        "losses": losses,
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "download_seconds": dl_sec,
        "reconstruct_seconds": reconstruct_sec,
        "train_seconds": train_sec,
        "merge_seconds": merged_sec,
        "calibration_seconds": cal_sec,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "final_adapter_dir": str(ckpt_dir),
        "merged_model_dir": str(merged_dir) if not args.skip_merge else None,
        "tokenizer_3k_probe_tokens": tok_check_len,
        "verbalizer_sha256": hashlib.sha256(verb_path.read_bytes()).hexdigest(),
    }
    summary_path = out_dir / "train_repro_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Clean Hub-only Stage 2.5 v2 training reproduction launcher")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--train-dataset", type=str, default=DEFAULT_TRAIN_DATASET)
    p.add_argument("--v1-base-model", type=str, default=DEFAULT_V1_BASE_MODEL)
    p.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=112)
    p.add_argument("--grad-accum", type=int, default=10)
    p.add_argument("--learning-rate", "--lr", dest="learning_rate", type=float, default=3.0e-5)
    p.add_argument("--skip-merge", action="store_true")
    p.add_argument("--fit-calibration", dest="fit_calibration", action="store_true", default=True)
    p.add_argument("--skip-calibration", dest="fit_calibration", action="store_false")
    p.add_argument("--calibrate-only-model", type=str, default=None)
    return p


def run_self_test() -> dict[str, Any]:
    assert "halo" not in sys.modules, "Host launcher self-test must never import halo"
    repo_root = _repo_root()
    recipe_path = repo_root / DEFAULT_RECIPE
    assert recipe_path.is_file(), f"Missing recipe: {recipe_path}"
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    assert int(recipe["max_steps"]) == 112
    assert int(recipe["gradient_accumulation_steps"]) == 10
    assert abs(float(recipe["learning_rate"]) - 3.0e-5) < 1e-12
    assert int(recipe["max_length"]) == 16384
    assert bool(recipe["packing"]) is True

    out_dir = DEFAULT_OUT_DIR.resolve()
    assert out_dir != repo_root and repo_root not in out_dir.parents
    assert _resolve_recipe_file(
        recipe_path,
        Path("/tmp"),
        base_model_dir=Path(recipe["model_name_or_path"]),
        dataset_dir=Path(recipe["dataset"]),
        sft_out=Path(recipe["output_dir"]),
    ) == recipe_path
    cmd = build_sft_cli_command(
        repo_root=repo_root,
        recipe_path=recipe_path,
        max_steps=112,
        grad_accum=10,
        learning_rate=3.0e-5,
        seed=42,
    )
    assert "--gradient_accumulation_steps=10" in cmd
    assert "--max_steps=112" in cmd
    assert "--seed=42" in cmd
    assert "--report_to=none" in cmd

    parser = _build_arg_parser()
    assert parser.parse_args([]).fit_calibration is True
    assert parser.parse_args(["--fit-calibration"]).fit_calibration is True
    assert parser.parse_args(["--skip-calibration"]).fit_calibration is False
    assert parser.parse_args(["--calibrate-only-model", "philbert440/SessionWiki-JEV-v2"]).calibrate_only_model == "philbert440/SessionWiki-JEV-v2"

    manifest = yaml.safe_load((repo_root / "competition/submission.yaml").read_text(encoding="utf-8"))
    tokens = shlex.split(str(manifest["finetune"]["command"]))
    idx = 0
    while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
        idx += 1
    assert tokens[idx : idx + 3] == ["python3", "-m", "projects.sessionwiki_jev.reproduce_s25_v2_train"], (
        f"Unexpected finetune.command prefix: {tokens[: idx + 3]}"
    )
    parsed = parser.parse_args(tokens[idx + 3 :])
    assert abs(float(parsed.learning_rate) - 3.0e-5) < 1e-12
    assert parsed.max_steps == 112
    assert parsed.grad_accum == 10
    assert parsed.seed == 42
    assert parsed.fit_calibration is True
    assert parsed.v1_base_model == "philbert440/SessionWiki-JEV"
    assert parsed.train_dataset == "philbert440/sessionwiki-jev-v2-train"

    # Exercise Stage 2.5 calibration path deterministically on CPU when torch is installed (zero halo import)
    cal_fixture_info: Any = "skipped_no_torch"
    try:
        import math
        import numpy as np
        from projects.common import fit_jev_calibration

        verb_path = repo_root / "projects/sessionwiki_jev/verbalizer.json"
        with tempfile.TemporaryDirectory(prefix="repro_cal_cpu_") as td:
            tp = Path(td)
            cal_jsonl = tp / "cal.jsonl"
            cache_npz = tp / "cal_cache.npz"
            cal_out = tp / "cal_out"
            rng = np.random.default_rng(20261206)
            n = 120
            logits_264 = rng.normal(0.0, 1.5, size=(n, 264)).astype(np.float32)
            targets = np.zeros(n, dtype=np.int64)
            arities = np.zeros(n, dtype=np.int64)
            kinds: list[str] = []
            oomass = np.full(n, 0.002, dtype=np.float32)
            rows_txt: list[str] = []
            for i in range(n):
                mod = i % 3
                if mod == 0:
                    k, ar, tgt = "noul", 2, i % 2
                elif mod == 1:
                    k, ar, tgt = "score", 6, 2 + (i % 6)
                else:
                    ar = int([4, 16, 64, 256][(i // 3) % 4])
                    k, tgt = "choice", 8 + int(rng.integers(0, ar))
                kinds.append(k)
                arities[i] = ar
                targets[i] = tgt
                logits_264[i, tgt] += 3.2
                rows_txt.append(json.dumps({"prompt": f"probe_{i}", "target_slot_index": int(tgt), "kind": k, "arity": int(ar)}))
            cal_jsonl.write_text("\n".join(rows_txt) + "\n", encoding="utf-8")
            np.savez_compressed(cache_npz, logits_264=logits_264, targets=targets, kinds=np.array(kinds), arities=arities, oomass=oomass)
            cal_res = fit_jev_calibration.fit_calibration(
                model_path="cpu_fixture",
                cal_jsonl=cal_jsonl,
                verbalizer_json=verb_path,
                out_dir=cal_out,
                cache_logits_path=cache_npz,
            )
            assert (cal_out / "calibration.json").is_file()
            assert (cal_out / "decision_head.json").is_file()
            assert cal_res["selected_mode"] in ("temperature_only", "temp_plus_l2_bias")
            assert all(math.isfinite(float(v)) for v in cal_res["temperatures"].values())
            cal_fixture_info = cal_res["selected_mode"]
    except ImportError:
        pass

    assert "halo" not in sys.modules, "Host launcher self-test must never import halo"
    return {
        "status": "self_test_passed",
        "train_dataset": DEFAULT_TRAIN_DATASET,
        "v1_base_model": DEFAULT_V1_BASE_MODEL,
        "recipe": str(DEFAULT_RECIPE),
        "default_out_dir": str(DEFAULT_OUT_DIR),
        "fit_calibration_default": True,
        "manifest_finetune_command_parsed": True,
        "cpu_cal_fixture_mode": cal_fixture_info,
        "cli_preview": cmd,
    }


def main() -> None:
    args = _build_arg_parser().parse_args()
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return
    if args.calibrate_only_model:
        run_calibrate_only(args)
        return
    run_reproduction(args)


if __name__ == "__main__":
    main()

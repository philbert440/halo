"""Modal 1x B200 runner for SessionWiki-JEV v3.2 Stage 2 + Calibration + Full 5-Suite Eval.

Resumes directly from the already-completed Stage 1 Pure-S1 adapter saved in
`hf://buckets/philbert440/halo-runs/track2_v32/v32_run/stage1_adapter` (160 steps, 36,049 rows),
runs Stage 2 Consolidation (90 steps, lr=2.0e-5, grad_accum=10) + Calibration (noul_temp_floor=0.75)
+ Suite A (600) on 1x B200 (`blackwell-1.3.0`), commits artifacts to both the Modal `halo-runs`
volume AND `hf://buckets/philbert440/halo-runs/track2_v32/`, then runs the all-in-one 5-suite vLLM
evaluator (`vllm-0.32.0`) on 1x B200.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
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
        build_vllm_b200_image,
    )
else:
    _REPO_ROOT = Path("/opt/repo")
    from modal_qwen4_common import (  # type: ignore[import-not-found]
        QWEN4_HOST_MEMORY_MIB,
        build_qwen4_halo_image,
        build_vllm_b200_image,
    )

app = modal.App("halo-track2-sessionwiki-v32-b200")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

train_image = build_qwen4_halo_image(modal)
eval_image = build_vllm_b200_image(modal)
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
if eval_image is not None:
    eval_image = eval_image.add_local_dir(
        str(_REPO_ROOT / "projects"),
        "/opt/repo/projects",
        ignore=["**/__pycache__", "**/*.pyc", "*.pyc"],
    )


def _sync_from_hf_bucket(outputs_root: Path, rel_paths: list[str], hf_token: str | None) -> None:
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(token=hf_token)
    for rel in rel_paths:
        dst = outputs_root / rel
        if dst.exists() and (dst.is_file() or any(dst.iterdir())):
            continue
        src = f"buckets/philbert440/halo-runs/{rel}"
        info = fs.info(src)
        if info["type"] == "directory":
            dst.mkdir(parents=True, exist_ok=True)
            fs.get(src, str(dst), recursive=True)
            # HfFileSystem.get into existing dir sometimes nests basename; flatten if needed
            nested = dst / Path(rel).name
            if nested.is_dir() and nested != dst:
                for ch in list(nested.iterdir()):
                    shutil.move(str(ch), str(dst / ch.name))
                shutil.rmtree(nested, ignore_errors=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            fs.get(src, str(dst))
        print(f"[modal-v3.2] synced {rel} -> {dst}", flush=True)


def _upload_dir_to_hf_bucket(local_dir: Path, bucket_rel: str, hf_token: str | None) -> None:
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(token=hf_token)
    for p in sorted(local_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(local_dir).as_posix()
        remote = f"buckets/philbert440/halo-runs/{bucket_rel}/{rel}"
        fs.put_file(str(p), remote)
    print(f"[modal-v3.2] uploaded {local_dir} -> hf://{bucket_rel}", flush=True)


@app.function(
    image=train_image,
    gpu="B200",
    memory=QWEN4_HOST_MEMORY_MIB,
    timeout=5400,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/mnt/halo": volume},
)
def run_v32_stage2_and_cal(
    stage2_steps: int = 90,
    stage2_grad_accum: int = 10,
    stage2_lr: float = 2.0e-5,
    noul_temp_floor: float = 0.75,
) -> dict[str, Any]:
    sys.path.insert(0, "/workspace")
    sys.path.insert(0, "/opt/repo")
    from projects.sessionwiki_jev import run_v31_two_stage_hf_job

    hf_token = os.environ.get("HF_TOKEN") or None
    outputs_root = Path("/mnt/halo/v32_outputs")
    outputs_root.mkdir(parents=True, exist_ok=True)

    _sync_from_hf_bucket(
        outputs_root,
        [
            "track2_v32/v32_run/stage1_adapter",
            "track2_v32/baked_v32_stage2_consol_16k",
            "track2_v3/di_eval/di03_s50_rows.jsonl",
            "track2_v2/s25_hf_runner/cal_qwen_5k.jsonl",
            "track2_v2/s25_hf_runner/eval_locked_300.jsonl",
            "track2_v2/s25_hf_runner/eval_oss_grounded_40.jsonl",
        ],
        hf_token,
    )

    args = argparse.Namespace(
        outputs_root=str(outputs_root),
        repo_dir="/opt/repo",
        work_dir="/tmp/v32_work",
        base_hub_model="philbert440/SessionWiki-JEV-v2",
        stage1_dataset_rel="track2_v32/baked_v32_stage1_s1_16k",
        stage2_dataset_rel="track2_v32/baked_v32_stage2_consol_16k",
        out_rel="track2_v32/v32_run",
        stage1_steps=160,
        stage1_grad_accum=6,
        stage1_lr=5.5e-5,
        stage2_steps=stage2_steps,
        stage2_grad_accum=stage2_grad_accum,
        stage2_lr=stage2_lr,
        noul_temp_floor=noul_temp_floor,
        resume_stage1_adapter=str(outputs_root / "track2_v32/v32_run/stage1_adapter"),
    )
    report = run_v31_two_stage_hf_job.run_job(args)
    volume.commit()
    _upload_dir_to_hf_bucket(outputs_root / "track2_v32/v32_run", "track2_v32/v32_run", hf_token)
    return report


@app.function(
    image=eval_image,
    gpu="B200",
    memory=QWEN4_HOST_MEMORY_MIB,
    timeout=3600,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/mnt/halo": volume},
)
def run_v32_eval_all5() -> dict[str, Any]:
    sys.path.insert(0, "/opt/repo")
    sys.path.insert(0, "/root")
    volume.reload()

    hf_token = os.environ.get("HF_TOKEN") or None
    outputs_root = Path("/mnt/halo/v32_outputs")
    outputs_root.mkdir(parents=True, exist_ok=True)

    _sync_from_hf_bucket(
        outputs_root,
        [
            "track2_v32/v32_run/stage1_adapter",
            "track2_v32/v32_run/stage2_adapter",
            "track2_v32/v32_run/decision_head.json",
            "track2_v3/di_eval/di03_s50_rows.jsonl",
            "track2_v3/oss_64k_bench/oss_64k_benchmark.jsonl",
            "track2_v2/s25_hf_runner/realworld_mem_eval_120.jsonl",
            "track2_v2/s25_hf_runner/s25_vllm_eval_prompts.json",
        ],
        hf_token,
    )

    from projects.sessionwiki_jev import eval_v3_all_in_one_hf

    # Invoke eval_v3_all_in_one_hf.main via sys.argv cleanly
    sys.argv = [
        "eval_v3_all_in_one_hf.py",
        "--model",
        "philbert440/SessionWiki-JEV-v2",
        "--lora-adapter",
        f"{outputs_root}/track2_v32/v32_run/stage1_adapter,{outputs_root}/track2_v32/v32_run/stage2_adapter",
        "--decision-head",
        f"{outputs_root}/track2_v32/v32_run/decision_head.json",
        "--outputs-root",
        str(outputs_root),
        "--out-rel",
        "track2_v32/v32_eval",
        "--max-model-len",
        "65536",
    ]
    eval_v3_all_in_one_hf.main()
    volume.commit()
    eval_dir = outputs_root / "track2_v32/v32_eval"
    _upload_dir_to_hf_bucket(eval_dir, "track2_v32/v32_eval", hf_token)
    rw = json.loads((eval_dir / "s25_unified_realworld_eval_report.json").read_text(encoding="utf-8"))
    oss = json.loads((eval_dir / "oss_64k_eval_v3.json").read_text(encoding="utf-8"))
    return {
        "realworld_120": rw,
        "oss_64k": {k: v for k, v in oss.items() if k != "rows"},
    }


@app.local_entrypoint()
def main(skip_train: bool = False) -> None:
    if not skip_train:
        train_rep = run_v32_stage2_and_cal.remote()
        print("=== V3.2 STAGE 2 + CAL REPORT ===", flush=True)
        print(json.dumps(train_rep, indent=2), flush=True)
    eval_rep = run_v32_eval_all5.remote()
    print("=== V3.2 ALL-5-SUITE EVAL SUMMARY ===", flush=True)
    print(json.dumps(eval_rep, indent=2), flush=True)

"""Modal 1x B200 Official Paired 3-Seed Track 2 Judge Eval for rivet-1 (v3.2) vs Base Qwen4-35B-A3B.

Merges the already-saved v3.2 Stage 1 + Stage 2 LoRA adapters in-place onto a local copy of
`philbert440/SessionWiki-JEV-v2` (from Modal volume `/mnt/halo/v32_outputs/track2_v32/v32_run/`),
runs the exact standalone `eval_judge_track2` paired 3-seed evaluator (`--seeds 42,43,44`,
`--gen-max-tokens 3072`, `--compare-model Qwen/Qwen4-35B-A3B`), and persists the official JSON report
to both `/mnt/halo/v32_outputs/track2_v32/v32_eval/` and `hf://buckets/philbert440/halo-runs/track2_v32/v32_eval/`.
"""

from __future__ import annotations

import argparse
import json
import os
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
        build_vllm_b200_image,
    )
else:
    _REPO_ROOT = Path("/opt/repo")
    from modal_qwen4_common import (  # type: ignore[import-not-found]
        QWEN4_HOST_MEMORY_MIB,
        build_vllm_b200_image,
    )

app = modal.App("halo-track2-rivet1-judge-3seed-b200")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

eval_image = build_vllm_b200_image(modal)
if eval_image is not None:
    eval_image = eval_image.add_local_dir(
        str(_REPO_ROOT / "projects"),
        "/opt/repo/projects",
        ignore=["**/__pycache__", "**/*.pyc", "*.pyc"],
    )


def _sync_if_missing(outputs_root: Path, rel_paths: list[str], hf_token: str | None) -> None:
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
            nested = dst / Path(rel).name
            if nested.is_dir() and nested != dst:
                for ch in list(nested.iterdir()):
                    shutil.move(str(ch), str(dst / ch.name))
                shutil.rmtree(nested, ignore_errors=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            fs.get(src, str(dst))
        print(f"[rivet1-3seed] synced {rel} -> {dst}", flush=True)


@app.function(
    image=eval_image,
    gpu="B200",
    memory=QWEN4_HOST_MEMORY_MIB,
    timeout=5400,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/mnt/halo": volume},
)
def run_rivet1_paired_3seed(
    seeds: str = "42,43,44",
    gen_max_tokens: int = 3072,
    locked_limit: int = 120,
) -> dict[str, Any]:
    sys.path.insert(0, "/opt/repo")
    from huggingface_hub import HfFileSystem, snapshot_download
    from projects.sessionwiki_jev import eval_judge_track2 as ej
    from projects.sessionwiki_jev.eval_v3_all_in_one_hf import _streaming_merge_lora_inplace

    t0 = time.perf_counter()
    hf_token = os.environ.get("HF_TOKEN") or None
    outputs_root = Path("/mnt/halo/v32_outputs")
    _sync_if_missing(
        outputs_root,
        [
            "track2_v32/v32_run/stage1_adapter",
            "track2_v32/v32_run/stage2_adapter",
            "track2_v32/v32_run/decision_head.json",
        ],
        hf_token,
    )

    merged_dir = Path("/tmp/rivet1_merged")
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    print("[rivet1-3seed] downloading philbert440/SessionWiki-JEV-v2 -> /tmp/rivet1_merged...", flush=True)
    snapshot_download("philbert440/SessionWiki-JEV-v2", local_dir=str(merged_dir), token=hf_token)

    for ad_name in ("stage1_adapter", "stage2_adapter"):
        ad_path = outputs_root / "track2_v32/v32_run" / ad_name
        t_m = time.perf_counter()
        _streaming_merge_lora_inplace(merged_dir, ad_path)
        print(f"[rivet1-3seed] merged {ad_name} in {time.perf_counter() - t_m:.1f}s", flush=True)

    shutil.copy2(outputs_root / "track2_v32/v32_run/decision_head.json", merged_dir / "decision_head.json")

    out_path = outputs_root / "track2_v32/v32_eval/rivet1_judge_3seed_paired.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    args = argparse.Namespace(
        model=str(merged_dir),
        compare_model="Qwen/Qwen4-35B-A3B",
        seed=42,
        seeds=seeds,
        out=out_path,
        eval_dataset=ej.DEFAULT_EVAL_DATASET,
        eval_dir=None,
        locked_limit=locked_limit,
        gen_max_tokens=gen_max_tokens,
        tp=1,
        no_enforce_eager=False,
        skip_realworld=False,
    )
    res = ej.evaluate_model(args)
    res["model_display_name"] = "rivet-1 (SessionWiki-JEV-v3.2)"
    res["total_wall_seconds"] = round(time.perf_counter() - t0, 1)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    volume.commit()

    fs = HfFileSystem(token=hf_token)
    fs.put_file(str(out_path), "buckets/philbert440/halo-runs/track2_v32/v32_eval/rivet1_judge_3seed_paired.json")
    print(f"[rivet1-3seed] DONE in {res['total_wall_seconds']}s -> uploaded to HF bucket!", flush=True)
    return res


@app.local_entrypoint()
def main(seeds: str = "42,43,44", gen_max_tokens: int = 3072, locked_limit: int = 120) -> None:
    res = run_rivet1_paired_3seed.remote(seeds=seeds, gen_max_tokens=gen_max_tokens, locked_limit=locked_limit)
    out_local = Path(os.environ.get("V32_EVAL_OUT", "projects/sessionwiki_jev/rivet1_reports/rivet1_judge_3seed_paired.json"))
    out_local.parent.mkdir(parents=True, exist_ok=True)
    out_local.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Saved local paired 3-seed report:", out_local)
    print(json.dumps({k: v for k, v in res.items() if k in ("model_display_name", "seeds", "aggregate", "paired_delta", "total_wall_seconds")}, indent=2))

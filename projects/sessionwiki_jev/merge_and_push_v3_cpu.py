"""CPU-only streaming merge & HF Hub upload for trained SessionWiki-JEV-v3 adapter."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from projects.sessionwiki_jev.reproduce_s25_v2_train import sanitize_tokenizer_dir
from projects.sessionwiki_jev.run_s25_train_hf_job import (
    _overlay_halo_workspace,
    _patch_adapter_and_merge,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-hub-model", default="philbert440/SessionWiki-JEV-v2")
    p.add_argument("--adapter-dir", default="/outputs/track2_v3/v3_sft_unified/adapter_full")
    p.add_argument("--sidecar-dir", default="/outputs/track2_v3/v3_sft_unified")
    p.add_argument("--repo-dir", default="/outputs/track2_v2/s25_hf_runner/repo")
    p.add_argument("--push-hub-repo", default="philbert440/SessionWiki-JEV-v3")
    p.add_argument("--work-dir", default="/tmp/v3_merge_push")
    args = p.parse_args()

    repo_dir = Path(args.repo_dir)
    _overlay_halo_workspace(repo_dir)

    work_dir = Path(args.work_dir)
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or None

    t0 = time.perf_counter()
    base_local = work_dir / "v2_base"
    snapshot_download(args.base_hub_model, local_dir=str(base_local), token=hf_token)
    sanitize_tokenizer_dir(base_local)
    print(f"[merge-push-v3] downloaded base in {time.perf_counter() - t0:.1f}s", flush=True)

    t1 = time.perf_counter()
    merged_local = work_dir / "v3_merged"
    _patch_adapter_and_merge(
        src_adapter=Path(args.adapter_dir),
        staged_adapter=work_dir / "ad_staged",
        base_dir=base_local,
        merged_out=merged_local,
    )
    sanitize_tokenizer_dir(merged_local)
    shutil.rmtree(base_local, ignore_errors=True)
    print(f"[merge-push-v3] merged in {time.perf_counter() - t1:.1f}s", flush=True)

    sidecar_dir = Path(args.sidecar_dir)
    for sc in ("calibration.json", "decision_head.json", "v3_suite_a_600.json"):
        if (sidecar_dir / sc).exists():
            shutil.copy2(sidecar_dir / sc, merged_local / sc)
    shutil.copy2(repo_dir / "projects/sessionwiki_jev/verbalizer.json", merged_local / "verbalizer.json")

    t2 = time.perf_counter()
    api = HfApi(token=hf_token)
    api.create_repo(args.push_hub_repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(merged_local),
        repo_id=args.push_hub_repo,
        repo_type="model",
        commit_message="Upload SessionWiki-JEV-v3 SFT merged checkpoint + calibration + Suite A (0.8667)",
    )
    print(f"[merge-push-v3] pushed {args.push_hub_repo} in {time.perf_counter() - t2:.1f}s", flush=True)
    shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

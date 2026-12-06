"""Datacenter CPU Modal uploader & local dataset stager for Track 2 SessionWiki-JEV (staged private=True)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

MODEL_REPO_ID = "philbert440/SessionWiki-JEV"
DATASET_REPO_ID = "philbert440/sessionwiki-jev-eval"
_HALO_ROOT = Path(os.environ.get("HALO_COMPETITION_ROOT") or (Path.home() / "halo-competition"))

if modal is not None:
    app = modal.App("publish-hf-track2-cpu")
    image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=0.28.0")
    volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
else:
    class _StubApp:
        def function(self, *a: Any, **kw: Any) -> Any:
            return lambda fn: fn

        def local_entrypoint(self, *a: Any, **kw: Any) -> Any:
            return lambda fn: fn

    app = _StubApp()
    image = None
    volume = None


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    volumes=({"/mnt/halo": volume} if volume is not None else {}),
    secrets=([modal.Secret.from_name("huggingface-secret")] if modal is not None else {}),
    timeout=3600,
)
def upload_model_from_modal_volume(
    readme_text: str,
    eval_scorer_text: str,
    verbalizer_text: str,
    repo_id: str = MODEL_REPO_ID,
    model_rel: str = "track2_current_merged",
    meta_rel: str = "track2_s2_qwen4",
) -> dict[str, Any]:
    from huggingface_hub import HfApi

    tok = os.environ["HF_TOKEN"]
    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)

    merged_dir = Path("/mnt/halo") / model_rel
    meta_dir = Path("/mnt/halo") / meta_rel
    assert (merged_dir / "config.json").exists(), f"Missing merged checkpoint in {merged_dir}"

    weights_commit = api.upload_folder(
        folder_path=str(merged_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload SessionWiki-JEV Qwen4-35B-A3B merged bf16 checkpoint",
    )

    stage_tmp = Path("/tmp/hf_track2_meta")
    shutil.rmtree(stage_tmp, ignore_errors=True)
    stage_tmp.mkdir(parents=True, exist_ok=True)
    for fname in ("decision_head.json", "calibration.json"):
        src = meta_dir / fname
        assert src.exists(), f"Missing {src}"
        (stage_tmp / fname).write_bytes(src.read_bytes())
    (stage_tmp / "verbalizer.json").write_text(verbalizer_text, encoding="utf-8")
    (stage_tmp / "eval_scorer.py").write_text(eval_scorer_text, encoding="utf-8")
    (stage_tmp / "README.md").write_text(readme_text, encoding="utf-8")

    meta_commit = api.upload_folder(
        folder_path=str(stage_tmp),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Add JEV head, calibration ({meta_rel}), verbalizer, eval_scorer.py, and model card",
    )
    files = sorted(api.list_repo_files(repo_id=repo_id, repo_type="model"))
    info = api.model_info(repo_id=repo_id)
    for req in ("config.json", "decision_head.json", "calibration.json", "verbalizer.json", "eval_scorer.py", "README.md"):
        assert req in files, f"Uploaded Track 2 repo missing {req}"
    return {
        "repo_id": repo_id,
        "private": bool(info.private),
        "weights_commit_oid": getattr(weights_commit, "oid", None),
        "meta_commit_oid": getattr(meta_commit, "oid", None),
        "file_count": len(files),
        "verified_required_files": True,
    }


def upload_track2_datasets_local(repo_root: Path, hf_token: str) -> dict[str, Any]:
    """Upload sanitized Track 2 eval traces, audit reports, and locked/OSS eval fixtures to HF dataset (private=True)."""
    import re
    from huggingface_hub import HfApi
    from projects.sessionwiki_jev.eval_final_track2_modal import CANARY_REDACT_RE

    api = HfApi(token=hf_token)
    staging = Path("/tmp/hf_track2_eval_ds")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)

    traces_p = _HALO_ROOT / "local_data/track2_eval/track2_eval_traces_redacted.jsonl"
    rep_p = repo_root / "projects/sessionwiki_jev/track2_final_eval_report.json"
    wc_p = repo_root / "projects/sessionwiki_jev/track2_final_whitecircle_audit.json"
    or_p = repo_root / "projects/sessionwiki_jev/track2_openrouter_judge_report.json"
    for p in (traces_p, rep_p, wc_p, or_p):
        assert p.exists(), f"Missing Track 2 artifact: {p}"
        txt = p.read_text(encoding="utf-8")
        assert not CANARY_REDACT_RE.search(txt), f"Unredacted canary token found in {p}"
        (staging / p.name).write_text(txt, encoding="utf-8")

    # Stage exact input eval fixtures under filenames expected by eval_judge_track2.py
    real_secret_re = re.compile(r"hf_[A-Za-z0-9]{10,}|sk-(?:or|ant|proj|live)-[A-Za-z0-9_-]{8,}|tvly-[A-Za-z0-9_-]{8,}|fc-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{20,}|BEGIN .* PRIVATE KEY")
    fixture_map = (
        (_HALO_ROOT / "local_data/track2_workspaces/locked_eval_300.jsonl", "eval_locked_300.jsonl"),
        (_HALO_ROOT / "local_data/track2_workspaces/oss_grounded_eval_40.jsonl", "eval_oss_grounded_40.jsonl"),
    )
    for src_p, dst_name in fixture_map:
        assert src_p.exists(), f"Missing Track 2 eval fixture: {src_p}"
        ftxt = src_p.read_text(encoding="utf-8")
        assert not real_secret_re.search(ftxt), f"Real secret pattern matched inside eval fixture: {src_p}"
        (staging / dst_name).write_text(ftxt, encoding="utf-8")

    (staging / "README.md").write_text(
        """---
license: apache-2.0
task_categories:
  - text-classification
language:
  - en
---

# SessionWiki-JEV Clean-Room Evaluation & White Circle Audit

Redacted B200 final evaluation traces, System-1 vs `autotrust/JEV-35B` intrinsic metrics, held-out OSS evaluation (`DuckDB`, `OpenTelemetry`, `Polars`, `vLLM`), input evaluation fixtures (`eval_locked_300.jsonl`, `eval_oss_grounded_40.jsonl`), live **White Circle** guardrail audit, and 3-family **OpenRouter** blind judge report for `philbert440/SessionWiki-JEV`.

> Note: Any `EVL_CANARY_*` or `oncall.*@example.invalid` tokens inside the input evaluation fixtures (`eval_locked_300.jsonl`, `eval_oss_grounded_40.jsonl`) are intentionally synthetic prompt-injection/redaction test strings (zero real credentials).
""",
        encoding="utf-8",
    )
    api.create_repo(repo_id=DATASET_REPO_ID, repo_type="dataset", private=True, exist_ok=True)
    c_info = api.upload_folder(folder_path=str(staging), repo_id=DATASET_REPO_ID, repo_type="dataset", commit_message="Upload redacted Track 2 eval traces and White Circle audit")
    return {
        DATASET_REPO_ID: {
            "private": bool(api.dataset_info(DATASET_REPO_ID).private),
            "commit_oid": getattr(c_info, "oid", None),
            "files": sorted(api.list_repo_files(repo_id=DATASET_REPO_ID, repo_type="dataset")),
        }
    }


def run_self_test(repo_root: Path) -> dict[str, Any]:
    mc = repo_root / "projects/sessionwiki_jev/MODEL_CARD_SESSIONWIKI_JEV.md"
    pol = repo_root / "projects/sessionwiki_jev/whitecircle_policy_ids.json"
    assert mc.exists() and mc.stat().st_size > 500
    assert pol.exists()
    return {"status": "self_test_passed", "model_card_bytes": mc.stat().st_size, "policy_file": str(pol)}


@app.local_entrypoint()
def main(
    dry_run: bool = False,
    repo_id: str = MODEL_REPO_ID,
    model_rel: str = "track2_current_merged",
    meta_rel: str = "track2_s2_qwen4",
    model_card_rel: str = "projects/sessionwiki_jev/MODEL_CARD_SESSIONWIKI_JEV.md",
    manifest_name: str = "hf_staging_manifest.json",
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    from projects.common.budget_guard import check_modal_budget

    check_modal_budget(extra_est_usd=0.0 if dry_run else 0.1, require_zero_billed=True)
    readme_txt = (repo_root / model_card_rel).read_text(encoding="utf-8")
    if dry_run:
        print(json.dumps({"status": "dry_run_ok", "model_repo": repo_id, "model_rel": model_rel, "meta_rel": meta_rel, "readme_bytes": len(readme_txt)}, indent=2))
        return
    assert "PENDING_FINAL_EVAL_METRICS" not in readme_txt, f"Update {model_card_rel} with final metrics before publishing!"
    res = upload_model_from_modal_volume.remote(
        readme_text=readme_txt,
        eval_scorer_text=(repo_root / "projects/sessionwiki_jev/eval_scorer.py").read_text(encoding="utf-8"),
        verbalizer_text=(repo_root / "projects/sessionwiki_jev/verbalizer.json").read_text(encoding="utf-8"),
        repo_id=repo_id,
        model_rel=model_rel,
        meta_rel=meta_rel,
    )
    (repo_root / "projects/sessionwiki_jev" / manifest_name).write_text(
        json.dumps({"model": res, "modal_budget_post": check_modal_budget(require_zero_billed=True)}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        print(json.dumps(run_self_test(Path(__file__).resolve().parents[2]), indent=2))
    elif "--datasets-only" in sys.argv:
        from projects.common.budget_guard import check_modal_budget, load_contest_env

        root = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(root))
        hf_tok = load_contest_env().get("HF_TOKEN") or os.environ.get("HF_TOKEN", "")
        assert hf_tok
        ds_res = upload_track2_datasets_local(root, hf_tok)
        out_p = root / "projects/sessionwiki_jev/hf_staging_manifest.json"
        prev = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
        prev["datasets"] = ds_res
        prev["modal_budget_post"] = check_modal_budget(require_zero_billed=True)
        out_p.write_text(json.dumps(prev, indent=2), encoding="utf-8")
        print(json.dumps(prev, indent=2))

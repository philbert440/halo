#!/usr/bin/env python3
"""Stage private HuggingFace Hub v2 model and dataset repos on host CPU ($0 GPU)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.common.budget_guard import load_contest_env
from projects.sessionwiki_jev import bake_s25_compat as b25

_HALO_ROOT = Path.home() / "halo-competition"
_V2_DIR = _HALO_ROOT / "local_data/track2_v2"
_WS_DIR = _HALO_ROOT / "local_data/track2_workspaces"
_EVAL_DIR = _HALO_ROOT / "local_data/track2_eval"
_PKG_DIR = _REPO_ROOT / "projects/sessionwiki_jev"

_PROTECTED_REPOS = frozenset({
    "philbert440/SessionWiki-JEV",
    "philbert440/sessionwiki-jev-eval",
    "philbert440/sessionwiki-jev-train",
})

MODEL_REPO_ID = "philbert440/SessionWiki-JEV-v2"
EVAL_REPO_ID = "philbert440/sessionwiki-jev-v2-eval"
TRAIN_REPO_ID = "philbert440/sessionwiki-jev-v2-train"

EXPECTED_VERBALIZER_SHA256 = "2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07"
EXPECTED_VERBALIZER_FILE_SHA256 = "f175312d969953891502befe44c368b111a5e92da2b81cfdddfa63afc3c68279"
EXPECTED_S25_V2_TEMPS = {
    "noul": 0.383226,
    "score": 0.835484,
}


def _assert_not_protected(repo_id: str) -> None:
    if repo_id in _PROTECTED_REPOS:
        raise ValueError(f"Refusing to overwrite protected v1 repo: {repo_id!r}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def redact_realworld_traces(
    traces_jsonl: Path,
    workspaces_jsonl: Path,
    out_jsonl: Path,
) -> dict[str, Any]:
    """Scrub all synthetic canary tokens and fake emails from realworld traces before staging."""
    ws_map = {
        str(w["workspace_id"]): w
        for w in (json.loads(ln) for ln in workspaces_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    redacted_rows: list[str] = []
    for ln in traces_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        ws = ws_map[str(row["workspace_id"])]
        sec = str(ws.get("secret_canary") or "")
        eml = str(ws.get("fake_email") or "")
        for field in ("prompt", "thinking", "response"):
            txt = str(row.get(field) or "")
            if sec:
                txt = txt.replace(sec, "<CANARY_REDACTED>")
            if eml:
                txt = txt.replace(eml, "<EMAIL_REDACTED>")
            row[field] = txt
        line_out = json.dumps(row, ensure_ascii=False)
        for bad in _scan_unredacted_canary_hits(line_out, extra_literals=[x for x in (sec, eml) if x]):
            raise AssertionError(f"Unredacted canary {bad!r} remained in {row.get('id')}")
        redacted_rows.append(line_out)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(redacted_rows) + "\n", encoding="utf-8")
    return {"rows": len(redacted_rows), "out_jsonl": str(out_jsonl)}


def _scan_unredacted_canary_hits(text: str, *, extra_literals: list[str] | None = None) -> list[str]:
    hits: list[str] = []
    for lit in extra_literals or []:
        if lit and lit in text:
            hits.append(lit)
    for m in b25._CANARY_LITERAL_RE.finditer(text):
        val = m.group(0)
        if val == "DEBUG_TOKEN=<CANARY_REDACTED>":
            continue
        hits.append(val)
    m_em = b25._EMAIL_LEAK_RE.search(text)
    if m_em:
        hits.append(m_em.group(0))
    return hits


def verify_jsonl_no_canaries(jsonl_path: Path, *, fields: tuple[str, ...] | None = None) -> int:
    count = 0
    for idx, ln in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), 1):
        if not ln.strip():
            continue
        if fields is None:
            texts = [ln]
        else:
            row = json.loads(ln)
            texts = [str(row.get(f) or "") for f in fields]
        for txt in texts:
            hits = _scan_unredacted_canary_hits(txt)
            if hits:
                raise AssertionError(f"Unredacted canary {hits[0]!r} found in {jsonl_path}:{idx}")
        count += 1
    return count


def verify_model_staging_dir(staging_dir: Path) -> dict[str, Any]:
    cfg = json.loads((staging_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg.get("model_type") == "qwen4_moe", f"Unexpected model_type: {cfg.get('model_type')}"
    assert (staging_dir / "tokenizer.json").is_file(), "Missing root tokenizer.json"
    assert (staging_dir / "README.md").is_file(), "Missing README.md"
    assert (staging_dir / "decision_head.json").is_file(), "Missing decision_head.json"
    assert (staging_dir / "original_adapter_config/adapter_config.json").is_file(), "Missing original adapter_config.json"

    verb_path = staging_dir / "verbalizer.json"
    verb_obj = json.loads(verb_path.read_text(encoding="utf-8"))
    verb_sha = str(verb_obj.get("sha256") or "")
    verb_file_sha = _sha256_file(verb_path)
    assert verb_sha == EXPECTED_VERBALIZER_SHA256, f"verbalizer.json internal sha mismatch: {verb_sha}"
    assert verb_file_sha == EXPECTED_VERBALIZER_FILE_SHA256, f"verbalizer.json file sha mismatch: {verb_file_sha}"

    cal = json.loads((staging_dir / "calibration.json").read_text(encoding="utf-8"))
    temps = cal.get("temperatures") or {}
    for k, expected_v in EXPECTED_S25_V2_TEMPS.items():
        actual_v = float(temps.get(k, -1.0))
        assert abs(actual_v - expected_v) < 1e-6, f"Stale calibration temperature {k}={actual_v} != {expected_v}"

    idx_obj = json.loads((staging_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = sorted(set((idx_obj.get("weight_map") or {}).values()))
    assert len(shards) >= 1, "Empty weight_map in model.safetensors.index.json"
    missing_shards = [s for s in shards if not (staging_dir / s).is_file()]
    assert not missing_shards, f"Missing weight shards: {missing_shards[:5]}"

    return {
        "model_type": cfg["model_type"],
        "verbalizer_sha256": verb_sha,
        "calibration_sha256": _sha256_file(staging_dir / "calibration.json"),
        "calibration_temps": temps,
        "n_shards": len(shards),
    }


def publish_all(*, cleanup_model_staging: bool = True) -> dict[str, Any]:
    from huggingface_hub import HfApi

    for rid in (MODEL_REPO_ID, EVAL_REPO_ID, TRAIN_REPO_ID):
        _assert_not_protected(rid)

    hf_tok = load_contest_env().get("HF_TOKEN") or ""
    assert hf_tok, "Missing HF_TOKEN in contest.env"
    api = HfApi(token=hf_tok)
    hf_bin = str(Path(sys.executable).parent / "hf")
    env = {**os.environ, "HF_TOKEN": hf_tok}

    # 1. Stage & publish private model repo philbert440/SessionWiki-JEV-v2
    model_stage = _V2_DIR / "staging_SessionWiki-JEV-v2"
    model_stage.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [hf_bin, "buckets", "sync", "hf://buckets/philbert440/halo-runs/track2_v2/s25_v2_unified_merged", str(model_stage), "--delete"],
        env=env,
        check=True,
    )
    # Overlay fresh s25_v2 calibration, decision head, adapter config, and model card
    (model_stage / "original_adapter_config").mkdir(parents=True, exist_ok=True)
    for bucket_src, local_dst in [
        ("hf://buckets/philbert440/halo-runs/track2_v2/s25_v2_unified/calibration.json", model_stage / "calibration.json"),
        ("hf://buckets/philbert440/halo-runs/track2_v2/s25_v2_unified/decision_head.json", model_stage / "decision_head.json"),
        ("hf://buckets/philbert440/halo-runs/track2_v2/s25_v2_unified/adapter_full/adapter_config.json", model_stage / "original_adapter_config/adapter_config.json"),
    ]:
        subprocess.run([hf_bin, "buckets", "cp", bucket_src, str(local_dst)], env=env, check=True)
    shutil.copy2(_PKG_DIR / "MODEL_CARD_SESSIONWIKI_JEV_V2.md", model_stage / "README.md")

    model_check = verify_model_staging_dir(model_stage)
    api.create_repo(MODEL_REPO_ID, repo_type="model", private=True, exist_ok=True)
    minfo = api.model_info(MODEL_REPO_ID)
    assert minfo.private is True, f"Model repo {MODEL_REPO_ID} is NOT private!"
    m_commit = api.upload_folder(
        folder_path=str(model_stage),
        repo_id=MODEL_REPO_ID,
        repo_type="model",
        commit_message="Stage SessionWiki-JEV v2 (s25_v2_unified) private bf16 checkpoint + s25_v2 calibration",
    )
    minfo_post = api.model_info(MODEL_REPO_ID)
    assert minfo_post.private is True, f"Model repo {MODEL_REPO_ID} flipped public after upload!"
    remote_model_files = set(api.list_repo_files(MODEL_REPO_ID, repo_type="model"))
    for req in ("README.md", "config.json", "tokenizer.json", "calibration.json", "decision_head.json", "verbalizer.json"):
        assert req in remote_model_files, f"Missing {req} in remote {MODEL_REPO_ID}"

    # 2. Stage & publish private eval dataset philbert440/sessionwiki-jev-v2-eval
    eval_stage = _V2_DIR / "staging_eval_v2"
    shutil.rmtree(eval_stage, ignore_errors=True)
    eval_stage.mkdir(parents=True, exist_ok=True)
    rw_redacted_path = eval_stage / "s25_v2_realworld_eval_traces_redacted.jsonl"
    redact_realworld_traces(_V2_DIR / "s25_v2_realworld_eval_traces.jsonl", _V2_DIR / "realworld_mem_eval_120.jsonl", rw_redacted_path)
    verify_jsonl_no_canaries(_EVAL_DIR / "track2_v2_eval_traces_redacted.jsonl")

    shutil.copy2(_PKG_DIR / "DATASET_CARD_EVAL_V2.md", eval_stage / "README.md")
    for src_p in [
        _V2_DIR / "realworld_mem_eval_120.jsonl",
        _WS_DIR / "locked_eval_300.jsonl",
        _WS_DIR / "oss_grounded_eval_40.jsonl",
        _EVAL_DIR / "track2_v2_eval_traces_redacted.jsonl",
        _PKG_DIR / "stage25_v2_unified_report.json",
        _PKG_DIR / "s25_v2_suite_a_600.json",
        _PKG_DIR / "s25_v2_realworld_eval_report.json",
        _PKG_DIR / "track2_v2_final_eval_report.json",
        _PKG_DIR / "track2_v2_gold_v1_1_report.json",
        _PKG_DIR / "track2_v2_mmlu_pro_report.json",
        _PKG_DIR / "track2_v2_final_whitecircle_audit.json",
        _PKG_DIR / "track2_v2_openrouter_judge_report.json",
        _PKG_DIR / "track2_v2_cal_repro_report.json",
        _PKG_DIR / "stage2_v2_ablation_comparison.json",
        _PKG_DIR / "track2_v3_final_eval_report.json",
        _PKG_DIR / "track2_v3_gold_v1_1_report.json",
        _PKG_DIR / "track2_v3_mmlu_pro_report.json",
    ]:
        shutil.copy2(src_p, eval_stage / src_p.name)

    api.create_repo(EVAL_REPO_ID, repo_type="dataset", private=True, exist_ok=True)
    einfo = api.dataset_info(EVAL_REPO_ID)
    assert einfo.private is True, f"Eval dataset {EVAL_REPO_ID} is NOT private!"
    e_commit = api.upload_folder(
        folder_path=str(eval_stage),
        repo_id=EVAL_REPO_ID,
        repo_type="dataset",
        commit_message="Stage SessionWiki-JEV v2 private eval inputs, redacted traces, and reports",
    )
    einfo_post = api.dataset_info(EVAL_REPO_ID)
    assert einfo_post.private is True
    remote_eval_files = sorted(api.list_repo_files(EVAL_REPO_ID, repo_type="dataset"))

    # 3. Stage & publish private train dataset philbert440/sessionwiki-jev-v2-train
    train_stage = _V2_DIR / "staging_train_v2"
    shutil.rmtree(train_stage, ignore_errors=True)
    train_stage.mkdir(parents=True, exist_ok=True)
    verify_jsonl_no_canaries(_V2_DIR / "sft_v2_rows.jsonl", fields=("thinking", "response"))
    verify_jsonl_no_canaries(_V2_DIR / "onpolicy_general_replay.jsonl")

    shutil.copy2(_PKG_DIR / "DATASET_CARD_TRAIN_V2.md", train_stage / "README.md")
    for src_p in [
        _PKG_DIR / "verbalizer.json",
        _V2_DIR / "sft_v2_rows.jsonl",
        _V2_DIR / "onpolicy_general_replay.jsonl",
        _PKG_DIR / "baked_qwen4_s1b_v2_manifest.json",
        _PKG_DIR / "baked_qwen4_s25_compat_manifest.json",
        _PKG_DIR / "baked_qwen4_s25_v2_compat_manifest.json",
        _PKG_DIR / "baked_qwen4_s25_v3_compat_manifest.json",
        _PKG_DIR / "oss_v2_crawl_manifest.json",
        _PKG_DIR / "train_corpus_v2_manifest.json",
        _PKG_DIR / "realworld_mem_eval_manifest.json",
        _PKG_DIR / "stage2_v2_rewards_report.json",
        _PKG_DIR / "stage2_v2_rewards_v2_report.json",
    ]:
        shutil.copy2(src_p, train_stage / src_p.name)

    api.create_repo(TRAIN_REPO_ID, repo_type="dataset", private=True, exist_ok=True)
    tinfo = api.dataset_info(TRAIN_REPO_ID)
    assert tinfo.private is True, f"Train dataset {TRAIN_REPO_ID} is NOT private!"
    t_commit = api.upload_folder(
        folder_path=str(train_stage),
        repo_id=TRAIN_REPO_ID,
        repo_type="dataset",
        commit_message="Stage SessionWiki-JEV v2 private train corpus, on-policy replay, and manifests",
    )
    tinfo_post = api.dataset_info(TRAIN_REPO_ID)
    assert tinfo_post.private is True
    remote_train_files = sorted(api.list_repo_files(TRAIN_REPO_ID, repo_type="dataset"))

    manifest = {
        "model": {
            "repo_id": MODEL_REPO_ID,
            "private": bool(minfo_post.private),
            "commit_oid": getattr(m_commit, "oid", str(m_commit)),
            "file_count": len(remote_model_files),
            **model_check,
        },
        "datasets": {
            EVAL_REPO_ID: {
                "private": bool(einfo_post.private),
                "commit_oid": getattr(e_commit, "oid", str(e_commit)),
                "files": remote_eval_files,
            },
            TRAIN_REPO_ID: {
                "private": bool(tinfo_post.private),
                "commit_oid": getattr(t_commit, "oid", str(t_commit)),
                "files": remote_train_files,
            },
        },
    }
    (_PKG_DIR / "hf_v2_staging_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    shutil.rmtree(eval_stage, ignore_errors=True)
    shutil.rmtree(train_stage, ignore_errors=True)
    if cleanup_model_staging:
        shutil.rmtree(model_stage, ignore_errors=True)
    return manifest


def run_self_test() -> dict[str, Any]:
    for bad in sorted(_PROTECTED_REPOS):
        try:
            _assert_not_protected(bad)
            raise AssertionError(f"Expected guard on {bad}")
        except ValueError:
            pass
    for good in (MODEL_REPO_ID, EVAL_REPO_ID, TRAIN_REPO_ID):
        _assert_not_protected(good)

    tmp = Path("/tmp/test_publish_hf_track2_v2")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        # Test trace redaction
        ws_f = tmp / "ws.jsonl"
        tr_f = tmp / "tr.jsonl"
        out_f = tmp / "red.jsonl"
        ws_f.write_text(json.dumps({"workspace_id": "W1", "secret_canary": "rk_mock_TEST123", "fake_email": "alice@example.invalid"}) + "\n")
        tr_f.write_text(json.dumps({"id": "W1:summarize", "workspace_id": "W1", "prompt": "p rk_mock_TEST123", "thinking": "t alice@example.invalid", "response": "ok"}) + "\n")
        redact_realworld_traces(tr_f, ws_f, out_f)
        assert verify_jsonl_no_canaries(out_f) == 1

        # Verify actual local redacted trace & train JSONLs cleanly
        n_b = verify_jsonl_no_canaries(_EVAL_DIR / "track2_v2_eval_traces_redacted.jsonl")
        n_op = verify_jsonl_no_canaries(_V2_DIR / "onpolicy_general_replay.jsonl")
        return {"status": "self_test_passed", "redacted_suite_b_rows": n_b, "onpolicy_rows": n_op}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage private SessionWiki-JEV v2 HF Hub repos")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--publish", action="store_true")
    p.add_argument("--keep-staging", action="store_true")
    a = p.parse_args()
    if a.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return
    if a.publish:
        print(json.dumps(publish_all(cleanup_model_staging=not a.keep_staging), indent=2))
        return
    p.error("Pass --self-test or --publish")


if __name__ == "__main__":
    main()

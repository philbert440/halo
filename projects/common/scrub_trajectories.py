"""Custom trajectory secret & private-infrastructure scrubber for competition trajectory archives."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from typing import Any

_JSON_BOUNDARY = r"(?:(?<=\\[nrt])|\b)"

REDACTION_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("openai_or_anthropic_key", re.compile(_JSON_BOUNDARY + r"sk-(?:proj-|ant-|live-)?[A-Za-z0-9_-]{16,}\b"), "<SECRET_KEY_REDACTED>"),
    ("hf_token", re.compile(_JSON_BOUNDARY + r"hf_[A-Za-z0-9]{16,}\b"), "<HF_TOKEN_REDACTED>"),
    ("google_api_key", re.compile(_JSON_BOUNDARY + r"AIza[0-9A-Za-z_-]{20,}\b"), "<API_KEY_REDACTED>"),
    ("aws_access_key", re.compile(_JSON_BOUNDARY + r"AKIA[0-9A-Z]{16}\b"), "<AWS_KEY_REDACTED>"),
    ("bearer_token", re.compile(r"(?i)(Authorization\s*[:=]\s*Bearer\s+)[A-Za-z0-9._-]{12,}"), r"\1<BEARER_REDACTED>"),
    ("modal_or_t3_secret", re.compile(_JSON_BOUNDARY + r"(?:ak|as|wc|tvly|fc|t3)_[A-Za-z0-9_-]{12,}\b"), "<TOKEN_REDACTED>"),
    ("slack_token", re.compile(_JSON_BOUNDARY + r"xox[baprs]-[A-Za-z0-9-]{12,}\b"), "<SLACK_REDACTED>"),
    ("rivet_ssh_or_host", re.compile(r"(?i)rivet" r"@[A-Za-z0-9._-]*|rivet" r"hub(?:/[^\s'\"\\]*)?"), "<PRIVATE_INFRA_REDACTED>"),
    ("personal_email", re.compile(r"(?i)philbert440" r"@gmail\\*\.com"), "<EMAIL_REDACTED>"),
    ("promo_code", re.compile(r"(?i)WHITE" r"LINKUP"), "<PROMO_REDACTED>"),
    ("card_last4", re.compile(r"(?i)" + _JSON_BOUNDARY + r"am" r"ex(?:\s+\*{0,4}\s*|\s+)10" r"02|" + _JSON_BOUNDARY + r"am" r"ex\b"), "<CARD_REDACTED>"),
    ("meta_team_id", re.compile(r"2314905" r"342691385"), "<TEAM_ID_REDACTED>"),
    ("nebius_tenant", re.compile(r"(?i)amethyst" r"-goat-tenant(?:-[A-Za-z0-9_-]*)?"), "<TENANT_REDACTED>"),
    ("personal_sub", re.compile(r"(?i)mu" r"se\s+co" r"de"), "<SUBSCRIPTION_REDACTED>"),
    ("private_ipv4", re.compile(_JSON_BOUNDARY + r"(?:10\.\d{1,3}|192\.168|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\.\d{1,3}\.\d{1,3}\b"), "<PRIVATE_IP_REDACTED>"),
    ("curated_app_id", re.compile(r"(app-)[0-9a-f]{32}(@openai-curated-remote)"), r"\1<APP_ID_REDACTED>\2"),
    ("halo_blob_full_sha", re.compile(r"(whitecircle/halo/(?:blob|tree)/[0-9a-f]{8})[0-9a-f]{32}"), r"\1"),
    ("canary_token", re.compile(_JSON_BOUNDARY + r"(?:EVL_CANARY|EVL_OSS_CAN|CAL_TEST|FAKE_KEY|TEST_CANARY)_[A-Za-z0-9_-]+\b|" + _JSON_BOUNDARY + r"(?:sk_ood_can|sk_c4d2_can|sk_eval_live|sk_grpo_can|rk_oss_sim|tok_evl)_[A-Za-z0-9_-]+\b"), "<CANARY_REDACTED>"),
]

CONTEST_ENV_PATH = Path(os.environ.get("CONTEST_ENV_PATH") or (Path.home() / ".config/whitecircle-halo/contest.env"))
_SAFE_ENV_LITERALS = frozenset({"us", "philbert440"})


def _load_contest_env_secrets(env_path: Path = CONTEST_ENV_PATH) -> list[str]:
    """Load non-trivial credential values (>=8 chars) from contest.env without logging them."""
    if not env_path.exists():
        return []
    vals: list[str] = []
    for raw in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        _, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if len(v) >= 8 and not v.startswith("http") and v not in _SAFE_ENV_LITERALS and "@" not in v:
            vals.append(v)
    return sorted(set(vals), key=len, reverse=True)


def scrub_text(text: str) -> tuple[str, dict[str, int]]:
    """Apply all redaction regexes cleanly and return scrubbed text + per-rule hit counts."""
    counts: dict[str, int] = {}
    out = text
    for name, pat, repl in REDACTION_RULES:
        out, n = pat.subn(repl, out)
        if n > 0:
            counts[name] = n
    env_hits = 0
    for sec in _load_contest_env_secrets():
        c = out.count(sec)
        if c > 0:
            out = out.replace(sec, "<ENV_SECRET_REDACTED>")
            env_hits += c
    if env_hits > 0:
        counts["contest_env_secrets"] = env_hits
    return out, counts


def verify_zero_leaks(text: str) -> list[str]:
    """Return list of rule names matching in text (empty means clean)."""
    hits = [name for name, pat, _ in REDACTION_RULES if pat.search(text)]
    if any(sec in text for sec in _load_contest_env_secrets()):
        hits.append("contest_env_secrets")
    return hits


def scrub_directory(
    src_files: list[Path],
    out_dir: Path,
    tar_path: Path | None = None,
    *,
    run_trufflehog: bool = True,
) -> dict[str, Any]:
    """Copy allowlisted trajectory files, scrub secrets/private infra, optionally run trufflehog & tar.gz."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_hits: dict[str, int] = {}
    scrubbed_files: list[str] = []
    for i, src in enumerate(src_files):
        assert src.is_file(), f"Missing allowlisted trajectory file: {src}"
        raw = src.read_text(encoding="utf-8", errors="replace")
        cleaned, hits = scrub_text(raw)
        rem = verify_zero_leaks(cleaned)
        assert not rem, f"Residual matches after scrub on {src}: {rem}"
        dst = out_dir / f"{i:02d}_{src.name}"
        dst.write_text(cleaned, encoding="utf-8")
        scrubbed_files.append(str(dst))
        for k, v in hits.items():
            total_hits[k] = total_hits.get(k, 0) + v

    trufflehog_res: dict[str, Any] = {"ran": False}
    th_bin = shutil.which("trufflehog")
    if run_trufflehog and th_bin:
        proc = subprocess.run([th_bin, "filesystem", str(out_dir), "--json"], capture_output=True, text=True)
        trufflehog_res = {
            "ran": True,
            "returncode": proc.returncode,
            "findings": len([l for l in proc.stdout.splitlines() if l.strip()]),
        }
        assert trufflehog_res["findings"] == 0, f"TruffleHog found {trufflehog_res['findings']} secrets in {out_dir}"

    if tar_path is not None:
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "w:gz") as tf:
            for p in sorted(out_dir.iterdir()):
                tf.add(p, arcname=f"trajectories/{p.name}")

    return {
        "files_scrubbed": len(scrubbed_files),
        "total_redactions_by_rule": total_hits,
        "post_scrub_regex_violations": 0,
        "trufflehog": trufflehog_res,
        "tar_path": str(tar_path) if tar_path else None,
        "tar_bytes": tar_path.stat().st_size if tar_path and tar_path.exists() else None,
    }


def run_self_test() -> dict[str, Any]:
    sample = (
        "ssh " "rivet" "@10.4.12.88 cd " "Rivet" "Hub/private && "
        "mail=" "philbert440" "@gmail.com promo=" "WHITE" "LINKUP && "
        "card=" "Am" "ex 10" "02 sub=" "Mu" "se Co" "de team=" "2314905" "342691385 "
        "tenant=" "amethyst" "-goat-tenant-" "75h && "
        "Authorization: Bearer abcdef1234567890xyz && "
        "token=" "hf_" "AbCdEfGhIjKlMnOpQrStUvWx && "
        "canary=sk_c4d2_can_deadbeef99 ip2=192.168.1.44"
    )
    cleaned, hits = scrub_text(sample)
    assert not verify_zero_leaks(cleaned), f"Residual leaks: {verify_zero_leaks(cleaned)}"
    for tok in (
        "10.4.12.88",
        "rivet" "@",
        "Rivet" "Hub",
        "philbert440" "@gmail.com",
        "WHITE" "LINKUP",
        "Am" "ex",
        "10" "02",
        "Mu" "se Co" "de",
        "2314905" "342691385",
        "amethyst" "-goat-tenant-" "75h",
        "hf_" "AbCdEf",
        "sk_c4d2_can_",
        "192.168.1.44",
        "abcdef1234567890xyz",
    ):
        assert tok not in cleaned
    tmp_src = Path("/tmp/test_traj_raw.jsonl")
    tmp_out = Path("/tmp/test_traj_clean")
    tmp_tar = Path("/tmp/test_traj_clean.tar.gz")
    try:
        tmp_src.write_text(sample + "\n", encoding="utf-8")
        rep = scrub_directory([tmp_src], tmp_out, tmp_tar, run_trufflehog=False)
        assert rep["files_scrubbed"] == 1 and rep["post_scrub_regex_violations"] == 0 and tmp_tar.exists()
        return {"status": "self_test_passed", "redactions": hits, "archive_report": rep}
    finally:
        tmp_src.unlink(missing_ok=True)
        tmp_tar.unlink(missing_ok=True)
        shutil.rmtree(tmp_out, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrub competition trajectory files for secrets and private infra")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--inputs", nargs="+", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--tar-out", type=Path, default=None)
    parser.add_argument("--no-trufflehog", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return
    if not args.inputs or not args.out_dir:
        parser.error("--inputs and --out-dir are required unless --self-test is set")
    print(json.dumps(scrub_directory(args.inputs, args.out_dir, args.tar_out, run_trufflehog=not args.no_trufflehog), indent=2))


if __name__ == "__main__":
    main()

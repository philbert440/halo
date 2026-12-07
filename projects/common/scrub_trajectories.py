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
_EMAIL_RE = re.compile(r"(?:(?<=\\[nrt])|(?<![A-Za-z0-9._%+\\-]))([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")

ALLOWED_EMAILS: frozenset[str] = frozenset({
    "halo@whitecircle.ai",
    "legal@whitecircle.com",
    "sergey@whitecircle.com",
    "noreply@anthropic.com",
    "support@modal.com",
    "git@github.com",
    "n@contextlib.contextmanager",
    "n@app.function",
    "n@app.local",
})
ALLOWED_EMAIL_DOMAINS: frozenset[str] = frozenset({
    "example.invalid",
    "example.com",
    "whitecircle.com",
    "whitecircle.ai",
})

INFRA_RECORD_TYPES: frozenset[str] = frozenset({
    "attachment",
    "api-request-shape",
    "api-request-blob",
    "world_state",
    "tools-used",
    "data-flow-records",
    "session_meta",
    "session-owner",
})

INFRA_DROP_LINE_RE = re.compile(
    r"(?i)(?:"
    r"1password|onepassword|"
    r"\bop\s+(?:item|vault|signin|whoami|get)\b|"
    r"op-signin|op-rivet|"
    r"\.secrets(?:/|\\|\"|'|\b)|"
    r"master\s+password|vault\s+item|"
    r"memory_(?:search|browse|get_full|team|stats|tags)\b|"
    r"\b(?:openwrt|adapify|proxmox|pve\d+|ct114)\b|"
    r"hivaze"
    r")"
)

REDACTION_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("openai_or_anthropic_key", re.compile(_JSON_BOUNDARY + r"sk-(?:proj-|ant-|live-)?[A-Za-z0-9_-]{16,}\b"), "<SECRET_KEY_REDACTED>"),
    ("github_token", re.compile(_JSON_BOUNDARY + r"(?:ghp_|gho_|github_pat_)[A-Za-z0-9_]{16,}\b"), "<GITHUB_TOKEN_REDACTED>"),
    ("hf_token", re.compile(_JSON_BOUNDARY + r"hf_[A-Za-z0-9]{16,}\b"), "<HF_TOKEN_REDACTED>"),
    ("google_api_key", re.compile(_JSON_BOUNDARY + r"AIza[0-9A-Za-z_-]{20,}\b"), "<API_KEY_REDACTED>"),
    ("aws_access_key", re.compile(_JSON_BOUNDARY + r"AKIA[0-9A-Z]{16}\b"), "<AWS_KEY_REDACTED>"),
    ("bearer_token", re.compile(r"(?i)(Authorization\s*[:=]\s*Bearer\s+)[A-Za-z0-9._-]{12,}"), r"\1<BEARER_REDACTED>"),
    ("modal_or_t3_secret", re.compile(_JSON_BOUNDARY + r"(?:ak|as|wc|tvly|fc|t3)[-_][A-Za-z0-9_-]{12,}\b"), "<TOKEN_REDACTED>"),
    ("slack_token", re.compile(_JSON_BOUNDARY + r"xox[baprs]-[A-Za-z0-9-]{12,}\b"), "<SLACK_REDACTED>"),
    ("rivet_ssh_or_host", re.compile(r"(?i)rivet" r"@[A-Za-z0-9._-]*|rivet" r"hub(?:/[^\s'\"\\]*)?|mcp__rivetos__[A-Za-z0-9_]+"), "<PRIVATE_INFRA_REDACTED>"),
    ("private_hostname", re.compile(r"(?i)(?:phildesk|rivet-gemini|rivet-local)|\b(?:gerty|proxmox|pve\d+|ct114|openwrt|adapify)\b"), "<PRIVATE_HOST_REDACTED>"),
    ("local_home_path", re.compile(r"(?:/home/(?:phil|rivet)|/Users/[A-Za-z0-9._-]+)(?=/|[^A-Za-z0-9._-]|$)"), "<HOME_DIR_REDACTED>"),
    ("secret_tool_ref", re.compile(r"(?i)~/?\.op-signin\.sh|op-rivet|1password|onepassword|~/?\.secrets(?:/[A-Za-z0-9._-]+)*|/\.secrets(?:/[A-Za-z0-9._-]+)*"), "<PRIVATE_SECRET_TOOL_REDACTED>"),
    ("personal_email", re.compile(r"(?i)philbert440" r"@gmail(?:\.com)?|rivetphilbot(?:@gmail(?:\.com)?)?"), "<EMAIL_REDACTED>"),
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


def _is_email_allowed(addr: str) -> bool:
    low = addr.lower()
    if low in ALLOWED_EMAILS:
        return True
    _, _, dom = low.partition("@")
    return dom in ALLOWED_EMAIL_DOMAINS


def _scrub_emails(text: str) -> tuple[str, int]:
    hits = 0

    def _repl(m: re.Match[str]) -> str:
        nonlocal hits
        addr = m.group(1)
        if _is_email_allowed(addr):
            return addr
        hits += 1
        return "<EMAIL_REDACTED>"

    return _EMAIL_RE.sub(_repl, text), hits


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


def scrub_text(text: str, *, extra_secrets: list[str] | None = None) -> tuple[str, dict[str, int]]:
    """Apply all redaction regexes, email allowlist, and env secrets cleanly."""
    counts: dict[str, int] = {}
    out = text
    for name, pat, repl in REDACTION_RULES:
        out, n = pat.subn(repl, out)
        if n > 0:
            counts[name] = n
    out, email_hits = _scrub_emails(out)
    if email_hits > 0:
        counts["non_allowlisted_email"] = email_hits
    env_hits = 0
    secrets = list(_load_contest_env_secrets()) + list(extra_secrets or [])
    for sec in sorted(set(secrets), key=len, reverse=True):
        c = out.count(sec)
        if c > 0:
            out = out.replace(sec, "<ENV_SECRET_REDACTED>")
            env_hits += c
    if env_hits > 0:
        counts["contest_env_secrets"] = env_hits
    return out, counts


def verify_zero_leaks(text: str, *, extra_secrets: list[str] | None = None) -> list[str]:
    """Return list of rule names matching in text (empty means clean)."""
    hits = [name for name, pat, _ in REDACTION_RULES if pat.search(text)]
    disallowed_emails = [m.group(1) for m in _EMAIL_RE.finditer(text) if not _is_email_allowed(m.group(1))]
    if disallowed_emails:
        hits.append("non_allowlisted_email")
    secrets = list(_load_contest_env_secrets()) + list(extra_secrets or [])
    if any(sec in text for sec in secrets):
        hits.append("contest_env_secrets")
    return hits


def _should_drop_record(raw_line: str) -> bool:
    if INFRA_DROP_LINE_RE.search(raw_line):
        return True
    try:
        obj = json.loads(raw_line)
    except Exception:
        return False
    if isinstance(obj, dict) and str(obj.get("type") or "") in INFRA_RECORD_TYPES:
        return True
    return False


def _filter_jsonl_records(raw_text: str) -> tuple[str, int, int]:
    """Drop infra/1Password/memory/harness-dump JSONL records and return filtered text, kept, dropped."""
    kept: list[str] = []
    dropped = 0
    for line in raw_text.splitlines():
        if not line.strip():
            continue
        if _should_drop_record(line):
            dropped += 1
            continue
        kept.append(line)
    return ("\n".join(kept) + ("\n" if kept else "")), len(kept), dropped


def _parse_trufflehog_output(raw_stdout: str) -> tuple[int, int, int]:
    rows = [json.loads(l) for l in raw_stdout.splitlines() if l.strip()]
    verified = sum(1 for r in rows if bool(r.get("Verified")))
    unverified = len(rows) - verified
    return len(rows), verified, unverified


def scrub_directory(
    src_files: list[Path],
    out_dir: Path,
    tar_path: Path | None = None,
    *,
    run_trufflehog: bool = True,
    drop_infra_records: bool = True,
    docker_trufflehog: bool = False,
    trufflehog_json_in: Path | None = None,
    extra_secrets_files: list[Path] | None = None,
    preserve_names: bool = False,
) -> dict[str, Any]:
    """Copy trajectory files, optionally filter infra records, scrub secrets/infra, run trufflehog & tar.gz."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    extra_secrets: list[str] = []
    for sp in extra_secrets_files or []:
        extra_secrets.extend(_load_contest_env_secrets(sp))

    total_hits: dict[str, int] = {}
    records_kept_by_file: dict[str, int] = {}
    records_dropped_by_file: dict[str, int] = {}
    scrubbed_files: list[str] = []
    for i, src in enumerate(src_files):
        assert src.is_file(), f"Missing allowlisted trajectory file: {src}"
        raw = src.read_text(encoding="utf-8", errors="replace")
        if drop_infra_records and src.suffix == ".jsonl":
            filtered, kept_n, dropped_n = _filter_jsonl_records(raw)
        else:
            filtered = raw
            kept_n = len([l for l in raw.splitlines() if l.strip()])
            dropped_n = 0
        cleaned, hits = scrub_text(filtered, extra_secrets=extra_secrets)
        rem = verify_zero_leaks(cleaned, extra_secrets=extra_secrets)
        assert not rem, f"Residual matches after scrub on {src}: {rem}"
        dst_name = src.name if preserve_names else f"{i:02d}_{src.name}"
        dst = out_dir / dst_name
        dst.write_text(cleaned, encoding="utf-8")
        scrubbed_files.append(str(dst))
        records_kept_by_file[dst_name] = kept_n
        records_dropped_by_file[dst_name] = dropped_n
        for k, v in hits.items():
            total_hits[k] = total_hits.get(k, 0) + v

    trufflehog_res: dict[str, Any] = {"ran": False}
    th_bin = shutil.which("trufflehog")
    if trufflehog_json_in is not None and trufflehog_json_in.is_file():
        findings, ver, unver = _parse_trufflehog_output(trufflehog_json_in.read_text(encoding="utf-8", errors="replace"))
        trufflehog_res = {
            "ran": True,
            "tool": "docker_trufflesecurity_trufflehog",
            "image": "trufflesecurity/trufflehog:latest",
            "verified_secrets": ver,
            "unverified_secrets": unver,
            "findings": findings,
        }
        assert findings == 0, f"TruffleHog found {findings} secrets in {trufflehog_json_in}"
    elif run_trufflehog and docker_trufflehog and shutil.which("docker"):
        proc = subprocess.run(
            ["docker", "run", "--rm", "-v", f"{out_dir.resolve()}:/pwd:ro", "trufflesecurity/trufflehog:latest", "filesystem", "/pwd", "--json"],
            capture_output=True,
            text=True,
        )
        findings, ver, unver = _parse_trufflehog_output(proc.stdout)
        trufflehog_res = {
            "ran": True,
            "tool": "docker_trufflesecurity_trufflehog",
            "image": "trufflesecurity/trufflehog:latest",
            "returncode": proc.returncode,
            "verified_secrets": ver,
            "unverified_secrets": unver,
            "findings": findings,
        }
        assert findings == 0, f"TruffleHog found {findings} secrets in {out_dir}"
    elif run_trufflehog and th_bin:
        proc = subprocess.run([th_bin, "filesystem", str(out_dir), "--json"], capture_output=True, text=True)
        findings, ver, unver = _parse_trufflehog_output(proc.stdout)
        trufflehog_res = {
            "ran": True,
            "tool": th_bin,
            "returncode": proc.returncode,
            "verified_secrets": ver,
            "unverified_secrets": unver,
            "findings": findings,
        }
        assert findings == 0, f"TruffleHog found {findings} secrets in {out_dir}"

    if tar_path is not None:
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "w:gz") as tf:
            for p in sorted(out_dir.iterdir()):
                tf.add(p, arcname=f"trajectories/{p.name}")

    return {
        "files_scrubbed": len(scrubbed_files),
        "drop_infra_records": drop_infra_records,
        "records_kept_by_file": records_kept_by_file,
        "records_dropped_infra_by_file": records_dropped_by_file,
        "total_redactions_by_rule": total_hits,
        "post_scrub_regex_violations": 0,
        "trufflehog": trufflehog_res,
        "tar_path": str(tar_path) if tar_path else None,
        "tar_bytes": tar_path.stat().st_size if tar_path and tar_path.exists() else None,
    }


def run_self_test() -> dict[str, Any]:
    sample = (
        "ssh " "rivet" "@10.4.12.88 cd " "Rivet" "Hub/private && "
        "host=phildesk host2=rivet-gemini host3=gerty path=/home/phil/work path2=/home/rivet/a && "
        "mail=" "philbert440" "@gmail.com mail2=rivetphilbot@gmail.com mail3=other@person.org ok=legal@whitecircle.com && "
        "promo=" "WHITE" "LINKUP && "
        "card=" "Am" "ex 10" "02 sub=" "Mu" "se Co" "de team=" "2314905" "342691385 "
        "tenant=" "amethyst" "-goat-tenant-" "75h && "
        "Authorization: Bearer abcdef1234567890xyz && "
        "token=" "hf_" "AbCdEfGhIjKlMnOpQrStUvWx && "
        "tvly_dash=" "tvly-" "devAbCdEfGhIjKlMn && fc_dash=" "fc-" "1234567890abcdef && ak_dash=" "ak-" "1234567890abcdef && "
        "canary=sk_c4d2_can_deadbeef99 ip2=192.168.1.44"
    )
    cleaned, hits = scrub_text(sample)
    assert not verify_zero_leaks(cleaned), f"Residual leaks: {verify_zero_leaks(cleaned)}"
    assert "pve1" not in scrub_text("node=pve1 ct114")[0]
    for tok in (
        "10.4.12.88",
        "rivet" "@",
        "Rivet" "Hub",
        "phildesk",
        "rivet-gemini",
        "gerty",
        "/home/phil",
        "/home/rivet",
        "philbert440" "@gmail.com",
        "rivetphilbot@gmail.com",
        "other@person.org",
        "WHITE" "LINKUP",
        "Am" "ex",
        "10" "02",
        "Mu" "se Co" "de",
        "2314905" "342691385",
        "amethyst" "-goat-tenant-" "75h",
        "hf_" "AbCdEf",
        "tvly-" "devAbCd",
        "fc-" "123456",
        "ak-" "123456",
        "sk_c4d2_can_",
        "192.168.1.44",
        "abcdef1234567890xyz",
    ):
        assert tok not in cleaned, f"Token survived: {tok}"
    assert "legal@whitecircle.com" in cleaned

    tmp_src = Path("/tmp/test_traj_raw.jsonl")
    tmp_out = Path("/tmp/test_traj_clean")
    tmp_tar = Path("/tmp/test_traj_clean.tar.gz")
    try:
        rows = [
            json.dumps({"type": "USER_INPUT", "content": sample}),
            json.dumps({"type": "api-request-blob", "content": "huge system prompt dump"}),
            json.dumps({"type": "session_meta", "payload": {"creator_user_id": "user-123"}}),
            json.dumps({"type": "GENERIC", "content": "1password item list and memory_search result"}),
        ]
        tmp_src.write_text("\n".join(rows) + "\n", encoding="utf-8")
        rep = scrub_directory([tmp_src], tmp_out, tmp_tar, run_trufflehog=False, drop_infra_records=True)
        assert rep["files_scrubbed"] == 1 and rep["post_scrub_regex_violations"] == 0 and tmp_tar.exists()
        assert rep["records_kept_by_file"]["00_test_traj_raw.jsonl"] == 1
        assert rep["records_dropped_infra_by_file"]["00_test_traj_raw.jsonl"] == 3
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
    parser.add_argument("--docker-trufflehog", action="store_true")
    parser.add_argument("--trufflehog-json-in", type=Path, default=None)
    parser.add_argument("--keep-infra-records", action="store_true")
    parser.add_argument("--preserve-names", action="store_true")
    parser.add_argument("--extra-secrets-file", action="append", type=Path, default=[])
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return
    if not args.inputs or not args.out_dir:
        parser.error("--inputs and --out-dir are required unless --self-test is set")
    print(
        json.dumps(
            scrub_directory(
                args.inputs,
                args.out_dir,
                args.tar_out,
                run_trufflehog=not args.no_trufflehog,
                drop_infra_records=not args.keep_infra_records,
                docker_trufflehog=args.docker_trufflehog,
                trufflehog_json_in=args.trufflehog_json_in,
                extra_secrets_files=args.extra_secrets_file,
                preserve_names=args.preserve_names,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

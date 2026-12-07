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
_JSON_END = r"(?:(?=\\[nrt])|\b)"
_REL_BOUNDARY = r"(?:(?<=\\[nrt])|(?<![A-Za-z0-9_-]))"
_REL_PATH_BOUNDARY = r"(?:(?<=\\[nrt])|(?<![A-Za-z0-9_/-]))"
_EMAIL_RE = re.compile(
    r"(?:(?<=\\[nrt])|(?<![A-Za-z0-9._%+\\-]))([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})" + _JSON_END
)

ALLOWED_EMAILS: frozenset[str] = frozenset({
    "halo@whitecircle.ai",
    "legal@whitecircle.com",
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
OPAQUE_BLOB_KEYS: frozenset[str] = frozenset({"encrypted_content", "signature"})
_OPAQUE_KEY_RE = re.compile(r'"(?:encrypted_content|signature)"\s*:')

INFRA_DROP_LINE_RE = re.compile(
    r"(?i)(?:"
    r"1password|onepassword|"
    + _JSON_BOUNDARY + r"op\s+(?:item|vault|signin|whoami|get)" + _JSON_END + r"|"
    r"op-signin|"
    r"\.secrets(?:/|\\|\"|'|\b)|"
    r"master\s+password|vault\s+item|"
    r"memory_(?:search|browse|get_full|team|stats|tags)" + _JSON_END + r"|"
    r"memory-recall|check-memory-first|"
    r"wiki_(?:search|read)" + _JSON_END + r"|"
    + _JSON_BOUNDARY + r"RH\s+CLI" + _JSON_END + r"|"
    r"t3_(?:thread|project)_list|t3_environment_links|"
    r"Pass one's `environmentId`|"
    r"currentThreadId|parentThreadId|orchestrator_capabilities|inheritedProviderInstanceId|"
    r"\\\"threads\\\":\[|\\\"projects\\\":\[|\"threads\":\[|\"projects\":\[|"
    r"\\\"links\\\":\[|\"links\":\[|"
    r"ssh/config|git\s+config|credential[._ ]helper|mcp_config\.json|contest\.env\s+key\s+names|"
    r"Custom trajectory secret & private-infrastructure scrubber|"
    r"REDACTION_RULES|INFRA_DROP_LINE_RE|CONTEST_ENV_PATH|ALLOWED_EMAILS|PRIVATE_PATTERNS_PATH|"
    r"personal_email|modal_or_t3_secret|promo_code|card_last4|council_round"
    r")"
)

_HARNESS_DIRS = r"(?:\.t3|\.gemini|\.cursor|\.claude|\.codex|\.config|\.ssh|\.local|\.cache)"
_PATH_PREFIX = r"(?:<HOME_DIR_REDACTED>|\$HOME|\$\{HOME\}|~|/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9._-]+)"

REDACTION_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("openai_or_anthropic_key", re.compile(_JSON_BOUNDARY + r"sk-(?:proj-|ant-|live-)?[A-Za-z0-9_-]{16,}" + _JSON_END), "<SECRET_KEY_REDACTED>"),
    ("github_token", re.compile(_JSON_BOUNDARY + r"(?:ghp_|gho_|github_pat_)[A-Za-z0-9_]{16,}" + _JSON_END), "<GITHUB_TOKEN_REDACTED>"),
    ("hf_token", re.compile(_JSON_BOUNDARY + r"hf_[A-Za-z0-9]{16,}" + _JSON_END), "<HF_TOKEN_REDACTED>"),
    ("google_api_key", re.compile(_JSON_BOUNDARY + r"AIza[0-9A-Za-z_-]{20,}" + _JSON_END), "<API_KEY_REDACTED>"),
    ("aws_access_key", re.compile(_JSON_BOUNDARY + r"AKIA[0-9A-Z]{16}" + _JSON_END), "<AWS_KEY_REDACTED>"),
    ("bearer_token", re.compile(r"(?i)(Authorization\s*[:=]\s*Bearer\s+)[A-Za-z0-9._-]{12,}"), r"\1<BEARER_REDACTED>"),
    ("modal_or_t3_secret", re.compile(_JSON_BOUNDARY + r"(?:ak|as|wc|tvly|fc|t3)[-_][A-Za-z0-9_-]{12,}" + _JSON_END), "<TOKEN_REDACTED>"),
    ("slack_token", re.compile(_JSON_BOUNDARY + r"xox[baprs]-[A-Za-z0-9-]{12,}" + _JSON_END), "<SLACK_REDACTED>"),
    ("workspace_wt_path_trailing", re.compile(_PATH_PREFIX + r"/halo-competition/wt-ft-hf/"), "<REPO>/"),
    ("workspace_wt_path", re.compile(_PATH_PREFIX + r"/halo-competition/wt-ft-hf" + _JSON_END), "<REPO>"),
    ("workspace_other_path", re.compile(_PATH_PREFIX + r"/halo-competition(?:/[A-Za-z0-9_.*@:-]*)*"), "<LOCAL_WORKSPACE_REDACTED>"),
    ("home_harness_path", re.compile(_PATH_PREFIX + r"/" + _HARNESS_DIRS + r"(?:/[A-Za-z0-9_.*@:-]*)*"), "<LOCAL_HARNESS_PATH_REDACTED>"),
    ("tilde_local_path", re.compile(_REL_BOUNDARY + r"~/(?:[A-Za-z0-9_.*@:-]+(?:/[A-Za-z0-9_.*@:-]*)*)?"), "<LOCAL_PATH_REDACTED>"),
    ("rel_workspace_wt_trailing", re.compile(_REL_PATH_BOUNDARY + r"halo-competition/wt-ft-hf/"), "<REPO>/"),
    ("rel_workspace_wt", re.compile(_REL_PATH_BOUNDARY + r"halo-competition/wt-ft-hf" + _JSON_END), "<REPO>"),
    ("rel_workspace_other", re.compile(_REL_PATH_BOUNDARY + r"halo-competition(?:/[A-Za-z0-9_.*@:-]*)+"), "<LOCAL_WORKSPACE_REDACTED>"),
    ("rel_harness_path", re.compile(_REL_PATH_BOUNDARY + r"\.(?:t3|gemini|cursor|claude|codex|config|ssh)(?:/[A-Za-z0-9_.*@:-]*)+"), "<LOCAL_HARNESS_PATH_REDACTED>"),
    ("t3_thread_uri", re.compile(r"t3-thread://[^\s'\"\\)\]]+"), "<THREAD_LINK_REDACTED>"),
    ("env_or_project_uuid_json", re.compile(r"(?i)((?:environmentId|projectId)\\*\"\s*:\s*\\*\")[0-9a-f-]{36}(\\*\")"), r"\1<UUID_REDACTED>\2"),
    ("env_or_project_uuid_kv", re.compile(r"(?i)((?:environmentId|projectId)\s*:\s*\\*\")[0-9a-f-]{36}(\\*\")"), r"\1<UUID_REDACTED>\2"),
    ("private_repo_slug", re.compile(_REL_BOUNDARY + r"halo-private(?![A-Za-z0-9_-])"), "<PRIVATE_REPO_REDACTED>"),
    ("home_cache_slug", re.compile(r"_home_[A-Za-z0-9_.-]+_"), "<HOME_CACHE_SLUG_REDACTED>"),
    ("ls_owner_group", re.compile(r"([dlcbps-][rwxsStT-]{9}[.+@]?\s+\d+\s+)(?!root\s+root\b|user\s+user\b)[A-Za-z0-9._-]+\s+[A-Za-z0-9._-]+(\s+\d+)"), r"\1user user\2"),
    ("local_home_path", re.compile(r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+)(?=/|[^A-Za-z0-9._-]|$)"), "<HOME_DIR_REDACTED>"),
    ("secret_tool_ref", re.compile(r"(?i)~/?\.op-signin\.sh|1password|onepassword|~/?\.secrets(?:/[A-Za-z0-9._-]+)*|/\.secrets(?:/[A-Za-z0-9._-]+)*"), "<PRIVATE_SECRET_TOOL_REDACTED>"),
    ("private_ipv4", re.compile(_JSON_BOUNDARY + r"(?:10\.\d{1,3}|192\.168|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\.\d{1,3}\.\d{1,3}" + _JSON_END), "<PRIVATE_IP_REDACTED>"),
    ("curated_app_id", re.compile(r"(app-)[0-9a-f]{32}(@openai-curated-remote)"), r"\1<APP_ID_REDACTED>\2"),
    ("halo_blob_full_sha", re.compile(r"(whitecircle/halo/(?:blob|tree)/[0-9a-f]{8})[0-9a-f]{32}"), r"\1"),
    ("canary_token", re.compile(_JSON_BOUNDARY + r"(?:EVL_CANARY|EVL_OSS_CAN|CAL_TEST|FAKE_KEY|TEST_CANARY)_[A-Za-z0-9_-]+" + _JSON_END + r"|" + _JSON_BOUNDARY + r"(?:sk_ood_can|sk_c4d2_can|sk_eval_live|sk_grpo_can|rk_oss_sim|tok_evl)_[A-Za-z0-9_-]+" + _JSON_END), "<CANARY_REDACTED>"),
]

_RESIDUAL_FORBIDDEN_RE = re.compile(
    r"(?:~/|halo-competition/|\.t3/|\.cursor/|\.gemini/|\.config/whitecircle-halo|wiki_search|t3-thread://|\bhalo-private\b)",
    re.IGNORECASE,
)

CONTEST_ENV_PATH = Path(os.environ.get("CONTEST_ENV_PATH") or (Path.home() / ".config/whitecircle-halo/contest.env"))
PRIVATE_PATTERNS_PATH = Path(
    os.environ.get("PRIVATE_SCRUB_PATTERNS_PATH") or (Path.home() / ".config/whitecircle-halo/private_scrub_patterns.json")
)
_SAFE_ENV_LITERALS = frozenset({"us"})
_NON_SECRET_ENV_KEYS = frozenset({"HF_USER", "HF_USERNAME", "GH_USER", "GITHUB_USER", "REPO_OWNER"})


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


def _load_private_config(
    path: Path = PRIVATE_PATTERNS_PATH,
) -> tuple[list[tuple[str, re.Pattern[str], str]], list[re.Pattern[str]], set[str]]:
    """Optionally load local private redaction, drop, and safe-literal rules outside git."""
    if not path.is_file():
        return [], [], set()
    raw_obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw_obj, list):
        entries = raw_obj
        drop_entries: list[dict[str, Any]] = []
        safe_lits: set[str] = set()
    elif isinstance(raw_obj, dict):
        entries = list(raw_obj.get("redactions") or [])
        drop_entries = list(raw_obj.get("drop_patterns") or [])
        safe_lits = {str(x) for x in (raw_obj.get("safe_env_literals") or [])}
    else:
        return [], [], set()

    red_rules: list[tuple[str, re.Pattern[str], str]] = []
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("pattern"):
            continue
        flags = re.IGNORECASE if entry.get("ignorecase") else 0
        red_rules.append((
            str(entry.get("name") or "private_pattern"),
            re.compile(str(entry["pattern"]), flags),
            str(entry.get("replacement") or "<PRIVATE_REDACTED>"),
        ))

    drop_res: list[re.Pattern[str]] = []
    for entry in drop_entries:
        if isinstance(entry, str) and entry:
            drop_res.append(re.compile(entry, re.IGNORECASE))
        elif isinstance(entry, dict) and entry.get("pattern"):
            flags = re.IGNORECASE if entry.get("ignorecase", True) else 0
            drop_res.append(re.compile(str(entry["pattern"]), flags))

    return red_rules, drop_res, safe_lits


def _load_private_patterns(path: Path = PRIVATE_PATTERNS_PATH) -> list[tuple[str, re.Pattern[str], str]]:
    red_rules, _, _ = _load_private_config(path)
    return red_rules


def _load_contest_env_secrets(
    env_path: Path = CONTEST_ENV_PATH,
    *,
    extra_safe_literals: set[str] | None = None,
) -> list[str]:
    """Load non-trivial credential values (>=8 chars) from contest.env without logging them."""
    if not env_path.exists():
        return []
    safe = set(_SAFE_ENV_LITERALS) | set(extra_safe_literals or set())
    vals: list[str] = []
    for raw in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        k, v = line.split("=", 1)
        if k.strip() in _NON_SECRET_ENV_KEYS:
            continue
        v = v.strip().strip('"').strip("'")
        if len(v) >= 8 and not v.startswith("http") and v not in safe and "@" not in v:
            vals.append(v)
    return sorted(set(vals), key=len, reverse=True)


def scrub_text(
    text: str,
    *,
    extra_secrets: list[str] | None = None,
    private_patterns: list[tuple[str, re.Pattern[str], str]] | None = None,
    extra_safe_literals: set[str] | None = None,
) -> tuple[str, dict[str, int]]:
    """Apply all redaction regexes, optional private patterns, email allowlist, and env secrets."""
    counts: dict[str, int] = {}
    out = text
    if private_patterns is None:
        priv, _, priv_safe = _load_private_config()
    else:
        priv, priv_safe = list(private_patterns), set()
    safe_lits = set(priv_safe) | set(extra_safe_literals or set())
    for name, pat, repl in priv:
        out, n = pat.subn(repl, out)
        if n > 0:
            counts[name] = counts.get(name, 0) + n
    for name, pat, repl in REDACTION_RULES:
        out, n = pat.subn(repl, out)
        if n > 0:
            counts[name] = counts.get(name, 0) + n
    out, email_hits = _scrub_emails(out)
    if email_hits > 0:
        counts["non_allowlisted_email"] = email_hits
    env_hits = 0
    secrets = list(_load_contest_env_secrets(extra_safe_literals=safe_lits)) + list(extra_secrets or [])
    for sec in sorted(set(secrets), key=len, reverse=True):
        c = out.count(sec)
        if c > 0:
            out = out.replace(sec, "<ENV_SECRET_REDACTED>")
            env_hits += c
    if env_hits > 0:
        counts["contest_env_secrets"] = env_hits
    return out, counts


def verify_zero_leaks(
    text: str,
    *,
    extra_secrets: list[str] | None = None,
    private_patterns: list[tuple[str, re.Pattern[str], str]] | None = None,
    private_drop_patterns: list[re.Pattern[str]] | None = None,
    extra_safe_literals: set[str] | None = None,
) -> list[str]:
    """Return list of rule names matching in text (empty means clean)."""
    if private_patterns is None or private_drop_patterns is None:
        cfg_red, cfg_drop, cfg_safe = _load_private_config()
    else:
        cfg_red, cfg_drop, cfg_safe = [], [], set()
    priv = cfg_red if private_patterns is None else list(private_patterns)
    priv_drop = cfg_drop if private_drop_patterns is None else list(private_drop_patterns)
    safe_lits = set(cfg_safe) | set(extra_safe_literals or set())

    hits = [name for name, pat, _ in priv if pat.search(text)]
    hits.extend(name for name, pat, _ in REDACTION_RULES if pat.search(text))
    disallowed_emails = [m.group(1) for m in _EMAIL_RE.finditer(text) if not _is_email_allowed(m.group(1))]
    if disallowed_emails:
        hits.append("non_allowlisted_email")
    secrets = list(_load_contest_env_secrets(extra_safe_literals=safe_lits)) + list(extra_secrets or [])
    if any(sec in text for sec in secrets):
        hits.append("contest_env_secrets")
    if _RESIDUAL_FORBIDDEN_RE.search(text):
        hits.append("residual_forbidden_marker")
    if _OPAQUE_KEY_RE.search(text):
        hits.append("residual_opaque_blob_key")
    if any(dp.search(text) for dp in priv_drop):
        hits.append("residual_private_drop_marker")
    return hits


def _strip_opaque_keys(obj: Any) -> tuple[Any, int]:
    """Recursively remove uninspectable opaque reasoning/signature blobs from JSON records."""
    if isinstance(obj, dict):
        removed = 0
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in OPAQUE_BLOB_KEYS:
                removed += 1
                continue
            cleaned_v, sub_removed = _strip_opaque_keys(v)
            out[k] = cleaned_v
            removed += sub_removed
        return out, removed
    if isinstance(obj, list):
        removed = 0
        out_list: list[Any] = []
        for item in obj:
            cleaned_item, sub_removed = _strip_opaque_keys(item)
            out_list.append(cleaned_item)
            removed += sub_removed
        return out_list, removed
    return obj, 0


def _should_drop_record(raw_line: str, *, extra_drop_patterns: list[re.Pattern[str]] | None = None) -> bool:
    if INFRA_DROP_LINE_RE.search(raw_line):
        return True
    if any(dp.search(raw_line) for dp in (extra_drop_patterns or [])):
        return True
    try:
        obj = json.loads(raw_line)
    except Exception:
        return False
    if not isinstance(obj, dict):
        return False
    rec_type = str(obj.get("type") or "")
    if rec_type in INFRA_RECORD_TYPES:
        return True
    if rec_type == "response_item":
        payload = obj.get("payload")
        if isinstance(payload, dict) and payload.get("role") == "developer":
            return True
    return False


def _filter_jsonl_records(
    raw_text: str,
    *,
    extra_drop_patterns: list[re.Pattern[str]] | None = None,
) -> tuple[str, int, int]:
    """Drop infra/1Password/memory/harness-dump JSONL records and return filtered text, kept, dropped."""
    kept: list[str] = []
    dropped = 0
    for line in raw_text.splitlines():
        if not line.strip():
            continue
        if _should_drop_record(line, extra_drop_patterns=extra_drop_patterns):
            dropped += 1
            continue
        try:
            obj = json.loads(line)
        except Exception:
            kept.append(line)
            continue
        cleaned_obj, removed = _strip_opaque_keys(obj)
        kept.append(json.dumps(cleaned_obj, ensure_ascii=False) if removed > 0 else line)
    return ("\n".join(kept) + ("\n" if kept else "")), len(kept), dropped


def _parse_trufflehog_output(raw_stdout: str) -> tuple[int, int, int]:
    rows = [json.loads(l) for l in raw_stdout.splitlines() if l.strip()]
    verified = sum(1 for r in rows if bool(r.get("Verified")))
    unverified = len(rows) - verified
    return len(rows), verified, unverified


def _norm_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
    """Normalize archive member ownership so host user/group names never leak in tar headers."""
    ti.uid = 0
    ti.gid = 0
    ti.uname = "user"
    ti.gname = "user"
    return ti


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
    private_patterns_file: Path | None = None,
    preserve_names: bool = False,
) -> dict[str, Any]:
    """Copy trajectory files, optionally filter infra records, scrub secrets/infra, run trufflehog & tar.gz."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    priv_patterns, priv_drops, priv_safe = _load_private_config(private_patterns_file or PRIVATE_PATTERNS_PATH)
    extra_secrets: list[str] = []
    for sp in extra_secrets_files or []:
        extra_secrets.extend(_load_contest_env_secrets(sp, extra_safe_literals=priv_safe))

    total_hits: dict[str, int] = {}
    records_kept_by_file: dict[str, int] = {}
    records_dropped_by_file: dict[str, int] = {}
    scrubbed_files: list[str] = []
    for i, src in enumerate(src_files):
        assert src.is_file(), f"Missing allowlisted trajectory file: {src}"
        raw = src.read_text(encoding="utf-8", errors="replace")
        if drop_infra_records and src.suffix == ".jsonl":
            filtered, kept_n, dropped_n = _filter_jsonl_records(raw, extra_drop_patterns=priv_drops)
        else:
            filtered = raw
            kept_n = len([l for l in raw.splitlines() if l.strip()])
            dropped_n = 0
        cleaned, hits = scrub_text(
            filtered,
            extra_secrets=extra_secrets,
            private_patterns=priv_patterns,
            extra_safe_literals=priv_safe,
        )
        rem = verify_zero_leaks(
            cleaned,
            extra_secrets=extra_secrets,
            private_patterns=priv_patterns,
            private_drop_patterns=priv_drops,
            extra_safe_literals=priv_safe,
        )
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
                tf.add(p, arcname=f"trajectories/{p.name}", filter=_norm_tarinfo)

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
        "ssh testuser@10.99.99.1 cat /home/testuser/halo-competition/wt-ft-hf/file.py "
        "~/notes/todo.txt .cursor/projects/home-demo-workspace/state "
        "repo=halo-private cache=_home_testuser_cache_ link=t3-thread://v2/abc/mcp:launch:123 "
        'environmentId: "11111111-2222-3333-4444-555555555555" '
        "-rw-r--r-- 1 testuser testgroup 1024 Dec  6 12:00 notes.txt "
        "email=alice.test@private-corp.org allowed=halo@whitecircle.ai "
        "OPENAI=sk-proj-FAKE1234567890ABCDEF "
        "GH=ghp_FAKE1234567890ABCDEFGH "
        "HF=hf_FAKE1234567890ABCDEFGH "
    )
    priv_test = [("synthetic_secret_tag", re.compile(r"TEST_PRIVATE_LITERAL_999"), "<PRIVATE_REDACTED>")]
    cleaned, hits = scrub_text(
        sample + " TEST_PRIVATE_LITERAL_999",
        extra_secrets=["SYNTHETIC_ENV_SECRET_XYZ"],
        private_patterns=priv_test,
    )
    rem = verify_zero_leaks(
        cleaned,
        extra_secrets=["SYNTHETIC_ENV_SECRET_XYZ"],
        private_patterns=priv_test,
        private_drop_patterns=[],
    )
    assert not rem, f"Residual leaks found in self-test: {rem}"
    assert "halo@whitecircle.ai" in cleaned
    assert "alice.test@private-corp.org" not in cleaned
    assert "<REPO>/file.py" in cleaned
    assert "<LOCAL_PATH_REDACTED>" in cleaned
    assert "<LOCAL_HARNESS_PATH_REDACTED>" in cleaned
    assert "<PRIVATE_REPO_REDACTED>" in cleaned
    assert "<HOME_CACHE_SLUG_REDACTED>" in cleaned
    assert "<THREAD_LINK_REDACTED>" in cleaned
    assert "<UUID_REDACTED>" in cleaned
    assert "1 user user 1024" in cleaned
    assert "sk-proj-" not in cleaned
    assert "ghp_" not in cleaned
    assert "hf_FAKE" not in cleaned
    assert "10.99.99.1" not in cleaned
    assert "TEST_PRIVATE_LITERAL_999" not in cleaned

    tmp_src = Path("/tmp/test_traj_raw.jsonl")
    tmp_out = Path("/tmp/test_traj_out")
    tmp_tar = Path("/tmp/test_traj_out.tar.gz")
    try:
        rows = [
            json.dumps({
                "type": "USER_INPUT",
                "content": sample,
                "signature": "opaque-sig",
                "nested": {"encrypted_content": "opaque-enc"},
            }),
            json.dumps({"type": "api-request-blob", "content": "huge system prompt dump"}),
            json.dumps({"type": "session_meta", "payload": {"creator_user_id": "user-123"}}),
            json.dumps({"type": "GENERIC", "content": "1password item list and memory_search result"}),
            json.dumps({"type": "GENERIC", "content": "RH CLI session list"}),
            json.dumps({"type": "PLANNER_RESPONSE", "content": "t3_thread_list lookup"}),
            json.dumps({"type": "GENERIC", "content": 't3_environment_links {"links":[{"id":"x"}]}'}),
            json.dumps({"type": "GENERIC", "content": "promo_code and council_round notes"}),
            json.dumps({"type": "GENERIC", "content": "REDACTION_RULES inspection"}),
            json.dumps({"type": "response_item", "payload": {"role": "developer", "content": "harness rules"}}),
        ]
        tmp_src.write_text("\n".join(rows) + "\n", encoding="utf-8")
        rep = scrub_directory(
            [tmp_src],
            tmp_out,
            tmp_tar,
            run_trufflehog=False,
            drop_infra_records=True,
            private_patterns_file=Path("/nonexistent/test_only_skip.json"),
        )
        assert rep["files_scrubbed"] == 1 and rep["post_scrub_regex_violations"] == 0 and tmp_tar.exists()
        assert rep["records_kept_by_file"]["00_test_traj_raw.jsonl"] == 1
        assert rep["records_dropped_infra_by_file"]["00_test_traj_raw.jsonl"] == 9
        out_txt = (tmp_out / "00_test_traj_raw.jsonl").read_text(encoding="utf-8")
        assert '"signature"' not in out_txt and '"encrypted_content"' not in out_txt
        assert "residual_opaque_blob_key" in verify_zero_leaks('{"signature": "x"}', private_patterns=[], private_drop_patterns=[])
        with tarfile.open(tmp_tar, "r:gz") as tf:
            for member in tf.getmembers():
                assert member.uid == 0 and member.gid == 0
                assert member.uname == "user" and member.gname == "user"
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
    parser.add_argument("--private-patterns-file", type=Path, default=None)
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
                private_patterns_file=args.private_patterns_file,
                preserve_names=args.preserve_names,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

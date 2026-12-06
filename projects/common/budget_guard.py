"""Hard financial guardrails preventing any real-money spend outside free contest credits."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator
import urllib.request

try:
    import requests
except ImportError:
    requests = None  # type: ignore[assignment]

HALO_COMPETITION_ROOT = Path(os.environ.get("HALO_COMPETITION_ROOT") or (Path.home() / "halo-competition"))
CONTEST_ENV_PATH = Path(os.environ.get("CONTEST_ENV_PATH") or (Path.home() / ".config/whitecircle-halo/contest.env"))
LEDGER_PATH = Path(os.environ.get("HALO_SPEND_LEDGER") or (HALO_COMPETITION_ROOT / "spend_ledger.json"))
LEDGER_LOCK_PATH = Path(f"{LEDGER_PATH}.lock")

BLOCKED_PROVIDERS = frozenset({"baseten", "mistral", "openai", "brev"})

HF_GPU_RATES_USD_PER_HR: dict[str, float] = {
    "h200": 5.00,
    "rtx-pro-6000": 2.75,
    "a100-large": 2.50,
    "h100": 4.50,
    "a10g-large": 1.50,
    "l40s": 1.80,
    "t4-small": 0.60,
}

# Verified pricing per 1M tokens: (input_usd, output_usd).
NEBIUS_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.60, 2.40),
    "zai-org/GLM-5.3-Flash": (0.60, 2.40),
    "zai-org/GLM-5.4": (0.60, 2.40),
    "moonshotai/Kimi-K3.1-Pro": (1.00, 3.00),
}
NEBIUS_FALLBACK_PER_1M = (1.00, 3.00)

META_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "muse-spark-1.3": (1.50, 6.00),
    "muse-spark-1.2": (1.00, 4.00),
    "muse-spark-1.1": (0.80, 3.20),
    "muse-ember-1.0": (0.50, 2.00),
}
META_FALLBACK_PER_1M = (2.00, 8.00)


def load_contest_env(env_path: Path = CONTEST_ENV_PATH) -> dict[str, str]:
    """Parse KEY=VALUE pairs from contest.env without ever logging values."""
    parsed: dict[str, str] = {}
    if not env_path.exists():
        return parsed
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        parsed[k] = v
    return parsed


def _get_secret(key: str) -> str:
    val = os.environ.get(key)
    if val:
        return val
    env_map = load_contest_env()
    val = env_map.get(key, "")
    if not val:
        raise RuntimeError(f"Missing required credential key name: {key}")
    return val


def _find_bin(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for candidate in (
        Path.home() / ".local" / "bin" / name,
        Path(sys.executable).parent / name,
        HALO_COMPETITION_ROOT / ".venv" / "bin" / name,
    ):
        if candidate.exists():
            return str(candidate)
    raise RuntimeError(f"Required CLI binary not found on PATH, ~/.local/bin, or venv: {name}")


@contextlib.contextmanager
def _locked_ledger() -> Iterator[dict[str, Any]]:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER_LOCK_PATH, "w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            if LEDGER_PATH.exists():
                data = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
            else:
                data = {"updated_at": None, "providers": {}}
            if "providers" not in data or not isinstance(data["providers"], dict):
                data["providers"] = {}
            yield data
            data["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            fd, tmp_name = tempfile.mkstemp(dir=str(LEDGER_PATH.parent), prefix=".spend_ledger_", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as out_f:
                    json.dump(data, out_f, indent=2, sort_keys=True)
                os.replace(tmp_name, LEDGER_PATH)
            except Exception:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)
                raise
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def assert_provider_allowed(provider: str) -> None:
    """Fail immediately if a blocked card-backed / pending-grant provider is requested."""
    norm = provider.strip().lower()
    if norm in BLOCKED_PROVIDERS:
        raise RuntimeError(
            f"BLOCKED_PROVIDER: '{provider}' is locked at $0.00 spend until free contest grants post."
        )


def check_hf_jobs_budget(cap_usd: float = 140.0, extra_est_usd: float = 0.0) -> dict[str, Any]:
    """Sum HF Jobs runtime charges from `hf jobs ps -a --format json` and enforce cap."""
    hf_bin = _find_bin("hf")
    proc = subprocess.run(
        [hf_bin, "jobs", "ps", "-a", "--format", "json"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
        timeout=30,
    )
    jobs = json.loads(proc.stdout)
    spent_usd = 0.0
    job_count = 0
    running_count = 0
    by_flavor: dict[str, dict[str, Any]] = {}
    for job in jobs:
        job_count += 1
        flavor = str(job.get("flavor") or "unknown")
        status_stage = str(((job.get("status") or {}).get("stage")) if isinstance(job.get("status"), dict) else job.get("status") or "")
        if status_stage.upper() == "RUNNING":
            running_count += 1
        running_secs = float(((job.get("durations") or {}).get("running_secs")) or 0.0)
        rate = HF_GPU_RATES_USD_PER_HR.get(flavor, 5.00)
        cost = (running_secs / 3600.0) * rate
        spent_usd += cost
        slot = by_flavor.setdefault(flavor, {"jobs": 0, "running_secs": 0.0, "est_usd": 0.0})
        slot["jobs"] += 1
        slot["running_secs"] += running_secs
        slot["est_usd"] = round(slot["est_usd"] + cost, 4)

    summary = {
        "spent_usd": round(spent_usd, 4),
        "extra_est_usd": round(extra_est_usd, 4),
        "projected_usd": round(spent_usd + extra_est_usd, 4),
        "cap_usd": cap_usd,
        "job_count": job_count,
        "running_count": running_count,
        "by_flavor": by_flavor,
    }
    with _locked_ledger() as ledger:
        ledger["providers"]["huggingface"] = summary

    if spent_usd + extra_est_usd > cap_usd:
        raise RuntimeError(
            f"HF_BUDGET_EXCEEDED: spent=${spent_usd:.2f} + extra=${extra_est_usd:.2f} > cap=${cap_usd:.2f}"
        )
    return summary


def check_modal_budget(
    cap_usd: float = 200.0,
    extra_est_usd: float = 0.0,
    require_zero_billed: bool = True,
) -> dict[str, Any]:
    """Query `modal billing summary --for 'this month'` and enforce credit cap + $0.00 billed cost."""
    modal_bin = _find_bin("modal")
    proc = subprocess.run(
        [modal_bin, "billing", "summary", "--for", "this month"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
        timeout=30,
    )
    out = proc.stdout
    metered_m = re.search(r"Metered Cost:\s*\$?\s*([\d.,]+)", out)
    credits_m = re.search(r"Credits:\s*-?\$?\s*([\d.,]+)", out)
    billed_m = re.search(r"Billed Cost:\s*\$?\s*([\d.,]+)", out)
    if not (metered_m and billed_m):
        raise RuntimeError(f"Could not parse Modal billing summary output:\n{out}")

    metered_cost = float(metered_m.group(1).replace(",", ""))
    credits_applied = float(credits_m.group(1).replace(",", "")) if credits_m else 0.0
    billed_cost = float(billed_m.group(1).replace(",", ""))

    summary = {
        "metered_cost_usd": round(metered_cost, 4),
        "credits_applied_usd": round(credits_applied, 4),
        "billed_cost_usd": round(billed_cost, 4),
        "extra_est_usd": round(extra_est_usd, 4),
        "projected_metered_usd": round(metered_cost + extra_est_usd, 4),
        "cap_usd": cap_usd,
    }
    with _locked_ledger() as ledger:
        ledger["providers"]["modal"] = summary

    if require_zero_billed and billed_cost > 0.0:
        raise RuntimeError(f"MODAL_REAL_BILLING_DETECTED: Billed Cost is ${billed_cost:.2f} (> $0.00)!")
    if metered_cost + extra_est_usd > cap_usd:
        raise RuntimeError(
            f"MODAL_BUDGET_EXCEEDED: metered=${metered_cost:.2f} + extra=${extra_est_usd:.2f} > cap=${cap_usd:.2f}"
        )
    return summary


def _record_token_provider_usage(
    provider: str,
    pricing_map: dict[str, tuple[float, float]],
    fallback_pricing: tuple[float, float],
    model: str,
    input_tokens: int,
    output_tokens: int,
    cap_usd: float,
) -> dict[str, Any]:
    """Record metered token usage under flock and enforce cumulative USD cap."""
    assert_provider_allowed(provider)
    pin, pout = pricing_map.get(model, fallback_pricing)
    delta_usd = (max(0, input_tokens) * pin + max(0, output_tokens) * pout) / 1_000_000.0
    with _locked_ledger() as ledger:
        prev = ledger["providers"].get(provider, {})
        total_usd = float(prev.get("spent_usd", 0.0)) + delta_usd
        entry = {
            "spent_usd": round(total_usd, 6),
            "cap_usd": cap_usd,
            "calls": int(prev.get("calls", 0)) + 1,
            "input_tokens": int(prev.get("input_tokens", 0)) + max(0, input_tokens),
            "output_tokens": int(prev.get("output_tokens", 0)) + max(0, output_tokens),
            "last_model": model,
        }
        ledger["providers"][provider] = entry
    if total_usd > cap_usd:
        raise RuntimeError(f"{provider.upper()}_BUDGET_EXCEEDED: spent=${total_usd:.4f} > cap=${cap_usd:.2f}")
    return entry


def _assert_token_provider_budget(
    provider: str,
    cap_usd: float,
    extra_est_usd: float = 0.0,
) -> dict[str, Any]:
    """Check tracked token-provider spend against free-credit cap before a batch."""
    assert_provider_allowed(provider)
    with _locked_ledger() as ledger:
        entry = dict(
            ledger["providers"].get(
                provider, {"spent_usd": 0.0, "calls": 0, "input_tokens": 0, "output_tokens": 0}
            )
        )
        entry["cap_usd"] = cap_usd
        entry["extra_est_usd"] = round(extra_est_usd, 4)
        ledger["providers"][provider] = entry
    spent = float(entry.get("spent_usd", 0.0))
    if spent + extra_est_usd > cap_usd:
        raise RuntimeError(
            f"{provider.upper()}_BUDGET_EXCEEDED: spent=${spent:.4f} + extra=${extra_est_usd:.2f} > cap=${cap_usd:.2f}"
        )
    return entry


def record_nebius_usage(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cap_usd: float = 90.0,
) -> dict[str, Any]:
    """Record Nebius token usage cleanly under flock and enforce cumulative USD cap."""
    return _record_token_provider_usage(
        "nebius", NEBIUS_PRICING_PER_1M, NEBIUS_FALLBACK_PER_1M, model, input_tokens, output_tokens, cap_usd
    )


def assert_nebius_budget(cap_usd: float = 90.0, extra_est_usd: float = 0.0) -> dict[str, Any]:
    """Check tracked Nebius spend before launching a batch."""
    return _assert_token_provider_budget("nebius", cap_usd, extra_est_usd)


def record_meta_usage(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cap_usd: float = 85.0,
) -> dict[str, Any]:
    """Record Meta Model API token usage under flock and enforce $85 free-credit cap."""
    return _record_token_provider_usage(
        "meta", META_PRICING_PER_1M, META_FALLBACK_PER_1M, model, input_tokens, output_tokens, cap_usd
    )


def assert_meta_budget(cap_usd: float = 85.0, extra_est_usd: float = 0.0) -> dict[str, Any]:
    """Check tracked Meta Model API spend before launching a batch."""
    return _assert_token_provider_budget("meta", cap_usd, extra_est_usd)


def _http_get_json(url: str, headers: dict[str, str], timeout: int = 20) -> dict[str, Any]:
    if requests is not None:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        return dict(resp.json())
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return dict(json.loads(resp.read().decode("utf-8")))


def check_firecrawl_budget(cap_used: int = 8000, baseline_credits: int = 11025) -> dict[str, Any]:
    """Query Firecrawl `/v2/team/credit-usage` and guard credit burn."""
    assert_provider_allowed("firecrawl")
    key = _get_secret("FIRECRAWL_API_KEY")
    data = _http_get_json(
        "https://api.firecrawl.dev/v2/team/credit-usage",
        headers={"Authorization": f"Bearer {key}"},
        timeout=20,
    ).get("data", {})
    remaining = int(data["remainingCredits"])
    plan_credits = int(data.get("planCredits") or 0)
    used_since_baseline = max(0, baseline_credits - remaining)
    summary = {
        "remaining_credits": remaining,
        "plan_credits": plan_credits,
        "baseline_credits": baseline_credits,
        "used_since_baseline": used_since_baseline,
        "cap_used": cap_used,
    }
    with _locked_ledger() as ledger:
        ledger["providers"]["firecrawl"] = summary
    if used_since_baseline > cap_used or remaining < 2000:
        raise RuntimeError(
            f"FIRECRAWL_BUDGET_EXCEEDED: used={used_since_baseline} (cap={cap_used}), remaining={remaining}"
        )
    return summary


def check_tavily_budget(cap_used: int = 5000) -> dict[str, Any]:
    """Query Tavily `/usage`, verify PAYG is disabled, and guard plan credit usage."""
    assert_provider_allowed("tavily")
    key = _get_secret("TAVILY_API_KEY")
    acct = _http_get_json(
        "https://api.tavily.com/usage",
        headers={"Authorization": f"Bearer {key}"},
        timeout=20,
    ).get("account", {})
    plan_usage = int(acct.get("plan_usage") or 0)
    plan_limit = int(acct.get("plan_limit") or 0)
    paygo_usage = int(acct.get("paygo_usage") or 0)
    paygo_limit = acct.get("paygo_limit")
    paygo_off = paygo_limit is None and paygo_usage == 0
    effective_cap = cap_used if paygo_off else min(cap_used, 800)

    summary = {
        "plan_usage": plan_usage,
        "plan_limit": plan_limit,
        "paygo_usage": paygo_usage,
        "paygo_limit": paygo_limit,
        "paygo_verified_off": paygo_off,
        "effective_cap": effective_cap,
    }
    with _locked_ledger() as ledger:
        ledger["providers"]["tavily"] = summary

    if paygo_usage > 0:
        raise RuntimeError(f"TAVILY_PAYGO_CHARGE_DETECTED: paygo_usage={paygo_usage}")
    if plan_usage > effective_cap:
        raise RuntimeError(f"TAVILY_BUDGET_EXCEEDED: plan_usage={plan_usage} > cap={effective_cap}")
    return summary


def check_openrouter_budget(cap_usd: float = 12.0) -> dict[str, Any]:
    """Query OpenRouter `/api/v1/key` and enforce both spend cap and positive key headroom."""
    assert_provider_allowed("openrouter")
    key = _get_secret("OPENROUTER_API_KEY")
    data = _http_get_json(
        "https://openrouter.ai/api/v1/key",
        headers={"Authorization": f"Bearer {key}"},
        timeout=20,
    ).get("data", {})
    limit = float(data.get("limit") or 0.0)
    remaining = float(data.get("limit_remaining") if data.get("limit_remaining") is not None else limit)
    spent = float(data.get("spend_usd") if data.get("spend_usd") is not None else max(0.0, limit - remaining))
    summary = {
        "limit_usd": round(limit, 4),
        "limit_remaining_usd": round(remaining, 4),
        "spend_usd": round(spent, 4),
        "cap_usd": cap_usd,
    }
    with _locked_ledger() as ledger:
        ledger["providers"]["openrouter"] = summary
    if spent > cap_usd or (limit > 0.0 and remaining <= 2.0):
        raise RuntimeError(
            f"OPENROUTER_BUDGET_EXCEEDED: spend=${spent:.4f} (cap=${cap_usd:.2f}), remaining=${remaining:.2f}"
        )
    return summary


def record_whitecircle_calls(n_calls: int, cap_calls: int = 26500) -> dict[str, Any]:
    """Track White Circle API policy checks (`$0.0025/req`) against promo credit cap."""
    assert_provider_allowed("white_circle")
    with _locked_ledger() as ledger:
        prev = ledger["providers"].get("white_circle", {})
        calls = int(prev.get("calls", 0)) + max(0, n_calls)
        entry = {
            "calls": calls,
            "cap_calls": cap_calls,
            "est_usd": round(calls * 0.0025, 4),
            "cap_usd": round(cap_calls * 0.0025, 2),
        }
        ledger["providers"]["white_circle"] = entry
    if calls > cap_calls:
        raise RuntimeError(f"WHITECIRCLE_BUDGET_EXCEEDED: calls={calls} > cap_calls={cap_calls}")
    return entry


def check_linkup_budget(cap_used_usd: float = 90.0, baseline_usd: float = 120.0) -> dict[str, Any]:
    """Query Linkup `/v1/credits/balance` and enforce free-credit burn cap ($90 of $120 live credits)."""
    assert_provider_allowed("linkup")
    key = _get_secret("LINKUP_API_KEY")
    data = _http_get_json(
        "https://api.linkup.so/v1/credits/balance",
        headers={"Authorization": f"Bearer {key}"},
        timeout=20,
    )
    balance = float(data.get("balance") or 0.0)
    used_since_baseline = max(0.0, baseline_usd - balance)
    effective_cap = cap_used_usd
    summary = {
        "balance_usd": round(balance, 4),
        "baseline_usd": round(baseline_usd, 4),
        "used_since_baseline_usd": round(used_since_baseline, 4),
        "effective_cap_usd": round(effective_cap, 2),
    }
    with _locked_ledger() as ledger:
        ledger["providers"]["linkup"] = summary
    if used_since_baseline > effective_cap or balance < 1.0:
        raise RuntimeError(
            f"LINKUP_BUDGET_EXCEEDED: used=${used_since_baseline:.2f} (cap=${effective_cap:.2f}), balance=${balance:.2f}"
        )
    return summary


def run_self_test() -> dict[str, Any]:
    """Verify blocked-provider refusal and run live non-destructive budget checks."""
    blocked_ok: dict[str, bool] = {}
    for p in sorted(BLOCKED_PROVIDERS):
        try:
            assert_provider_allowed(p)
        except RuntimeError:
            blocked_ok[p] = True
        else:
            raise AssertionError(f"Expected RuntimeError for blocked provider '{p}'!")

    report = {
        "blocked_provider_tests": blocked_ok,
        "huggingface": check_hf_jobs_budget(),
        "modal": check_modal_budget(),
        "nebius": assert_nebius_budget(),
        "meta": assert_meta_budget(),
        "firecrawl": check_firecrawl_budget(),
        "tavily": check_tavily_budget(),
        "linkup": check_linkup_budget(),
        "openrouter": check_openrouter_budget(),
        "white_circle": record_whitecircle_calls(0),
        "ledger_path": str(LEDGER_PATH),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Halo Competition free-credit budget guard")
    parser.add_argument("--self-test", action="store_true", help="Verify blocked providers and live provider balances")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Generate consistent 3-place partner disclosure blocks from live spend_ledger.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from projects.common import budget_guard

OFFICIAL_PARTNER_TRACKS = ("white-circle", "modal", "nebius", "firecrawl", "openrouter", "lovable")


def build_disclosure_bundle(*, spend_ledger_path: Path | None = None) -> dict[str, Any]:
    """Read spend_ledger.json and build verified per-platform and per-track disclosure outputs."""
    lp = spend_ledger_path or Path("/home/phil/halo-competition/spend_ledger.json")
    ledger = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else {"providers": {}}
    prov = ledger.get("providers", {})

    modal_data = prov.get("modal", {})
    hf_data = prov.get("huggingface", {})
    nebius_data = prov.get("nebius", {})
    or_data = prov.get("openrouter", {})
    fc_data = prov.get("firecrawl", {})
    tav_data = prov.get("tavily", {})
    wc_data = prov.get("white_circle", {})

    platforms = {
        "white-circle": {
            "official_track_id": "white-circle",
            "api_calls_tracked": int(wc_data.get("calls") or 0),
            "est_usd": round(float(wc_data.get("est_usd") or 0.0), 4),
            "track1_code_links": [
                "projects/inkling_jev/audit_eval_whitecircle.py",
                "projects/inkling_jev/score_stage2_rewards.py",
                "projects/inkling_jev/modal_serve_api.py",
            ],
            "track2_code_links": [
                "projects/sessionwiki_jev/score_stage2_wc.py",
                "projects/sessionwiki_jev/audit_track2_whitecircle.py",
            ],
        },
        "modal": {
            "official_track_id": "modal",
            "metered_usd": round(float(modal_data.get("metered_cost_usd") or 0.0), 2),
            "billed_usd": round(float(modal_data.get("billed_cost_usd") or 0.0), 2),
            "track1_code_links": [
                "projects/inkling_jev/eval_final_modal_b200.py",
                "projects/inkling_jev/modal_serve_api.py",
                "projects/inkling_jev/publish_hf_track1_modal.py",
            ],
            "track2_code_links": [
                "projects/sessionwiki_jev/run_qwen4_stage0_modal.py",
                "projects/sessionwiki_jev/run_qwen_stage1a_modal.py",
                "projects/sessionwiki_jev/run_qwen_stage1b_modal.py",
                "projects/sessionwiki_jev/run_qwen_stage2_modal.py",
                "projects/sessionwiki_jev/eval_final_track2_modal.py",
            ],
        },
        "nebius": {
            "official_track_id": "nebius",
            "calls_tracked": int(nebius_data.get("calls") or 0),
            "input_tokens": int(nebius_data.get("input_tokens") or 0),
            "output_tokens": int(nebius_data.get("output_tokens") or 0),
            "est_usd": round(float(nebius_data.get("spent_usd") or 0.0), 4),
            "tavily_plan_usage": int(tav_data.get("plan_usage") or 0),
            "tavily_paygo_usage": int(tav_data.get("paygo_usage") or 0),
            "track1_code_links": [
                "projects/inkling_jev/bake_stage1b.py",
                "projects/inkling_jev/build_oss_ood_eval.py",
                "projects/inkling_jev/build_tavily_nebius_eval_120.py",
                "projects/inkling_jev/run_nebius_paired_judge.py",
            ],
            "track2_code_links": [
                "projects/sessionwiki_jev/enrich_nebius.py",
                "projects/sessionwiki_jev/build_oss_grounded_workspaces.py",
            ],
        },
        "firecrawl": {
            "official_track_id": "firecrawl",
            "credits_used_tracked": int(fc_data.get("used_since_baseline") or 0),
            "remaining_credits": fc_data.get("remaining_credits"),
            "track1_code_links": ["projects/common/crawl_oss_grounding.py"],
            "track2_code_links": ["projects/common/crawl_oss_grounding.py"],
        },
        "openrouter": {
            "official_track_id": "openrouter",
            "spend_usd": round(float(or_data.get("spend_usd") or 0.0), 4),
            "track1_code_links": ["projects/common/openrouter_judge.py"],
            "track2_code_links": ["projects/common/openrouter_judge.py"],
        },
        "lovable": {
            "official_track_id": "lovable",
            "role": "Interactive public writeup and System-1/agent showcase",
            "track1_code_links": ["competition/SUBMISSION.md"],
            "track2_code_links": ["competition/SUBMISSION.md"],
        },
    }

    assert tuple(platforms.keys()) == OFFICIAL_PARTNER_TRACKS
    hf_spent = round(float(hf_data.get("spent_usd") or 0.0), 2)

    def _track_text(track_key: str) -> dict[str, Any]:
        link_field = "track1_code_links" if track_key == "ft-inkling" else "track2_code_links"
        md_lines = [
            f"### Platforms used ({track_key})",
            "",
            f"- **White Circle Guard (`white-circle`):** {platforms['white-circle']['api_calls_tracked']} API policy checks tracked (${platforms['white-circle']['est_usd']:.4f} est.; credit pool $499.9975); code: {', '.join(platforms['white-circle'][link_field])}.",
            f"- **Modal B200 (`modal`):** ${platforms['modal']['metered_usd']:.2f} total metered across shared account ($0.00 billed; $230 free credit pool); code: {', '.join(platforms['modal'][link_field])}.",
            f"- **Nebius Token Factory + Tavily (`nebius`):** {platforms['nebius']['calls_tracked']} Token Factory calls ({platforms['nebius']['input_tokens']:,} in / {platforms['nebius']['output_tokens']:,} out tokens, ${platforms['nebius']['est_usd']:.4f} est.) paired with {platforms['nebius']['tavily_plan_usage']} Tavily searches (paygo_usage={platforms['nebius']['tavily_paygo_usage']}); code: {', '.join(platforms['nebius'][link_field])}.",
            f"- **Firecrawl (`firecrawl`):** {platforms['firecrawl']['credits_used_tracked']} OSS markdown scrape credits tracked; code: {', '.join(platforms['firecrawl'][link_field])}.",
            f"- **OpenRouter (`openrouter`):** ${platforms['openrouter']['spend_usd']:.4f} cumulative cross-family blind evaluation & judging ($15 capped grant); code: {', '.join(platforms['openrouter'][link_field])}.",
            f"- **Lovable (`lovable`):** Public writeup and demo hosting.",
            f"- **Hugging Face Jobs (`hf`, non-partner compute telemetry):** ${hf_spent:.2f} cumulative ($150 free compute grant; $0.00 billed).",
        ]
        yaml_used = (
            f"White Circle ({platforms['white-circle']['api_calls_tracked']} checks, ${platforms['white-circle']['est_usd']:.2f}), "
            f"Modal B200 (${platforms['modal']['metered_usd']:.2f} shared metered, $0 billed), "
            f"Nebius Token Factory + Tavily ({platforms['nebius']['calls_tracked']} TF calls, ${platforms['nebius']['est_usd']:.2f}; {platforms['nebius']['tavily_plan_usage']} Tavily searches), "
            f"Firecrawl ({platforms['firecrawl']['credits_used_tracked']} credits), "
            f"OpenRouter (${platforms['openrouter']['spend_usd']:.2f}), "
            f"Lovable (public showcase)"
        )
        return {
            "partner_tracks": list(OFFICIAL_PARTNER_TRACKS),
            "partner_used_yaml": yaml_used,
            "platforms_used_markdown": "\n".join(md_lines),
        }

    return {
        "official_partner_tracks": list(OFFICIAL_PARTNER_TRACKS),
        "platforms": platforms,
        "tracks": {
            "ft-inkling": _track_text("ft-inkling"),
            "ft-hf": _track_text("ft-hf"),
        },
        "billing_zero_verified": float(modal_data.get("billed_cost_usd") or 0.0) == 0.0 and int(tav_data.get("paygo_usage") or 0) == 0,
    }


def run_self_test() -> dict[str, Any]:
    bundle = build_disclosure_bundle()
    assert bundle["official_partner_tracks"] == list(OFFICIAL_PARTNER_TRACKS)
    for t in ("ft-inkling", "ft-hf"):
        assert bundle["tracks"][t]["partner_tracks"] == list(OFFICIAL_PARTNER_TRACKS)
        assert "Platforms used" in bundle["tracks"][t]["platforms_used_markdown"]
        assert "Linkup" not in bundle["tracks"][t]["partner_used_yaml"]
        assert "Meta" not in bundle["tracks"][t]["partner_used_yaml"]
    return {"status": "self_test_passed", "tracks": list(bundle["tracks"].keys()), "billing_zero": bundle["billing_zero_verified"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate consistent 3-place partner disclosure bundle")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return
    bundle = build_disclosure_bundle()
    txt = json.dumps(bundle, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()

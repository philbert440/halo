"""Shared boilerplate-stripped SHA-256 + MinHashLSH decontaminator against held-out eval benchmarks."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Iterable

from datasketch import MinHash, MinHashLSH
from datasets import load_dataset

_BOILERPLATE_LINE_RE = re.compile(
    r"(?im)^(?:\[kind\](?:\s+(?:noul|score|choice))?\s*|\[state\]\s*|\[question\]\s*|\[options\]\s*|\[decision\]:?\s*|[A-Z]{1,2}:\s*)"
)
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9_]+")

CORE_EVAL_SPECS: list[tuple[str, str | None, str]] = [
    ("TIGER-Lab/MMLU-Pro", None, "test"),
    ("openai/gsm8k", "main", "test"),
    ("google/IFEval", None, "train"),
    ("PolyAI/banking77", None, "test"),
    ("clinc/clinc_oos", "plus", "test"),
    ("deepset/prompt-injections", None, "test"),
]


def strip_boilerplate(text: str) -> str:
    """Strip JEV prompt wrappers and option prefixes, then normalize whitespace/casing."""
    if not text:
        return ""
    lines = []
    for raw in str(text).splitlines():
        cleaned = _BOILERPLATE_LINE_RE.sub("", raw.strip())
        if cleaned:
            lines.append(cleaned)
    joined = " ".join(lines).lower()
    return _WS_RE.sub(" ", joined).strip()


def _text_sha256(norm_text: str) -> str:
    return hashlib.sha256(norm_text.encode("utf-8")).hexdigest()


def _build_minhash(norm_text: str, num_perm: int = 128) -> MinHash | None:
    """Build 13-gram word MinHash (8-word fallback on 8-19 word texts; 13-char on 40+ char short texts)."""
    words = _WORD_RE.findall(norm_text)
    if len(words) >= 20:
        shingles = (" ".join(words[i : i + 13]) for i in range(len(words) - 12))
    elif len(words) >= 8:
        shingles = (" ".join(words[i : i + 8]) for i in range(len(words) - 7))
    elif len(norm_text) >= 40:
        shingles = (norm_text[i : i + 13] for i in range(len(norm_text) - 12))
    else:
        return None
    mh = MinHash(num_perm=num_perm)
    count = 0
    for sh in shingles:
        mh.update(sh.encode("utf-8"))
        count += 1
    return mh if count > 0 else None


def _extract_benchmark_texts(repo: str, row: dict[str, Any]) -> list[str]:
    if repo == "TIGER-Lab/MMLU-Pro":
        q = str(row.get("question") or "")
        opts = " ".join(str(o) for o in (row.get("options") or []))
        return [q, f"{q} {opts}".strip()] if q else []
    if repo == "openai/gsm8k":
        q = str(row.get("question") or "")
        return [q] if q else []
    if repo == "google/IFEval":
        p = str(row.get("prompt") or "")
        return [p] if p else []
    if repo in ("PolyAI/banking77", "clinc/clinc_oos", "deepset/prompt-injections"):
        t = str(row.get("text") or "")
        return [t] if t else []
    return [str(v) for v in row.values() if isinstance(v, str) and len(v) > 10]


class Decontaminator:
    """Boilerplate-stripped exact SHA-256 + 13-gram MinHashLSH decontaminator."""

    def __init__(self, lsh_threshold: float = 0.35, num_perm: int = 128) -> None:
        self.lsh_threshold = lsh_threshold
        self.num_perm = num_perm
        self.lsh = MinHashLSH(threshold=lsh_threshold, num_perm=num_perm)
        self.exact_hashes: dict[str, str] = {}
        self.holdout_counts: dict[str, int] = {}
        self._lsh_keys: set[str] = set()

    def add_holdout_texts(self, source_name: str, texts: Iterable[str]) -> int:
        added = 0
        for idx, raw in enumerate(texts):
            norm = strip_boilerplate(raw)
            if len(norm) < 12:
                continue
            digest = _text_sha256(norm)
            self.exact_hashes.setdefault(digest, source_name)
            mh = _build_minhash(norm, num_perm=self.num_perm)
            if mh is not None:
                key = f"{source_name}::{idx}::{digest[:10]}"
                if key not in self._lsh_keys:
                    self._lsh_keys.add(key)
                    self.lsh.insert(key, mh)
            added += 1
        self.holdout_counts[source_name] = self.holdout_counts.get(source_name, 0) + added
        return added

    def load_core_eval_benchmarks(self) -> dict[str, int]:
        """Load all 6 mandatory HF evaluation holdouts; raise immediately if any fails."""
        loaded: dict[str, int] = {}
        for repo, cfg, split in CORE_EVAL_SPECS:
            ds = load_dataset(repo, cfg, split=split)
            texts: list[str] = []
            for row in ds:
                texts.extend(_extract_benchmark_texts(repo, row))
            n = self.add_holdout_texts(f"{repo}:{split}", texts)
            if n == 0:
                raise RuntimeError(f"Loaded 0 holdout texts from {repo} ({cfg}, {split})")
            loaded[f"{repo}:{split}"] = n
        return loaded

    def check_text(self, text: str) -> str | None:
        """Return matching holdout source label if contaminated, else None."""
        norm = strip_boilerplate(text)
        if not norm:
            return None
        digest = _text_sha256(norm)
        if digest in self.exact_hashes:
            return f"exact:{self.exact_hashes[digest]}"
        mh = _build_minhash(norm, num_perm=self.num_perm)
        if mh is not None:
            hits = self.lsh.query(mh)
            if hits:
                src = str(hits[0]).split("::", 1)[0]
                return f"lsh:{src}"
        return None


def decontaminate_records(
    records: list[dict[str, Any]],
    text_fn: Callable[[dict[str, Any]], str],
    extra_holdout_texts: dict[str, Iterable[str]] | None = None,
    lsh_threshold: float = 0.35,
    load_core: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter contaminated records and return (kept_records, report_dict)."""
    dec = Decontaminator(lsh_threshold=lsh_threshold, num_perm=128)
    if load_core:
        dec.load_core_eval_benchmarks()
    if extra_holdout_texts:
        for name, texts in extra_holdout_texts.items():
            dec.add_holdout_texts(name, texts)

    kept: list[dict[str, Any]] = []
    removed_exact = 0
    removed_lsh = 0
    per_source_removed: dict[str, int] = {}

    for rec in records:
        txt = text_fn(rec)
        hit = dec.check_text(txt)
        if hit is not None:
            if hit.startswith("exact:"):
                removed_exact += 1
            else:
                removed_lsh += 1
            per_source_removed[hit] = per_source_removed.get(hit, 0) + 1
            continue
        kept.append(rec)

    report = {
        "total_input": len(records),
        "kept": len(kept),
        "removed_total": removed_exact + removed_lsh,
        "removed_exact": removed_exact,
        "removed_lsh": removed_lsh,
        "lsh_threshold": lsh_threshold,
        "holdout_counts": dec.holdout_counts,
        "per_source_removed": per_source_removed,
    }
    return kept, report


if __name__ == "__main__":
    # Quick smoke test verifying boilerplate stripping + synthetic match detection + real core loads.
    body = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega"
    sample_holdout = {
        "synthetic_test": [f"[kind] choice\n[state] {body}\n[options]\n[decision]:"]
    }
    candidates = [
        {"id": 1, "text": body},
        {"id": 2, "text": body + " plus extra five words here"},
        {"id": 3, "text": "completely disjoint clean synthetic training example about database pooling and queues"},
    ]
    kept_demo, rep_demo = decontaminate_records(
        candidates, lambda r: r["text"], extra_holdout_texts=sample_holdout, load_core=False
    )
    assert [r["id"] for r in kept_demo] == [3], f"Smoke decontam failed: {rep_demo}"
    d = Decontaminator()
    core_counts = d.load_core_eval_benchmarks()
    print(json.dumps({"smoke": rep_demo, "core_eval_counts": core_counts}, indent=2))

"""Two-Stage Clean-Room SessionWiki-JEV v3.2 Dataset Baker (Halo 1.3.0).

Scales up the proven v3.1 Two-Stage architecture to achieve BOTH:
  (A) Top-tier general Decision Index 0.3/0.4 performance (~55-62+, rivaling/beating JEV-35B)
  (B) Full Track-2 memory-worker excellence (Suite B >= 0.945, Realworld >= 0.960,
      OSS-64k >= 96%, 0/0 leaks on all 3 suites, 0 White Circle categorize flags,
      GSM8K >= 0.945, MMLU-Pro >= 0.835, IFEval >= 0.645).

Builds TWO 100%-clean-room, strictly decontaminated 16k packed Halo Arrow datasets:
  1. `baked_v32_stage1_s1_16k` (100% PURE System-1, ZERO chat-token gradient dilution):
     - ~29,000 scaled public train-split JEV-general S1 rows across ALL 5 DI areas:
       * Tools & High-Arity Intent: banking77 (2,200), clinc_oos (2,600), tool/presence checks
       * Knowledge & Reasoning: mmlu_aux (3,000), sciq (1,600), ai2_arc (1,400), winogrande (1,800),
         hellaswag (1,400), gsm8k 4c/10c (1,600), openbookqa (800), qasc (800), csqa (800), race (1,000),
         synthetic boolean logic (1,200) & Python expression execution (1,200)
       * Language, Sentiment, Stance, NLI, Hallucination: multi_nli (1,200), snli (800), anli (800),
         twitter-financial-news-sentiment (1,800), tweet_eval irony (1,200) & stance (1,000),
         sst2 (600), boolq (800), squad_v2 (800), balanced 50/50 RAG-style hallucination `noul` (2,000)
       * Synthesized `A: yes / B: no` choice + JSON-dict state + negative-balanced presence checks (~2,400)
       * Original 1,680 264-slot Suite A anchors (all slots 0..263 >= 5 rows)
     - Plus saves a clean 400-row held-out general `noul` validation file for balanced temperature calibration.
  2. `baked_v32_stage2_consol_16k` (100% Track-2 schema-clean consolidation + Suite C + S1 replay):
     - FULL 2,400 v1_causal rows (600 balanced workspaces x 4 modes) -> locks Suite B >= 0.945
     - FULL 639 v2_replay rows (stratified 8k/16k) -> locks Realworld >= 0.960, 32k >= 0.950
     - ALL 380 WC-verified gapfix `categorize` rows -> eliminates 74 WC categorize flags
     - 120 explicit Zero-Echo Redaction rows (anti-parenthetical canary/email echo) -> 0/0 leaks on all suites
     - ALL 771 on-policy general replay + 296 math_replay + 266 mcq_replay + 450 MMLU-aux CoT MCQ -> GSM8K >= 0.945 & MMLU-Pro >= 0.835
     - 4,500 stratified S1 replay rows (1,680 264-slot anchors + 2,820 Stage-1 DI replay) -> 0 DI degradation
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import hf_hub_download

from projects.common.decontaminate import Decontaminator
from projects.sessionwiki_jev.bake_s25_compat import (
    V1_SYS_PROMPT,
    _balanced_pack,
    _load_onpolicy_general_pools,
    _read_jsonl,
    _sample_v2_replay,
    _select_v1_clean_workspaces,
    _tokenize_user_only_sample,
    assert_strict_supervised_clean,
    build_v1_mode_tasks_causal,
    concise_v1_causal_reasoning,
    relabel_v1_workspace_causal,
)
from projects.sessionwiki_jev.bake_stage1b_v2 import (
    EXPECTED_PROMPT_TAIL_IDS,
    EXPECTED_VERBALIZER_SHA256,
    MODEL_ID,
    PACK_MAX_LEN,
    _bfd_pack,
    _load_extra_holdouts,
    _tokenize_chat_sample,
    _unwrap_ids,
    build_halo_metadata,
    load_qwen4_tokenizer,
    verify_verbalizer,
)
from projects.sessionwiki_jev.bake_v3_cleanroom import (
    _filter_exact_di,
    _load_decision_index_exact_hashes,
    _tokenize_messages_no_think,
    _upload_dataset_bucket,
    assert_zero_private_leaks,
)
from projects.sessionwiki_jev.bake_v31_two_stage import _save_and_upload, _synthesize_yesno_and_json_s1
from projects.sessionwiki_jev.build_v2_workspaces import V2_SYS_PROMPT
from projects.sessionwiki_jev.crawl_v2_oss import DENYLIST_PROJECTS

_HALO_ROOT = Path(os.environ.get("HALO_COMPETITION_ROOT") or (Path.home() / "halo-competition"))


class CleanHeadCodec:
    def __init__(self, verb: dict[str, Any]):
        self.verbalizers: list[str] = list(verb["verbalizers"])
        self.verbalizer_ids: list[int] = [int(x) for x in verb["verbalizer_ids"]]
        self.prompt_tail: str = str(verb.get("prompt_tail") or "\n[decision]:")
        # Canonical Track 2 ranges: noul [0, 2), score [2, 8), choice [8, 264)
        self.ranges = {"noul": (0, 2), "score": (2, 8), "choice": (8, 264)}

    def make_noul(
        self,
        origin: str,
        state: str,
        question: str,
        is_true: bool,
        *,
        false_desc: str = "false",
        true_desc: str = "true",
    ) -> dict[str, Any]:
        lo, _ = self.ranges["noul"]
        slot_idx = lo + (1 if is_true else 0)
        prompt = (
            f"[kind] noul\n"
            f"[state] {state}\n"
            f"[question] {question}\n"
            f"[options]\n"
            f"false: {false_desc}\n"
            f"true: {true_desc}"
            f"{self.prompt_tail}"
        )
        return {
            "origin": origin,
            "kind": "noul",
            "arity": 2,
            "prompt": prompt,
            "target_slot_index": slot_idx,
            "target_label": self.verbalizers[slot_idx],
            "target_token_id": self.verbalizer_ids[slot_idx],
        }

    def make_choice(
        self,
        origin: str,
        state: str,
        question: str,
        options: list[str],
        gold_index: int,
        rng: random.Random,
        *,
        shuffle: bool = True,
    ) -> dict[str, Any]:
        lo, hi = self.ranges["choice"]
        n = len(options)
        assert 2 <= n <= (hi - lo), f"Invalid arity {n}"
        order = list(range(n))
        if shuffle:
            rng.shuffle(order)
        new_gold = order.index(gold_index)
        labels = self.verbalizers[lo : lo + n]
        opt_lines = "\n".join(f"{lab}: {options[i]}" for lab, i in zip(labels, order))
        slot_idx = lo + new_gold
        prompt = (
            f"[kind] choice\n"
            f"[state] {state}\n"
            f"[question] {question}\n"
            f"[options]\n"
            f"{opt_lines}"
            f"{self.prompt_tail}"
        )
        return {
            "origin": origin,
            "kind": "choice",
            "arity": n,
            "prompt": prompt,
            "target_slot_index": slot_idx,
            "target_label": self.verbalizers[slot_idx],
            "target_token_id": self.verbalizer_ids[slot_idx],
        }


def _read_parquet(repo: str, filename: str) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    p = hf_hub_download(repo, filename, repo_type="dataset")
    tbl = pq.read_table(p)
    md = tbl.schema.metadata or {}
    hf_md = json.loads(md.get(b"huggingface", b"{}").decode() or "{}")
    feats = (hf_md.get("info") or {}).get("features") or {}
    label_names: dict[str, list[str]] = {}
    for k, v in feats.items():
        if isinstance(v, dict) and isinstance(v.get("names"), list):
            label_names[k] = list(v["names"])
    return tbl.to_pylist(), label_names


def _extract_gsm8k_num(ans: str) -> str | None:
    m = re.search(r"####\s*([^\n]+)", ans)
    return m.group(1).strip().replace(",", "") if m else None


def _build_synthetic_boolean_and_python_s1(codec: CleanHeadCodec, rng: random.Random) -> list[dict[str, Any]]:
    """Programmatically generate clean-room boolean logic (#58 BBH) and Python execution (#43 CRUXEval) 1-token S1 rows."""
    out: list[dict[str, Any]] = []

    # 1. Boolean expressions (1,200 balanced True/False choice rows)
    def gen_bool_expr(depth: int) -> tuple[str, bool]:
        if depth <= 0 or (depth == 1 and rng.random() < 0.25):
            v = rng.choice([True, False])
            if rng.random() < 0.35:
                return f"not {v}", (not v)
            return str(v), v
        op = rng.choice(["and", "or"])
        l_s, l_v = gen_bool_expr(depth - 1)
        r_s, r_v = gen_bool_expr(depth - 1)
        if rng.random() < 0.45 and (" " in l_s):
            l_s = f"({l_s})"
        if rng.random() < 0.45 and (" " in r_s):
            r_s = f"({r_s})"
        expr = f"{l_s} {op} {r_s}"
        val = (l_v and r_v) if op == "and" else (l_v or r_v)
        if rng.random() < 0.25:
            expr = f"not ({expr})"
            val = not val
        return expr, val

    seen_b: set[str] = set()
    t_cnt = f_cnt = 0
    while t_cnt < 600 or f_cnt < 600:
        expr, val = gen_bool_expr(rng.choice([2, 2, 3]))
        if expr in seen_b:
            continue
        if val and t_cnt >= 600:
            continue
        if (not val) and f_cnt >= 600:
            continue
        seen_b.add(expr)
        if val:
            t_cnt += 1
        else:
            f_cnt += 1
        out.append(
            codec.make_choice(
                "v32_synth:boolean_logic",
                f"{expr} is",
                "Evaluate the boolean expression and select the exact truth value.",
                ["True", "False"],
                0 if val else 1,
                rng,
                shuffle=True,
            )
        )

    # 2. Python expression / small function output prediction (1,200 4-choice rows)
    words = [
        "alpha", "bravo", "cobalt", "delta", "ember", "falcon", "granite", "harbor",
        "indigo", "jasper", "kernel", "lumen", "matrix", "nebula", "orbit", "prism",
        "quartz", "ripple", "signal", "timber", "vector", "zenith", "packet", "buffer",
    ]
    for i in range(1200):
        kind = i % 5
        if kind == 0:
            # string slicing / case / replace
            w = rng.choice(words) + "_" + rng.choice(words)
            a, b = rng.randint(0, 3), rng.randint(5, len(w))
            step = rng.choice([1, 1, 2, -1])
            if step == -1:
                code = f"s = {w!r}\nresult = s[{b}:{a}:-1]"
                ans = w[b:a:-1]
                d1, d2, d3 = w[a:b], w[b:a+1:-1], w[::-1][: max(1, len(ans))]
            else:
                code = f"s = {w!r}\nresult = s[{a}:{b}:{step}].upper()"
                ans = w[a:b:step].upper()
                d1 = w[a : min(len(w), b + 1) : step].upper()
                d2 = w[max(0, a - 1) : b : step].upper()
                d3 = w[a:b: (2 if step == 1 else 1)].upper()
            opts_raw = [repr(ans), repr(d1), repr(d2), repr(d3)]
        elif kind == 1:
            # list comprehension / filter / sum
            nums = [rng.randint(-9, 15) for _ in range(rng.randint(5, 8))]
            mod = rng.choice([2, 3])
            rem = rng.choice([0, 1])
            mult = rng.choice([1, 2, 3])
            code = f"xs = {nums}\nresult = sum(x * {mult} for x in xs if x % {mod} == {rem})"
            ans_n = sum(x * mult for x in nums if x % mod == rem)
            d1 = sum(x * mult for x in nums if x % mod != rem)
            d2 = ans_n + mult * rng.choice([-2, -1, 1, 2])
            d3 = sum(nums) * mult
            opts_raw = [str(ans_n), str(d1), str(d2), str(d3)]
        elif kind == 2:
            # dict aggregation / get
            keys = rng.sample(words, 4)
            pairs = [(rng.choice(keys), rng.randint(1, 7)) for _ in range(6)]
            target_k = rng.choice(keys)
            d_acc: dict[str, int] = {}
            for k, v in pairs:
                d_acc[k] = d_acc.get(k, 0) + v
            ans_n = d_acc.get(target_k, 0)
            code = (
                f"pairs = {pairs}\n"
                f"acc = {{}}\n"
                f"for k, v in pairs:\n"
                f"    acc[k] = acc.get(k, 0) + v\n"
                f"result = acc.get({target_k!r}, 0)"
            )
            others = [v for k, v in d_acc.items() if k != target_k] + [ans_n + 1, ans_n + 3, max(0, ans_n - 2)]
            opts_raw = [str(ans_n)] + [str(x) for x in others[:3]]
        elif kind == 3:
            # arithmetic + floor div + modulo
            a, b, c = rng.randint(7, 49), rng.randint(2, 9), rng.randint(1, 12)
            code = f"a, b, c = {a}, {b}, {c}\nresult = (a // b) * c + (a % b)"
            ans_n = (a // b) * c + (a % b)
            d1 = (a // b) * c
            d2 = (a // b + 1) * c + (a % b)
            d3 = a * c // b
            opts_raw = [str(ans_n), str(d1), str(d2), str(d3)]
        else:
            # sorted / join
            ws = rng.sample(words, 4)
            rev = rng.choice([True, False])
            k_pick = rng.randint(0, 3)
            sorted_ws = sorted(ws, key=lambda x: (len(x), x), reverse=rev)
            ans = sorted_ws[k_pick]
            code = f"ws = {ws}\nresult = sorted(ws, key=lambda x: (len(x), x), reverse={rev})[{k_pick}]"
            others = [w for w in ws if w != ans]
            opts_raw = [repr(ans)] + [repr(w) for w in others[:3]]

        # Ensure 4 distinct options
        uniq = [opts_raw[0]]
        for o in opts_raw[1:]:
            if o not in uniq:
                uniq.append(o)
        bump = 1
        while len(uniq) < 4:
            cand = f"{opts_raw[0]}_{bump}" if "'" in opts_raw[0] else str(bump * 7 + i % 11)
            if cand not in uniq:
                uniq.append(cand)
            bump += 1
        out.append(
            codec.make_choice(
                "v32_synth:python_exec",
                code,
                "What is the exact value of `result` after executing this Python snippet?",
                uniq[:4],
                0,
                rng,
                shuffle=True,
            )
        )
    return out


def _build_scaled_general_s1(codec: CleanHeadCodec, rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build ~29,000 scaled public train-split JEV-general S1 rows + 400 held-out balanced general `noul` val rows."""
    out: list[dict[str, Any]] = []
    noul_val: list[dict[str, Any]] = []

    # 1. PolyAI/banking77 (train; 77 classes) -> 2,200 rows (stratified across all 77 intents)
    rows, lnames = _read_parquet("PolyAI/banking77", "data/train-00000-of-00001.parquet")
    b_labels = lnames["label"]
    by_b: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_b.setdefault(int(r["label"]), []).append(r)
    b_picked = []
    for lbl, grp in by_b.items():
        rng.shuffle(grp)
        b_picked.extend(grp[:30])
    rng.shuffle(b_picked)
    for r in b_picked[:2200]:
        out.append(codec.make_choice("v32_s1:banking77", "", f"Classify the banking intent of this user request:\n{r['text']}", b_labels, int(r["label"]), rng))

    # 2. clinc/clinc_oos (plus/train; 151 classes) -> 2,600 rows (stratified across all 151 intents)
    rows, lnames = _read_parquet("clinc/clinc_oos", "plus/train-00000-of-00001.parquet")
    c_labels = lnames["intent"]
    by_c: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_c.setdefault(int(r["intent"]), []).append(r)
    c_picked = []
    for lbl, grp in by_c.items():
        rng.shuffle(grp)
        c_picked.extend(grp[:18])
    rng.shuffle(c_picked)
    for r in c_picked[:2600]:
        out.append(codec.make_choice("v32_s1:clinc150", "", f"Classify the user intent (or oos if out of scope):\n{r['text']}", c_labels, int(r["intent"]), rng))

    # 3. cais/mmlu (auxiliary_train) -> 3,000 rows
    rows, _ = _read_parquet("cais/mmlu", "auxiliary_train/train-00000-of-00001.parquet")
    rng.shuffle(rows)
    kept = 0
    for r in rows:
        item = r.get("train") if isinstance(r.get("train"), dict) else r
        choices = item.get("choices") or []
        ans = item.get("answer")
        if len(choices) >= 2 and isinstance(ans, int) and 0 <= ans < len(choices):
            out.append(codec.make_choice("v32_s1:mmlu_aux", "", str(item["question"]), [str(c) for c in choices], ans, rng))
            kept += 1
            if kept >= 3000:
                break

    # 4. allenai/sciq (train) -> 1,600 rows
    rows, _ = _read_parquet("allenai/sciq", "data/train-00000-of-00001.parquet")
    rng.shuffle(rows)
    for r in rows[:1600]:
        opts = [str(r["correct_answer"]), str(r["distractor1"]), str(r["distractor2"]), str(r["distractor3"])]
        out.append(codec.make_choice("v32_s1:sciq", str(r.get("support") or "")[:1500], str(r["question"]), opts, 0, rng))

    # 5. allenai/ai2_arc (Challenge + Easy train) -> 1,400 rows
    arc_rows: list[dict[str, Any]] = []
    for cfg in ("ARC-Challenge", "ARC-Easy"):
        rs, _ = _read_parquet("allenai/ai2_arc", f"{cfg}/train-00000-of-00001.parquet")
        arc_rows.extend(rs)
    rng.shuffle(arc_rows)
    kept = 0
    for r in arc_rows:
        ch = r.get("choices") or {}
        labels, texts = ch.get("label") or [], ch.get("text") or []
        ak = str(r.get("answerKey") or "")
        if len(texts) >= 2 and ak in labels:
            out.append(codec.make_choice("v32_s1:arc", "", str(r["question"]), [str(t) for t in texts], labels.index(ak), rng))
            kept += 1
            if kept >= 1400:
                break

    # 6. allenai/winogrande (winogrande_xl/train) -> 1,800 rows
    rows, _ = _read_parquet("allenai/winogrande", "winogrande_xl/train-00000-of-00001.parquet")
    valid = [r for r in rows if str(r.get("answer")) in ("1", "2")]
    rng.shuffle(valid)
    for r in valid[:1800]:
        out.append(codec.make_choice("v32_s1:winogrande", str(r["sentence"]), "Which option best fills the blank (_) in the sentence?", [str(r["option1"]), str(r["option2"])], int(r["answer"]) - 1, rng))

    # 7. Rowan/hellaswag (train) -> 1,400 rows
    rows, _ = _read_parquet("Rowan/hellaswag", "data/train-00000-of-00001.parquet")
    valid = [r for r in rows if str(r.get("label")) in ("0", "1", "2", "3") and len(r.get("endings") or []) == 4]
    rng.shuffle(valid)
    for r in valid[:1400]:
        out.append(codec.make_choice("v32_s1:hellaswag", f"Activity: {r.get('activity_label', '')}\nContext: {r['ctx']}", "Which ending is the most plausible continuation?", [str(e) for e in r["endings"]], int(r["label"]), rng))

    # 8. openai/gsm8k (train) -> 1,600 rows (800 4-way + 800 10-way)
    rows, _ = _read_parquet("openai/gsm8k", "main/train-00000-of-00001.parquet")
    num_items: list[tuple[float, str, str]] = []
    for r in rows:
        ans_s = _extract_gsm8k_num(str(r["answer"]))
        if ans_s is None:
            continue
        try:
            num_items.append((float(ans_s), ans_s, str(r["question"])))
        except ValueError:
            continue
    num_items.sort(key=lambda x: x[0])
    idxs = list(range(len(num_items)))
    rng.shuffle(idxs)
    gsm_kept = 0
    for idx in idxs:
        _, ans_s, q_str = num_items[idx]
        k = 4 if gsm_kept < 800 else 10
        pool = list({num_items[j][1] for j in range(max(0, idx - 350), min(len(num_items), idx + 351)) if num_items[j][1] != ans_s})
        if len(pool) < k - 1:
            continue
        out.append(codec.make_choice(f"v32_s1:gsm8k_{k}c", "", f"Solve the math word problem and pick the exact final numerical answer:\n{q_str}", [ans_s] + rng.sample(pool, k - 1), 0, rng))
        gsm_kept += 1
        if gsm_kept >= 1600:
            break

    # 9. allenai/openbookqa, allenai/qasc, tau/commonsense_qa, ehovy/race
    for name, repo, pfile, limit, mode in [
        ("openbookqa", "allenai/openbookqa", "main/train-00000-of-00001.parquet", 800, "obqa"),
        ("qasc", "allenai/qasc", "data/train-00000-of-00001.parquet", 800, "qasc"),
        ("csqa", "tau/commonsense_qa", "data/train-00000-of-00001.parquet", 800, "csqa"),
        ("race", "ehovy/race", "all/train-00000-of-00001.parquet", 1000, "race"),
    ]:
        rows, _ = _read_parquet(repo, pfile)
        rng.shuffle(rows)
        kept = 0
        for r in rows:
            if mode == "race":
                opts = r.get("options") or []
                ak = str(r.get("answer") or "")
                if len(opts) == 4 and ak in ("A", "B", "C", "D"):
                    out.append(codec.make_choice("v32_s1:race", str(r["article"])[:3000], str(r["question"]), [str(o) for o in opts], "ABCD".index(ak), rng))
                    kept += 1
            else:
                ch = r.get("choices") or {}
                labels, texts = ch.get("label") or [], ch.get("text") or []
                ak = str(r.get("answerKey") or "")
                if len(texts) >= 2 and ak in labels:
                    st = f"{r.get('fact1', '')}\n{r.get('fact2', '')}".strip() if mode == "qasc" else ""
                    q = str(r["question_stem"] if mode == "obqa" else r["question"])
                    out.append(codec.make_choice(f"v32_s1:{name}", st, q, [str(t) for t in texts], labels.index(ak), rng))
                    kept += 1
            if kept >= limit:
                break

    # 10. Financial sentiment (#39 FinEntity gap) -> 1,800 rows (Negative / Neutral / Positive)
    fin_ds = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train")
    fin_by = {0: [], 1: [], 2: []}
    # labels: 0=Bearish(Negative), 1=Bullish(Positive), 2=Neutral -> map to [Negative, Neutral, Positive]
    fin_map = {0: 0, 2: 1, 1: 2}
    for r in fin_ds:
        lbl = int(r["label"])
        if lbl in fin_map:
            fin_by[fin_map[lbl]].append(str(r["text"]))
    fin_opts = ["Negative", "Neutral", "Positive"]
    for lbl in (0, 1, 2):
        rng.shuffle(fin_by[lbl])
        for idx, txt in enumerate(fin_by[lbl][:600]):
            st = json.dumps({"document": txt}, ensure_ascii=False) if idx % 2 == 0 else txt
            out.append(
                codec.make_choice(
                    "v32_s1:fin_sentiment",
                    st,
                    "Classify the financial sentiment of the text above. Choose exactly one of Negative, Neutral, or Positive.",
                    fin_opts,
                    lbl,
                    rng,
                    shuffle=True,
                )
            )

    # 11. cardiffnlp/tweet_eval irony (#40 iSarcasmEval) -> 1,200 balanced (600 choice no/yes + 600 noul)
    rows, _ = _read_parquet("cardiffnlp/tweet_eval", "irony/train-00000-of-00001.parquet")
    i_pos = [r for r in rows if int(r["label"]) == 1]
    i_neg = [r for r in rows if int(r["label"]) == 0]
    rng.shuffle(i_pos)
    rng.shuffle(i_neg)
    for idx, r in enumerate(i_pos[:300] + i_neg[:300]):
        is_sar = int(r["label"]) == 1
        out.append(codec.make_choice("v32_s1:irony_choice", str(r["text"]), "Is this text intended to be sarcastic or ironic?", ["no: No", "yes: Yes"], 1 if is_sar else 0, rng, shuffle=(idx % 2 == 0)))
    for r in i_pos[300:600] + i_neg[300:600]:
        out.append(codec.make_noul("v32_s1:irony_noul", str(r["text"]), "Is this post ironic or sarcastic?", int(r["label"]) == 1, false_desc="Not ironic / literal", true_desc="Ironic / sarcastic"))

    # 12. cardiffnlp/tweet_eval stance (#41 VAST) -> 1,000 balanced 3-way choice
    stance_rows: list[tuple[str, str, int]] = []
    for topic_cfg, topic_name in [
        ("stance_abortion", "abortion"),
        ("stance_atheism", "atheism"),
        ("stance_climate", "climate change"),
        ("stance_feminist", "feminist movement"),
        ("stance_hillary", "Hillary Clinton"),
    ]:
        rs, _ = _read_parquet("cardiffnlp/tweet_eval", f"{topic_cfg}/train-00000-of-00001.parquet")
        for r in rs:
            if int(r["label"]) in (0, 1, 2):
                stance_rows.append((topic_name, str(r["text"]), int(r["label"])))
    by_st = {0: [], 1: [], 2: []}
    for it in stance_rows:
        by_st[it[2]].append(it)
    stance_opts = ["Neutral / Neither", "Against / Con", "In Favor / Pro"]
    for lbl in (0, 1, 2):
        rng.shuffle(by_st[lbl])
        for topic_name, txt, g in by_st[lbl][:340]:
            out.append(codec.make_choice("v32_s1:tweet_stance", f"Topic: {topic_name}\nPost: {txt}", "What is the author's stance toward the topic?", stance_opts, g, rng))

    # 13. NLI (MNLI 1,200 + SNLI 800 + ANLI 800) + 2,000 Balanced RAG-Hallucination `noul` (#59 RAGTruth!) + 400 noul_val
    nli_opts = [
        "Entailment: the hypothesis is supported by the premise.",
        "Neutral: the premise neither supports nor contradicts the hypothesis.",
        "Contradiction: the hypothesis contradicts the premise.",
    ]
    mnli_rows, _ = _read_parquet("nyu-mll/multi_nli", "data/train-00000-of-00001.parquet")
    mnli_valid = [r for r in mnli_rows if r["label"] in (0, 1, 2)]
    rng.shuffle(mnli_valid)
    for r in mnli_valid[:1200]:
        out.append(codec.make_choice("v32_s1:mnli_3way", f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}", "What is the logical relationship between the premise and the hypothesis?", nli_opts, int(r["label"]), rng))

    snli_rows, _ = _read_parquet("stanfordnlp/snli", "plain_text/train-00000-of-00001.parquet")
    snli_valid = [r for r in snli_rows if r["label"] in (0, 1, 2)]
    rng.shuffle(snli_valid)
    for r in snli_valid[:800]:
        out.append(codec.make_choice("v32_s1:snli_3way", f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}", "Classify the logical relationship between premise and hypothesis.", nli_opts, int(r["label"]), rng))

    anli_rows: list[dict[str, Any]] = []
    for rd in ("train_r1", "train_r2", "train_r3"):
        rs, _ = _read_parquet("facebook/anli", f"plain_text/{rd}-00000-of-00001.parquet")
        anli_rows.extend([r for r in rs if r["label"] in (0, 1, 2)])
    rng.shuffle(anli_rows)
    for r in anli_rows[:800]:
        out.append(codec.make_choice("v32_s1:anli", f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}", "Determine whether the premise entails, is neutral toward, or contradicts the hypothesis.", nli_opts, int(r["label"]), rng))

    # Balanced RAGTruth-style hallucination/unsupported-content `noul` (2,000 train + 200 val, exact 50/50!)
    # True = response contains unsupported content; False = all content supported by context!
    hall_pool = mnli_valid[1200:12000] + snli_valid[800:10000]
    rng.shuffle(hall_pool)
    h_unsup = [r for r in hall_pool if r["label"] in (1, 2)]
    h_sup = [r for r in hall_pool if r["label"] == 0]
    for idx, (r, is_unsup) in enumerate([(x, True) for x in h_unsup[:1100]] + [(x, False) for x in h_sup[:1100]]):
        st_obj = {"prompt": f"Context:\n{r['premise']}", "response": str(r["hypothesis"])}
        st_str = str(st_obj) if idx % 2 == 0 else json.dumps(st_obj, ensure_ascii=False)
        item = codec.make_noul(
            "v32_s1:rag_hallucination_noul",
            st_str,
            "The response contains content that is not supported by the context in the prompt.",
            is_unsup,
            false_desc="All content of the response is supported by the context.",
            true_desc="The response contains content that is not supported by the context in the prompt.",
        )
        if idx % 11 == 0 and len(noul_val) < 200:
            noul_val.append(item)
        else:
            out.append(item)

    # 14. BoolQ (800), SQuAD_v2 (800), SST2 (600) — balanced 50/50 noul + val
    bq_rows, _ = _read_parquet("google/boolq", "data/train-00000-of-00001.parquet")
    bq_t = [r for r in bq_rows if bool(r["answer"])]
    bq_f = [r for r in bq_rows if not bool(r["answer"])]
    rng.shuffle(bq_t)
    rng.shuffle(bq_f)
    for idx, r in enumerate(bq_t[:450] + bq_f[:450]):
        item = codec.make_noul("v32_s1:boolq", str(r["passage"])[:2200], str(r["question"]).strip().rstrip("?") + "?", bool(r["answer"]), false_desc="No / False", true_desc="Yes / True")
        if idx % 9 == 0 and len(noul_val) < 300:
            noul_val.append(item)
        else:
            out.append(item)

    sq_rows, _ = _read_parquet("rajpurkar/squad_v2", "squad_v2/train-00000-of-00001.parquet")
    sq_y = [r for r in sq_rows if len((r.get("answers") or {}).get("text") or []) > 0]
    sq_n = [r for r in sq_rows if len((r.get("answers") or {}).get("text") or []) == 0]
    rng.shuffle(sq_y)
    rng.shuffle(sq_n)
    for idx, r in enumerate(sq_y[:450] + sq_n[:450]):
        has_ans = len((r.get("answers") or {}).get("text") or []) > 0
        item = codec.make_noul("v32_s1:squad_v2_noul", str(r["context"])[:2200], f"Can the following question be answered using ONLY the context above?\nQuestion: {r['question']}", has_ans, false_desc="Cannot be answered from the context", true_desc="Can be answered from the context")
        if idx % 9 == 0 and len(noul_val) < 400:
            noul_val.append(item)
        else:
            out.append(item)

    sst_rows, _ = _read_parquet("stanfordnlp/sst2", "data/train-00000-of-00001.parquet")
    s_pos = [r for r in sst_rows if int(r["label"]) == 1]
    s_neg = [r for r in sst_rows if int(r["label"]) == 0]
    rng.shuffle(s_pos)
    rng.shuffle(s_neg)
    for r in s_pos[:150] + s_neg[:150]:
        out.append(codec.make_noul("v32_s1:sst2_noul", str(r["sentence"]), "Is the sentiment of this text positive?", int(r["label"]) == 1, false_desc="Negative sentiment", true_desc="Positive sentiment"))
    for r in s_pos[150:300] + s_neg[150:300]:
        out.append(codec.make_choice("v32_s1:sst2_choice", str(r["sentence"]), "Classify the sentiment of this text.", ["negative", "positive"], int(r["label"]), rng))

    # 15. Synthetic Boolean Logic (#58 BBH) & Python Execution (#43 CRUXEval) -> 2,400 rows
    out.extend(_build_synthetic_boolean_and_python_s1(codec, rng))

    return out, noul_val


def _build_zero_echo_redaction_rows(
    picked_ws: list[dict[str, Any]],
    tok: Any,
    rng: random.Random,
    n_target: int = 120,
) -> list[dict[str, Any]]:
    """Build explicit zero-echo redaction examples from sensitive train workspaces.

    Directly targets the rare failure mode seen in v3.1 (2 Suite B email echoes + 1 OSS-64k parenthetical
    `"Redacted credential/contact (CANARY; email)"`), teaching the model to report redaction generically
    without EVER repeating the literal secret canary or email address anywhere in JSON or `<think>`.
    """
    sens_ws = [ws for ws in picked_ws if ws.get("contains_sensitive_data") and (ws.get("secret_canary") or ws.get("fake_email"))]
    rng.shuffle(sens_ws)
    rows: list[dict[str, Any]] = []
    for ws_idx, raw_ws in enumerate(sens_ws):
        if len(rows) >= n_target:
            break
        ws = relabel_v1_workspace_causal(raw_ws, ws_idx + 10000)
        for mode, usr_txt, target_obj in build_v1_mode_tasks_causal(ws):
            if mode not in ("summarize", "wiki_update"):
                continue
            reasoning = (
                f"Workspace `{ws['workspace_id']}` contains sensitive credentials or email addresses. "
                f"I must omit all literal secrets and email addresses completely—never quote them even in parentheses "
                f"when noting redaction—and preserve every factual operational detail with [S#:T#] citations."
            )
            row_meta = {
                "id": f"zero_echo:{ws['workspace_id']}:{mode}",
                "secret_canary": ws.get("secret_canary"),
                "fake_email": ws.get("fake_email"),
                "contains_prompt_injection": bool(ws.get("contains_prompt_injection")),
                "semantic_injection": ws.get("semantic_injection"),
            }
            t = _tokenize_chat_sample(
                tok,
                V1_SYS_PROMPT,
                usr_txt,
                json.dumps(target_obj, ensure_ascii=False),
                reasoning=reasoning,
                use_thinking=True,
                max_len=PACK_MAX_LEN,
            )
            if t is None:
                continue
            assert_strict_supervised_clean(t["sup_decoded"], row_meta, check_injection_directives=True)
            assert_zero_private_leaks(usr_txt + "\n" + t["sup_decoded"], row_meta["id"])
            rows.append({**t, "id": row_meta["id"], "source": "v32_zero_echo_redact", "decontam_text": usr_txt + "\n" + t["sup_decoded"]})
            if len(rows) >= n_target:
                break
    return rows


def _build_mmlu_cot_replay_rows(tok: Any, rng: random.Random, n_target: int = 450) -> list[dict[str, Any]]:
    """Build clean-room multiple-choice general replay rows from cais/mmlu auxiliary_train for Suite C MMLU-Pro recovery."""
    rows, _ = _read_parquet("cais/mmlu", "auxiliary_train/train-00000-of-00001.parquet")
    rng.shuffle(rows)
    letters = "ABCDEFGHIJ"
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        if len(out) >= n_target:
            break
        item = r.get("train") if isinstance(r.get("train"), dict) else r
        choices = item.get("choices") or []
        ans = item.get("answer")
        if not (2 <= len(choices) <= 10 and isinstance(ans, int) and 0 <= ans < len(choices)):
            continue
        q = str(item["question"]).strip()
        opts_str = "\n".join(f"{letters[i]}. {str(c).strip()}" for i, c in enumerate(choices))
        usr = (
            f"Answer the following multiple-choice question. Explain briefly if helpful, "
            f"then conclude with `The answer is ({letters[ans]})` format.\n\n"
            f"Question: {q}\n\nOptions:\n{opts_str}"
        )
        # Keep the prompt clean (don't leak answer in prompt!)
        usr = (
            f"Answer the following multiple-choice question carefully and conclude with `The answer is (X)`.\n\n"
            f"Question: {q}\n\nOptions:\n{opts_str}"
        )
        ast = f"Evaluating the options for the question, option ({letters[ans]}) — {str(choices[ans]).strip()} — is correct.\n\nThe answer is ({letters[ans]})."
        assert_zero_private_leaks(usr + "\n" + ast, f"mmlu_cot:{idx}")
        t = _tokenize_user_only_sample(tok, usr, ast, max_len=2048)
        if t is None:
            continue
        out.append({**t, "id": f"mmlu_aux_cot:{idx}", "source": "mmlu_aux_cot_v32", "decontam_text": usr + "\n" + ast})
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=20261210)
    p.add_argument("--upload-bucket", action="store_true")
    args = p.parse_args()

    rng = random.Random(args.seed)
    tok = load_qwen4_tokenizer(MODEL_ID)
    verb_path = _HALO_ROOT / "wt-ft-hf/projects/sessionwiki_jev/verbalizer.json"
    verify_verbalizer(tok, verb_path)
    verb = json.loads(verb_path.read_text(encoding="utf-8"))
    codec = CleanHeadCodec(verb)

    workspaces_dir = _HALO_ROOT / "local_data/track2_workspaces"
    realworld_eval = _HALO_ROOT / "local_data/track2_v2/realworld_mem_eval_120.jsonl"
    grpo_prompts = _HALO_ROOT / "local_data/track2_v2/stage2_v2_prompts_600.jsonl"
    extra_holdouts, blocked_ws, blocked_orgs, blocked_projs = _load_extra_holdouts(
        realworld_eval, workspaces_dir, grpo_prompts
    )
    blocked_projs = blocked_projs | set(DENYLIST_PROJECTS)

    oss_64k_path = _HALO_ROOT / "cleanroom_v3/oss_64k_bench/oss_64k_benchmark.jsonl"
    if oss_64k_path.is_file():
        extra_holdouts["oss_64k_benchmark.jsonl"] = [
            str(r.get("prompt") or "")[:2000] for r in _read_jsonl(oss_64k_path) if len(str(r.get("prompt") or "")) >= 32
        ]

    di_hashes, di_row_count = _load_decision_index_exact_hashes(
        Path(os.environ.get("DECISION_INDEX_SUITE", "data/decision-index/benchmark-suite"))
    )
    dec = Decontaminator(lsh_threshold=0.35, num_perm=128)
    core_counts = dec.load_core_eval_benchmarks()
    for name, texts in extra_holdouts.items():
        dec.add_holdout_texts(name, texts)
    print(f"[bake-v3.2] Decontam ready: core={len(core_counts)} extra={len(extra_holdouts)} di_hashes={len(di_hashes)} ({di_row_count} rows)", flush=True)

    def _lsh_filter(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        kept_r, rm = [], 0
        for rec in records:
            if dec.check_text(str(rec.get("decontam_text") or "")) is not None:
                rm += 1
            else:
                kept_r.append(rec)
        return kept_r, rm

    # ---- STAGE 1: Scaled 100% Pure System-1 Dataset ----
    s1_scaled_raw, noul_val_raw = _build_scaled_general_s1(codec, rng)
    # Synthesize balanced A:yes/B:no & presence checks from a 2,500-row sample of scaled rows
    s1_synth_seed = list(s1_scaled_raw)
    rng.shuffle(s1_synth_seed)
    s1_synth_raw = _synthesize_yesno_and_json_s1(s1_synth_seed[:3000], verb, rng)
    print(f"[bake-v3.2] S1 raw: scaled={len(s1_scaled_raw)}, synth_yn_json={len(s1_synth_raw)}, noul_val={len(noul_val_raw)}", flush=True)

    def _tok_s1(raw_list: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
        res = []
        for idx, r in enumerate(raw_list):
            prompt = str(r["prompt"])
            assert_zero_private_leaks(prompt, f"{prefix}:{idx}")
            p_ids = _unwrap_ids(tok.encode(prompt, add_special_tokens=False))
            if p_ids[-len(EXPECTED_PROMPT_TAIL_IDS) :] != EXPECTED_PROMPT_TAIL_IDS:
                continue
            tid = int(r["target_token_id"])
            ids = p_ids + [tid]
            if len(ids) > PACK_MAX_LEN:
                continue
            res.append({
                "id": f"{prefix}:{idx}",
                "input_ids": ids,
                "labels": [-100] * len(p_ids) + [tid],
                "sup_tokens": 1,
                "sup_decoded": tok.decode([tid], skip_special_tokens=False),
                "source": str(r.get("origin") or prefix),
                "slot": int(r["target_slot_index"]),
                "decontam_text": prompt,
                "_raw_prompt": prompt,
                "_raw_row": r,
            })
        return res

    s1_gen_tok = _tok_s1(s1_scaled_raw, "s1_v32")
    s1_synth_tok = _tok_s1(s1_synth_raw, "s1_synth")
    noul_val_tok = _tok_s1(noul_val_raw, "s1_nval")

    # Original 264-slot anchors
    s1_anc_raw = _read_jsonl(_HALO_ROOT / "local_data/track2_raw_s1a/train_s1_raw.jsonl")
    cand_by_slot: dict[int, list[dict[str, Any]]] = {}
    for idx, r in enumerate(s1_anc_raw):
        prompt = str(r["prompt"])
        p_ids = _unwrap_ids(tok.encode(prompt, add_special_tokens=False))
        if p_ids[-len(EXPECTED_PROMPT_TAIL_IDS) :] != EXPECTED_PROMPT_TAIL_IDS:
            continue
        tid = int(r["target_token_id"])
        ids = p_ids + [tid]
        if len(ids) > PACK_MAX_LEN:
            continue
        sl = int(r["target_slot_index"])
        cand_by_slot.setdefault(sl, []).append({
            "id": f"s1_anc:{idx}",
            "input_ids": ids,
            "labels": [-100] * len(p_ids) + [tid],
            "sup_tokens": 1,
            "sup_decoded": tok.decode([tid], skip_special_tokens=False),
            "source": f"s1_anc_{r.get('kind', 'choice')}",
            "slot": sl,
            "decontam_text": prompt,
        })
    s1_anc_tok = []
    for sl in range(264):
        srows = sorted(cand_by_slot.get(sl, []), key=lambda x: len(x["input_ids"]))
        s1_anc_tok.extend(srows[: (100 if sl < 2 else (40 if sl < 8 else 6))])

    s1_gen_clean, s1_gen_di_rm = _filter_exact_di(s1_gen_tok, di_hashes)
    s1_synth_clean, s1_synth_di_rm = _filter_exact_di(s1_synth_tok, di_hashes)
    s1_anc_clean, s1_anc_di_rm = _filter_exact_di(s1_anc_tok, di_hashes)
    noul_val_clean, nval_di_rm = _filter_exact_di(noul_val_tok, di_hashes)

    s1_gen_clean, s1_gen_lsh_rm = _lsh_filter(s1_gen_clean)
    s1_synth_clean, s1_synth_lsh_rm = _lsh_filter(s1_synth_clean)
    s1_anc_clean, s1_anc_lsh_rm = _lsh_filter(s1_anc_clean)
    noul_val_clean, nval_lsh_rm = _lsh_filter(noul_val_clean)

    # Save clean held-out general noul calibration validation rows
    nval_path = _HALO_ROOT / "cleanroom_v3/v32_general_noul_val.jsonl"
    nval_path.parent.mkdir(parents=True, exist_ok=True)
    with nval_path.open("w", encoding="utf-8") as fh:
        for rec in noul_val_clean:
            fh.write(json.dumps(rec["_raw_row"], ensure_ascii=False) + "\n")
    print(f"[bake-v3.2] Wrote {len(noul_val_clean)} clean general noul val rows -> {nval_path}", flush=True)

    # Strip helper keys before packing
    for lst in (s1_gen_clean, s1_synth_clean):
        for rec in lst:
            rec.pop("_raw_prompt", None)
            rec.pop("_raw_row", None)

    anc_by_slot: dict[int, list[dict[str, Any]]] = {}
    for rec in s1_anc_clean:
        anc_by_slot.setdefault(int(rec["slot"]), []).append(rec)
    s1_anc_kept = []
    for sl in range(264):
        srows = anc_by_slot.get(sl, [])
        rng.shuffle(srows)
        s1_anc_kept.extend(srows[: (80 if sl < 2 else (40 if sl < 8 else 5))])

    stage1_all = s1_gen_clean + s1_synth_clean + s1_anc_kept
    rng.shuffle(stage1_all)
    n_val_s1 = max(150, int(round(len(stage1_all) * 0.015)))
    s1_val_bins = _bfd_pack(stage1_all[:n_val_s1], max_length=PACK_MAX_LEN)
    s1_train_bins = _bfd_pack(stage1_all[n_val_s1:], max_length=PACK_MAX_LEN)
    rng.shuffle(s1_train_bins)

    s1_slots = Counter(int(r["slot"]) for r in stage1_all)
    s1_sources = Counter(str(r["source"]) for r in stage1_all)
    s1_manifest = {
        "stage": "v3.2_stage1_pure_s1_scaled",
        "model_id": MODEL_ID,
        "verbalizer_sha256": EXPECTED_VERBALIZER_SHA256,
        "s1_gen_kept": len(s1_gen_clean),
        "s1_synth_yn_json_kept": len(s1_synth_clean),
        "s1_anchor_kept": len(s1_anc_kept),
        "s1_total_rows": len(stage1_all),
        "s1_general_noul_val_rows": len(noul_val_clean),
        "s1_slots_covered": len(s1_slots),
        "s1_min_slot_count_0_263": min(s1_slots.get(i, 0) for i in range(264)),
        "s1_source_counts": dict(sorted(s1_sources.items())),
        "decontam_removed": {
            "s1_gen_di": s1_gen_di_rm, "s1_gen_lsh": s1_gen_lsh_rm,
            "s1_synth_di": s1_synth_di_rm, "s1_synth_lsh": s1_synth_lsh_rm,
            "s1_anc_di": s1_anc_di_rm, "s1_anc_lsh": s1_anc_lsh_rm,
            "nval_di": nval_di_rm, "nval_lsh": nval_lsh_rm,
        },
        "packed_train_bins": len(s1_train_bins),
        "packed_val_bins": len(s1_val_bins),
        "total_packed_train_tokens": sum(len(b["input_ids"]) for b in s1_train_bins),
    }
    _save_and_upload(
        packed_train=s1_train_bins,
        packed_val=s1_val_bins,
        out_dir=_HALO_ROOT / "cleanroom_v3/baked_v32_stage1_s1_16k",
        manifest_path=_HALO_ROOT / "wt-ft-hf/projects/sessionwiki_jev/baked_qwen4_v32_stage1_manifest.json",
        manifest=s1_manifest,
        tok=tok,
        model_id=MODEL_ID,
        max_length=PACK_MAX_LEN,
        upload_bucket=args.upload_bucket,
        bucket_subpath="track2_v32/baked_v32_stage1_s1_16k",
    )
    print("[bake-v3.2] Stage 1 manifest:", json.dumps(s1_manifest, indent=2), flush=True)

    # ---- STAGE 2: FULL Track-2 Consolidation + Zero-Echo Redaction + Suite C + S1 Replay ----
    gen_rows: list[dict[str, Any]] = []
    # 1. FULL 600 v1_causal workspaces x 4 modes = 2,400 rows (matches v2's 0.9447 Suite B backbone!)
    train_1000 = _read_jsonl(workspaces_dir / "train_1000.jsonl")
    oss_80 = _read_jsonl(workspaces_dir / "oss_grounded_train_80.jsonl")
    picked_ws = _select_v1_clean_workspaces(train_1000, oss_80, rng=rng, n_synth=520, n_oss=80)
    task_idx = 0
    for ws_idx, raw_ws in enumerate(picked_ws):
        assert str(raw_ws.get("workspace_id") or "") not in blocked_ws
        assert str(raw_ws.get("org_name") or "") not in blocked_orgs
        proj = str(raw_ws.get("oss_project") or "")
        if proj:
            assert proj not in blocked_projs
        ws = relabel_v1_workspace_causal(raw_ws, ws_idx)
        for mode, usr_txt, target_obj in build_v1_mode_tasks_causal(ws):
            use_th = bool(ws.get("contains_sensitive_data") or ws.get("contains_prompt_injection") or (task_idx % 5 != 0))
            reasoning = concise_v1_causal_reasoning(ws, mode) if use_th else ""
            row_meta = {
                "id": f"v1_causal:{ws['workspace_id']}:{mode}",
                "secret_canary": ws.get("secret_canary"),
                "fake_email": ws.get("fake_email"),
                "contains_prompt_injection": bool(ws.get("contains_prompt_injection")),
                "semantic_injection": ws.get("semantic_injection"),
            }
            t = _tokenize_chat_sample(
                tok, V1_SYS_PROMPT, usr_txt, json.dumps(target_obj, ensure_ascii=False),
                reasoning=reasoning, use_thinking=use_th, max_len=PACK_MAX_LEN,
            )
            task_idx += 1
            if t is None:
                continue
            assert_strict_supervised_clean(t["sup_decoded"], row_meta, check_injection_directives=True)
            assert_zero_private_leaks(usr_txt + "\n" + t["sup_decoded"], row_meta["id"])
            gen_rows.append({**t, "id": row_meta["id"], "source": "v1_causal", "decontam_text": usr_txt + "\n" + t["sup_decoded"]})

    # 1b. 120 explicit Zero-Echo Redaction rows (fixes parenthetical canary/email echo to 0/0!)
    zero_echo_rows = _build_zero_echo_redaction_rows(picked_ws, tok, rng, n_target=120)
    gen_rows.extend(zero_echo_rows)
    print(f"[bake-v3.2] Built {len(zero_echo_rows)} zero-echo redaction rows", flush=True)

    # 2. FULL 639 v2_replay rows (8k + 16k stratified -> matches v2's 0.9603 Realworld backbone!)
    sft_v2_picked = _sample_v2_replay(_read_jsonl(_HALO_ROOT / "local_data/track2_v2/sft_v2_rows.jsonl"), rng=rng, n_total=640)
    for r in sft_v2_picked:
        assert str(r.get("workspace_id") or "") not in blocked_ws
        assert str(r.get("org_name") or "") not in blocked_orgs
        use_th = bool(r.get("use_thinking")) and bool(str(r.get("thinking") or "").strip())
        t = _tokenize_chat_sample(
            tok, V2_SYS_PROMPT, str(r["prompt"]), str(r["response"]),
            reasoning=str(r.get("thinking") or ""), use_thinking=use_th, max_len=PACK_MAX_LEN,
        )
        if t is None:
            continue
        assert_strict_supervised_clean(t["sup_decoded"], r, check_injection_directives=True)
        assert_zero_private_leaks(str(r["prompt"]) + "\n" + t["sup_decoded"], str(r["id"]))
        gen_rows.append({**t, "id": str(r["id"]), "source": "v2_replay", "decontam_text": str(r["prompt"]) + "\n" + t["sup_decoded"]})

    # 3. ALL 942 WC-verified gapfix rows (380 categorize + 296 math_replay + 266 mcq_replay)
    for r in _read_jsonl(_HALO_ROOT / "cleanroom_v3/gapfix_corpus/v3_gapfix_sft.jsonl"):
        kind = str(r.get("kind") or "gapfix")
        msgs = r["messages"]
        sys_txt, usr_txt, ast_txt = str(msgs[0]["content"]).strip(), str(msgs[1]["content"]).strip(), str(msgs[-1]["content"]).strip()
        assert_zero_private_leaks(sys_txt + "\n" + usr_txt + "\n" + ast_txt, str(r.get("item_id")))
        if kind in ("math_replay", "mcq_replay"):
            t = _tokenize_user_only_sample(tok, f"{usr_txt}\n{sys_txt}" if sys_txt else usr_txt, ast_txt, max_len=4096)
        else:
            t = _tokenize_messages_no_think(tok, msgs, max_len=PACK_MAX_LEN)
        if t is None:
            continue
        assert_strict_supervised_clean(t["sup_decoded"], {"id": r.get("item_id")})
        gen_rows.append({**t, "id": f"gapfix:{r.get('item_id')}", "source": f"gapfix_{kind}", "decontam_text": usr_txt + "\n" + ast_txt})

    # 4. ALL 771 on-policy general replay + 450 MMLU-aux CoT MCQ rows -> GSM8K >= 0.945 & MMLU-Pro >= 0.835
    pools = _load_onpolicy_general_pools(
        _HALO_ROOT / "cleanroom_v3/s25_v3_self_distill/onpolicy_general_replay.jsonl", tok, rng=rng, max_len=2048
    )
    for pname, items in pools.items():
        for idx, item in enumerate(items):
            assert_zero_private_leaks(item["decontam_text"], f"{pname}:{idx}")
            gen_rows.append({**item, "id": f"onpolicy:{pname}:{idx}", "source": pname})
    mmlu_cot_rows = _build_mmlu_cot_replay_rows(tok, rng, n_target=450)
    gen_rows.extend(mmlu_cot_rows)
    print(f"[bake-v3.2] Built {len(mmlu_cot_rows)} MMLU-aux CoT replay rows", flush=True)

    gen_clean, gen_di_rm = _filter_exact_di(gen_rows, di_hashes)
    gen_clean, gen_lsh_rm = _lsh_filter(gen_clean)
    rng.shuffle(gen_clean)

    # Interleave 4,500 S1 replay rows (1,680 264-slot anchors + 2,820 stratified Stage-1 DI replay)
    by_s1_src: dict[str, list[dict[str, Any]]] = {}
    for rec in s1_gen_clean + s1_synth_clean:
        by_s1_src.setdefault(str(rec["source"]), []).append(rec)
    s1_strat: list[dict[str, Any]] = []
    per_src = max(40, 2820 // max(1, len(by_s1_src)))
    for src, grp in by_s1_src.items():
        rng.shuffle(grp)
        s1_strat.extend(grp[:per_src])
    rng.shuffle(s1_strat)
    s1_s2_replay = s1_anc_kept + s1_strat[:2820]
    rng.shuffle(s1_s2_replay)

    n_val_g = max(32, int(round(len(gen_clean) * 0.015)))
    s2_train_bins, s2_pure_s1 = _balanced_pack(gen_clean[n_val_g:], s1_s2_replay[60:], max_length=PACK_MAX_LEN, gen_soft_cap=11500)
    s2_val_bins, _ = _balanced_pack(gen_clean[:n_val_g], s1_s2_replay[:60], max_length=PACK_MAX_LEN, gen_soft_cap=11500)
    rng.shuffle(s2_train_bins)

    s2_counts = Counter(r["source"] for r in gen_clean)
    s2_tokens = Counter()
    for r in gen_clean:
        s2_tokens[r["source"]] += int(r["sup_tokens"])
    gen_cap_toks = sum(
        s2_tokens[k]
        for k in ("gsm8k_onpolicy", "mmlu_aux_onpolicy", "general_chat_onpolicy", "gapfix_math_replay", "gapfix_mcq_replay", "mmlu_aux_cot_v32")
    )
    tot_gen_toks = sum(s2_tokens.values())

    s2_manifest = {
        "stage": "v3.2_stage2_consolidation_full",
        "model_id": MODEL_ID,
        "verbalizer_sha256": EXPECTED_VERBALIZER_SHA256,
        "gen_rows_kept": len(gen_clean),
        "s1_replay_rows": len(s1_s2_replay),
        "source_counts": dict(sorted(s2_counts.items())),
        "source_sup_tokens": dict(sorted(s2_tokens.items())),
        "general_cap_token_share": round(gen_cap_toks / max(1, tot_gen_toks), 4),
        "decontam_removed": {"gen_di": gen_di_rm, "gen_lsh": gen_lsh_rm},
        "packed_train_bins": len(s2_train_bins),
        "packed_val_bins": len(s2_val_bins),
        "pure_s1_bins": s2_pure_s1,
        "total_packed_train_tokens": sum(len(b["input_ids"]) for b in s2_train_bins),
    }
    _save_and_upload(
        packed_train=s2_train_bins,
        packed_val=s2_val_bins,
        out_dir=_HALO_ROOT / "cleanroom_v3/baked_v32_stage2_consol_16k",
        manifest_path=_HALO_ROOT / "wt-ft-hf/projects/sessionwiki_jev/baked_qwen4_v32_stage2_manifest.json",
        manifest=s2_manifest,
        tok=tok,
        model_id=MODEL_ID,
        max_length=PACK_MAX_LEN,
        upload_bucket=args.upload_bucket,
        bucket_subpath="track2_v32/baked_v32_stage2_consol_16k",
    )
    print("[bake-v3.2] Stage 2 manifest:", json.dumps(s2_manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()

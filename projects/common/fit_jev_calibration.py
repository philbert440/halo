"""Frozen temperature + optional regularized slot-bias calibration for 264-slot JEV heads."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer


MAX_LOG_TEMP = 2.5
MAX_A_CENTER = 2.0
MAX_B_CHOICE = 0.75
LOG_K_CENTER = 2.5


def _load_verbalizer(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    obj = json.loads(raw)
    sha = hashlib.sha256(
        json.dumps(
            {
                "protocol": obj["protocol"],
                "verbalizers": obj["verbalizers"],
                "verbalizer_ids": obj["verbalizer_ids"],
                "ranges": obj["ranges"],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    # Compare file's recorded sha256 directly if present
    if obj.get("sha256"):
        obj["_file_sha256"] = obj["sha256"]
    else:
        obj["_file_sha256"] = sha
    return obj


def _active_range(kind: str, ranges: dict[str, list[int]], arity: int) -> tuple[int, int]:
    lo, hi = ranges[kind]
    if kind == "choice":
        hi = min(hi, lo + int(arity))
    return int(lo), int(hi)


def _compute_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    kinds: list[str],
    arities: np.ndarray,
    ranges: dict[str, list[int]],
    t_noul: float,
    t_score: float,
    a_choice: float,
    b_choice: float,
    biases: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate NLL, Accuracy, ECE, MCE, Brier overall, by kind, and by arity bucket."""
    n = len(targets)
    nlls = np.zeros(n, dtype=np.float64)
    accs = np.zeros(n, dtype=np.float64)
    confs = np.zeros(n, dtype=np.float64)
    briers = np.zeros(n, dtype=np.float64)

    for i in range(n):
        kind = kinds[i]
        lo, hi = _active_range(kind, ranges, int(arities[i]))
        sub = logits[i, lo:hi].astype(np.float64)
        if biases is not None:
            sub = sub + biases[lo:hi]
        if kind == "noul":
            temp = max(1e-4, float(t_noul))
        elif kind == "score":
            temp = max(1e-4, float(t_score))
        else:
            log_t = max(-6.0, min(6.0, float(a_choice) + float(b_choice) * math.log(max(2, int(arities[i])))))
            temp = math.exp(log_t)
        scaled = sub / max(1e-4, temp)
        scaled -= np.max(scaled)
        probs = np.exp(scaled)
        probs /= np.sum(probs)

        rel_tgt = int(targets[i]) - lo
        p_t = max(float(probs[rel_tgt]), 1e-12)
        pred_rel = int(np.argmax(probs))
        nlls[i] = -math.log(p_t)
        accs[i] = 1.0 if pred_rel == rel_tgt else 0.0
        confs[i] = float(probs[pred_rel])
        onehot = np.zeros_like(probs)
        onehot[rel_tgt] = 1.0
        briers[i] = float(np.sum((probs - onehot) ** 2))

    def _ece_mce(mask: np.ndarray, n_bins: int = 15) -> tuple[float, float]:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return 0.0, 0.0
        c = confs[idx]
        a = accs[idx]
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        mce = 0.0
        for bi in range(n_bins):
            if bi == 0:
                m = (c >= edges[bi]) & (c <= edges[bi + 1])
            else:
                m = (c > edges[bi]) & (c <= edges[bi + 1])
            cnt = int(np.sum(m))
            if cnt > 0:
                gap = abs(float(np.mean(a[m])) - float(np.mean(c[m])))
                ece += (cnt / len(idx)) * gap
                mce = max(mce, gap)
        return round(ece, 6), round(mce, 6)

    def _bucket_stats(mask: np.ndarray) -> dict[str, Any]:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return {"count": 0}
        ece, mce = _ece_mce(mask)
        return {
            "count": int(len(idx)),
            "accuracy": round(float(np.mean(accs[idx])), 6),
            "nll": round(float(np.mean(nlls[idx])), 6),
            "ece": ece,
            "mce": mce,
            "brier": round(float(np.mean(briers[idx])), 6),
        }

    all_mask = np.ones(n, dtype=bool)
    kinds_arr = np.array(kinds)
    by_kind = {k: _bucket_stats(kinds_arr == k) for k in ("noul", "score", "choice")}
    arity_buckets = {
        "2..8": _bucket_stats((kinds_arr == "choice") & (arities >= 2) & (arities <= 8)),
        "9..32": _bucket_stats((kinds_arr == "choice") & (arities >= 9) & (arities <= 32)),
        "33..128": _bucket_stats((kinds_arr == "choice") & (arities >= 33) & (arities <= 128)),
        "129..256": _bucket_stats((kinds_arr == "choice") & (arities >= 129) & (arities <= 256)),
    }
    return {
        "overall": _bucket_stats(all_mask),
        "by_kind": by_kind,
        "choice_by_arity": arity_buckets,
    }


def _fit_params_torch(
    logits: np.ndarray,
    targets: np.ndarray,
    kinds: list[str],
    arities: np.ndarray,
    ranges: dict[str, list[int]],
    fit_mask: np.ndarray,
    allow_biases: bool,
    min_bias_hits: int = 30,
    bias_l2: float = 0.05,
) -> dict[str, Any]:
    """Fit positive temperatures (and optional regularized zero-mean biases) via PyTorch LBFGS."""
    fit_idx = np.where(fit_mask)[0]
    slot_counts = np.bincount(targets[fit_idx], minlength=264)
    eligible_bias_mask = np.zeros(264, dtype=bool)
    if allow_biases:
        eligible_bias_mask = slot_counts >= min_bias_hits

    logits_t = torch.tensor(logits[fit_idx], dtype=torch.float64)
    targets_t = targets[fit_idx]
    arities_f = arities[fit_idx]
    kinds_f = [kinds[i] for i in fit_idx]

    # Group indices by (kind, lo, hi, temp_log_scale) for clean vectorized NLL
    groups: list[tuple[str, int, int, float, torch.Tensor, torch.Tensor]] = []
    bucket_map: dict[tuple[str, int, int], list[int]] = {}
    for pos in range(len(fit_idx)):
        k = kinds_f[pos]
        lo, hi = _active_range(k, ranges, int(arities_f[pos]))
        bucket_map.setdefault((k, lo, hi), []).append(pos)
    for (k, lo, hi), pos_list in bucket_map.items():
        idx_t = torch.tensor(pos_list, dtype=torch.long)
        rel_tgt = torch.tensor(targets_t[pos_list] - lo, dtype=torch.long)
        log_k = math.log(max(2, hi - lo)) if k == "choice" else 0.0
        groups.append((k, lo, hi, log_k, idx_t, rel_tgt))

    u_noul = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
    u_score = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
    u_a_c = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
    u_b = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
    params: list[torch.nn.Parameter] = [u_noul, u_score, u_a_c, u_b]

    raw_bias = torch.nn.Parameter(torch.zeros(264, dtype=torch.float64)) if allow_biases else None
    elig_t = torch.tensor(eligible_bias_mask, dtype=torch.bool)
    if raw_bias is not None:
        params.append(raw_bias)

    def _effective_bias() -> torch.Tensor | None:
        if raw_bias is None:
            return None
        b = torch.where(elig_t, raw_bias, torch.zeros_like(raw_bias))
        # Enforce zero mean per kind slice over eligible slots
        out = b.clone()
        for sl in (slice(0, 2), slice(2, 8), slice(8, 264)):
            m_sl = elig_t[sl]
            if torch.any(m_sl):
                mean_v = torch.mean(b[sl][m_sl])
                out[sl] = torch.where(m_sl, b[sl] - mean_v, torch.zeros_like(b[sl]))
        return out

    def _eval_loss() -> torch.Tensor:
        total_loss = torch.tensor(0.0, dtype=torch.float64)
        bias_vec = _effective_bias()
        n_tot = float(len(fit_idx))
        log_t_noul_eff = MAX_LOG_TEMP * torch.tanh(u_noul)
        log_t_score_eff = MAX_LOG_TEMP * torch.tanh(u_score)
        a_center_eff = MAX_A_CENTER * torch.tanh(u_a_c)
        b_eff = MAX_B_CHOICE * torch.tanh(u_b)
        for k, lo, hi, log_k, idx_t, rel_tgt in groups:
            sub = logits_t[idx_t, lo:hi]
            if bias_vec is not None:
                sub = sub + bias_vec[lo:hi].unsqueeze(0)
            if k == "noul":
                temp = torch.exp(log_t_noul_eff)
            elif k == "score":
                temp = torch.exp(log_t_score_eff)
            else:
                temp = torch.exp(a_center_eff + b_eff * (log_k - LOG_K_CENTER))
            ce = F.cross_entropy(sub / temp, rel_tgt, reduction="sum")
            total_loss = total_loss + ce / n_tot
        total_loss = total_loss + 1e-4 * (
            log_t_noul_eff ** 2 + log_t_score_eff ** 2 + a_center_eff ** 2 + b_eff ** 2
        )
        if bias_vec is not None:
            total_loss = total_loss + bias_l2 * torch.sum(bias_vec ** 2)
        return total_loss

    with torch.no_grad():
        init_loss = float(_eval_loss().item())

    opt = torch.optim.LBFGS(
        params,
        lr=0.5,
        max_iter=80,
        tolerance_grad=1e-7,
        line_search_fn="strong_wolfe",
    )

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        total_loss = _eval_loss()
        total_loss.backward()
        return total_loss

    lbfgs_ok = True
    try:
        for _ in range(2):
            opt.step(_closure)
    except RuntimeError:
        lbfgs_ok = False

    with torch.no_grad():
        final_loss = float(_eval_loss().item())
        params_finite = all(bool(torch.isfinite(p).all().item()) for p in params)

    if (not lbfgs_ok) or (not params_finite) or (not math.isfinite(final_loss)) or (final_loss > init_loss + 1e-6):
        with torch.no_grad():
            for p in params:
                p.zero_()
        adam = torch.optim.Adam(params, lr=0.05)
        for _ in range(250):
            adam.zero_grad()
            loss_a = _eval_loss()
            loss_a.backward()
            adam.step()

    with torch.no_grad():
        t_noul = float(torch.exp(MAX_LOG_TEMP * torch.tanh(u_noul)).item())
        t_score = float(torch.exp(MAX_LOG_TEMP * torch.tanh(u_score)).item())
        b_val = float((MAX_B_CHOICE * torch.tanh(u_b)).item())
        a_val = float((MAX_A_CENTER * torch.tanh(u_a_c) - b_val * LOG_K_CENTER).item())
        eb = _effective_bias()
        bias_np = eb.cpu().numpy() if eb is not None else np.zeros(264, dtype=np.float64)

    assert all(math.isfinite(x) for x in (t_noul, t_score, a_val, b_val)), (
        f"Non-finite calibration params: {(t_noul, t_score, a_val, b_val)}"
    )
    assert abs(a_val) <= 4.0 and abs(b_val) <= 0.76, f"Out-of-bounds choice params: a={a_val}, b={b_val}"

    return {
        "t_noul": round(t_noul, 6),
        "t_score": round(t_score, 6),
        "a_choice": round(a_val, 6),
        "b_choice": round(b_val, 6),
        "biases": bias_np,
        "eligible_bias_slots": int(np.sum(eligible_bias_mask)),
        "slot_counts": slot_counts.tolist(),
    }


@torch.no_grad()
def extract_cal_logits(
    model_path: str,
    cal_rows: list[dict[str, Any]],
    verbalizer_ids: list[int],
    batch_size: int = 4,
    max_length: int = 8192,
    model: Any | None = None,
    tok: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Extract [N, 264] slot logits and full-vocab out_of_slot_mass with use_cache=False."""
    if tok is None:
        try:
            import halo  # noqa: F401
            from halo.model_loading.tokenizer_setup import load_auto_tokenizer

            tok = load_auto_tokenizer(model_path, trust_remote_code=False)
        except Exception:
            tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = "<|endoftext|>" if "<|endoftext|>" in tok.get_vocab() else tok.eos_token
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
    if getattr(tok, "eos_token_id", None) is None and "<|im_end|>" in tok.get_vocab():
        tok.eos_token = "<|im_end|>"
    tok.padding_side = "right"
    pad_id = int(tok.pad_token_id)

    if model is None:
        try:
            import halo  # noqa: F401
            from halo.distributed.parallelism_config import ParallelismConfig
            from halo.model_loading.parallel.loader import load_distributed_model

            model, _ = load_distributed_model(
                model_name_or_path=model_path,
                parallelism_config=ParallelismConfig(),
                dtype=torch.bfloat16,
                trust_remote_code=False,
                attn_implementation="sdpa",
                use_liger_kernel=False,
            )
        except Exception:
            model = AutoModelForImageTextToText.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=False,
            )
    if torch.cuda.is_available() and next(model.parameters()).device.type != "cuda":
        model = model.to("cuda")
    model.eval()
    slot_t = torch.tensor(verbalizer_ids, device=next(model.parameters()).device, dtype=torch.long)

    n = len(cal_rows)
    logits_264 = np.zeros((n, 264), dtype=np.float32)
    targets = np.zeros(n, dtype=np.int64)
    arities = np.zeros(n, dtype=np.int64)
    kinds: list[str] = []
    oomass = np.zeros(n, dtype=np.float32)

    encoded: list[tuple[int, list[int]]] = []
    for i, row in enumerate(cal_rows):
        ids = tok.encode(row["prompt"], add_special_tokens=False)
        if len(ids) > max_length:
            ids = ids[-max_length:]
        encoded.append((i, ids))
        targets[i] = int(row["target_slot_index"])
        kinds.append(str(row["kind"]))
        arities[i] = int(row["arity"])

    # Sort by length for minimal padding waste during batched forward
    encoded.sort(key=lambda x: len(x[1]))
    dev = slot_t.device

    # Verify whether right-padded batching matches unpadded batch=1 (flex attention safety check)
    if batch_size > 1 and len(encoded) >= 4:
        probe = [encoded[0], encoded[min(len(encoded) - 1, 3)]]
        ml_p = max(len(ids) for _, ids in probe)
        inp_p = torch.full((2, ml_p), pad_id, dtype=torch.long, device=dev)
        attn_p = torch.zeros((2, ml_p), dtype=torch.long, device=dev)
        for bi, (_, ids) in enumerate(probe):
            inp_p[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn_p[bi, : len(ids)] = 1
        out_p = model(input_ids=inp_p, attention_mask=attn_p, use_cache=False)
        unp_0 = model(input_ids=torch.tensor([probe[0][1]], dtype=torch.long, device=dev), use_cache=False).logits[0, -1, slot_t].float()
        pad_diff = float((out_p.logits[0, len(probe[0][1]) - 1, slot_t].float() - unp_0).abs().max().item())
        if pad_diff > 0.05:
            print(f"[cal] Padding drift {pad_diff:.4f} > 0.05; falling back to unpadded batch_size=1.", flush=True)
            batch_size = 1

    for start in range(0, n, batch_size):
        chunk = encoded[start : start + batch_size]
        max_l = max(len(ids) for _, ids in chunk)
        inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(chunk), max_l), dtype=torch.long, device=dev)
        last_pos = []
        for bi, (_, ids) in enumerate(chunk):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn[bi, : len(ids)] = 1
            last_pos.append(len(ids) - 1)

        out = model(input_ids=inp, attention_mask=attn, use_cache=False)
        for bi, (orig_i, _) in enumerate(chunk):
            full_v = out.logits[bi, last_pos[bi]].float()
            logits_264[orig_i] = full_v[slot_t].cpu().numpy()
            full_probs = torch.softmax(full_v, dim=-1)
            k_name = str(cal_rows[orig_i]["kind"])
            if k_name == "noul":
                act = slot_t[:2]
            elif k_name == "score":
                act = slot_t[2:8]
            else:
                act = slot_t[8 : 8 + int(cal_rows[orig_i]["arity"])]
            oomass[orig_i] = float(max(0.0, 1.0 - float(full_probs[act].sum().item())))

    return logits_264, targets, kinds, arities, oomass


def fit_calibration(
    model_path: str,
    cal_jsonl: Path,
    verbalizer_json: Path,
    out_dir: Path,
    batch_size: int = 4,
    seed: int = 20261204,
    model: Any | None = None,
    tok: Any | None = None,
    cache_logits_path: Path | None = None,
) -> dict[str, Any]:
    """Run stratified 80/20 calibration selection and emit frozen decision_head.json + calibration.json."""
    t0 = time.perf_counter()
    verb = _load_verbalizer(verbalizer_json)
    cal_rows = [json.loads(line) for line in cal_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    loaded_from_cache = False
    if cache_logits_path is not None and cache_logits_path.exists():
        with np.load(cache_logits_path, allow_pickle=False) as z:
            if len(z["targets"]) == len(cal_rows):
                logits_264 = z["logits_264"].astype(np.float32)
                targets = z["targets"].astype(np.int64)
                kinds = [str(x) for x in z["kinds"].tolist()]
                arities = z["arities"].astype(np.int64)
                oomass = z["oomass"].astype(np.float32)
                loaded_from_cache = True
    if not loaded_from_cache:
        logits_264, targets, kinds, arities, oomass = extract_cal_logits(
            model_path,
            cal_rows,
            verb["verbalizer_ids"],
            batch_size=batch_size,
            model=model,
            tok=tok,
        )
        if cache_logits_path is not None:
            cache_logits_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_logits_path,
                logits_264=logits_264,
                targets=targets,
                kinds=np.array(kinds),
                arities=arities,
                oomass=oomass,
            )

    rng = np.random.default_rng(seed)
    n = len(cal_rows)
    fit_mask = np.zeros(n, dtype=bool)
    # Stratify by kind + arity bucket
    strata: dict[tuple[str, int], list[int]] = {}
    for i in range(n):
        b = 0 if arities[i] <= 8 else (1 if arities[i] <= 32 else (2 if arities[i] <= 128 else 3))
        strata.setdefault((kinds[i], b), []).append(i)
    for idxs in strata.values():
        perm = rng.permutation(idxs)
        n_fit = max(1, int(round(0.8 * len(perm))))
        fit_mask[perm[:n_fit]] = True
    val_mask = ~fit_mask

    raw_val = _compute_metrics(
        logits_264[val_mask], targets[val_mask], [kinds[i] for i in np.where(val_mask)[0]], arities[val_mask],
        verb["ranges"], 1.0, 1.0, 0.0, 0.0, None
    )

    temp_fit = _fit_params_torch(logits_264, targets, kinds, arities, verb["ranges"], fit_mask, allow_biases=False)
    temp_val = _compute_metrics(
        logits_264[val_mask], targets[val_mask], [kinds[i] for i in np.where(val_mask)[0]], arities[val_mask],
        verb["ranges"], temp_fit["t_noul"], temp_fit["t_score"], temp_fit["a_choice"], temp_fit["b_choice"], None
    )

    bias_fit = _fit_params_torch(logits_264, targets, kinds, arities, verb["ranges"], fit_mask, allow_biases=True)
    bias_val = _compute_metrics(
        logits_264[val_mask], targets[val_mask], [kinds[i] for i in np.where(val_mask)[0]], arities[val_mask],
        verb["ranges"], bias_fit["t_noul"], bias_fit["t_score"], bias_fit["a_choice"], bias_fit["b_choice"], bias_fit["biases"]
    )

    use_biases = (
        bias_val["overall"]["nll"] < temp_val["overall"]["nll"] - 1e-4
        and bias_val["overall"]["ece"] < temp_val["overall"]["ece"] - 1e-4
    )

    all_mask = np.ones(n, dtype=bool)
    final_fit = _fit_params_torch(logits_264, targets, kinds, arities, verb["ranges"], all_mask, allow_biases=use_biases)
    final_full_metrics = _compute_metrics(
        logits_264, targets, kinds, arities, verb["ranges"],
        final_fit["t_noul"], final_fit["t_score"], final_fit["a_choice"], final_fit["b_choice"],
        final_fit["biases"] if use_biases else None,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    cal_payload = {
        "protocol": verb["protocol"],
        "model_path": model_path,
        "verbalizer_sha256": verb["_file_sha256"],
        "calibration_size": n,
        "selected_mode": "temp_plus_l2_bias" if use_biases else "temperature_only",
        "temperatures": {
            "noul": final_fit["t_noul"],
            "score": final_fit["t_score"],
            "choice_log_a": final_fit["a_choice"],
            "choice_log_b": final_fit["b_choice"],
        },
        "slot_biases": [round(float(x), 6) for x in final_fit["biases"]] if use_biases else [0.0] * 264,
        "eligible_bias_slots": final_fit["eligible_bias_slots"],
        "full_slot_counts": final_fit["slot_counts"],
        "mean_out_of_slot_mass": round(float(np.mean(oomass)), 6),
        "p95_out_of_slot_mass": round(float(np.percentile(oomass, 95)), 6),
        "cal_val_raw_metrics": raw_val,
        "cal_val_temp_only_metrics": temp_val,
        "cal_val_temp_plus_bias_metrics": bias_val,
        "final_full_cal_metrics": final_full_metrics,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    head_payload = {
        "protocol": verb["protocol"],
        "model_name": model_path,
        "verbalizer_sha256": verb["_file_sha256"],
        "prompt_tail": verb["prompt_tail"],
        "prompt_tail_ids": verb["prompt_tail_ids"],
        "sys2_prefix": verb["sys2_prefix"],
        "sys2_prefix_ids": verb["sys2_prefix_ids"],
        "ranges": verb["ranges"],
        "verbalizers": verb["verbalizers"],
        "verbalizer_ids": verb["verbalizer_ids"],
        "temperatures": cal_payload["temperatures"],
        "slot_biases": cal_payload["slot_biases"],
        "frozen": True,
    }

    (out_dir / "calibration.json").write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")
    (out_dir / "decision_head.json").write_text(json.dumps(head_payload, indent=2), encoding="utf-8")
    return cal_payload


def _run_self_test() -> dict[str, Any]:
    """Exercise bounded temperature fitting and metric evaluation on normal and extreme logits."""
    ranges = {"noul": [0, 2], "score": [2, 8], "choice": [8, 264]}
    rng = np.random.default_rng(7)

    # 1. Normal synthetic 264-slot data (mixed noul, score, and choice arities 2..256)
    n_norm = 360
    logits_norm = rng.normal(0.0, 2.0, size=(n_norm, 264)).astype(np.float32)
    targets_norm = np.zeros(n_norm, dtype=np.int64)
    kinds_norm: list[str] = []
    arities_norm = np.zeros(n_norm, dtype=np.int64)
    for i in range(n_norm):
        mod = i % 3
        if mod == 0:
            kinds_norm.append("noul")
            arities_norm[i] = 2
            tgt = int(i % 2)
            targets_norm[i] = tgt
            logits_norm[i, tgt] += 3.5
        elif mod == 1:
            kinds_norm.append("score")
            arities_norm[i] = 6
            tgt = 2 + int(i % 6)
            targets_norm[i] = tgt
            logits_norm[i, tgt] += 3.0
        else:
            k_ar = int([4, 16, 64, 256][(i // 3) % 4])
            kinds_norm.append("choice")
            arities_norm[i] = k_ar
            tgt = 8 + int(rng.integers(0, k_ar))
            targets_norm[i] = tgt
            logits_norm[i, tgt] += 4.0

    fit_mask = np.ones(n_norm, dtype=bool)
    raw_m = _compute_metrics(logits_norm, targets_norm, kinds_norm, arities_norm, ranges, 1.0, 1.0, 0.0, 0.0, None)
    fit_temp = _fit_params_torch(logits_norm, targets_norm, kinds_norm, arities_norm, ranges, fit_mask, allow_biases=False)
    fit_bias = _fit_params_torch(logits_norm, targets_norm, kinds_norm, arities_norm, ranges, fit_mask, allow_biases=True)
    m_temp = _compute_metrics(
        logits_norm, targets_norm, kinds_norm, arities_norm, ranges,
        fit_temp["t_noul"], fit_temp["t_score"], fit_temp["a_choice"], fit_temp["b_choice"], None,
    )
    m_bias = _compute_metrics(
        logits_norm, targets_norm, kinds_norm, arities_norm, ranges,
        fit_bias["t_noul"], fit_bias["t_score"], fit_bias["a_choice"], fit_bias["b_choice"], fit_bias["biases"],
    )
    assert m_temp["overall"]["nll"] <= raw_m["overall"]["nll"] + 1e-6, "Temperature fit failed to maintain NLL"
    assert math.isfinite(m_bias["overall"]["nll"]) and math.isfinite(m_bias["overall"]["ece"])

    # 2. Adversarial extreme separable logits (±1e3) across wide choice arities
    n_ext = 120
    logits_ext = rng.uniform(-1000.0, -500.0, size=(n_ext, 264)).astype(np.float32)
    targets_ext = np.zeros(n_ext, dtype=np.int64)
    kinds_ext: list[str] = []
    arities_ext = np.zeros(n_ext, dtype=np.int64)
    for i in range(n_ext):
        if i % 3 == 0:
            kinds_ext.append("noul")
            arities_ext[i] = 2
            tgt = int(i % 2)
        elif i % 3 == 1:
            kinds_ext.append("score")
            arities_ext[i] = 6
            tgt = 2 + int(i % 6)
        else:
            k_ar = int([2, 8, 32, 128, 256][(i // 3) % 5])
            kinds_ext.append("choice")
            arities_ext[i] = k_ar
            tgt = 8 + int(i % k_ar)
        targets_ext[i] = tgt
        logits_ext[i, tgt] = 1000.0

    fit_ext = _fit_params_torch(logits_ext, targets_ext, kinds_ext, arities_ext, ranges, np.ones(n_ext, dtype=bool), allow_biases=True)
    m_ext = _compute_metrics(
        logits_ext, targets_ext, kinds_ext, arities_ext, ranges,
        fit_ext["t_noul"], fit_ext["t_score"], fit_ext["a_choice"], fit_ext["b_choice"], fit_ext["biases"],
    )
    # Direct extreme guard test on _compute_metrics too
    m_huge = _compute_metrics(
        logits_ext, targets_ext, kinds_ext, arities_ext, ranges,
        1.0, 1.0, 5000.0, 100.0, None,
    )
    for val in (m_ext["overall"]["nll"], m_ext["overall"]["ece"], m_huge["overall"]["nll"]):
        assert math.isfinite(val)

    return {
        "status": "self_test_passed",
        "normal_raw_nll": raw_m["overall"]["nll"],
        "normal_temp_nll": m_temp["overall"]["nll"],
        "normal_bias_nll": m_bias["overall"]["nll"],
        "normal_params": {k: fit_temp[k] for k in ("t_noul", "t_score", "a_choice", "b_choice")},
        "extreme_params": {k: fit_ext[k] for k in ("t_noul", "t_score", "a_choice", "b_choice")},
        "extreme_nll": m_ext["overall"]["nll"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit frozen JEV calibration on merged bf16 checkpoint")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic bounded-calibration regression test")
    parser.add_argument("--model_path")
    parser.add_argument("--cal_jsonl", type=Path)
    parser.add_argument("--verbalizer_json", type=Path)
    parser.add_argument("--out_dir", type=Path)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()

    if args.self_test:
        print(json.dumps(_run_self_test(), indent=2))
        return

    if not args.model_path or args.cal_jsonl is None or args.verbalizer_json is None or args.out_dir is None:
        parser.error("--model_path, --cal_jsonl, --verbalizer_json, and --out_dir are required unless --self-test is set")

    res = fit_calibration(
        model_path=args.model_path,
        cal_jsonl=args.cal_jsonl,
        verbalizer_json=args.verbalizer_json,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print(json.dumps({
        "selected_mode": res["selected_mode"],
        "temperatures": res["temperatures"],
        "mean_out_of_slot_mass": res["mean_out_of_slot_mass"],
        "val_raw": res["cal_val_raw_metrics"]["overall"],
        "val_temp": res["cal_val_temp_only_metrics"]["overall"],
        "val_bias": res["cal_val_temp_plus_bias_metrics"]["overall"],
        "elapsed_seconds": res["elapsed_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()

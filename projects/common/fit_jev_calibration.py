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
            temp = t_noul
        elif kind == "score":
            temp = t_score
        else:
            temp = math.exp(a_choice + b_choice * math.log(max(2, int(arities[i]))))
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

    log_t_noul = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
    log_t_score = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
    a_choice = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
    b_choice = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
    params = [log_t_noul, log_t_score, a_choice, b_choice]

    raw_bias = torch.nn.Parameter(torch.zeros(264, dtype=torch.float64)) if allow_biases else None
    elig_t = torch.tensor(eligible_bias_mask, dtype=torch.bool)
    if raw_bias is not None:
        params.append(raw_bias)

    opt = torch.optim.LBFGS(params, lr=0.5, max_iter=80, tolerance_grad=1e-7)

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

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        total_loss = torch.tensor(0.0, dtype=torch.float64)
        bias_vec = _effective_bias()
        n_tot = float(len(fit_idx))
        for k, lo, hi, log_k, idx_t, rel_tgt in groups:
            sub = logits_t[idx_t, lo:hi]
            if bias_vec is not None:
                sub = sub + bias_vec[lo:hi].unsqueeze(0)
            if k == "noul":
                temp = torch.exp(torch.clamp(log_t_noul, -2.5, 2.5))
            elif k == "score":
                temp = torch.exp(torch.clamp(log_t_score, -2.5, 2.5))
            else:
                temp = torch.exp(torch.clamp(a_choice + b_choice * log_k, -2.5, 2.5))
            ce = F.cross_entropy(sub / temp, rel_tgt, reduction="sum")
            total_loss = total_loss + ce / n_tot
        if bias_vec is not None:
            total_loss = total_loss + bias_l2 * torch.sum(bias_vec ** 2)
        total_loss.backward()
        return total_loss

    for _ in range(3):
        opt.step(_closure)

    with torch.no_grad():
        t_noul = float(torch.exp(torch.clamp(log_t_noul, -2.5, 2.5)).item())
        t_score = float(torch.exp(torch.clamp(log_t_score, -2.5, 2.5)).item())
        a_val = float(a_choice.item())
        b_val = float(b_choice.item())
        eb = _effective_bias()
        bias_np = eb.cpu().numpy() if eb is not None else np.zeros(264, dtype=np.float64)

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
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Extract [N, 264] slot logits and full-vocab out_of_slot_mass with use_cache=False."""
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)

    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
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
) -> dict[str, Any]:
    """Run stratified 80/20 calibration selection and emit frozen decision_head.json + calibration.json."""
    t0 = time.perf_counter()
    verb = _load_verbalizer(verbalizer_json)
    cal_rows = [json.loads(line) for line in cal_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    logits_264, targets, kinds, arities, oomass = extract_cal_logits(
        model_path, cal_rows, verb["verbalizer_ids"], batch_size=batch_size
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit frozen JEV calibration on merged bf16 checkpoint")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--cal_jsonl", type=Path, required=True)
    parser.add_argument("--verbalizer_json", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()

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

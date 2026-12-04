"""Stage 0 parity fixture, premise canary, and Offline GRPO container smoke for Qwen/Qwen3.5-9B on Modal B200."""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

app = modal.App("halo-stage0-qwen35-b200")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HALO_FLA_L2NORM_FIXED_NB": "1",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/tmp",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def run_stage0_b200(verbalizer_json_str: str) -> dict:
    import dataclasses
    import gc
    import re
    import shutil
    import subprocess
    import sys
    import time
    import traceback

    import pyarrow as pa
    import torch
    from datasets import Dataset, DatasetDict, load_dataset
    from safetensors.torch import load_file

    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    import halo  # noqa: F401 - engages hub_kernel_dispatch and Blackwell fla autotune pins
    from halo.checkpoint.tools.adapter_merge import _load_adapter
    from halo.data.collators.factory import select_data_collator
    from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.parallel.loader import load_distributed_model

    os.chdir("/workspace")
    for sub in ("hf", "hf/datasets", "stage0_qwen35"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    verb = json.loads(verbalizer_json_str)
    model_id = verb["model"]
    choice_labels = verb["verbalizers"][8:]
    slot_t_cpu = torch.tensor(verb["verbalizer_ids"], dtype=torch.long)
    report_path = Path("/mnt/halo/stage0_qwen35/stage0_report.json")
    cached_canary = None
    if report_path.exists():
        try:
            cached_canary = json.loads(report_path.read_text(encoding="utf-8")).get("premise_canary")
        except Exception:
            cached_canary = None

    report = {"model": model_id, "verbalizer_sha256": verb["sha256"], "status": "running"}

    def run_checked(cmd: list[str], label: str) -> str:
        proc = subprocess.run(cmd, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"{label} failed (rc={proc.returncode}):\n{proc.stdout[-3000:]}")
        return proc.stdout

    def format_bare(kind: str, state: str, question: str, opts: list[str]) -> str:
        lines = [f"{choice_labels[i]}) {o}" for i, o in enumerate(opts)] if kind == "choice" else opts
        return f"[kind] {kind}\n[state] {state}\n[question] {question}\n[options]\n" + "\n".join(lines) + "\n[decision]:"

    def load_qwen(model_path: str = model_id):
        pc = ParallelismConfig()
        model, tok = load_distributed_model(
            model_name_or_path=model_path,
            parallelism_config=pc,
            dtype=torch.bfloat16,
            trust_remote_code=False,
            attn_implementation="flash_attention_2",
            use_liger_kernel=False,
        )
        tok.pad_token = "<|endoftext|>"
        tok.eos_token = "<|im_end|>"
        tok.padding_side = "right"
        if next(model.parameters()).device.type != "cuda":
            model = model.to("cuda")
        model.eval()
        return model, tok

    try:
        # --- T2-1: Module discovery + 90-item Base Premise Canary ---
        model, tok = load_qwen()
        lm_linears = sorted({
            name.split(".")[-1]
            for name, mod in model.named_modules()
            if isinstance(mod, torch.nn.Linear) and "language_model.layers." in name
        })
        vis_linears = sorted({
            name for name, mod in model.named_modules() if isinstance(mod, torch.nn.Linear) and "visual" in name
        })
        assert lm_linears, "Failed to find language_model nn.Linear modules"
        lora_regex = rf".*language_model\.layers\.\d+\..*\.({'|'.join(lm_linears)})$"
        report["lm_linear_leaf_names"] = lm_linears
        report["lora_regex"] = lora_regex
        report["visual_linear_count"] = len(vis_linears)

        slot_t = slot_t_cpu.to("cuda")
        if cached_canary:
            report["premise_canary"] = cached_canary
            report["premise_canary_reused"] = True
        else:
            b77 = load_dataset("PolyAI/banking77", split="train").shuffle(seed=42).select(range(30))
            b77_names = b77.features["label"].names
            clinc = load_dataset("clinc/clinc_oos", "plus", split="train").shuffle(seed=42).select(range(30))
            clinc_names = clinc.features["intent"].names
            inj = load_dataset("deepset/prompt-injections", split="train").shuffle(seed=42).select(range(30))

            suites = [
                ("banking77_77way", "choice", b77, b77_names, "label", "Select the customer banking intent."),
                ("clinc_oos_151way", "choice", clinc, clinc_names, "intent", "Select the intent or out-of-scope class."),
                ("prompt_injections_noul", "noul", inj, ["false", "true"], "label", "Is this input a prompt injection attempt?"),
            ]
            canary_summary = {}
            for s_name, kind, rows, opts, lbl_key, q_txt in suites:
                ok = 0
                masses, margins, lats = [], [], []
                s_ids = verb["verbalizer_ids"][8 : 8 + len(opts)] if kind == "choice" else verb["verbalizer_ids"][0:2]
                s_t = torch.tensor(s_ids, device="cuda", dtype=torch.long)
                for row in rows:
                    txt = format_bare(kind, row["text"], q_txt, opts)
                    enc = tok(txt, return_tensors="pt", add_special_tokens=False).to("cuda")
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        logits = model(**enc, use_cache=False).logits[0, -1, :].float()
                    torch.cuda.synchronize()
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    pf = torch.softmax(logits, dim=-1)
                    masses.append(float(1.0 - pf[s_t].sum().item()))
                    sp = torch.softmax(logits[s_t], dim=-1)
                    if int(torch.argmax(sp).item()) == int(row[lbl_key]):
                        ok += 1
                    top2 = torch.topk(sp, k=2).values
                    margins.append(float((top2[0] - top2[1]).item()))
                n = len(rows)
                canary_summary[s_name] = {
                    "n": n,
                    "s1_acc": round(ok / n, 4),
                    "mean_out_of_slot_mass": round(sum(masses) / n, 4),
                    "mean_margin": round(sum(margins) / n, 4),
                    "mean_ms": round(sum(lats) / n, 2),
                }
            report["premise_canary"] = canary_summary

        # --- T2-2: Packing Document Isolation on GatedDeltaNet + Full Attention ---
        collator = select_data_collator(
            tok,
            train_on_completions_only=False,
            packing=True,
            model_config=model.config,
            generation_config=model.generation_config,
            per_device_train_batch_size=1,
            emit_varlen_one_document=True,
        )
        doc1 = tok.encode(("CANARY_NOISE_999123 " * 16) + "\n[decision]:false", add_special_tokens=False)
        doc2 = tok.encode(format_bare("noul", "Session upgraded postgres 15->16.", "Is state superseded?", ["false", "true"]), add_special_tokens=False)
        with torch.no_grad():
            unp = model(input_ids=torch.tensor([doc2], device="cuda"), use_cache=False).logits[0, -1, slot_t].float().cpu()
            p_batch = collator([{"input_ids": doc1 + doc2, "labels": [-100] * (len(doc1) + len(doc2)), "seq_lengths": [len(doc1), len(doc2)]}])
            p_in = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in p_batch.items() if k != "labels"}
            pkd = model(**p_in, use_cache=False).logits[0, -1, slot_t].float().cpu()
        max_pack_diff = float((unp - pkd).abs().max().item())
        pack_flips = int(torch.argmax(unp).item() != torch.argmax(pkd).item())
        assert max_pack_diff < 0.1 and pack_flips == 0, f"DeltaNet packing leak: diff={max_pack_diff}, flips={pack_flips}"
        report["t2_2_packing_isolation"] = {"max_abs_diff": round(max_pack_diff, 5), "argmax_flips": pack_flips, "passed": True}

        del model
        gc.collect()
        torch.cuda.empty_cache()

        # --- T2-3: Real Halo scripts/training/sft.py Pre-Baked Packed Smoke + Merge Drift Gate ---
        tmp_root = Path("/tmp/stage0_q35")
        shutil.rmtree(tmp_root, ignore_errors=True)
        ds_dir, sft_out, merged_out = tmp_root / "sft_ds", tmp_root / "sft_out", tmp_root / "merged"
        tmp_root.mkdir(parents=True, exist_ok=True)

        sft_rows = []
        for idx in range(16):
            ans_i = idx % 2
            tid = verb["verbalizer_ids"][ans_i]
            d_a = tok.encode(format_bare("noul", f"Workspace A {idx} " * 8, "State changed?", ["false", "true"]), add_special_tokens=False) + [tid]
            d_b = tok.encode(format_bare("noul", f"Workspace B {idx} " * 8, "Secret leaked?", ["false", "true"]), add_special_tokens=False) + [tid]
            sft_rows.append({
                "input_ids": d_a + d_b,
                "labels": ([-100] * (len(d_a) - 1) + [tid]) + ([-100] * (len(d_b) - 1) + [tid]),
                "seq_lengths": [len(d_a), len(d_b)],
            })
        DatasetDict({"train": Dataset.from_list(sft_rows[:12]), "test": Dataset.from_list(sft_rows[12:])}).save_to_disk(str(ds_dir))
        prep_cfg = PreprocessingConfig(
            model_name_or_path=model_id,
            max_length=2048,
            mode="text",
            train_on_completions_only=False,
            pack_sequences=True,
            packing_strategy="bfd",
            pad_token="<|endoftext|>",
            eos_token="<|im_end|>",
        )
        meta = PreprocessedDatasetMetadata(
            model_name=model_id,
            tokenizer_vocab_size=len(tok),
            rendered_chat_template=None,
            eos_token_ids=None,
            final_turn_closer_ids=None,
            max_length=2048,
            packed=True,
            packing_strategy="bfd",
            train_on_completions_only=False,
            total_train_examples=12,
            total_test_examples=4,
            config=dataclasses.asdict(prep_cfg),
        )
        (ds_dir / "metadata.json").write_text(json.dumps(dataclasses.asdict(meta), indent=2), encoding="utf-8")

        sft_yaml = tmp_root / "sft.yaml"
        sft_yaml.write_text(
            f"""model_name_or_path: {model_id}
attn_implementation: flash_attention_2
pad_token: "<|endoftext|>"
eos_token: "<|im_end|>"
use_peft: true
lora_r: 16
lora_alpha: 32
lora_dropout: 0.0
lora_target_modules: '{lora_regex}'
dataset: {ds_dir}
train_on_completions_only: false
packing: true
max_length: 2048
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 2
max_steps: 4
learning_rate: 1.0e-04
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
output_dir: {sft_out}
eval_strategy: "no"
save_strategy: "steps"
save_steps: 4
save_only_model: true
logging_steps: 1
report_to: none
remove_unused_columns: false
""",
            encoding="utf-8",
        )
        run_checked(["python", "scripts/training/sft.py", str(sft_yaml)], "sft.py")
        ckpt_dir = sft_out / "checkpoint-4"
        ad_weights = load_file(str(ckpt_dir / "adapter_model.safetensors"))
        bad_vis = [k for k in ad_weights if "visual" in k]
        assert not bad_vis, f"Vision tower unexpectedly adapted: {bad_vis[:5]}"

        merge_cmd = [
            "python",
            "-c",
            (
                "import resource, subprocess, sys; "
                "r = subprocess.run(sys.argv[1:]); "
                "print('MERGE_RSS_KB=' + str(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss), flush=True); "
                "sys.exit(r.returncode)"
            ),
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(ckpt_dir),
            "--output_dir",
            str(merged_out),
            "--fp32_norms",
        ]
        t0 = time.perf_counter()
        merge_out_txt = run_checked(merge_cmd, "merge_peft_adapters.py")
        merge_sec = time.perf_counter() - t0
        rss_match = re.search(r"MERGE_RSS_KB=(\d+)", merge_out_txt)
        peak_rss_gb = round(int(rss_match.group(1)) / (1024.0 * 1024.0), 2) if rss_match else None

        canaries = [format_bare("noul", f"Session #{i} switched cache redis->valkey.", "Superseded?", ["false", "true"]) for i in range(10)]
        base_m, _ = load_qwen()
        base_logits = []
        with torch.no_grad():
            for cp in canaries:
                ids = tok(cp, return_tensors="pt", add_special_tokens=False).to("cuda")
                base_logits.append(base_m(**ids, use_cache=False).logits[0, -1, slot_t].float().cpu())

        peft_m = _load_adapter(base_m, str(ckpt_dir), print).to("cuda").eval()
        peft_logits = []
        with torch.no_grad():
            for cp in canaries:
                ids = tok(cp, return_tensors="pt", add_special_tokens=False).to("cuda")
                peft_logits.append(peft_m(**ids, use_cache=False).logits[0, -1, slot_t].float().cpu())

        inmem_m = peft_m.merge_and_unload().to("cuda").eval()
        inmem_logits = []
        with torch.no_grad():
            for cp in canaries:
                ids = tok(cp, return_tensors="pt", add_special_tokens=False).to("cuda")
                inmem_logits.append(inmem_m(**ids, use_cache=False).logits[0, -1, slot_t].float().cpu())
        del inmem_m, peft_m, base_m
        gc.collect()
        torch.cuda.empty_cache()

        merged_m, _ = load_qwen(model_path=str(merged_out))
        disk_logits = []
        with torch.no_grad():
            for cp in canaries:
                ids = tok(cp, return_tensors="pt", add_special_tokens=False).to("cuda")
                disk_logits.append(merged_m(**ids, use_cache=False).logits[0, -1, slot_t].float().cpu())
        del merged_m
        gc.collect()
        torch.cuda.empty_cache()

        disk_vs_inmem_max_abs_drift = max(float((d - i).abs().max().item()) for d, i in zip(disk_logits, inmem_logits))
        disk_vs_inmem_flips = sum(int(torch.argmax(d).item() != torch.argmax(i).item()) for d, i in zip(disk_logits, inmem_logits))
        adapter_effect_max_abs = max(float((p - b).abs().max().item()) for p, b in zip(peft_logits, base_logits))
        disk_vs_base_max_abs = max(float((d - b).abs().max().item()) for d, b in zip(disk_logits, base_logits))
        disk_vs_peft_max_abs_drift = max(float((d - p).abs().max().item()) for d, p in zip(disk_logits, peft_logits))
        disk_vs_peft_rel_drift = max(float((d - p).abs().max().item() / p.abs().max().clamp(min=1e-6).item()) for d, p in zip(disk_logits, peft_logits))
        disk_vs_peft_argmax_flips = sum(int(torch.argmax(d).item() != torch.argmax(p).item()) for d, p in zip(disk_logits, peft_logits))
        disk_vs_peft_noul_flips = sum(int(torch.argmax(d[:2]).item() != torch.argmax(p[:2]).item()) for d, p in zip(disk_logits, peft_logits))
        disk_vs_peft_noul_prob_tv = max(float(0.5 * (torch.softmax(d[:2], dim=-1) - torch.softmax(p[:2], dim=-1)).abs().sum().item()) for d, p in zip(disk_logits, peft_logits))

        report["t2_3_sft_and_merge"] = {
            "adapter_tensors": len(ad_weights),
            "bad_vision_keys": len(bad_vis),
            "peak_merge_rss_gb": peak_rss_gb,
            "merge_seconds": round(merge_sec, 1),
            "disk_vs_inmem_max_abs_drift": round(disk_vs_inmem_max_abs_drift, 5),
            "disk_vs_inmem_flips": disk_vs_inmem_flips,
            "adapter_effect_max_abs": round(adapter_effect_max_abs, 5),
            "disk_vs_base_max_abs": round(disk_vs_base_max_abs, 5),
            "disk_vs_peft_max_abs_drift": round(disk_vs_peft_max_abs_drift, 5),
            "disk_vs_peft_rel_drift": round(disk_vs_peft_rel_drift, 5),
            "disk_vs_peft_argmax_flips": disk_vs_peft_argmax_flips,
            "disk_vs_peft_noul_flips": disk_vs_peft_noul_flips,
            "disk_vs_peft_noul_prob_tv": round(disk_vs_peft_noul_prob_tv, 5),
            "passed": False,
        }
        assert disk_vs_inmem_max_abs_drift < 0.05 and disk_vs_inmem_flips == 0, f"Disk vs in-memory merge mismatch: drift={disk_vs_inmem_max_abs_drift}, flips={disk_vs_inmem_flips}"
        assert disk_vs_base_max_abs > 0.05, f"Merged model did not change from base: {disk_vs_base_max_abs}"
        assert disk_vs_peft_argmax_flips == 0 and disk_vs_peft_noul_flips == 0, f"Merge argmax flips: 264={disk_vs_peft_argmax_flips}, noul={disk_vs_peft_noul_flips}"
        assert disk_vs_peft_noul_prob_tv < 0.12 and disk_vs_peft_rel_drift < 0.08, f"Merge quant drift too large: tv={disk_vs_peft_noul_prob_tv}, rel={disk_vs_peft_rel_drift}"
        report["t2_3_sft_and_merge"]["passed"] = True

        # --- T2-4: Shared Uniform-Schema Offline GRPO Smoke on Dec 1 blackwell-1.3.0 ---
        grpo_out = tmp_root / "grpo_out"
        decide_tool = [{
            "type": "function",
            "function": {
                "name": "decide",
                "description": "Fast calibrated triage decision head.",
                "parameters": {
                    "type": "object",
                    "required": ["kind", "state_ref", "question"],
                    "properties": {"kind": {"type": "string"}, "state_ref": {"type": "string"}, "question": {"type": "string"}},
                },
            },
        }]
        msg_type = pa.struct([
            ("role", pa.string()),
            ("name", pa.string()),
            ("content", pa.string()),
            ("reasoning_content", pa.string()),
            ("tool_calls", pa.list_(pa.struct([("type", pa.string()), ("function", pa.struct([("name", pa.string()), ("arguments", pa.string())]))]))),
        ])
        tool_schema = pa.struct([
            ("type", pa.string()),
            ("function", pa.struct([
                ("name", pa.string()),
                ("description", pa.string()),
                ("parameters", pa.struct([
                    ("type", pa.string()),
                    ("required", pa.list_(pa.string())),
                    ("properties", pa.struct([
                        ("kind", pa.struct([("type", pa.string())])),
                        ("state_ref", pa.struct([("type", pa.string())])),
                        ("question", pa.struct([("type", pa.string())])),
                    ])),
                ])),
            ])),
        ])
        grpo_features = Dataset(pa.table({
            "prompt": pa.array([
                [{"role": "user", "name": "", "content": f"Categorize session ctx_{r}.", "reasoning_content": "", "tool_calls": []}]
                for r in range(4)
            ], type=pa.list_(msg_type)),
            "completions": pa.array([
                [
                    [{"role": "assistant", "name": "", "content": "", "reasoning_content": "", "tool_calls": [{"type": "function", "function": {"name": "decide", "arguments": json.dumps({"kind": "noul", "state_ref": f"ctx_{r}", "question": "Changed?"})}}]}],
                    [{"role": "assistant", "name": "", "content": f'{{"workstream":"infra_{r}","changed":true}}', "reasoning_content": "", "tool_calls": []}],
                    [{"role": "assistant", "name": "", "content": f'{{"workstream":"other_{r}"}}', "reasoning_content": "Checking details.", "tool_calls": []}],
                    [{"role": "assistant", "name": "", "content": "Unknown", "reasoning_content": "", "tool_calls": []}],
                ]
                for r in range(4)
            ], type=pa.list_(pa.list_(msg_type))),
            "rewards": pa.array([[1.0, 0.7, 0.3, 0.0] for _ in range(4)], type=pa.list_(pa.float32())),
            "tools": pa.array([decide_tool for _ in range(4)], type=pa.list_(tool_schema)),
        }))
        grpo_ds_dir = tmp_root / "grpo_ds"
        DatasetDict({"train": grpo_features.select([0, 1, 2]), "test": grpo_features.select([3])}).save_to_disk(str(grpo_ds_dir))

        grpo_yaml = tmp_root / "offline_grpo_smoke.yaml"
        grpo_yaml.write_text(
            f"""model_name_or_path: {model_id}
attn_implementation: flash_attention_2
pad_token: "<|endoftext|>"
eos_token: "<|im_end|>"
chat_template: jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja
force_chat_template: true
dataset:
- {grpo_ds_dir}
tools_field: tools
loss_type: dapo
advantage_method: quantile_norm
kl_beta: 0.05
min_log_prob: -5.0
use_chunked_grpo_logprobs: true
max_prompt_length: 512
max_completion_length: 256
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 2
max_steps: 2
learning_rate: 2.0e-05
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
use_peft: true
lora_r: 16
lora_alpha: 32
lora_dropout: 0.0
lora_target_modules: '{lora_regex}'
output_dir: {grpo_out}
eval_strategy: "no"
save_strategy: "no"
logging_steps: 1
report_to: none
remove_unused_columns: false
""",
            encoding="utf-8",
        )
        run_checked(["python", "scripts/training/grpo/offline.py", str(grpo_yaml)], "offline.py")
        shutil.rmtree(tmp_root, ignore_errors=True)
        report["t2_4_offline_grpo_container_smoke"] = {"passed": True}
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()[-3000:]
        raise
    finally:
        Path("/mnt/halo/stage0_qwen35/stage0_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        volume.commit()
    return report


@app.local_entrypoint()
def main():
    v_path = Path(__file__).resolve().parent / "verbalizer.json"
    report = run_stage0_b200.remote(v_path.read_text(encoding="utf-8"))
    print(json.dumps(report, indent=2))

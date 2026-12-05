"""Shared Modal helpers for Track 2 SessionWiki-JEV (Qwen/Qwen4-35B-A3B) on B200."""

from __future__ import annotations

from pathlib import Path
from typing import Any

QWEN4_MODEL_ID = "Qwen/Qwen4-35B-A3B"
QWEN4_HOST_MEMORY_MIB = 196608  # 192 GiB RAM for 42 GiB HostNGramTable mmap + streaming merge
QWEN4_LORA_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj))$"
)
VERBALIZER_EXPECTED_SHA256 = "2a5d8ab7fa5c4395c1c40b8d46dc5edd698322e3205b8eadc9631cef42e29b07"

QWEN4_HALO_PATCH_FILES: tuple[str, ...] = (
    "halo/models/upstream/qwen4_moe_compat.py",
    "halo/model_loading/model_preparation.py",
    "halo/models/moe/family_specs.py",
    "halo/model_loading/liger/family_specs.py",
    "halo/model_loading/tokenizer_setup.py",
    "halo/entrypoints/model_setup.py",
    "halo/model_loading/parallel/loader.py",
    "halo/entrypoints/eval_contract.py",
)

QWEN36_STALE_VOLUME_DIRS: tuple[str, ...] = (
    "track2_current_merged",
    "track2_current_merged_tmp",
    "track2_s1a_qwen36",
    "track2_s1a_qwen36_smoke",
    "track2_s1b_qwen36",
    "track2_s1b_v2_qwen36",
    "track2_s1c_qwen36",
    "track2_s2_qwen36",
    "track2_s2_v2_qwen36",
    "track2_s2_v3_qwen36",
    "track2_final_eval",
    "hf/hub/models--Qwen--Qwen3.6-35B-A3B",
)


def build_qwen4_halo_image(modal_mod: Any):
    """Build the unmodified blackwell-1.3.0 image layered with repo-local qwen4_moe Halo patches."""
    if not modal_mod.is_local():
        return None
    repo_root = Path(__file__).resolve().parents[2]
    image = (
        modal_mod.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": "/workspace",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HALO_FLA_L2NORM_FIXED_NB": "1",
                "HF_HOME": "/mnt/halo/hf",
                "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
                "TRITON_CACHE_DIR": "/tmp/triton_cache",
                "TORCHINDUCTOR_CACHE_DIR": "/tmp/torchinductor_cache",
                "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": "/tmp/fa4_cute_cache",
                "TMPDIR": "/tmp",
            }
        )
    )
    for dirname in ("halo", "scripts", "jinja-templates", "packages"):
        src_dir = repo_root / dirname
        if src_dir.is_dir():
            image = image.add_local_dir(
                str(src_dir),
                f"/workspace/{dirname}",
                ignore=["**/__pycache__", "**/*.pyc", "*.pyc"],
            )
    common_src = repo_root / "projects/sessionwiki_jev/modal_qwen4_common.py"
    image = image.add_local_file(str(common_src), "/root/modal_qwen4_common.py")
    return image


def build_vllm_b200_image(modal_mod: Any):
    """Build the pinned whitecircle/halo:vllm-0.32.0 serving image with Modal client deps."""
    if not modal_mod.is_local():
        return None
    repo_root = Path(__file__).resolve().parents[2]
    probe = (
        "import importlib, importlib.metadata, importlib.util, shutil, subprocess, sys; "
        "deps = ["
        "('grpclib','grpclib==0.4.8'),('h2','h2==4.2.0'),('hpack','hpack==4.1.0'),"
        "('hyperframe','hyperframe==6.1.0'),('cbor2','cbor2==5.7.0'),('aiohttp','aiohttp==3.12.7'),"
        "('aiohappyeyeballs','aiohappyeyeballs==2.6.1'),('aiosignal','aiosignal==1.3.2'),"
        "('attrs','attrs==25.3.0'),('certifi','certifi==2026.10.19'),('frozenlist','frozenlist==1.6.0'),"
        "('idna','idna==3.10'),('multidict','multidict==6.4.4'),('propcache','propcache==0.3.1'),"
        "('google.protobuf','protobuf==6.31.1'),('typing_extensions','typing_extensions==4.13.2'),"
        "('yarl','yarl==1.20.0')"
        "]; "
        "missing = [s for m, s in deps if importlib.util.find_spec(m) is None]; "
        "print('missing_modal_deps=', missing, flush=True); "
        "uv_bin = shutil.which('uv'); "
        "pip_mod = subprocess.run([sys.executable, '-m', 'pip', '--version'], "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0; "
        "cmd = ([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '--no-deps', '--break-system-packages'] "
        "if pip_mod else [uv_bin, 'pip', 'install', '--python', sys.executable, '--break-system-packages', '--no-deps']); "
        "(subprocess.check_call(cmd + missing) if missing else None); "
        "[importlib.import_module(m) for m, _ in deps]; "
        "import vllm, transformers; "
        "print({'ok': True, 'vllm': vllm.__version__, 'transformers': transformers.__version__})"
    )
    return (
        modal_mod.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0")
        .entrypoint([])
        .run_commands(
            'P3=$(command -v python3 || command -v /usr/bin/python3 || command -v /usr/local/bin/python3); '
            'echo "resolved python3=$P3"; '
            '[ -e /usr/local/bin/python ] || ln -sf "$P3" /usr/local/bin/python; '
            '[ -e /usr/bin/python ] || ln -sf "$P3" /usr/bin/python; '
            "python --version"
        )
        .run_commands(f'python -c "{probe}"')
        .env(
            {
                "HF_HOME": "/mnt/halo/hf",
                "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
                "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
                "TMPDIR": "/tmp",
            }
        )
        .add_local_file(str(repo_root / "projects/sessionwiki_jev/modal_qwen4_common.py"), "/root/modal_qwen4_common.py")
    )


def prepare_vllm_qwen4_alias(
    model_source: str,
    alias_dir: str = "/tmp/vllm_qwen4_alias",
) -> Path:
    """Create a symlinked qwen4_exp + tokenizer-compat alias directory for pinned vllm-0.32.0."""
    import json
    import os
    import shutil
    from huggingface_hub import snapshot_download

    mnt_cand = Path("/mnt/halo") / model_source
    if (mnt_cand / "config.json").exists():
        src_dir = mnt_cand
    elif Path(model_source).is_dir() and (Path(model_source) / "config.json").exists():
        src_dir = Path(model_source)
    else:
        src_dir = Path(snapshot_download(model_source, local_files_only=False))

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "qwen4_moe":
        return src_dir

    dst_root = Path(alias_dir)
    shutil.rmtree(dst_root, ignore_errors=True)
    dst_root.mkdir(parents=True, exist_ok=True)

    cfg["model_type"] = "qwen4_exp"
    cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"]["model_type"] = "qwen4_exp_text"
    if isinstance(cfg.get("vision_config"), dict):
        cfg["vision_config"]["model_type"] = "qwen4_exp_vision"
        cfg["vision_config"].setdefault("deepstack_visual_indexes", [])
    (dst_root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    for item in src_dir.iterdir():
        if item.name == "config.json":
            continue
        dst = dst_root / item.name
        if item.is_file() or item.is_symlink():
            os.symlink(str(item.resolve()), str(dst))

    # Overlay tokenizer-compat when root lacks tokenizer.json or still declares custom auto_map
    tc_json = src_dir / "tokenizer_config.json"
    has_auto_map = False
    if tc_json.exists():
        try:
            has_auto_map = "auto_map" in json.loads(tc_json.read_text(encoding="utf-8"))
        except Exception:
            has_auto_map = True
    tc_compat = src_dir / "tokenizer-compat"
    if tc_compat.is_dir() and (not (src_dir / "tokenizer.json").exists() or has_auto_map):
        for tp in tc_compat.iterdir():
            tdst = dst_root / tp.name
            if tdst.exists() or tdst.is_symlink():
                tdst.unlink()
            shutil.copy2(str(tp.resolve()), str(tdst))

    return dst_root


def decode_preserving_think(tok: Any, token_ids: Any) -> str:
    """Decode token IDs preserving <think>/</think> while stripping all other tokenizer special tokens."""
    ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
    raw = tok.decode(ids, skip_special_tokens=False)
    for sp in getattr(tok, "all_special_tokens", ()) or ():
        if sp and sp not in ("<think>", "</think>"):
            raw = raw.replace(sp, "")
    return raw.strip()

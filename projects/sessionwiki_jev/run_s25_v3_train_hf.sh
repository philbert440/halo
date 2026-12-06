#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace:/outputs/track2_v2/s25_hf_runner/repo:${PYTHONPATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HALO_FLA_L2NORM_FIXED_NB=1
export TRITON_CACHE_DIR=/tmp/triton_cache
export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_cache
export FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=/tmp/fa4_cute_cache
export TMPDIR=/tmp
PY=$(command -v python || command -v python3 || echo /opt/conda/bin/python)
exec "$PY" -u /outputs/track2_v2/s25_hf_runner/repo/projects/sessionwiki_jev/run_s25_train_hf_job.py \
  --outputs_root /outputs \
  --repo_dir /outputs/track2_v2/s25_hf_runner/repo \
  --work_dir /tmp/s25_v3_work \
  --dataset_rel track2_v2/baked_s25_v3_compat_16k \
  --expected_train_rows 567 \
  --out_rel track2_v2/s25_v3_unified \
  --merged_rel track2_v2/s25_v3_unified_merged \
  --max_steps 100 \
  --learning_rate 2.2e-5 \
  --grad_accum 10 \
  --max_length 16384

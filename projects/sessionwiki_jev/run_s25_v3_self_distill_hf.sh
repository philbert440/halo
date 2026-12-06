#!/usr/bin/env bash
set -euo pipefail
PY=$(command -v python3 || command -v python || echo /opt/conda/bin/python)
export VLLM_ENFORCE_STRICT_TOOL_CALLING=0
export HF_HOME=/tmp/hf
export PYTHONPATH=/outputs/track2_v2/s25_hf_runner/repo:${PYTHONPATH:-}
exec "$PY" -u /outputs/track2_v2/s25_hf_runner/repo/projects/sessionwiki_jev/run_s25_self_distill_hf_job.py \
  --run-vllm \
  --outputs_root /outputs \
  --repo_dir /outputs/track2_v2/s25_hf_runner/repo \
  --prompts_json /outputs/track2_v2/s25_hf_runner/s25_v3_self_distill_prompts.json \
  --out_dir /outputs/track2_v2/s25_v3_self_distill

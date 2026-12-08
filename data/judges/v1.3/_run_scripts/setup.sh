#!/usr/bin/env bash
# SRW judge run on v1.3: install Kev (source, pinned commit) and fetch all weights into persistent /work storage.
set -u
export HF_HUB_CACHE=/work/12420199/hf_cache HF_HOME=/work/12420199/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0
cd /work/12420199/external/kev
echo "kev commit $(git rev-parse HEAD)"
UV_PROJECT_ENVIRONMENT=/work/12420199/envs/kev uv sync --extra serve 2>&1 | tail -3
HF=/home/ucloud/.local/bin/hf
for m in jaredpalmer/kev-27b jaredpalmer/kev-9b jaredpalmer/kev-4b; do
  echo "== $m@v1.0"; $HF download $m --revision v1.0 --quiet && echo ok
done
for m in allenai/OLMo-2-1124-7B allenai/OLMo-2-1124-7B-SFT allenai/OLMo-2-1124-7B-DPO allenai/OLMo-2-1124-7B-Instruct \
         allenai/OLMo-2-0325-32B allenai/OLMo-2-0325-32B-SFT allenai/OLMo-2-0325-32B-DPO allenai/OLMo-2-0325-32B-Instruct; do
  echo "== $m"; $HF download $m --include "*.json" "*.safetensors" "*.txt" "*.model" --quiet && echo ok
done
echo SETUP DONE

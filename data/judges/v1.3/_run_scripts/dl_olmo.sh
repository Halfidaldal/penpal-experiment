#!/usr/bin/env bash
export HF_HUB_CACHE=/work/12420199/hf_cache HF_HOME=/work/12420199/hf_cache
for m in allenai/OLMo-2-1124-7B allenai/OLMo-2-1124-7B-SFT allenai/OLMo-2-1124-7B-DPO allenai/OLMo-2-1124-7B-Instruct \
         allenai/OLMo-2-0325-32B allenai/OLMo-2-0325-32B-SFT allenai/OLMo-2-0325-32B-DPO allenai/OLMo-2-0325-32B-Instruct; do
  /home/ucloud/.local/bin/hf download $m --include "*.json" "*.safetensors" "*.txt" "*.model" --quiet >/dev/null 2>&1 && echo "ok $m $(date +%T)" || echo "FAIL $m"
done
echo OLMO DL DONE

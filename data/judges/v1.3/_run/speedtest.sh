#!/usr/bin/env bash
for p in $(pgrep -f "[h]f download"); do kill $p; done
export HF_TOKEN=$(cat /work/12420199/hf_token) HF_HUB_CACHE=/home/ucloud/hf_cache HF_HOME=/home/ucloud/hf_home HF_XET_HIGH_PERFORMANCE=1
/home/ucloud/.local/bin/hf auth whoami 2>&1 | grep -v Hint | head -2
nohup /home/ucloud/.local/bin/hf download allenai/OLMo-2-1124-7B --include "*.json" "*.safetensors" "*.txt" "*.model" --quiet > /tmp/t.log 2>&1 &
sleep 8; a=$(du -sm /home/ucloud/hf_cache /home/ucloud/hf_home | awk "{s+=\$1} END {print s}"); sleep 30
b=$(du -sm /home/ucloud/hf_cache /home/ucloud/hf_home | awk "{s+=\$1} END {print s}"); echo "$(( (b-a)/30 )) MB/s with token"

#!/usr/bin/env bash
# Plain LLM comparison for the SRW: Gemma-4-31B base (plain prompt) and -it (plain + chat), GPU 1 next to the OLMo-7B lane.
set -u
export HF_TOKEN=$(cat /work/12420199/hf_token) HF_HUB_CACHE=/home/ucloud/hf_cache HF_HOME=/home/ucloud/hf_home HF_HUB_DISABLE_XET=1
REC=/work/12420199/penpal-reception; LOG=/work/12420199/srw/logs; PY=/home/ucloud/envs/penpal/bin/python
/home/ucloud/.local/bin/hf download google/gemma-4-31B-it --quiet > /dev/null 2>&1 && echo "downloaded gemma4-31b-it $(date +%T)" &
DL=$!
run() { [ -f $REC/data/judges/v1.3/$2_$3/summary.json ] && { echo "skip $2_$3"; return; }; (cd $REC && CUDA_VISIBLE_DEVICES=1 $PY scripts/12_choice_prompt_judges.py --model $1 --tag $2 --format $3 --batch-size 16 > $LOG/judge_$2_$3.log 2>&1) \
          && echo "done $2_$3 $(date +%T)" || echo "FAIL $2_$3"; }
run google/gemma-4-31B gemma4-31b-base plain
wait $DL
run google/gemma-4-31B-it gemma4-31b-it plain
run google/gemma-4-31B-it gemma4-31b-it chat
echo GEMMA LANE DONE

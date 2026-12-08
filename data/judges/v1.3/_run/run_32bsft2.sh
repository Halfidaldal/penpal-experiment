#!/usr/bin/env bash
set -u
export HF_TOKEN=$(cat /work/12420199/hf_token) HF_HUB_CACHE=/home/ucloud/hf_cache HF_HOME=/home/ucloud/hf_home HF_HUB_DISABLE_XET=1
REC=/work/12420199/penpal-reception; LOG=/work/12420199/srw/logs; PY=/home/ucloud/envs/kev/bin/python
for F in plain chat; do
  (cd $REC && CUDA_VISIBLE_DEVICES=0 $PY scripts/12_choice_prompt_judges.py --model allenai/OLMo-2-0325-32B-SFT --tokenizer allenai/OLMo-2-0325-32B-DPO \
     --tag olmo2-32b-sft --format $F --batch-size 16 > $LOG/judge_olmo2-32b-sft_$F.log 2>&1) && echo "done olmo2-32b-sft_$F $(date +%T)" || echo "FAIL olmo2-32b-sft_$F"
done
echo SFT32 DONE

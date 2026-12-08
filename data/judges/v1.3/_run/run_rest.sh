#!/usr/bin/env bash
# OLMo-2 stages (7B, 32B) and Gemma-4-31B base/-it as plain choice-prompt judges on v1.3, single GPU, one env
# (kev env: transformers 5.17, torch 2.8). Plain prompt for every model; post-trained ones also in chat format.
set -u
export HF_TOKEN=$(cat /work/12420199/hf_token) HF_HUB_CACHE=/home/ucloud/hf_cache HF_HOME=/home/ucloud/hf_home HF_HUB_DISABLE_XET=1
REC=/work/12420199/penpal-reception; LOG=/work/12420199/srw/logs; PY=/home/ucloud/envs/kev/bin/python
MODELS="allenai/OLMo-2-1124-7B:olmo2-7b-base allenai/OLMo-2-1124-7B-SFT:olmo2-7b-sft allenai/OLMo-2-1124-7B-DPO:olmo2-7b-dpo
allenai/OLMo-2-1124-7B-Instruct:olmo2-7b-instruct allenai/OLMo-2-0325-32B:olmo2-32b-base allenai/OLMo-2-0325-32B-SFT:olmo2-32b-sft
allenai/OLMo-2-0325-32B-DPO:olmo2-32b-dpo allenai/OLMo-2-0325-32B-Instruct:olmo2-32b-instruct
google/gemma-4-31B:gemma4-31b-base google/gemma-4-31B-it:gemma4-31b-it"

# prefetch everything in parallel (weights only where safetensors exist; from_pretrained fetches converted ones otherwise)
for mt in $MODELS; do M=${mt%%:*}; T=${mt##*:}
  $PY -c "from huggingface_hub import snapshot_download as s; s('$M', max_workers=16, allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja']); print('ok')" > $LOG/dl_$T.log 2>&1 &
done

for mt in $MODELS; do M=${mt%%:*}; T=${mt##*:}
  until grep -q "^ok" $LOG/dl_$T.log 2>/dev/null; do grep -q Traceback $LOG/dl_$T.log 2>/dev/null && break; sleep 15; done
  case $T in *base) FMTS=plain;; *) FMTS="plain chat";; esac
  case $T in *32b*|*31b*) BS=16;; *) BS=32;; esac
  for F in $FMTS; do
    [ -f $REC/data/judges/v1.3/${T}_$F/summary.json ] && { echo "skip ${T}_$F"; continue; }
    (cd $REC && CUDA_VISIBLE_DEVICES=0 $PY scripts/12_choice_prompt_judges.py --model $M --tag $T --format $F --batch-size $BS > $LOG/judge_${T}_$F.log 2>&1) \
      && echo "done ${T}_$F $(date +%T)" || echo "FAIL ${T}_$F"
  done
done
echo REST RUN DONE

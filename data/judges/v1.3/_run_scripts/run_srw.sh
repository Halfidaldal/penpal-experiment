#!/usr/bin/env bash
# EACL SRW judge run on reception stimuli v1.3 (1,129 frozen pairs, both orders). Three lanes, one per GPU;
# each lane downloads its own weights (local disk, authenticated) and judges as soon as a model is in.
#   GPU 0: Kev-27B, 9B, 4B (weights @v1.0) via kev.serve; one context (v1.3 window = whole story so far).
#   GPU 1: OLMo-2-1124-7B base/SFT/DPO/Instruct (shares the GPU with another job; 7B fits in the free memory).
#   GPU 2: OLMo-2-0325-32B base/SFT/DPO/Instruct.
# OLMo: plain choice prompt for every stage; post-trained stages also in their chat template.
set -u
export HF_TOKEN=$(cat /work/12420199/hf_token) HF_HUB_CACHE=/home/ucloud/hf_cache HF_HOME=/home/ucloud/hf_home HF_HUB_DISABLE_XET=1
REC=/work/12420199/penpal-reception; LOG=/work/12420199/srw/logs; PY=/home/ucloud/envs/penpal/bin/python
KEVPY=/work/12420199/envs/kev/bin/python; HFCLI=/home/ucloud/.local/bin/hf

kev_lane() {
  for spec in "jaredpalmer/kev-27b v1.0 kev27b" "jaredpalmer/kev-9b v1.0 kev9b" "jaredpalmer/kev-4b v1.0 kev4b"; do
    set -- $spec; REPO=$1; REV=$2; TAG=$3
    $HFCLI download $REPO --revision $REV --quiet > /dev/null 2>&1 && echo "downloaded $TAG $(date +%T)"
    (cd /work/12420199/external/kev && CUDA_VISIBLE_DEVICES=0 exec $KEVPY -m kev.serve --run $REPO@$REV --port 8009 --device cuda) > $LOG/kev_serve_$TAG.log 2>&1 &
    SP=$!
    up=0; for i in $(seq 1 1440); do curl -sf localhost:8009/v1/models >/dev/null && { up=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 5; done
    if [ $up = 1 ]; then
      echo "kev up $TAG $(date +%T)"
      (cd $REC && $PY scripts/11_system1_judges.py --mode run --tag $TAG --context window --items frozen --workers 8 > $LOG/judge_$TAG.log 2>&1) \
        && echo "done $TAG $(date +%T)" || echo "FAIL judge $TAG"
    else echo "FAIL serve $TAG (see kev_serve_$TAG.log)"; fi
    kill $SP 2>/dev/null; sleep 20
  done
  echo KEV LANE DONE
}

olmo_lane() {   # <gpu> <size, e.g. 1124-7B> <batch size>
  local GPU=$1 S=$2 BS=$3
  for stage in "" -SFT -DPO -Instruct; do
    M=allenai/OLMo-2-$S$stage; TAG=olmo2-$(echo $S | cut -d- -f2 | tr A-Z a-z)-$(echo ${stage:-base} | tr -d - | tr A-Z a-z)
    $HFCLI download $M --include "*.json" "*.safetensors" "*.txt" "*.model" --quiet > /dev/null 2>&1 \
      && echo "downloaded $TAG $(date +%T)" || { echo "FAIL download $M"; continue; }
    for FMT in plain chat; do
      [ $FMT = chat ] && [ -z "$stage" ] && continue
      [ -f $REC/data/judges/v1.3/${TAG}_$FMT/summary.json ] && { echo "skip ${TAG}_$FMT"; continue; }
      (cd $REC && CUDA_VISIBLE_DEVICES=$GPU $PY scripts/12_choice_prompt_judges.py --model $M --tag $TAG --format $FMT --batch-size $BS > $LOG/judge_${TAG}_$FMT.log 2>&1) \
        && echo "done ${TAG}_$FMT $(date +%T)" || echo "FAIL ${TAG}_$FMT"
    done
  done
  echo "OLMO LANE $S DONE"
}

kev_lane > $LOG/lane_kev.log 2>&1 &
olmo_lane 1 1124-7B 32 > $LOG/lane_olmo7b.log 2>&1 &
olmo_lane 2 0325-32B 16 > $LOG/lane_olmo32b.log 2>&1 &
wait
echo SRW RUN DONE

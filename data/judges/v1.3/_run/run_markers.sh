#!/usr/bin/env bash
# A7 markers on v1.3 options (script 13). Two envs as in EMNLP: surprisal (transformers>=5.5) and embeddings (<5).
set -u
export HF_TOKEN=$(cat /work/12420199/hf_token) HF_HUB_CACHE=/home/ucloud/hf_cache HF_HOME=/home/ucloud/hf_home HF_HUB_DISABLE_XET=1
REC=/work/12420199/penpal-reception; LOG=/work/12420199/srw/logs; SRC=/work/12420199/penpal-emnlp-acl-src
A=/home/ucloud/envs/surp; B=/home/ucloud/envs/emb; mkdir -p $LOG /home/ucloud/envs
(uv venv -q --python 3.12 $A && uv pip install -q --python $A/bin/python torch==2.9.0 "transformers>=5.5" tokenizers accelerate protobuf pandas pyarrow pyyaml tqdm huggingface_hub && echo "env surp ok $(date +%T)") &
(uv venv -q --python 3.12 $B && uv pip install -q --python $B/bin/python torch==2.9.0 "transformers>=4.41,<5" sentence-transformers==5.1.2 pandas pyarrow pyyaml tqdm && echo "env emb ok $(date +%T)") &
wait
for m in google/gemma-4-31B google/gemma-4-12B Kingsoft-LLM/QZhou-Embedding sentence-transformers/paraphrase-multilingual-mpnet-base-v2; do
  $A/bin/python -c "from huggingface_hub import snapshot_download as s; s('$m', max_workers=16); print('ok $m')" > $LOG/dl_marker_$(basename $m).log 2>&1 &
done
wait; cat $LOG/dl_marker_*.log | grep "^ok"
cd $REC
(CUDA_VISIBLE_DEVICES=0 $A/bin/python scripts/13_score_markers.py --step surprisal --emnlp-src $SRC > $LOG/markers_surprisal.log 2>&1 && echo "surprisal done $(date +%T)" || echo "FAIL surprisal") &
(CUDA_VISIBLE_DEVICES=0 $B/bin/python scripts/13_score_markers.py --step embed --emnlp-src $SRC > $LOG/markers_embed.log 2>&1 && echo "embed done $(date +%T)" || echo "FAIL embed") &
wait
$A/bin/python scripts/13_score_markers.py --step merge > $LOG/markers_merge.log 2>&1 && echo "merge done" || echo "FAIL merge"
echo MARKERS DONE

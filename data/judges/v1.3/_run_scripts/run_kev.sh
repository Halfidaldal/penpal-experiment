#!/usr/bin/env bash
# Kev judges (27B, 9B, 4B @v1.0) on reception stimuli v1.3, single-GPU job. See /work/12420199/CLAUDE.md for the download rules.
set -u
export HF_TOKEN=$(cat /work/12420199/hf_token) HF_HUB_CACHE=/home/ucloud/hf_cache HF_HOME=/home/ucloud/hf_home HF_HUB_DISABLE_XET=1
export UV_PROJECT_ENVIRONMENT=/home/ucloud/envs/kev
REC=/work/12420199/penpal-reception; LOG=/work/12420199/srw/logs; KEV=/work/12420199/external/kev
PY=$UV_PROJECT_ENVIRONMENT/bin/python
mkdir -p $LOG /home/ucloud/envs

echo "env $(date +%T)"
(cd $KEV && uv sync --extra serve -q) && uv pip install -q --python $PY pandas pyarrow pyyaml requests && echo "env ok $(date +%T)" || { echo "FAIL env"; exit 1; }

fetch() { $PY - "$@" <<'PY'
import sys, json, os
from huggingface_hub import snapshot_download
repo, rev = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
p = snapshot_download(repo, revision=rev, max_workers=16)
print("ok", repo, rev or "", flush=True)
cfg = os.path.join(p, "adapter_config.json")
if os.path.exists(cfg):
    base = json.load(open(cfg)).get("base_model_name_or_path")
    if base:
        snapshot_download(base, max_workers=16, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
        print("ok base", base, flush=True)
PY
}
fetch jaredpalmer/kev-27b v1.0 > $LOG/dl_kev27b.log 2>&1 &
fetch jaredpalmer/kev-9b v1.0  > $LOG/dl_kev9b.log 2>&1 &
fetch jaredpalmer/kev-4b v1.0  > $LOG/dl_kev4b.log 2>&1 &

for spec in "jaredpalmer/kev-27b v1.0 kev27b" "jaredpalmer/kev-9b v1.0 kev9b" "jaredpalmer/kev-4b v1.0 kev4b"; do
  set -- $spec; REPO=$1; REV=$2; TAG=$3
  [ -f $REC/data/judges/v1.3/${TAG}_window/summary.json ] && { echo "skip $TAG"; continue; }
  until grep -q "^ok $REPO" $LOG/dl_$TAG.log 2>/dev/null; do grep -q Traceback $LOG/dl_$TAG.log 2>/dev/null && break; sleep 30; done
  grep -q Traceback $LOG/dl_$TAG.log && { echo "FAIL download $TAG"; continue; }
  if [ $TAG != kev27b ]; then until grep -q "^ok base" $LOG/dl_$TAG.log; do grep -q Traceback $LOG/dl_$TAG.log && break; sleep 30; done; fi
  echo "downloaded $TAG $(date +%T)"
  (cd $KEV && CUDA_VISIBLE_DEVICES=0 exec $PY -m kev.serve --run $REPO@$REV --port 8009 --device cuda) > $LOG/kev_serve_$TAG.log 2>&1 &
  SP=$!
  up=0; for i in $(seq 1 720); do curl -sf localhost:8009/v1/models >/dev/null && { up=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 5; done
  if [ $up = 1 ]; then
    echo "kev up $TAG $(date +%T)"
    (cd $REC && $PY scripts/11_system1_judges.py --mode run --tag $TAG --context window --items frozen --workers 8 > $LOG/judge_$TAG.log 2>&1) \
      && echo "done $TAG $(date +%T)" || echo "FAIL judge $TAG"
  else echo "FAIL serve $TAG (see kev_serve_$TAG.log)"; fi
  kill $SP 2>/dev/null; sleep 20
done
echo KEV RUN DONE

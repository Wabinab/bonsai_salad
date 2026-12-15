#!/usr/bin/env bash
set -u
cd /app

# No mmproj, no TEST_KERNELS: those were llama.cpp-only.
# Slot count is controlled by --host-state-slots / --device-state-slots (no --parallel here).
/opt/ninfer/multi/ninfer-serve /models/target.ninfer \
  --model-id bonsai-2-25-27b \
  --kv-dtype rk4v4-e8 \
  --spec dspine --draft-model /models/draft.ninfer \
  --draft-tokens "${DRAFT_TOKENS}" --adaptive-mtp \
  --max-context "${BONSAI_CTX}" --kv-capacity "${BONSAI_CTX}" \
  --host-kv-mib 2048 --host-state-slots 2 --device-state-slots 0 \
  --default-thinking-budget 8192 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 \
  --reasoning-loop conclude \
  --vision-cpu --vision-max-merged 1024 \
  --host "${BONSAI_HOST}" --port "${PORT}" &
LLAMA=$!
python /app/app.py &
API=$!
trap 'kill $LLAMA $API 2>/dev/null' TERM INT
wait -n
code=$?
kill $LLAMA $API 2>/dev/null
exit $(( code == 0 ? 1 : code ))   # either child dying = unhealthy; Salad restarts the container
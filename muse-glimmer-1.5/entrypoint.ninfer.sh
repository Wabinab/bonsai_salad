#!/usr/bin/env bash
set -u
cd /app

# Salad only (REQUIRE_GPU=1): no GPU -> ask for reallocation.
if [ "${REQUIRE_GPU:-0}" = 1 ] && ! nvidia-smi -L >/dev/null 2>&1; then
  echo "[boot] no NVIDIA GPU, reallocating"
  curl -sf --noproxy '*' -X POST http://169.254.169.254/v1/reallocate \
    -H 'Metadata: true' -H 'Content-Type: application/json' \
    -d '{"reason":"no NVIDIA device detected"}' && sleep 300
  exit 1
fi

# Env knobs: CTX, KV (int8|bf16|sk4v4), DRAFT_TOKENS (1-15), NINFER_ARGS (appended last).
# DFlash2 is inside the .ninfer file. Vision cannot run on CPU for Glimmer: overlay keeps
# its weights in host RAM and computes on the GPU.
ninfer-serve /models/target.ninfer \
  --model-id muse-glimmer-1.5-30b \
  --max-context "${CTX}" --kv-capacity "${CTX}" --max-concurrency 1 \
  --kv-dtype "${KV}" \
  --spec dflash2 --draft-tokens "${DRAFT_TOKENS}" --lookup-ngram 8 \
  --vision --vision-residency overlay --vision-max-merged 1024 \
  --embedding-residency host \
  --host-kv-mib 2048 --host-state-slots 2 --device-state-slots 0 \
  --host 127.0.0.1 --port "${PORT}" ${NINFER_ARGS:-} &
LLM=$!
python /app/app.py &
API=$!
trap 'kill $LLM $API 2>/dev/null' TERM INT
wait -n
code=$?
kill $LLM $API 2>/dev/null
exit $(( code == 0 ? 1 : code ))   # either child dying = unhealthy; the host restarts the container
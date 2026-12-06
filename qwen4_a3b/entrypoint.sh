#!/usr/bin/env bash
set -u
cd /app

# Deploy-time knobs (Salad env), nothing needs a rebuild:
#   CTX=65536            context size (check "KV buffer" in the log, then raise)
#   KV=q8_0              KV cache type (f16 = no quantization)
#   SPEC=1|0             MTP drafting
#   N_CPU_MOE=<n>        experts of the first n layers stay in RAM (99 = all). Unset = everything on GPU
#   MOE_CACHE_MIB=<n>    GPU cache for the RAM-resident experts (needs N_CPU_MOE). Decode only
#   MOE_CACHE_SHARE=0    --moe-cache-cpu-share; small cache wants high (0.95), big cache wants ~0
#   TUNE=1               run llama.cpp's moe-cache-tune.py, print result to the log, then idle (N_CPU_MOE ignored)
#   MMPROJ=off           ignore the baked-in vision projector (it runs on CPU when used)
#   LLAMA_ARGS=...       anything else, e.g. "--min-p 0.01 --presence-penalty 1.5" for loopy tiny quants
# Sampling is NOT set here: app.py sends the full set on every request.

# Split build (BAKE_ENGRAM=0): fetch the missing engram shard. No-op work otherwise is skipped.
[ "${BAKE_ENGRAM}" = 1 ] || hf download unsloth/Qwen4-35B-A3B-GGUF --include "${QUANT}/*" --local-dir /models
GGUF=$(ls /models/*/*-00001-of-*.gguf | head -1)

# PORT is where app.py looks for llama-server.
BASE=(-m "$GGUF" --alias qwen4-35b-a3b -np 1 -ngl 999 -c "$CTX" -ctk "$KV" -ctv "$KV"
      --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU)   # engram stays on SSD, read on demand
[ "${MMPROJ:-on}" != off ] && [ -f /models/mmproj-BF16.gguf ] && BASE+=(--mmproj /models/mmproj-BF16.gguf --no-mmproj-offload)

if [ "${TUNE:-0}" = 1 ]; then
  python3 /opt/moe-cache-tune.py -- /opt/llama/bin/llama-server "${BASE[@]}" -cmoe -t "$(nproc)"
  sleep infinity
fi

ARGS=("${BASE[@]}" --host 127.0.0.1 --port "$PORT")
[ "${SPEC}" = 1 ] && ARGS+=(--spec-type draft-mtp --spec-draft-n-max 2)
[ -n "${N_CPU_MOE:-}" ] && ARGS+=(--n-cpu-moe "$N_CPU_MOE")
[ -n "${MOE_CACHE_MIB:-}" ] && ARGS+=(--moe-cache-mib "$MOE_CACHE_MIB" --moe-cache-cpu-share "${MOE_CACHE_SHARE:-0}")

/opt/llama/bin/llama-server "${ARGS[@]}" ${LLAMA_ARGS:-} &
LLAMA=$!
python /app/app.py &
API=$!
trap 'kill $LLAMA $API 2>/dev/null' TERM INT
wait -n
code=$?
kill $LLAMA $API 2>/dev/null
exit $(( code == 0 ? 1 : code ))   # either child dying = unhealthy; Salad restarts the container

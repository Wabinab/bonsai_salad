#!/usr/bin/env bash
set -u
cd /app

if ! /opt/llama/bin/llama-server --list-devices 2>&1 | grep -q ROCm0; then
  echo "[boot] no ROCm GPU, reallocating"
  curl -sf --noproxy '*' -X POST http://169.254.169.254/v1/reallocate \
    -H 'Metadata: true' -H 'Content-Type: application/json' \
    -d '{"reason":"no ROCm device detected"}' && sleep 300
  exit 1
fi

# Deploy-time knobs (Salad env), nothing needs a rebuild:
#   QUANT=UD-IQ3_XXS     REQUIRED unless baked. Folder in unsloth/Qwen4-35B-A3B-GGUF. Env overrides the baked one
#   HF_TOKEN=...         Salad secret; authenticated downloads get higher HF rate limits
#   CTX=131072           context size. llama-server allocates KV for all of it at load, so too big = fails at start
#   KV=q4_0              KV cache type (q8_0 / f16 for more fidelity)
#   SPEC=1|0             MTP drafting
#   N_CPU_MOE=<n>        experts of the first n layers stay in RAM (99 = all). Unset = everything on GPU
#   MOE_CACHE_MIB=<n>    GPU cache for the RAM-resident experts (needs N_CPU_MOE). Decode only
#   MOE_CACHE_SHARE=0    --moe-cache-cpu-share; small cache wants high (0.95), big cache wants ~0
#   TUNE=1               run llama.cpp's moe-cache-tune.py, print result to the log, then idle (N_CPU_MOE ignored)
#   MMPROJ=off           ignore the baked-in vision projector (it runs on CPU when used)
#   LLAMA_ARGS=...       anything else, e.g. "--min-p 0.01 --presence-penalty 1.5" for loopy tiny quants
# Sampling and max_tokens are NOT set here: the frontend/app.py send them per request.

Q="${QUANT:?set QUANT, e.g. UD-IQ3_XXS}"
# Always sync: a no-op when the files are complete (baked or kept across a restart), resumes a partial download.
# If HF is unreachable we still try whatever is on disk; llama-server then fails loudly and Salad restarts us.
INC=("$Q/*"); [ "${MMPROJ:-on}" != off ] && INC+=("mmproj-BF16.gguf")   # projector lives at the repo root, not in $Q/
hf download unsloth/Qwen4-35B-A3B-GGUF --include "${INC[@]}" --local-dir /models || echo "[boot] hf download failed; trying files on disk"
GGUF=$(ls /models/"$Q"/*-00001-of-*.gguf | head -1)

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

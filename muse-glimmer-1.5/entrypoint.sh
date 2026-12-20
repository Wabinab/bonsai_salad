#!/usr/bin/env bash
set -u
cd /app

# ROCm/Salad images only (they bake REQUIRE_ROCM=1): when no AMD device enumerates, ask the host
# to reallocate and die so the group gets rescheduled. The CUDA image for Modal leaves it unset
# and skips this whole block (Modal has no Salad metadata service; it would crash-loop there).
if [ "${REQUIRE_ROCM:-0}" = 1 ] && ! /opt/llama/bin/llama-server --list-devices 2>&1 | grep -q ROCm0; then
  echo "[boot] no ROCm GPU, reallocating"
  curl -sf --noproxy '*' -X POST http://169.254.169.254/v1/reallocate \
    -H 'Metadata: true' -H 'Content-Type: application/json' \
    -d '{"reason":"no ROCm device detected"}' && sleep 300
  exit 1
fi

# unsloth/Muse-Glimmer-1.5-30B-GGUF keeps every file at the repo ROOT (no per-quant folders, no
# -00001-of- shards for the UD quants; the glob below tolerates shards anyway):
#   Muse-Glimmer-1.5-30B-<QUANT>.gguf          e.g. Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf (15.68 GB)
#   mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf    INT4 vision projector, 1.66 GB (exact conv of Meta's INT4 vision)
#   mmproj-Muse-Glimmer-1.5-30B-BF16.gguf      BF16 vision projector, ~3.8 GB (MMPROJ=bf16)
#   dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf    default DFlash-2 drafter, 1.88 GB
#   dflash/dflash-...-{Q8_0,BF16,NVFP4}.gguf   other drafter precisions (DRAFT env)
STEM=Muse-Glimmer-1.5-30B
REPO=unsloth/Muse-Glimmer-1.5-30B-GGUF
DRAFT="${DRAFT:-dflash-${STEM}-Q4_K_M.gguf}"

# Deploy-time knobs (Salad env / Modal function env), nothing needs a rebuild:
#   QUANT=UD-IQ4_XS     REQUIRED unless baked. Env overrides the baked one
#   HF_TOKEN=...        Salad secret; authenticated downloads get higher HF rate limits
#   CTX=262144          context. Only 13/52 layers attend to the full chat: 13 KiB/token KV @ f16
#                       (262144 -> ~3.25 GB @ f16, ~1.72 GB @ q8_0, ~0.86 GB @ q4_0); the 39 SWA
#                       layers only ever hold their 2048-token window (~78 MB, fixed)
#   KV=q8_0             KV cache type. q4_0 saves ~0.86 GB but hurts most exactly at long context
#   SPEC=1|0            DFlash-2 speculative decoding with the INT4 drafter (1.88 GB)
#   DRAFT=...           drafter file, e.g. dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf
#   SPEC_DRAFT_N=15     --spec-draft-n-max (Unsloth's recommended draft length for DFlash-2)
#   SPEC_TYPE=...       only if this build refuses to speculate from -md alone, e.g. dflash
#                       (check: llama-server --help | grep -i spec)
#   MMPROJ=on|bf16|off  on = INT4 Q4_K_M projector (default, 1.66 GB, runs on CPU), bf16 = BF16
#                       (~3.8 GB, matters on 16 GB RAM boxes), off = text-only
#   ALIAS=...           served name (default muse-glimmer-1.5-30b); set if your app pins the old one
#   LLAMA_ARGS=...      anything else, appended last: a later duplicate flag overrides earlier ones
# Sampling and max_tokens are NOT set here: the frontend app files send them per request.

Q="${QUANT:?set QUANT, e.g. UD-IQ4_XS}"
CTX="${CTX:-262144}"
KV="${KV:-q8_0}"

# Always sync: a no-op when the files are complete (baked or kept across a restart), resumes a
# partial download. If HF is unreachable we still try whatever is on disk; llama-server then
# fails loudly and the host restarts us.
INC=("${STEM}-${Q}*.gguf")   # single file or shards, both match
case "${MMPROJ:-on}" in
  bf16) MMPROJ_FILE="mmproj-${STEM}-BF16.gguf" ;;
  off)  MMPROJ_FILE="" ;;
  *)    MMPROJ_FILE="mmproj-${STEM}-Q4_K_M.gguf" ;;
esac
[ -n "$MMPROJ_FILE" ] && INC+=("$MMPROJ_FILE")
[ "${SPEC:-1}" = 1 ] && INC+=("$DRAFT")
hf download "$REPO" --include "${INC[@]}" --local-dir /models || echo "[boot] hf download failed; trying files on disk"

GGUF=$(ls /models/"${STEM}-${Q}"*.gguf 2>/dev/null | head -1)
[ -n "$GGUF" ] || { echo "[boot] no GGUF matching ${STEM}-${Q} under /models"; exit 1; }

# PORT is where app.py looks for llama-server.
BASE=(-m "$GGUF" --alias "${ALIAS:-muse-glimmer-1.5-30b}" -np 1 -ngl 999 -c "$CTX" -ctk "$KV" -ctv "$KV"
      --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU)   # harmless: matches the Qwen4 engram tensors, nothing on this dense model
[ -n "$MMPROJ_FILE" ] && [ -f "/models/$MMPROJ_FILE" ] && BASE+=(--mmproj "/models/$MMPROJ_FILE" --no-mmproj-offload)

ARGS=("${BASE[@]}" --host 127.0.0.1 --port "${PORT:?set PORT (the app looks for llama-server there)}")

# Qwen4 carried its MTP head inside the main GGUF, hence --spec-type draft-mtp with no second file.
# Muse Glimmer's DFlash-2 drafter is a SEPARATE GGUF: -md loads it and speculation normally starts
# from that alone. If this build wants the drafter mode spelled out (llama-server --help | grep -i spec),
# set SPEC_TYPE=dflash (or whatever --help shows) as a container env; no rebuild needed.
if [ "${SPEC:-1}" = 1 ]; then
  if [ -f "/models/$DRAFT" ]; then
    ARGS+=(-md "/models/$DRAFT" --spec-draft-n-max "${SPEC_DRAFT_N:-15}")
    [ -n "${SPEC_TYPE:-}" ] && ARGS+=(--spec-type "$SPEC_TYPE")
  else
    echo "[boot] drafter /models/$DRAFT missing; running without speculative decoding"
  fi
fi

/opt/llama/bin/llama-server "${ARGS[@]}" ${LLAMA_ARGS:-} &
LLAMA=$!
python /app/app.py &
API=$!
trap 'kill $LLAMA $API 2>/dev/null' TERM INT
wait -n
code=$?
kill $LLAMA $API 2>/dev/null
exit $(( code == 0 ? 1 : code ))   # either child dying = unhealthy; the host restarts the container
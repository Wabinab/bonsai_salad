#!/usr/bin/env bash
set -u
cd /app

# Used on Salad and Modal. On Salad a node without a working GPU asks to be reallocated (see below).
# On Modal gpu=GPU guarantees the device, so the check simply passes there.

# Deploy-time knobs (set via image_env in qwen4_35b_ninfer.py), nothing needs a rebuild:
#   QUANT (baked)        the image carries /models/Qwen4-35B-A3B-${QUANT}-ninfer-v3.ninfer
#                        (Dockerfile.ninfer --build-arg QUANT=...); the entrypoint only picks it
#   TABLE=BF16           n-gram table precision to serve: BF16 (38.15 GiB, the card's
#                        recommendation) / Q8_0 (20.27 GiB) / IQ4_NL (10.73 GiB). The artifact
#                        names the IQ4_NL table, so the engine WARNs with BF16/Q8_0 -- expected
#   TABLE_DIR=/models    first place to look for the table (Modal mounts the volume at /ngram-table)
#   CTX=131072           --max-context (native window 1M; the card's example is 32768)
#   KV=<dtype>           optional --kv-dtype passthrough. The card's checks mention INT8 KV and
#                        BF16 KV for this model; RTX-PRO-6000 sets bf16 in the Modal script.
#                        Unset = engine default. Replaces llama.cpp's -ctk/-ctv knob.
#   EXPERT_RESIDENCY     device | host | disk -- verified flag from ninfer's options.md. Unset:
#                        device on 40 GB+ cards; on smaller cards (< 40 GiB VRAM, e.g. A10 24 GB)
#                        auto-selects disk instead, because device cannot fit there (20.1 GiB of
#                        IQ4_XS weights vs 23,028 MiB usable after ECC). host = the card's 24 GB
#                        recipe (experts pinned to RAM at boot: slower cold load -- if you set it,
#                        also raise the Modal memory request). disk = experts streamed from the
#                        baked artifact file, the ninfer analog of the old --load-mode mmap
#                        --lazy-mode boot (fastest cold start, some decode cost).
#   N_CPU_MOE=<n>        any non-zero = EXPERT_RESIDENCY=host (old-config compatibility alias)
#   EXPERT_CACHE_MIB=<n> --expert-cache-mib (default auto = free VRAM after startup)
#   NGRAM_RAM=1          --ngram-residency ram: the whole table in RAM (needs 38.15 GiB spare;
#                        raise the Modal memory request if you use it). Default is disk residency:
#                        16 rows/token read from the file, page cache warms after start
#   MMPROJ=off           don't pass --vision (the Vision tower ships INSIDE the .ninfer file;
#                        there is no separate mmproj download any more)
#   VISION_RESIDENCY     resident (default) | overlay -- where the Vision tower lives. WARNING:
#                        CPU vision does NOT exist for this model. The engine hard-rejects it at
#                        artifact inspection ("Qwen4-35B-A3B runs its Vision tower on the GPU
#                        (--vision-residency resident|overlay)"), so llama.cpp's
#                        --no-mmproj-offload placement (the old VISION_CPU=1 here) has no ninfer
#                        equivalent and was removed. resident = tower always in VRAM (0.9 GB BF16);
#                        overlay = engine brings it in for image requests (lower steady VRAM).
#   LLAMA_ARGS=...       anything else for ninfer-serve, e.g. "--min-p 0.01 --presence-penalty 1.5"
#                        for loopy quants, or slot tuning like
#                        "--host-kv-mib 2048 --host-state-slots 2 --device-state-slots 0"
# Sampling and max_tokens are NOT set per request here: app.py sends them; the ninfer-serve
# sampling flags below are only engine-side fallbacks (mirrors the bonsai reference entrypoint,
# and matches app.py's INFERENCE_DEFAULTS).
#
# Removed llama.cpp knobs with NO ninfer equivalent (see the migration report):
#   MOE_CACHE_MIB / MOE_CACHE_SHARE (--moe-cache-mib / --moe-cache-cpu-share): ninfer manages its
#     expert cache itself; only --expert-residency / --expert-cache-mib are exposed.
#   TUNE=1: moe-cache-tune.py ships with llama.cpp only, not in the ninfer-all image.
#   SPEC=1|0 (--spec-type draft-mtp --spec-draft-n-max): the MTP block is inside the .ninfer
#     artifact; drafting (up to 6 tokens/round, confidence floor 0.9 since release 2026-12-15.2)
#     is automatic -- no flags, no drafter file to bake.

if ! nvidia-smi -L >/dev/null 2>&1; then
  nvidia-smi -L 2>&1 | head -10
  echo "[boot] no working NVIDIA GPU, reallocating"
  # Never exit here: exiting restarts the container on this same node before Salad can move it.
  while true; do
    code=$(curl -s -m 20 -o /tmp/realloc -w '%{http_code}' --noproxy '*' -X POST http://169.254.169.254/v1/reallocate \
      -H 'Metadata: true' -H 'Content-Type: application/json' \
      -d '{"reason":"no CUDA device detected"}' || true)
    echo "[boot] reallocate request: HTTP $code $(head -c 300 /tmp/realloc 2>/dev/null || true)"
    sleep 60
  done
fi

# Up before any download, so Salad's probes get an answer (503 until the engine is ready).
python /app/app.py &
API=$!
trap 'kill $API 2>/dev/null; exit 1' TERM INT

Q="${QUANT:-UD-IQ4_XS}"
MODEL="Qwen4-35B-A3B-${Q}-ninfer-v3.ninfer"
TABLE="${TABLE:-BF16}"
TABLE_FILE="Qwen4-35B-A3B-ngram-table-${TABLE}-ninfer-v3.ninfer"

find_table() {
  local d
  for d in "${TABLE_DIR:-}" /ngram-table /models; do
    [ -n "$d" ] && [ -f "$d/$TABLE_FILE" ] && { printf '%s' "$d/$TABLE_FILE"; return 0; }
  done
  return 1
}

T=$(find_table || true)

# Boot download only for a model-less image (HF_HUB_OFFLINE=1 is set by qwen4_35b_ninfer.py:
# the artifact is baked and the table comes from the volume, so nothing touches the network).
if [ "${HF_HUB_OFFLINE:-0}" != "1" ]; then
  if [ ! -f "/models/$MODEL" ]; then
    hf download "WaveCut/Qwen4-35B-A3B-${Q}-NInfer-all" "$MODEL" --local-dir /models \
      || echo "[boot] hf download failed; trying files on disk"
  fi
  if [ -z "$T" ]; then
    echo "[boot] downloading n-gram table $TABLE_FILE"
    SECONDS=0
    hf download "WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all" "$TABLE_FILE" --local-dir "${TABLE_DIR:-/models}" \
      || echo "[boot] hf download failed; trying files on disk"
    echo "[boot] table step took ${SECONDS}s"
    T=$(find_table || true)
  fi
fi

M="/models/$MODEL"
[ -f "$M" ] || M=$(ls /models/Qwen4-35B-A3B-*.ninfer 2>/dev/null | grep -v ngram-table | head -1 || true)
[ -n "${M:-}" ] && [ -f "$M" ] || { echo "[boot] no model artifact on disk: $MODEL"; exit 1; }
[ -n "$T" ] && [ -f "$T" ] || { echo "[boot] no n-gram table found (TABLE=$TABLE; looked in TABLE_DIR=${TABLE_DIR:-unset}, /ngram-table, /models)"; exit 1; }
echo "[boot] model: $M"
echo "[boot] ngram table: $T"

# PORT is where app.py looks for the engine. --model-id must match MODEL_NAME in app.py.
ARGS=("$M" --ngram-table "$T" --model-id qwen4-35b-a3b --max-context "$CTX")
[ "${MMPROJ:-on}" != off ] && ARGS+=(--vision)                              # vision tower, inside the artifact
if [ "${MMPROJ:-on}" != off ]; then                                          # GPU-only for this model:
  VRES="${VISION_RESIDENCY:-resident}"                                      # the engine rejects --vision-cpu
  case "$VRES" in                                                           # at artifact inspection
    resident|overlay) ARGS+=(--vision-residency "$VRES");;
    *) echo "[boot] VISION_RESIDENCY must be resident|overlay (got '$VRES') -- the engine only runs this model's Vision tower on the GPU"; exit 1;;
  esac
fi
[ "${NGRAM_RAM:-0}" = "1" ] && ARGS+=(--ngram-residency ram)
RES="${EXPERT_RESIDENCY:-}"; [ "${N_CPU_MOE:-0}" != "0" ] && RES=host
# Unset + small card: pick a residency that can actually boot. device on a 24 GB card does not
# fit (see header), so sub-40 GiB cards default to disk (fastest cold start -- the 20 s budget);
# bigger cards keep the engine default (device, everything on GPU).
if [ -z "$RES" ]; then
  VRAM_MIB=0
  command -v nvidia-smi >/dev/null 2>&1 && VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -cd '0-9')
  [ -n "$VRAM_MIB" ] && [ "$VRAM_MIB" -lt 40960 ] && RES=disk
fi
case "$RES" in device|host|disk) ARGS+=(--expert-residency "$RES");; esac
[ -n "${EXPERT_CACHE_MIB:-}" ] && ARGS+=(--expert-cache-mib "$EXPERT_CACHE_MIB")
[ -n "${KV:-}" ] && ARGS+=(--kv-dtype "$KV")
ARGS+=(--temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0)  # engine-side fallbacks

echo "[boot] exec: ninfer-serve ${ARGS[*]} --host 127.0.0.1 --port $PORT ${LLAMA_ARGS:-}"  # full command in the log, so a bad flag is visible without shell access
/opt/ninfer/multi/ninfer-serve "${ARGS[@]}" --host 127.0.0.1 --port "$PORT" ${LLAMA_ARGS:-} &
LLAMA=$!
trap 'kill $LLAMA $API 2>/dev/null' TERM INT
wait -n $LLAMA $API
code=$?
kill $LLAMA $API 2>/dev/null
exit $(( code == 0 ? 1 : code ))
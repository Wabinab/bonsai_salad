#!/usr/bin/env bash
set -u
cd /app

# Basalt fast track (RTX PRO 6000 Blackwell). Same skeleton as entrypoint.ninfer.sh:
# no GPU probe / reallocate block -- that is Salad-only plumbing, and Modal's gpu=...
# in qwen4_35b_basalt.py already guarantees the device. Everything here is plain
# basalt-serve flag wiring; a bad flag is visible in the log (the exec line is echoed).
#
# Deploy-time knobs (set via image_env in qwen4_35b_basalt.py), nothing needs a rebuild:
#   PACK (baked)         the image carries /models/Qwen4-35B-A3B-${PACK}.basalt
#                        (Dockerfile.basalt --build-arg PACK=NVFP4|MXFP8); this script only picks it
#   CTX=262144           --max-context. Engine default is 8192, so it is ALWAYS passed.
#                        Native window 1,048,576; int8 KV ≈ 11.8 KB/token → 262k ≈ 3 GiB, 1M ≈ 11.5 GiB
#   KV=int8              --kv: fp16 (upstream default) | int8 (docs-recommended for Qwen4-35B-A3B,
#                        halves VRAM) | nvfp4 (7.0 KB/token, opt-in) | k8v4/k8v5 (accepted, unmeasured).
#                        Replaces llama.cpp's -ctk/-ctv and ninfer's KV passthrough
#   VISION=dynamic       --vision: off (serve default) | dynamic (docs' setting for this model:
#                        the encoder borrows expert-cache slots and frees them between requests)
#                        | cpu (slow) | <gpu number> (sidecar on that card). The vision tower is
#                        INSIDE the pack -- no separate mmproj download any more. FFmpeg libs only
#                        matter for video input; without them video is off and images still work
#   PLE_IO=ram           --ple-io: ram locks the pack's 10.73 GiB n-gram (PLE) table in host RAM at
#                        start (+~20% prefill measured on a 72 GB card; needs ~12 GiB free host RAM --
#                        raise the Modal memory request if you enable it here) | direct (upstream
#                        default) reads rows off disk in 4 KiB reads, no RAM of its own.
#                        The basalt analog of ninfer's NGRAM_RAM / the Salad table placement.
#                        On Linux the driver holds the lock, so ulimit -l does not cap it
#   CONV_CACHE_MIB=2048  --conversation-cache-mib: RAM budget for PARKED conversations (idle slots
#                        included) so a follow-up turn skips the re-prefill -- basalt's analog of the
#                        Salad CONV_CACHE_MIB. 0 = off. Separately, --prompt-cache (default 6
#                        checkpoints) and --checkpoint-pool-mib (default 4096 MiB page-locked, held
#                        from start) are left at upstream defaults
#   DRAFTER              --drafter dmtp|dflash2|mtp. Unset = pack default: the DFlash 2 block drafter
#                        (DMTP only when the pack carries a dmtp section; this official pack carries
#                        MTP + DFlash 2). Drafting is ON by default (--spec 8); greedy output is
#                        bitwise identical with drafting on or off
#   SPEC                 --spec N: verify-window size, upstream default 8; 0 or 1 turns drafting off.
#                        Replaces ninfer's LLAMA_ARGS="--spec mtp --draft-tokens ..." (the MTP block
#                        and its draft vocab are inside the pack; no drafter file to bake)
#   MAX_RUNNING          --max-running 1..64 (upstream default 1). app.py is single-slot anyway (it
#                        cancels leftover generations), so leave unset unless batch-testing
#   VRAM_RESERVE_MIB     --vram-reserve-mib (model default 544, lowered to 300 on small cards). Only
#                        for reproducibility experiments; unset = engine default
#   EXPERT_CACHE         --expert-cache auto|count (default auto: what fits after weights, session and
#                        reserve). On the 96 GB card every expert fits, so unset is right; this is the
#                        knob for smaller-card experiments
#   GPU_IDX              --gpu "0"|"0,1"|"all". Unset = GPU 0 alone (the container sees exactly one
#                        card on Modal; named GPU_IDX to stay clear of Modal's own GPU selector)
#   ALIAS                --alias (default qwen4-35b-a3b = MODEL_NAME in app.py). Required in practice:
#                        the pack's own API name is 'Qwen4-35B-A3B' and the OpenAI client's model
#                        field must match what /v1/models reports
#   LLAMA_ARGS=...       anything else for basalt serve, e.g. "--kv-resident 20480 --max-running 2"
#                        (KV streaming out of pinned RAM) or "--video-max-tokens 12288".
#                        Names kept from the ninfer script for greppability; it is the same
#                        "extra flags" escape hatch
#
# Not a knob, hard-wired: --health-loading 503. Upstream default answers /health 200 with
# "loaded": false WHILE the model loads, which would open the Modal gate early. 503 mode makes
# /health answer 503 (with progress) until the pack is ready, so the gate's "200 = loaded"
# contract holds unchanged from the ninfer script. app.py itself readiness-checks /v1/models.
#
# Removed ninfer knobs with NO basalt equivalent (the pack carries them):
#   TABLE / TABLE_DIR / NGRAM_RAM: the per-layer n-gram table ships inside the .basalt file
#     (IQ4_NL in the NVFP4 pack, Q8_0 in MXFP8); PLE_IO replaces NGRAM_RAM. No modal.Volume,
#     no ::populate.
#   EXPERT_RESIDENCY / N_CPU_MOE / EXPERT_CACHE_MIB: expert placement is automatic
#     (expert-cache auto; resident-experts is "on with a profile" and only bites when the card
#     cannot hold every expert -- irrelevant on 96 GB). EXPERT_CACHE above covers the count pin.
#   MMPROJ / VISION_RESIDENCY: the vision tower is inside the pack; --vision dynamic|off|cpu|N
#     replaces the resident/overlay choice (and unlike ninfer, basalt even offers cpu vision).
#   KV_AUTO_RESIDENT / SH_STREAM / STRATA_*: Salad-side strata knobs; basalt's drafting/KV knobs
#     above are the equivalents worth ablating here.

# Pinned host memory insurance (Salad habit; CUDA page-locked pools do not need it, but it
# costs nothing and keeps any mlock path from failing silently).
ulimit -l unlimited 2>/dev/null || true

Q="${PACK:-NVFP4}"
MODEL="Qwen4-35B-A3B-${Q}.basalt"

# Boot download only for a pack-less image (HF_HUB_OFFLINE=1 is set by qwen4_35b_basalt.py:
# the pack is baked, so nothing touches the network).
if [ ! -f "/models/$MODEL" ] && [ "${HF_HUB_OFFLINE:-0}" != "1" ]; then
  hf download "jesdga/Qwen4-35B-A3B-Basalt" "$MODEL" --local-dir /models \
    || echo "[boot] hf download failed; trying files on disk"
fi

M="/models/$MODEL"
[ -f "$M" ] || M=$(ls /models/Qwen4-35B-A3B-*.basalt 2>/dev/null | head -1 || true)
[ -n "${M:-}" ] && [ -f "$M" ] || { echo "[boot] no .basalt pack on disk: $MODEL"; exit 1; }
echo "[boot] pack: $M"

# PORT is where app.py looks for the engine. --alias must match MODEL_NAME in app.py.
ARGS=("$M"
  --alias "${ALIAS:-qwen4-35b-a3b}"
  --host 127.0.0.1 --port "$PORT"
  --health-loading 503                 # gate contract: /health 200 only once the pack is loaded
  --max-context "$CTX"
  --kv "$KV"
  --vision "$VISION"
  --ple-io "$PLE_IO"
  --conversation-cache-mib "$CONV_CACHE_MIB"
  --fit-max-tokens                     # app.py always sends max_tokens=32768: clamp to the
)                                      # remaining context instead of a 400
[ -n "${DRAFTER:-}" ] && ARGS+=(--drafter "$DRAFTER")
[ -n "${SPEC:-}" ] && ARGS+=(--spec "$SPEC")
[ -n "${MAX_RUNNING:-}" ] && ARGS+=(--max-running "$MAX_RUNNING")
[ -n "${VRAM_RESERVE_MIB:-}" ] && ARGS+=(--vram-reserve-mib "$VRAM_RESERVE_MIB")
[ -n "${EXPERT_CACHE:-}" ] && ARGS+=(--expert-cache "$EXPERT_CACHE")
[ -n "${GPU_IDX:-}" ] && ARGS+=(--gpu "$GPU_IDX")

# Sampling: the pack carries the checkpoint's generation_config.json as defaults
# (temperature 1.0, top-p 0.95, top-k 20) -- exactly app.py's INFERENCE_DEFAULTS, and app.py
# sends them per request anyway. No engine-side sampling fallbacks to duplicate here.

echo "[boot] exec: basalt serve ${ARGS[*]} ${LLAMA_ARGS:-}"   # full command in the log
/opt/basalt/bin/basalt serve "${ARGS[@]}" ${LLAMA_ARGS:-} &
BASALT=$!
python /app/app.py &
API=$!
trap 'kill $BASALT $API 2>/dev/null' TERM INT
wait -n
code=$?
kill $BASALT $API 2>/dev/null
exit $(( code == 0 ? 1 : code ))

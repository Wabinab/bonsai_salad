#!/usr/bin/env bash
set -u
cd /app

# Muse-Glimmer-1.5-30B on MODAL (RTX PRO 6000 Blackwell 96 GB). Same skeleton as
# entrypoint.basalt.sh (Qwen4): plain basalt-serve flag wiring, bad flags visible in the
# log (the exec line is echoed), exec + trap, deploy-time knobs via image_env -- nothing
# needs a rebuild. Differences from the Qwen4 script, because this model is DENSE:
#   * PLE_IO removed -- the pack carries no n-gram table; --ple-io does not apply.
#   * EXPERT_CACHE removed -- no routed experts; per-card placement is all-or-nothing.
#   * SPEC defaults to 16 (the DFlash 2 drafter drafts 16 tokens per pass; the guide's own
#     serve lines use --spec 16).
#   * VISION must stay dynamic -- the ViT-G/14 tower's only mode (staged in pinned host
#     RAM, zero idle VRAM). CPU vision is not offered for this architecture.
#
# Knobs (image ENV defaults, overridable via image_env in the deploy script):
#   PACK (baked)         nvfp4 (default) -- Muse-Glimmer-1.5-30B-NVFP4.basalt (19.31 GB).
#                        MXFP8 (30.14 GiB file, KLD 0.0084 / top-1 97.19 vs NVFP4's
#                        0.0493 / 93.09, ~half decode speed) is documented upstream but not
#                        yet in the public pack repo -- extend the case table when it lands.
#   CTX=1048576          --max-context. Native window. int8 KV 6.9 KiB/position ->
#                        1M positions = 6.9 GiB; every 131072 ctx ~ 0.88 GiB. Engine
#                        default is 8192, so it is ALWAYS passed.
#   KV=int8              --kv. nvfp4 = 3.7 KiB/position (global layers only; the 39
#                        sliding-window rings stay fp16 under nvfp4).
#   VISION=dynamic       --vision. Only mode for this arch; video 2 fps max 600 frames
#                        (FFmpeg libs baked).
#   SPEC=16              --spec N: verify-window size, matching the drafter's native 16.
#                        0 or 1 turns drafting off -- the guide's undrafted numbers are
#                        91/89/90 tok/s on a 5090 vs 292/999/199 drafted (conversation /
#                        structured / prose), i.e. acceptance is content-dependent: watch
#                        'dl' in the s1 done lines before judging the config.
#   DRAFTER              --drafter: this pack carries DFlash 2 only (mtp/dmtp are not in
#                        it) -- leave unset; the flag exists for packs that carry more.
#   CONV_CACHE_MIB=2048  --conversation-cache-mib: RAM budget for PARKED conversations so
#                        a follow-up turn skips the re-prefill. ~0.88 GiB per 131K int8
#                        ctx; ~290K conversations are the ceiling here.
#   MAX_RUNNING          --max-running 1..64 (upstream 1). app.py is single-slot anyway.
#   GPU_IDX              --gpu "0"|"0,1"|"all". Unset = GPU 0 (the container sees exactly
#                        one card on Modal; named GPU_IDX to stay clear of Modal's own GPU
#                        selector).
#   ALIAS                --alias (default muse-glimmer-1.5). MUST equal MODEL_NAME in
#                        app_modal.py -- the pack's own API name is the architecture case
#                        ('Muse-Glimmer-1.5-30B'), different from the client's model slug.
#   LLAMA_ARGS=...       anything else for basalt serve -- the same "extra flags" escape
#                        hatch as the Qwen4 Modal script.
#
# Not a knob, hard-wired: --health-loading 503 (upstream default answers /health 200 with
# "loaded": false WHILE the pack loads, which would open the Modal gate early; 503 mode
# keeps the gate's "200 = loaded" contract) and --fit-max-tokens (app.py always sends
# max_tokens: clamp to the remaining context instead of a 400). No GPU probe -- Modal's
# gpu=... in the deploy script already guarantees the device. No driver gate -- Modal
# manages host drivers.

# Pinned host memory insurance (kept from the Qwen4 script; the vision tower's pinned
# staging and parked conversations live in page-locked RAM).
ulimit -l unlimited 2>/dev/null || true

# ---- pack selection (same table as the Dockerfile's ARG PACK) ----
Q="${PACK:-nvfp4}"
case "$Q" in
  nvfp4) HUB_REPO="jesdga/Muse-Glimmer-1.5-Basalt"; MODEL="Muse-Glimmer-1.5-30B-NVFP4.basalt" ;;
  *) echo "[boot] unknown PACK '$Q' (nvfp4; mxfp8 not published yet)"; exit 1 ;;
esac

# Boot download only for a pack-less image (HF_HUB_OFFLINE=1 is set by the deploy script:
# the pack is baked, so nothing touches the network).
if [ ! -f "/models/$MODEL" ] && [ "${HF_HUB_OFFLINE:-0}" != "1" ]; then
  hf download "$HUB_REPO" "$MODEL" --local-dir /models \
    || echo "[boot] hf download failed; trying files on disk"
fi

M="/models/$MODEL"
[ -f "$M" ] || M=$(ls /models/Muse-Glimmer-1.5-30B-*.basalt 2>/dev/null | head -1 || true)
[ -n "${M:-}" ] && [ -f "$M" ] || { echo "[boot] no .basalt pack on disk: $MODEL"; exit 1; }
echo "[boot] pack: $M"

# PORT is where app.py looks for the engine. --alias must match MODEL_NAME in app.py.
ARGS=("$M"
  --alias "${ALIAS:-muse-glimmer-1.5}"
  --host 127.0.0.1 --port "$PORT"
  --health-loading 503                 # gate contract: /health 200 only once the pack is loaded
  --max-context "$CTX"
  --kv "$KV"
  --vision "$VISION"
  --conversation-cache-mib "$CONV_CACHE_MIB"
  --fit-max-tokens                     # app.py always sends max_tokens: clamp to the
)                                      # remaining context instead of a 400
[ -n "${SPEC:-}" ] && ARGS+=(--spec "$SPEC")
[ -n "${MAX_RUNNING:-}" ] && ARGS+=(--max-running "$MAX_RUNNING")
[ -n "${VRAM_RESERVE_MIB:-}" ] && ARGS+=(--vram-reserve-mib "$VRAM_RESERVE_MIB")
[ -n "${GPU_IDX:-}" ] && ARGS+=(--gpu "$GPU_IDX")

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

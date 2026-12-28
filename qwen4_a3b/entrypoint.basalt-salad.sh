#!/usr/bin/env bash
set -u
cd /app

# Basalt on SALAD -- RTX 5070 Ti Laptop (12 GB VRAM, ~24 GB node RAM, ~20 GB borrowable).
# Same skeleton as entrypoint.basalt.sh (Modal 96 GB): plain basalt-serve flag wiring,
# bad flags visible in the log (the exec line is echoed), exec + trap. Differences:
#
#   * NEW driver gate. Salad only guarantees CUDA 12.8+ (R570) across the fleet; basalt
#     needs R580+ (580.95.05 Linux minimum for the CUDA 13.0.2-built archive) and drivers
#     615.00-615.71.08 make every reply loop endlessly (docs/platforms.md). Exit 1 on a bad
#     driver so the replica is rescheduled instead of serving garbage; ~97% of the fleet is
#     current, so this is rare.
#   * Pack table covers the STQ repo (florian862-art/Qwen4-35B-A3B-STQ-Basalt) alongside the
#     official one; the image bakes stq12 by default (Dockerfile.basalt-salad).
#   * Defaults (in the Dockerfile ENV, overridable per-deploy via Salad image_env without a
#     rebuild) are re-tuned for ~20 GB borrowable RAM and 12 GB VRAM. The knobs:
#
#   PACK (baked)         stq12 (default) | stq8 | stq6 | nvfp4 -- which /models/*.basalt to
#                        serve (Dockerfile.basalt-salad --build-arg PACK=...). nvfp4 cannot
#                        be BAKED (34.4 GB raw > Salad's 35 GB compressed pull limit); a
#                        pack-less image boot-downloads it below -- but note the pinned
#                        expert copy (~17-18 GB) likely refuses ~20 GB borrowable anyway,
#                        and the engine says so and exits if the machine cannot hold it.
#   CTX=65536            --max-context. Engine default is 8192, so it is ALWAYS passed.
#                        int8 KV ~ 11.8 KB/token -> 65536 = 0.77 GiB. The Modal default
#                        262144 (3 GiB) would starve the 12 GB card's expert cache, and the
#                        expert cache IS the decode speed here. Native window 1,048,576.
#   KV=int8              --kv: fp16 (upstream default) | int8 (docs-recommended for this
#                        model, halves VRAM) | nvfp4 (7.0 KB/token, opt-in ablation if VRAM
#                        is the binding side) | k8v4/k8v5 (accepted, unmeasured).
#   VISION=off           --vision: off (serve default, and the right default here: the
#                        encoder borrows expert-cache slots and frees them between requests
#                        -- works, but costs decode on a card this size) | dynamic | cpu
#                        (slow) | <gpu number>. The vision tower is INSIDE the pack. FFmpeg
#                        libs are baked, so video works when vision is on.
#   PLE_IO=direct        --ple-io. The pack's 10.73 GiB n-gram (PLE) table stays on disk:
#                        'direct' (upstream default) reads rows in 4 KiB reads off the
#                        node's NVMe, no RAM of its own. 'ram' locks the table in host RAM
#                        (+~20% prefill measured on a 72 GB card) but needs ~12 GiB FREE
#                        host RAM on top of the pinned expert copy -- it does not fit in
#                        ~20 GB borrowable. Only flip it on a 64 GB-class node.
#   CONV_CACHE_MIB=0     --conversation-cache-mib: RAM budget for PARKED conversations so a
#                        follow-up turn skips the re-prefill. 0 here -- parked conversations
#                        are a RAM luxury on this node class (docs: below the RAM reserve
#                        the engine parks no conversations anyway and says 'commit charge
#                        low'). The re-prefill cost is mitigated by PROMPT_CACHE below.
#   CHECKPOINT_POOL_MIB=2048  --checkpoint-pool-mib: page-locked pool held from start.
#                        Upstream default is 4096 MiB -- 20% of the whole budget here.
#                        Docs' rule when lowering: keep room for AT LEAST TWO CHECKPOINTS;
#                        if the log complains, raise before anything else.
#   PROMPT_CACHE=2       --prompt-cache: checkpoint count, matched to the pool above
#                        (upstream default 6 checkpoints). Two recent checkpoints still
#                        skip most of the re-prefill on the common "reply, then follow-up"
#                        pattern. Raise both back to 4096/6 on bigger nodes.
#   VRAM_RESERVE_MIB=300 --vram-reserve-mib. Docs' small-card value (model default 544).
#                        Doubles as the reproducibility pin: Salad nodes are consumer
#                        machines whose GPU may drive a desktop, and that VRAM "moves
#                        between starts" -- the reserve + a pinned expert-cache keep greedy
#                        output stable (docs' own advice for display-attached cards).
#   EXPERT_CACHE         --expert-cache auto|count. Unset = auto (what fits after weights,
#                        session and reserve) -- right for this card; the count pin is the
#                        ablation knob.
#   DRAFTER / SPEC       --drafter dmtp|dflash2|mtp / --spec N (verify window, upstream
#                        default 8; 0 or 1 turns drafting off). Unset = pack default: the
#                        DFlash 2 block drafter at spec 8 -- the exact configuration of the
#                        359.1 tok/s community run on this card. Drafting IS the speed here;
#                        do not turn it off for RAM either (greedy output is bitwise
#                        identical with drafting on or off).
#   MAX_RUNNING          --max-running 1..64 (upstream 1). app.py is single-slot anyway
#                        (it cancels leftover generations), so leave unset unless
#                        batch-testing.
#   GPU_IDX              --gpu "0"|"0,1"|"all". Unset = GPU 0 alone (the container sees
#                        exactly one card; named GPU_IDX to stay clear of Salad's own
#                        GPU selector).
#   ALIAS                --alias (default qwen4-35b-a3b = MODEL_NAME in app.py). Required
#                        in practice: the pack's own API name differs in case, and the
#                        OpenAI client's model field must match /v1/models.
#   LLAMA_ARGS=...       anything else for basalt serve, e.g. "--kv-resident 20480"
#                        (KV streaming out of pinned RAM) or "--video-max-tokens 12288".
#                        Same "extra flags" escape hatch as the Modal script.
#
# Not a knob, hard-wired: --health-loading 503. Upstream default answers /health 200 with
# "loaded": false WHILE the model loads, which would open the Salad gate early. 503 mode
# makes /health answer 503 (with progress) until the pack is ready, so the gateway's
# "200 = loaded" contract holds unchanged from the ninfer script. app.py itself
# readiness-checks the engine and only flips /health to 200 when the engine answers.

# ---- driver gate (see header) ----
DRV=""
if [ -r /proc/driver/nvidia/version ]; then
  DRV=$(grep -oE '[0-9]{3,4}\.[0-9]{2}\.[0-9]{2}' /proc/driver/nvidia/version | head -1 || true)
fi
if [ -z "$DRV" ]; then
  echo "[boot] WARNING: could not read the NVIDIA driver version from /proc/driver/nvidia/version; continuing"
else
  # bad: older than R580 (580.95.05 is the CUDA 13.0.2 Linux minimum), or the broken
  # 615.00 - 615.71.08 range (endless replies).
  if ! awk -v v="$DRV" 'BEGIN{
      split(v, a, "."); maj = a[1] + 0; min = a[2] + 0; pat = (a[3] == "" ? 0 : a[3] + 0);
      bad = (maj < 580) || (maj == 615 && (min < 71 || (min == 71 && pat < 9)));
      exit (bad ? 1 : 0) }'; then
    echo "[boot] FATAL: NVIDIA driver $DRV unusable for basalt (need >= 580.95.05; 615.00-615.71.08 loops replies). Exiting so the replica is rescheduled."
    exit 1
  fi
  echo "[boot] driver $DRV ok (R580+)"
fi

# ---- node RAM, for the log (pinned-copy refusals quote these numbers back at you) ----
grep -E '^(MemTotal|MemAvailable):' /proc/meminfo || true

# Pinned host memory insurance (kept from the Modal script; CUDA page-locked pools do not
# need it, but it costs nothing and keeps any mlock path from failing silently).
ulimit -l unlimited 2>/dev/null || true

# ---- pack selection (same table as the Dockerfile's ARG PACK) ----
Q="${PACK:-stq12}"
case "$Q" in
  stq12) HUB_REPO="florian862-art/Qwen4-35B-A3B-STQ-Basalt"; MODEL="Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt" ;;
  stq8)  HUB_REPO="florian862-art/Qwen4-35B-A3B-STQ-Basalt"; MODEL="Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt" ;;
  stq6)  HUB_REPO="florian862-art/Qwen4-35B-A3B-STQ-Basalt"; MODEL="Qwen4-35B-A3B-STQ-2.000bpw-6GB-8GB.basalt" ;;
  nvfp4) HUB_REPO="jesdga/Qwen4-35B-A3B-Basalt";             MODEL="Qwen4-35B-A3B-NVFP4.basalt" ;;
  *) echo "[boot] unknown PACK '$Q' (stq12|stq8|stq6|nvfp4)"; exit 1 ;;
esac

# Boot download only for a pack-less image (HF_HUB_OFFLINE=1 short-circuits it; the default
# image bakes the pack, so this branch is dead weight there -- and 'hf' comes from the app
# /venv on PATH, which carries huggingface_hub).
if [ ! -f "/models/$MODEL" ] && [ "${HF_HUB_OFFLINE:-0}" != "1" ]; then
  hf download "$HUB_REPO" "$MODEL" --local-dir /models \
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
[ -n "${CHECKPOINT_POOL_MIB:-}" ] && ARGS+=(--checkpoint-pool-mib "$CHECKPOINT_POOL_MIB")
[ -n "${PROMPT_CACHE:-}" ] && ARGS+=(--prompt-cache "$PROMPT_CACHE")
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

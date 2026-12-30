#!/usr/bin/env bash
set -u
cd /app

# Muse-Glimmer-1.5-30B on SALAD -- RTX 5060 Ti (16 GB). Same skeleton as
# entrypoint.basalt-salad.sh (Qwen4): driver gate, plain basalt-serve flag wiring, exec +
# trap, deploy-time knobs via Salad image_env -- nothing needs a rebuild. Differences from
# the Qwen4 script, because this model is DENSE:
#   * PLE_IO removed -- the pack carries no n-gram table; --ple-io does not apply.
#   * EXPERT_CACHE removed -- no routed experts; per-card placement is all-or-nothing
#     (weights fit VRAM or the pack is wrong for the card -- the guide's tier table does
#     the picking: this build bakes the 3.00bpw-Attn3.50 tier, "16 GB all-in").
#   * SPEC defaults to 16 (the DFlash 2 drafter drafts 16 tokens per pass).
#   * VISION must stay dynamic -- the ViT-G/14 tower's only mode (staged in pinned host
#     RAM, zero idle VRAM). CPU vision is not offered for this architecture.
#
# Knobs (image ENV defaults, overridable per-deploy via Salad image_env):
#   PACK (baked)         stq16 (default) | stq24 | stq12 | stq8 | nvfp4 -- which
#                        /models/*.basalt to serve (Dockerfile.museglimmer-salad
#                        --build-arg PACK=...). stq24 is the 24 GB tier: on a 16 GB card
#                        it only works with SPEC=0 (the guide's own note). nvfp4 does NOT
#                        fit a 16 GB card with the drafter (14.6 GiB weights + 1.74 GiB
#                        drafter) -- pack-less build + the boot download below, and only
#                        for a --spec 0 ablation.
#   CTX=131072           --max-context. Engine default is 8192, so it is ALWAYS passed.
#                        The 3.00bpw tier's design point ("16 GB all-in + 128K KV"): int8
#                        KV is 6.9 KiB/position -> 0.88 GiB at 131072 (the 39
#                        sliding-window layers keep 4,096 rings regardless of context, so
#                        KV does NOT grow the way Qwen4's did). 262144 (1.76 GiB) also
#                        fits per the guide's 2.50bpw tier line -- env-flip to try.
#   KV=int8              --kv: fp16 (upstream default, 13 KiB/position) | int8 (6.9, the
#                        guide's serving default) | nvfp4 (3.7; global layers only, rings
#                        stay fp16) | fp8 (6.5, rings included). Halving KV bytes frees
#                        VRAM on this card; ablate if you push CTX past 131072.
#   VISION=dynamic       --vision: the ONLY mode for this arch. The tower (1.61 GiB)
#                        stages in pinned host RAM and takes zero idle VRAM; images and
#                        video (2 fps, max 600 frames) work; FFmpeg libs are baked.
#   SPEC=16              --spec N: verify-window size, matching the drafter's native 16;
#                        0 or 1 turns drafting off. Guide numbers (RTX 5090 @ int8):
#                        drafted 292/999/199 tok/s vs ~90 undrafted for conversation /
#                        structured / prose -- acceptance is content-dependent, so compare
#                        configs per traffic mix using 'dl' in the s1 done lines, not one
#                        prompt.
#   DRAFTER              --drafter: this pack carries DFlash 2 only (mtp/dmtp are not in
#                        it) -- leave unset.
#   CONV_CACHE_MIB=2048  --conversation-cache-mib: RAM budget for PARKED conversations so
#                        a follow-up turn skips the re-prefill; ~0.88 GiB per 131K int8
#                        ctx -> ~2 parked conversations here.
#   CHECKPOINT_POOL_MIB=2048  --checkpoint-pool-mib: page-locked pool held from start.
#                        Two 131K int8 checkpoints (0.88 GiB each) fit exactly -- the
#                        docs' rule: keep room for AT LEAST TWO CHECKPOINTS. Raise with
#                        the pool if you push CTX to 262144 (1.76 GiB each).
#   PROMPT_CACHE=2       --prompt-cache: checkpoint count, matched to the pool above
#                        (upstream default 6). Two recent checkpoints still skip most of
#                        the re-prefill on the common "reply, then follow-up" pattern.
#   VRAM_RESERVE_MIB=300 --vram-reserve-mib. Docs' small-card value (model default 544).
#                        Doubles as the reproducibility pin for Salad's display-attached
#                        cards, whose VRAM "moves between starts".
#   MAX_RUNNING          --max-running 1..64 (upstream 1). app.py is single-slot anyway.
#   GPU_IDX              --gpu "0"|"0,1"|"all". Unset = GPU 0 (the container sees exactly
#                        one card; named GPU_IDX to stay clear of Salad's own selector).
#   ALIAS                --alias (default muse-glimmer-1.5). MUST equal MODEL_NAME in
#                        app.py -- the pack's own API name is the architecture case
#                        ('Muse-Glimmer-1.5-30B'), different from the client's model slug.
#   LLAMA_ARGS=...       anything else for basalt serve -- the same "extra flags" escape
#                        hatch as the Qwen4 scripts.
#
# Not a knob, hard-wired: --health-loading 503 (the Salad gate's "200 = loaded" contract,
# same as the Qwen4 script) and --fit-max-tokens (app.py always sends max_tokens=32768:
# clamp to the remaining context instead of a 400). app.py itself readiness-checks the
# engine and only flips /health to 200 when the engine answers.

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

# ---- node RAM, for the log (the vision staging + pools are page-locked from start) ----
grep -E '^(MemTotal|MemAvailable):' /proc/meminfo || true

# Pinned host memory insurance (kept from the Qwen4 script; the vision tower's pinned
# staging, parked conversations and the checkpoint pool live in page-locked RAM).
ulimit -l unlimited 2>/dev/null || true

# ---- pack selection (same table as the Dockerfile's ARG PACK) ----
Q="${PACK:-stq16}"
case "$Q" in
  stq16) HUB_REPO="florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt"; MODEL="Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt" ;;
  stq24) HUB_REPO="florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt"; MODEL="Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt" ;;
  stq12) HUB_REPO="florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt"; MODEL="Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt" ;;
  stq8)  HUB_REPO="florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt"; MODEL="Muse-Glimmer-1.5-30B-STQ-2.00bpw-Attn2.50.basalt" ;;
  nvfp4) HUB_REPO="jesdga/Muse-Glimmer-1.5-Basalt";                 MODEL="Muse-Glimmer-1.5-30B-NVFP4.basalt" ;;
  *) echo "[boot] unknown PACK '$Q' (stq16|stq24|stq12|stq8|nvfp4)"; exit 1 ;;
esac

# Boot download only for a pack-less image (HF_HUB_OFFLINE=1 short-circuits it; the default
# image bakes the pack, so this branch is dead weight there -- and 'hf' comes from the app
# /venv on PATH, which carries huggingface_hub).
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
  --fit-max-tokens                     # app.py always sends max_tokens=32768: clamp to the
)                                      # remaining context instead of a 400
[ -n "${CHECKPOINT_POOL_MIB:-}" ] && ARGS+=(--checkpoint-pool-mib "$CHECKPOINT_POOL_MIB")
[ -n "${PROMPT_CACHE:-}" ] && ARGS+=(--prompt-cache "$PROMPT_CACHE")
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

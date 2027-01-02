#!/usr/bin/env bash
set -u
cd /app

# Basalt fast track (RTX PRO 6000 Blackwell), packless image: the pack comes from the
# modal.Volume mounted at MODELS_DIR (qwen4_35b_basalt.py mounts it at /models). Same
# skeleton as entrypoint.ninfer.sh: no GPU probe / reallocate block -- Modal's gpu=...
# already guarantees the device. A bad flag is visible in the log (the exec line is echoed).
#
# Deploy-time knobs (set via image_env in qwen4_35b_basalt.py), nothing needs a rebuild:
#   PACK                  'NVFP4'  -> Qwen4-35B-A3B-NVFP4.basalt            (32.02 GiB, jesdga pack)
#                         'STQ4'   -> Qwen4-35B-A3B-STQ-4.000bpw-24GB-v4.basalt (30.29 GiB, florian862-art)
#                         or any exact .basalt file name present in the Volume
#   PACK_PRECOPY=1        copy the pack Volume -> PRECOPY_DIR (/dev/shm/packs, i.e. RAM) with
#                         PRECOPY_THREADS (8) parallel readers before the engine opens it, and
#                         the copy line prints the Volume's GB/s. MEASURED: slower end to end --
#                         2.13 GB/s (34.4 GB in 16.2 s) paid up front, 30.3 s boot to gate against
#                         22.4-27.8 s letting the engine read the mount (its loader overlaps the
#                         reads with placement). Leave off. Costs the pack size in RAM too.
#   GPU_PLAN=1            print the engine's placement dry run (--gpu-plan: the memory section
#                         with what lands on the card and in RAM, no weights read) at boot, then
#                         serve as usual. MEASURED: 5.1-10.8 s from the Volume mount (small header
#                         reads), 0.55 s from a local pack. For a look, never in a timed start
#   CTX=262144            --max-context. Engine default is 8192, so it is ALWAYS passed.
#   KV=int8               --kv: fp16 (upstream default) | int8 (docs-recommended, halves VRAM)
#                         | nvfp4 (opt-in; the pack authors advise against it) | k8v4/k8v5 (unmeasured)
#   VISION=dynamic        --vision: off (serve default) | dynamic (the encoder borrows expert-cache
#                         slots and frees them between requests) | cpu (slow) | <gpu number>
#   PLE_IO=ram            --ple-io: ram locks the pack's 10.73 GiB n-gram table in host RAM at start;
#                         direct (the ENGINE DEFAULT when this is unset) reads rows off the file in
#                         4 KiB reads. There is no VRAM mode (direct|ram only). Measured on this
#                         deployment: direct ~15k t/s prefill / ~400 t/s decode, ram ~38k / ~590,
#                         so leave it at ram. Set PLE_IO='' only to reproduce the direct numbers
#   CONV_CACHE_MIB=0      --conversation-cache-mib: RAM for PARKED conversations; 0 = off
#   REPRO=1               --reproducible: the start's measured decisions use fixed costs instead --
#                         the expert split plans with the link rate the driver reports instead of a
#                         probe, the prompt split keeps its first cut, the CPU pool uses its prior
#                         cost. MEASURED: no startup gain (planning 2.4 s without it, 2.0 s with
#                         it) and decode 487-559 t/s against 504-590 t/s without, inside the noise
#                         of sampled outputs. Cost per docs/configuration/placement.md: adaptive
#                         expert copies no longer overlap decode and some overlap paths are unused
#   MMAP_EXPERTS=1        --mmap-experts: a file mapping instead of the RAM copy of the experts
#                         (skips the "placed ram" step: 3.5-4.2 s of the load in the measured
#                         starts). Works from basalt 0.12.0; the first rounds after a start run
#                         slower while pages fault in. Unmeasured here
#   EXPERT_CACHE          --expert-cache auto|count: expert blobs kept in VRAM. auto = what fits
#                         after weights, session and reserve; a count is honoured exactly or the
#                         start is refused (never trimmed). 10240 = every expert (40 layers x 256).
#                         MEASURED with 10240: the "planning weight allocation" gap fell from 15.3 s
#                         (auto, basalt 0.11.0) to 2.0-2.4 s (one slow Volume run: 8.9 s); the
#                         plan reports verdict "fits" on the 96 GB card. The dynamic vision
#                         encoder borrows cache slots, so test an image request under it
#   RESIDENT_BUDGET_GIB   --resident-budget-gib N: at most N GiB of experts in RAM, hottest first
#                         (auto = free RAM above the floor, capped by the experts the card lacks)
#   DRAFTER               --drafter dmtp|dflash2|mtp. Unset = pack default (this pack: DFlash 2)
#   SPEC                  --spec N: verify-window size (upstream default 8); 0 or 1 turns drafting off
#   MAX_RUNNING           --max-running 1..64 (upstream default 1). app.py is single-slot anyway
#   VRAM_RESERVE_MIB      --vram-reserve-mib (model default 544). Reproducibility experiments only
#   GPU_IDX               --gpu "0"|"0,1"|"all". Unset = GPU 0 (the container sees one card on Modal)
#   ALIAS                 --alias (default qwen4-35b-a3b = MODEL_NAME in app.py). Required in practice:
#                         the pack's own API name is 'Qwen4-35B-A3B' and the client's model field must
#                         match what /v1/models reports
#   LLAMA_ARGS=...        anything else for basalt serve, e.g. "--adapt-swaps 0". Names kept from
#                         the ninfer script for greppability; it is the same "extra flags" hatch
#
# Not a knob, hard-wired: --health-loading 503. Upstream's default answers /health 200 with
# "loaded": false WHILE the model loads, which would open the Modal gate early. 503 mode makes
# /health answer 503 (with progress) until the pack is ready, so the gate's "200 = loaded"
# contract holds. app.py itself readiness-checks /v1/models.

# Pinned host memory insurance (the PLE table and the expert copy are page-locked).
ulimit -l unlimited 2>/dev/null || true

# The image ENV carries these (Dockerfile.basalt) and image_env overrides them per deploy; the
# defaults here only mirror that ENV so the script also runs outside the image. PLE_IO gets no
# default on purpose: unset must stay "engine default" = direct (see the knob list above).
PORT="${PORT:-8081}"; CTX="${CTX:-262144}"; KV="${KV:-int8}"; VISION="${VISION:-dynamic}"
CONV_CACHE_MIB="${CONV_CACHE_MIB:-0}"

MODELS_DIR="${MODELS_DIR:-/models}"      # the modal.Volume mount
case "${PACK:-NVFP4}" in
  NVFP4) MODEL="Qwen4-35B-A3B-NVFP4.basalt" ;;
  STQ4)  MODEL="Qwen4-35B-A3B-STQ-4.000bpw-24GB-v4.basalt" ;;
  *)     MODEL="${PACK:-NVFP4}" ;;        # an exact file name in the Volume
esac

# Pack lookup: a baked pack (/opt/packs, Dockerfile --build-arg BAKE_PACK=...) wins over the
# Volume mount, so the same image serves baked or Volume-packed; the file name is the same in
# both places, and the baked copy shadows the Volume's copy of the same file.
SRC=""
for d in /opt/packs "$MODELS_DIR"; do
  [ -f "$d/$MODEL" ] && { SRC="$d/$MODEL"; break; }
done
[ -n "$SRC" ] || {
  echo "[boot] no pack '$MODEL' (PACK=${PACK:-NVFP4}) in /opt/packs or $MODELS_DIR."
  echo "[boot]   Volume: modal run qwen4_35b_basalt.py::populate"
  echo "[boot]   baked:  docker buildx build --build-arg BAKE_PACK=NVFP4|STQ4 (Dockerfile.basalt)"
  exit 1
}
echo "[boot] pack: $SRC"

# Optional: stage the pack in RAM with parallel readers, so the engine (and its mmap of the
# n-gram table) never touches the Volume mount. Prints the Volume's read rate. Measured slower
# end to end than reading the mount directly (see PACK_PRECOPY above); off by default.
M="$SRC"
FROM_VOLUME=0; case "$SRC" in "$MODELS_DIR"/*) FROM_VOLUME=1 ;; esac
if [ "${PACK_PRECOPY:-0}" = "1" ] && [ "$FROM_VOLUME" = "0" ]; then
  echo "[boot] precopy: skipped, $SRC is baked in the image (local disk already)"
elif [ "${PACK_PRECOPY:-0}" = "1" ]; then
  DST_DIR="${PRECOPY_DIR:-/dev/shm/packs}"
  mkdir -p "$DST_DIR"
  M="$DST_DIR/$MODEL"
  python3 - "$SRC" "$M" "${PRECOPY_THREADS:-8}" <<'PYEOF' || exit 1
import os, sys, threading, time
src, dst, nthreads = sys.argv[1], sys.argv[2], int(sys.argv[3])
size = os.path.getsize(src)
if os.path.exists(dst) and os.path.getsize(dst) == size:
    print(f"[boot] precopy: {dst} already complete"); sys.exit(0)
chunk = 64 << 20
jobs = [(off, min(chunk, size - off)) for off in range(0, size, chunk)]
lock, pos, done, t0 = threading.Lock(), 0, 0, time.time()
fd_in = os.open(src, os.O_RDONLY)
fd_out = os.open(dst + ".part", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
def worker():
    global pos, done
    while True:
        with lock:
            if pos >= len(jobs): return
            off, ln = jobs[pos]; pos += 1
        os.pwrite(fd_out, os.pread(fd_in, ln, off), off)
        with lock: done += ln
ts = [threading.Thread(target=worker) for _ in range(nthreads)]
for t in ts: t.start()
for t in ts: t.join()
os.fsync(fd_out); os.close(fd_in); os.close(fd_out)
if os.path.getsize(dst + ".part") != size:
    print("[boot] precopy: size mismatch"); sys.exit(1)
os.rename(dst + ".part", dst)
gb, dt = size / 1e9, time.time() - t0
print(f"[boot] precopy: {gb:.1f} GB in {dt:.1f} s = {gb / dt:.2f} GB/s with {nthreads} readers -> {dst}")
PYEOF
  echo "[boot] pack: $M"
fi

# Optional placement dry run: what the start would put on the card and in RAM (JSON, no
# weights read). Same flags the serve line below uses, so the answer matches the real start.
if [ "${GPU_PLAN:-0}" = "1" ]; then
  echo "[boot] gpu-plan dry run:"
  PLAN=(--model "$M" --serve --kv "$KV" --max-context "$CTX" --gpu "${GPU_IDX:-0}" --vision --gpu-plan)
  [ -n "${PLE_IO:-}" ] && PLAN+=(--ple-io "$PLE_IO")
  [ -n "${EXPERT_CACHE:-}" ] && PLAN+=(--expert-cache "$EXPERT_CACHE")
  /opt/basalt/bin/basalt "${PLAN[@]}" || echo "[boot] gpu-plan failed (non-fatal)"
fi

# PORT is where app.py looks for the engine. --alias must match MODEL_NAME in app.py.
ARGS=("$M"
  --alias "${ALIAS:-qwen4-35b-a3b}"
  --host 127.0.0.1 --port "$PORT"
  --health-loading 503                 # gate contract: /health 200 only once the pack is loaded
  --max-context "$CTX"
  --kv "$KV"
  --vision "$VISION"
  --conversation-cache-mib "$CONV_CACHE_MIB"
  --fit-max-tokens                     # app.py always sends max_tokens=32768: clamp to the
)                                      # remaining context instead of a 400
[ -n "${PLE_IO:-}" ] && ARGS+=(--ple-io "$PLE_IO")
[ "${REPRO:-0}" = "1" ] && ARGS+=(--reproducible)
[ "${MMAP_EXPERTS:-0}" = "1" ] && ARGS+=(--mmap-experts)
[ -n "${RESIDENT_BUDGET_GIB:-}" ] && ARGS+=(--resident-budget-gib "$RESIDENT_BUDGET_GIB")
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

#!/usr/bin/env bash
set -eu

# DXG bridge selection. Salad's host copy (/opt/rocm-host) is 7.x-era: a 10.x runtime
# wants hsaKmtSetPersistingCacheSize from it and dies. When the container itself is
# ROCm 10.x, put the baked bridge (/opt/dxg) ahead of it; on 7.2.4 the host copy
# matches and must win instead (that is the proven v0.2/v0.4 pairing).
# This needs two pieces the image must bake (see Dockerfile.rocm):
#   - /opt/rocm/.rocm-version (stage 1 stamp): without it ROCM_VER is "unknown" and a
#     10.x container keeps the host bridge -> the hsaKmtSetPersistingCacheSize crash.
#   - /opt/dxg/librocdxg.so.1 (dxg stage): without it there is nothing to switch to.
ROCM_VER=$(cat /opt/rocm/.rocm-version 2>/dev/null || echo unknown)
case "$ROCM_VER" in
  10.*) export LD_LIBRARY_PATH="/opt/dxg${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        echo "[boot] DXG bridge: baked /opt/dxg (container ROCm $ROCM_VER)" ;;
  *)    echo "[boot] DXG bridge: host /opt/rocm-host (container ROCm $ROCM_VER)" ;;
esac

# CTX, KV, CONV_CACHE_MIB, EXPERT_CACHE arrive as plain env from the Salad group and
# are used as-is below. The node fingerprint line prints the effective values, so a
# misconfigured group is visible at boot instead of silently ignored.

# Node fingerprint + memlock. Salad reallocates onto whatever machine is free, so
# "yesterday it worked" usually means "a different host today" (or that host's AMD
# driver updated overnight). One log line per boot makes crash vs no-crash matchable
# to a machine id. Also lift RLIMIT_MEMLOCK: the engine mlock()s and hipHostRegister()s
# its ~16 GiB expert arena; where the limit is small both fail and it falls back to a
# degraded 36-slice pin - prime suspect for late-startup SIGSEGVs. The engine's own
# "expert arena: mlock failed (raise ulimit -l)" line names this knob.
ulimit -l unlimited 2>/dev/null || ulimit -l "$(ulimit -Hl)" 2>/dev/null || true
echo "[boot] node fingerprint: $(nproc) threads | host RAM $(awk '/MemTotal/{printf "%.0f GiB", $2/1048576}' /proc/meminfo) | memlock $(ulimit -l) KiB | CTX=$CTX KV=$KV CONV_CACHE_MIB=${CONV_CACHE_MIB:-unset} EXPERT_CACHE=${EXPERT_CACHE:-auto}"

# App up FIRST, before the GPU check: the liveness probe polls /live, and during the
# no-GPU reallocate loop below it must keep answering - otherwise Salad restarts the
# container on this same node after 5 failed probes (5 x 30 s) and the move never
# happens. /health still says 503 until the engine is ready, which is correct.
python /app/app.py &
API=$!

out=$(rocminfo 2>&1 || true)
if ! grep -q gfx1100 <<<"$out"; then
  echo "$out" | head -30   # the real loader error now reaches the container logs
  echo "[boot] no gfx1100 GPU, reallocating"
  # Never exit here: exiting restarts the container on this same node before Salad can
  # move it. /live is already up (app.py above), so liveness holds; the startup probe
  # (/health, 60 x 10 s) caps this loop at ~10 min - that is the reallocate window.
  while true; do
    code=$(curl -s -m 20 -o /tmp/realloc -w '%{http_code}' --noproxy '*' -X POST http://169.254.169.254/v1/reallocate \
      -H 'Metadata: true' -H 'Content-Type: application/json' \
      -d '{"reason":"no ROCm device detected"}' || true)
    echo "[boot] reallocate request: HTTP $code $(head -c 300 /tmp/realloc 2>/dev/null || true)"
    sleep 60
  done
fi
echo "[boot] gfx1100 detected (container ROCm $ROCM_VER)"

C=/opt/carnelian M=/models
TRUNK=$M/trunk40.gguf
PLE=$M/ple.gguf

# Model is baked. Only join the pieces (GHCR layer limit), once per container disk.
# Salad wipes the container FS on every restart, so .joined never survives and this
# re-runs on each boot; the echoes make the silent cat-ing visible in the logs.
if [ ! -f $M/.joined ]; then
  echo "[boot] joining model pieces (about 31 GB)"
  SECONDS=0
  cat /parts/p*/trunk.* > $TRUNK
  echo "[boot] trunk done after ${SECONDS}s, joining ple"
  cat /parts/p*/ple.* > $PLE
  touch $M/.joined
  echo "[boot] join done after ${SECONDS}s"
fi

# Vision on the CPU, as in the Dioptase "Vision" section: the picture reader is
# strata-vision plus the base model's mmproj-F16.gguf. It takes about 0.9 GB of RAM,
# uses no VRAM, and leaves text speed unchanged. If either piece is missing the server
# still starts, text-only, instead of boot-looping on Salad.
# reader_args() also requires the main model: without a "model" key server.py dies with
# KeyError: 'model' while loading the vision encoder. $TRUNK is safe here: the join above
# has already rebuilt it, and it is the same file the engine gets as --native-dense-gguf.
VEXE=$C/bin/strata-vision
MM=$M/rest/mmproj-F16.gguf
VT=$(nproc)
if [ "$VT" -gt 16 ]; then VT=16; fi   # the README setup runs the reader with 16 threads
VSEC=
if [ "${MMPROJ:-on}" != off ] && [ -x "$VEXE" ] && [ -f "$MM" ]; then
  VSEC=" \"vision\": {\"exe\": \"$VEXE\", \"mmproj\": \"$MM\", \"model\": \"$TRUNK\", \"gpu\": false, \"max_tokens\": 2048, \"threads\": $VT},"
else
  echo "[boot] vision off or missing, starting text-only"
fi

# CONV_CACHE_MIB: RAM for parked conversations. Unset = engine sizes it from free RAM, 0 = off.
CC=
[ -n "${CONV_CACHE_MIB:-}" ] && CC="\"--conversation-cache-mib\", \"$CONV_CACHE_MIB\","

# Forward every STRATA_* variable the group exports into the engine's env dict, so the
# ablation knobs (STRATA_SIDE_MIXER=0, STRATA_SH_STREAM=0, STRATA_KV_AUTO_RESIDENT=0,
# ...) reach the strata process even if server.py assembles the child's environment
# from this dict alone - the same channel STRATA_HIPBLASLT_TUNING already uses (the
# engine's "version mismatch" log line proves it reads vars delivered this way). The
# echo shows the effective ablation settings in the Salad logs.
STRATA_ENV=""
for v in $(compgen -e | grep '^STRATA_' || true); do
  STRATA_ENV="$STRATA_ENV, \"$v\": \"${!v}\""
done
echo "[boot] STRATA env forwarded: ${STRATA_ENV:-none}"

cat > /tmp/engine.json <<JSON
{
 "exe": "$C/bin/strata",
 "args": ["--pack", "$M/pack", "--native", "$TRUNK", "--native-dense-gguf", "$TRUNK",
  "--ple-gguf", "$PLE", "--expert-profile", "$M/rest/profile.bin",
  $CC "--expert-cache", "${EXPERT_CACHE:-auto}", "--prefill", "auto", "--max-context", "$CTX", "--kv", "$KV",
  "--vram-reserve-mib", "768", "--draft", "dflash2", "--draft-model", "$M/rest/df2.pack",
  "--draft-tap", "block-input", "--draft-fallback", "none", "--spec", "6", "--draft-cap", "6",
  "--spec-min-p", "0", "--draft-conf", "0.2", "--mtp-draft-vocab", "$C/terminal/data/draft_vocab_en.bin"],
 "cwd": "$C", "tokenizer": "$M/pack/tokenizer", "model_name": "qwen4-35b-a3b",
 "log": "/tmp/engine.log", "lib_dirs": [], "port": $PORT, "backend": "hip",
 "env": {"LD_LIBRARY_PATH": "$LD_LIBRARY_PATH", "STRATA_HIPBLASLT_TUNING": "$C/terminal/tools/hip/gfx1100-hipblaslt-100500.txt"${STRATA_ENV}},
 "gpu": 0, "gpus_asked": true, "host": "127.0.0.1", "effort_position": "end", "fit_max_tokens": true, "answer_room": false,
 "drafting": "dflash2",
 "dflash2": {"pack": "$M/rest/df2.pack", "family": "qwen4", "tap": "block-input"},
$VSEC
 "user_args": ["--spec", "6", "--draft-conf", "0.2", "--mtp-draft-vocab", "$C/terminal/data/draft_vocab_en.bin"]
}
JSON

touch /tmp/engine.log
tail -F /tmp/engine.log &   # engine log goes to Salad's container logs
(cd $C/terminal && exec python serve/server.py --engine strata --config /tmp/engine.json --host 127.0.0.1 --port $PORT) &
ENGINE=$!
trap 'kill $ENGINE $API 2>/dev/null' TERM INT
wait -n $ENGINE $API || true
kill $ENGINE $API 2>/dev/null || true
# If the engine dies before it is ready (the SIGSEGV loop), hold the dying container so
# /tmp/engine.log and the [boot] lines can still be grabbed. Salad's liveness probe may
# cut the hold short, but it widens the window. Set ENGINE_CRASH_HOLD=1 on the group.
if [ "${ENGINE_CRASH_HOLD:-0}" = 1 ]; then
  echo "[boot] ENGINE_CRASH_HOLD=1: holding 1 h for log inspection before the restart"
  sleep 3600
fi
exit 1   # either child dying = unhealthy; Salad restarts the container

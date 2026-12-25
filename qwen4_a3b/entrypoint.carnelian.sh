#!/usr/bin/env bash
set -eu

if ! rocminfo | grep -q gfx1100; then
  echo "[boot] no gfx1100 GPU, reallocating"
  curl -sf --noproxy '*' -X POST http://169.254.169.254/v1/reallocate \
    -H 'Metadata: true' -H 'Content-Type: application/json' \
    -d '{"reason":"no ROCm device detected"}' && sleep 300
  exit 1
fi

C=/opt/carnelian M=/models
TRUNK=$M/trunk40.gguf
PLE=$M/ple.gguf

# Up before the model is assembled, so /live answers and /health says 503.
python /app/app.py &
API=$!

# Model is baked. Only join the pieces (GHCR layer limit), once per container disk.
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

cat > /tmp/engine.json <<JSON
{
 "exe": "$C/bin/strata",
 "args": ["--pack", "$M/pack", "--native", "$TRUNK", "--native-dense-gguf", "$TRUNK",
  "--ple-gguf", "$PLE", "--expert-profile", "$M/rest/profile.bin",
  "--expert-cache", "auto", "--prefill", "auto", "--max-context", "$CTX", "--kv", "$KV",
  "--vram-reserve-mib", "768", "--draft", "dflash2", "--draft-model", "$M/rest/df2.pack",
  "--draft-tap", "block-input", "--draft-fallback", "none", "--spec", "6", "--draft-cap", "6",
  "--spec-min-p", "0", "--draft-conf", "0.2", "--mtp-draft-vocab", "$C/terminal/data/draft_vocab_en.bin"],
 "cwd": "$C", "tokenizer": "$M/pack/tokenizer", "model_name": "qwen4-35b-a3b",
 "log": "/tmp/engine.log", "lib_dirs": [], "port": $PORT, "backend": "hip",
 "env": {"STRATA_HIPBLASLT_TUNING": "$C/terminal/tools/hip/gfx1100-hipblaslt-100500.txt"},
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
exit 1   # either child dying = unhealthy; Salad restarts the container

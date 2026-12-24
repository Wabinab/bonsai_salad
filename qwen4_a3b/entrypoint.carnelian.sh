#!/usr/bin/env bash
set -eu

if ! rocminfo | grep -q gfx1100; then
  echo "[boot] no gfx1100 GPU, reallocating"
  curl -sf --noproxy '*' -X POST http://169.254.169.254/v1/reallocate \
    -H 'Metadata: true' -H 'Content-Type: application/json' \
    -d '{"reason":"no ROCm device detected"}' && sleep 300
  exit 1
fi

C=/opt/carnelian M=/models N=Qwen4-35B-A3B-UD-IQ4_XS
S1=$M/UD-IQ4_XS/$N-00001-of-00002.gguf
TRUNK=$M/trunk40.gguf

# Up before the download, so /live answers and /health says 503 while the model is prepared.
python /app/app.py &
API=$!

# First boot only: download, convert, delete the inputs that are no longer needed.
if [ ! -f $M/.packed ]; then
  hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --include "mmproj-F16.gguf" --local-dir $M
  hf download RadixArk/Qwen4-35B-A3B-Dflash2 config.json model.safetensors --local-dir $M/df2
  python $C/terminal/tools/qwen4_split_gguf.py --gguf $S1 --out $TRUNK
  rm $S1
  python $C/terminal/tools/iq_pack.py --gguf $TRUNK --compat-bf16 --out $M/pack
  python $C/terminal/tools/qwen4_neutral_profile.py $M/profile.bin
  python $C/terminal/tools/dflash2_pack.py $M/df2/model.safetensors $M/df2/config.json $M/df2.pack
  rm -r $M/df2
  touch $M/.packed
elif [ ! -f $M/mmproj-F16.gguf ] && [ ! -f $M/UD-IQ4_XS/mmproj-F16.gguf ]; then
  # Volume was packed by an image without vision: fetch just the projector; if the
  # network hiccups, start text-only instead of failing the boot.
  echo "[boot] volume packed without vision, fetching mmproj-F16.gguf"
  hf download unsloth/Qwen4-35B-A3B-GGUF --include "mmproj-F16.gguf" --local-dir $M \
    || echo "[boot] mmproj download failed, starting text-only"
fi

# Vision on the CPU, as in the Dioptase "Vision" section: the picture reader is
# strata-vision plus the base model's mmproj-F16.gguf. It takes about 0.9 GB of RAM,
# uses no VRAM, and leaves text speed unchanged. If either piece is missing the server
# still starts, text-only, instead of boot-looping on Salad.
VEXE=/usr/local/bin/strata-vision
MM=$M/mmproj-F16.gguf
[ -f "$MM" ] || MM=$M/UD-IQ4_XS/mmproj-F16.gguf
VT=$(nproc)
if [ "$VT" -gt 16 ]; then VT=16; fi   # the README setup runs the reader with 16 threads
VSEC=
if [ -x "$VEXE" ] && [ -f "$MM" ]; then
  VSEC=" \"vision\": {\"exe\": \"$VEXE\", \"mmproj\": \"$MM\", \"gpu\": false, \"max_tokens\": 2048, \"threads\": $VT},"
else
  echo "[boot] strata-vision or mmproj-F16.gguf missing, starting text-only"
fi

cat > /tmp/engine.json <<JSON
{
 "exe": "$C/build/strata",
 "args": ["--pack", "$M/pack", "--native", "$TRUNK", "--native-dense-gguf", "$TRUNK",
  "--ple-gguf", "$M/UD-IQ4_XS/$N-00002-of-00002.gguf", "--expert-profile", "$M/profile.bin",
  "--expert-cache", "auto", "--prefill", "auto", "--max-context", "$CTX", "--kv", "int8",
  "--vram-reserve-mib", "768", "--draft", "dflash2", "--draft-model", "$M/df2.pack",
  "--draft-tap", "block-input", "--draft-fallback", "none", "--spec", "6", "--draft-cap", "6",
  "--spec-min-p", "0", "--draft-conf", "0.2", "--mtp-draft-vocab", "$C/terminal/data/draft_vocab_en.bin"],
 "cwd": "$C", "tokenizer": "$M/pack/tokenizer", "model_name": "qwen4-35b-a3b",
 "log": "/tmp/engine.log", "lib_dirs": [], "port": $PORT, "backend": "hip",
 "env": {"STRATA_HIPBLASLT_TUNING": "$C/terminal/tools/hip/gfx1100-hipblaslt-100500.txt"},
 "gpu": 0, "gpus_asked": true, "host": "127.0.0.1", "effort_position": "end", "fit_max_tokens": true, "answer_room": false,
 "drafting": "dflash2",
 "dflash2": {"pack": "$M/df2.pack", "family": "qwen4", "tap": "block-input"},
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
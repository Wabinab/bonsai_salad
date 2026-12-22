#!/usr/bin/env bash
set -u
cd /app

if ! rocminfo 2>/dev/null | grep -q 'Device Type:[[:space:]]*GPU'; then
  echo "[boot] no ROCm GPU, reallocating"
  curl -sf --noproxy '*' -X POST http://169.254.169.254/v1/reallocate \
    -H 'Metadata: true' -H 'Content-Type: application/json' \
    -d '{"reason":"no ROCm device detected"}' && sleep 300
  exit 1
fi

# Smoke test: set MODEL=muse-glimmer (hipfire's published 1.0 quant) to separate
# "hipfire is broken on Salad" from "our 1.5 quant is broken".
[ -f "$MODEL" ] || hipfire pull "$MODEL" || exit 1
hipfire diag
hipfire config set port "$PORT"
hipfire config set max_seq "$CTX"

hipfire serve "$MODEL" &
LLM=$!
python /app/app.py &
API=$!
trap 'kill $LLM $API 2>/dev/null' TERM INT
wait -n
code=$?
kill $LLM $API 2>/dev/null
exit $(( code == 0 ? 1 : code ))
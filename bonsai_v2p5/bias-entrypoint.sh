#!/usr/bin/env bash
# Factory entrypoint (Dockerfile.bias). Runs make_kv_bias.sh from the serving
# image against the baked model, then:
#  - copies the produced *-kv-bias.gguf into /out -> on a normal machine you
#    bind-mount a host folder there (-v $(pwd):/out) and the file lands on disk;
#  - if BIAS_UPLOAD_URL is set, uploads the file too -> for EPHEMERAL hosts
#    (Salad one-off job, no bind mount): grab the URL from the logs, download
#    on your machine, commit to GitHub, stop the deployment.
set -euo pipefail
cd /opt/Bonsai-demo

# make_kv_bias.sh picks the model from the demo's models dir; the serving image
# keeps it at BONSAI_GGUF (/models/<VARG>), so link it into place first.
MODEL_PATH="${BONSAI_GGUF:?BONSAI_GGUF not set in the BASE image}"
mkdir -p models
ln -sfn "$MODEL_PATH" "models/$(basename "$MODEL_PATH")"

./scripts/make_kv_bias.sh "$@"

mkdir -p /out
cp -v models/*-kv-bias.gguf /out/
ls -la /out
FILE="$(ls /out/*-kv-bias.gguf | head -n1)"

if [ -n "${BIAS_UPLOAD_URL:-}" ]; then
  echo "[upload] sending $FILE to $BIAS_UPLOAD_URL"
  if [ "${BIAS_UPLOAD_MODE:-put}" = "multipart" ]; then
    curl -sf --retry 3 -F "file=@$FILE" "$BIAS_UPLOAD_URL" \
      && echo "[upload] OK — copy the returned URL from the logs"
  else
    curl -sf --retry 3 -T "$FILE" "$BIAS_UPLOAD_URL" && echo "[upload] OK"
  fi
fi

echo "DONE: $FILE"

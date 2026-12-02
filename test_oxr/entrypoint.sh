#!/bin/sh
set -e
./fetch.sh   # no-op when the models are baked into the image
# optional other recognizer file (e.g. REC_GGUF=oxr-1.0-q8_0.gguf), fetched at start if missing
R="${MODELS_DIR:-/models}/$REC_GGUF"
[ -z "$REC_GGUF" ] || [ -s "$R" ] || { curl -fL --retry 3 -o "$R.part" "https://huggingface.co/cstr/OXR-1.0-GGUF/resolve/main/$REC_GGUF" && mv "$R.part" "$R"; }
# Salad's Container Gateway needs IPv6 ("::" is dual-stack); fall back to IPv4 where IPv6 is disabled
H="${HOST:-$(python3 -c "import socket;socket.socket(socket.AF_INET6).bind(('::',0))" 2>/dev/null && echo :: || echo 0.0.0.0)}"
echo "listening on $H:${PORT:-8000}"
exec uvicorn app:app --host "$H" --port "${PORT:-8000}"
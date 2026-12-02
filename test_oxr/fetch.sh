#!/bin/sh
set -e
M="${MODELS_DIR:-/models}"; mkdir -p "$M"

get() {  # repo file
  [ -s "$M/$2" ] || { curl -fL --retry 3 -o "$M/$2.part" "https://huggingface.co/$1/resolve/main/$2" && mv "$M/$2.part" "$M/$2"; }
}
get cstr/OXR-1.0-GGUF oxr-1.0-f16.gguf
get cstr/OXR-1.0-DFINE-layout-GGUF oxr-1.0-dfine-layout-f32.gguf
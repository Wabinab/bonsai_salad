#!/usr/bin/env bash
# Muse Glimmer 1.5 30B (Meta BF16) -> hipfire MQ4G256V2 (qt 44). CPU only, text only.
# Quantizes, then uploads to a private HF repo. Needs HF_TOKEN with write access, ~120 GB free disk.
# Ubuntu: apt-get install -y git curl build-essential pkg-config libssl-dev python3-venv
#   ./quantize_glimmer15.sh [workdir]
set -euo pipefail
: "${HF_TOKEN:?set a write token first}"
REPO="${HF_REPO:-wabinab/Muse-Glimmer-1.5-hipfire}"
W="${1:-$PWD/glimmer-quant}"
mkdir -p "$W" && cd "$W"

command -v cargo >/dev/null || curl -fsSL https://sh.rustup.rs | sh -s -- -y
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
[ -d hipfire ] || git clone --depth 1 https://github.com/warpfront/hipfire
(cd hipfire && cargo build --release -p hipfire-quantize)

[ -d venv ] || python3 -m venv venv
venv/bin/pip install -q huggingface_hub
venv/bin/hf download meta-models/Muse-Glimmer-1.5-30B --local-dir src

hipfire/target/release/hipfire-quantize --input src --output glimmer15.mq4 --format mq4v2
ls -lh glimmer15.mq4
venv/bin/hf upload "$REPO" glimmer15.mq4 glimmer15.mq4 --private
echo "uploaded to $REPO"
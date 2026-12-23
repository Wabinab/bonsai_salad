#!/usr/bin/env bash
# Muse Glimmer 1.5 - extras pass (v0.3): DFlash drafter + vision-tower sidecar.
# Companion to quantize_glimmer15.sh (which already produced glimmer15.mq4, trunk
# MQ4G256V2 / Glimmer arch 14). CPU only. Needs HF_TOKEN with write access.
#
#   ./quantize_glimmer15_extras.sh [workdir]     # DRAFT_SRC has a default now
#
# Env:
#   HF_TOKEN       (required) write token for the private HF repo
#   HF_REPO        target repo (default wabinab/Muse-Glimmer-1.5-hipfire)
#   DRAFT_SRC      Muse Glimmer 1.5 DFlash drafter snapshot: local dir OR HF
#                  repo id. Default: the official BF16 drafter release
#                  meta-models/Muse-Glimmer-1.5-30B-assistant (config.json +
#                  model.safetensors ~5.5 GB; architectures
#                  ["DFlash2DraftModel"], model_type "qwen3", dflash_config
#                  with num_target_layers 52, dtype bfloat16). Nobody has
#                  hipfire-converted it yet, so we convert it here. INT4/NVFP4
#                  drafter copies are refused (double-quantizing tanks tau).
#   VISION_SRC     vision input dir (default $W/src = the 1.5-30B snapshot used
#                  for the trunk). MUST be the full snapshot with its original
#                  config.json: the sidecar metadata carries config.vision_config
#                  from it (metadata is built before the prefix filter runs).
#   VISION_PREFIX  --include-prefix value. Default "auto" = detected with
#                  find_vision_prefix.py; set explicitly to override.
#
# Outputs (uploaded to $HF_REPO next to glimmer15.mq4, fetched by Dockerfile.hipfire):
#   glimmer15-dflash.mq4   DFlash drafter   (expect arch_id 23 in hfq_dump)
#   glimmer15-vision.hfq   vision sidecar  (named <trunk-stem>-vision.hfq for
#                                           glimmer15.mq4 -> loader sibling discovery)
#
# Reference numbers, if the drafter ever needs a quality rung: registry drafts ship
# mq4 (qwen35-9b-dflash-mq4.hfq, muse-glimmer-30b-dflash.mq4) with mq3/mq5/mq6
# variants on the Qwen3.8 tiers; mq4 is the recommended default body.
set -euo pipefail
shopt -s nullglob
: "${HF_TOKEN:?set a write token first}"
DRAFT_SRC="${DRAFT_SRC:-meta-models/Muse-Glimmer-1.5-30B-assistant}"

REPO="${HF_REPO:-wabinab/Muse-Glimmer-1.5-hipfire}"
W="${1:-$PWD/glimmer-quant}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$W" && cd "$W"

# --- toolchain (same as quantize_glimmer15.sh) ---------------------------------
command -v cargo >/dev/null 2>&1 || curl -fsSL https://sh.rustup.rs | sh -s -- -y
if [ -f "$HOME/.cargo/env" ]; then . "$HOME/.cargo/env"; fi
[ -d hipfire ] || git clone --depth 1 https://github.com/warpfront/hipfire
if [ ! -x hipfire/target/release/hipfire-quantize ]; then
  (cd hipfire && cargo build --release -p hipfire-quantize)
fi
if [ ! -x hipfire/target/release/examples/hfq_dump ]; then
  (cd hipfire && cargo build --release --example hfq_dump -p hipfire-quantize)
fi
Q="hipfire/target/release/hipfire-quantize"
DUMP="hipfire/target/release/examples/hfq_dump"

[ -d venv ] || python3 -m venv venv
venv/bin/pip install -q huggingface_hub

# --- 1. resolve the drafter snapshot -------------------------------------------
if [ -d "$DRAFT_SRC" ]; then
  DRAFT_DIR="$DRAFT_SRC"
else
  DRAFT_DIR="$W/draft-src"
  venv/bin/hf download "$DRAFT_SRC" --local-dir "$DRAFT_DIR"
fi
echo "== drafter snapshot: $DRAFT_DIR"

# --- 1b. verify the drafter signature ------------------------------------------
# The HF config signature is architectures ["DFlash2DraftModel"] + a
# dflash_config block; model_type "qwen3" is EXPECTED (the drafter trunk
# reuses the Qwen3 layout). verify_drafter.py also refuses INT4/NVFP4 copies
# and, when a trunk config.json is around, cross-checks vocab_size and
# num_target_layers (52) against the trunk. hfq_dump below then re-checks the
# internal arch id (23) after conversion.
set +e
python3 "$SCRIPT_DIR/verify_drafter.py" "$DRAFT_DIR"
DRC=$?
set -e
if [ "$DRC" = "4" ]; then
  echo "error: DRAFT_SRC only holds quantized drafter copies (INT4/NVFP4) -" >&2
  echo "       the BF16 release is required (double-quantizing tanks tau)." >&2
  exit 1
fi
if [ "$DRC" != "0" ] && [ "$DRC" != "5" ]; then
  echo "error: $DRAFT_DIR does not match the DFlash drafter signature - refusing" >&2
  echo "       to quantize. See the report above." >&2
  exit 1
fi

# --- 1c. stage the drafter + a tokenizer ---------------------------------------
# The official drafter repo ships NO tokenizer files. The drafter predicts
# target-vocab tokens (vocab_size 202048 == trunk), so stage the trunk's
# tokenizer.json / tokenizer_config.json next to the weights before quantizing.
DRAFT_STAGE="$W/draft-stage"
rm -rf "$DRAFT_STAGE" && mkdir -p "$DRAFT_STAGE"
for f in "$DRAFT_DIR"/config.json "$DRAFT_DIR"/*.safetensors; do
  ln -sf "$(readlink -f "$f")" "$DRAFT_STAGE/$(basename "$f")"
done
TOK_SRC=""
for c in "$W/src" "$W/src-base" "$W/tokenizer"; do
  if [ -f "$c/tokenizer.json" ]; then TOK_SRC="$c"; break; fi
done
if [ -z "$TOK_SRC" ]; then
  echo "== fetching tokenizer.json + tokenizer_config.json from meta-models/Muse-Glimmer-1.5-30B (~28 MB)"
  mkdir -p "$W/tokenizer"
  if venv/bin/hf download meta-models/Muse-Glimmer-1.5-30B tokenizer.json tokenizer_config.json \
       --local-dir "$W/tokenizer"; then
    TOK_SRC="$W/tokenizer"
  else
    echo "warning: tokenizer fetch failed - continuing without it" >&2
  fi
fi
if [ -n "$TOK_SRC" ]; then
  cp -f "$TOK_SRC/tokenizer.json" "$DRAFT_STAGE/" 2>/dev/null || true
  cp -f "$TOK_SRC/tokenizer_config.json" "$DRAFT_STAGE/" 2>/dev/null || true
  echo "== tokenizer staged from $TOK_SRC"
fi
TRUNK_CFG=""
for c in "$W/src" "$W/src-base"; do
  if [ -f "$c/config.json" ]; then TRUNK_CFG="$c/config.json"; break; fi
done
if [ -n "$TRUNK_CFG" ]; then
  echo "== cross-checking drafter vs trunk (vocab_size, num_target_layers)"
  set +e
  python3 "$SCRIPT_DIR/verify_drafter.py" "$DRAFT_STAGE" --trunk-config "$TRUNK_CFG"
  XRC=$?
  set -e
  if [ "$XRC" = "5" ]; then
    echo "warning: drafter/trunk cross-check FAILED - review before trusting tau" >&2
  fi
fi

# --- 2. quantize the drafter ----------------------------------------------------
# DFlash drafters are heads trained on the target's hidden states; mq4
# (qt 44 MQ4G256V2) is the body every registry draft artifact uses.
echo "== quantizing drafter -> glimmer15-dflash.mq4"
"$Q" --input "$DRAFT_STAGE" --format mq4 --output glimmer15-dflash.mq4
"$DUMP" glimmer15-dflash.mq4 | head -5

# --- 3. vision-tower sidecar -----------------------------------------------------
VISION_SRC="${VISION_SRC:-$W/src}"
if [ ! -f "$VISION_SRC/config.json" ]; then
  echo "error: $VISION_SRC/config.json missing - point VISION_SRC at the full" >&2
  echo "       1.5-30B snapshot (meta-models/Muse-Glimmer-1.5-30B: the tower" >&2
  echo "       tensors ride inside its BF16 shards); a stripped tower dir loses" >&2
  echo "       config.vision_config. For a separately-shipped encoder artifact," >&2
  echo "       run assemble_vision_snapshot.py first and point VISION_SRC at the" >&2
  echo "       merged dir it prints." >&2
  exit 1
fi
if [ "${VISION_PREFIX:-auto}" = "auto" ]; then
  VJSON="$(python3 "$SCRIPT_DIR/find_vision_prefix.py" "$VISION_SRC" --json)" || true
  VVERDICT="$(printf '%s' "$VJSON" | python3 -c 'import json,sys
try: print(json.load(sys.stdin).get("verdict") or "")
except Exception: print("")')" || true
  VPREFIX="$(printf '%s' "$VJSON" | python3 -c 'import json,sys
try: print(json.load(sys.stdin).get("suggested_include_prefix") or "")
except Exception: print("")')" || true
  if [ "$VVERDICT" = "separate_artifact" ]; then
    echo "error: no tower tensors under $VISION_SRC - the perception encoder ships" >&2
    echo "       as a separate artifact. Get that dir, then merge it into a complete" >&2
    echo "       snapshot:" >&2
    echo "         python3 $SCRIPT_DIR/assemble_vision_snapshot.py \\" >&2
    echo "           --snapshot $VISION_SRC --encoder <encoder-dir> --out $W/src-vision-merged" >&2
    echo "       and re-run with VISION_SRC=$W/src-vision-merged" >&2
    exit 1
  fi
  if [ -z "$VPREFIX" ]; then
    echo "error: no clean --include-prefix could be derived (verdict=${VVERDICT:-unknown})." >&2
    echo "       Run: python3 $SCRIPT_DIR/find_vision_prefix.py $VISION_SRC" >&2
    echo "       then set VISION_PREFIX explicitly." >&2
    exit 1
  fi
  VISION_PREFIX="$VPREFIX"
fi
echo "== vision prefix: '$VISION_PREFIX'  (input: $VISION_SRC)"

echo "== packing vision sidecar -> glimmer15-vision.hfq"
"$Q" --input "$VISION_SRC" \
     --include-vision --include-prefix "$VISION_PREFIX" \
     --output glimmer15-vision.hfq

# --- 4. census (CPU-only, per the quantize doc's hfq_dump flow) -------------------
echo "== census: glimmer15-vision.hfq"
"$DUMP" glimmer15-vision.hfq | head -5
echo "   F16 matrices (qt=1)     : $("$DUMP" glimmer15-vision.hfq | grep -c 'qt=1 ' || true)"
echo "   F32 norms/biases (qt=2) : $("$DUMP" glimmer15-vision.hfq | grep -c 'qt=2 ' || true)"

# Gate 1: every tensor row must sit inside the chosen prefix.
OUTSIDE="$("$DUMP" glimmer15-vision.hfq | grep 'qt=' | grep -vcF "$VISION_PREFIX" || true)"
# Gate 2: no trunk-looking tensors may leak in (catches an over-broad auto prefix).
TRUNKISH="$("$DUMP" glimmer15-vision.hfq | grep 'qt=' \
              | grep -cE '\.layers\.|lm_head|embed_tokens|tok_embeddings' || true)"
if [ "$OUTSIDE" != "0" ]; then
  echo "error: $OUTSIDE tensor rows fall outside '$VISION_PREFIX' - sidecar is dirty" >&2
  exit 1
fi
if [ "$TRUNKISH" != "0" ]; then
  echo "error: $TRUNKISH trunk-looking tensors (layers/lm_head/embed) in the sidecar;" >&2
  echo "       the auto-detected prefix is too broad - set VISION_PREFIX explicitly." >&2
  exit 1
fi
ls -lh glimmer15-dflash.mq4 glimmer15-vision.hfq

# --- 5. upload next to the trunk --------------------------------------------------
venv/bin/hf upload "$REPO" glimmer15-dflash.mq4 glimmer15-dflash.mq4 --private
venv/bin/hf upload "$REPO" glimmer15-vision.hfq glimmer15-vision.hfq --private
echo "uploaded drafter + vision sidecar to $REPO (next to glimmer15.mq4)"

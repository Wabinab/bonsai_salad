#!/usr/bin/env bash
# Thin app + bias overlay on an already-pushed serving image.
# No compile, GPU, or full image rebuild. Requires the selected app file and
# BIAS_FILE to exist in the build context.
#
# Usage:
#   ./thin_swap_and_push.sh
#   TARGETS="salad modal" ./thin_swap_and_push.sh
#   VERSION=v0.2 ./thin_swap_and_push.sh        # base stays v0.1; output uses v0.2
#   TAG_SUFFIX=-r2 ./thin_swap_and_push.sh      # append suffix to output tag
#   LOCAL=1 ./thin_swap_and_push.sh             # load locally instead of pushing
#
# Knobs (env):
#   REGISTRY=ghcr.io/wabinab  REPO=bonsai25
#   VERSION=v0.1  VARIANT=ptq1-mtp
#   TARGETS="modal" | "salad modal"
#   BIAS_FILE=Ternary-Bonsai-2.5-27B-PTQ1_0-mtp-kv-bias.gguf
#   TAG_SUFFIX=""  LOCAL=0|1

set -euo pipefail
cd "$(dirname "$0")"

REGISTRY="${REGISTRY:-ghcr.io/wabinab}"
REPO="${REPO:-bonsai25}"
VERSION="${VERSION:-v0.1}"  # output tag only; base image is always v0.1
VARIANT="${VARIANT:-ptq1-mtp}"
TARGETS="${TARGETS:-modal}"
BIAS_FILE="${BIAS_FILE:-Ternary-Bonsai-2.5-27B-PTQ1_0-mtp-kv-bias.gguf}"
TAG_SUFFIX="${TAG_SUFFIX:-}"
LOCAL="${LOCAL:-0}"
PLATFORM="linux/amd64"
DOCKERFILE="Dockerfile.thin_combined"

payload_for() {
  case "$1" in
    modal) echo "app_modal.py" ;;
    salad) echo "app.py" ;;
  esac
}

if [ ! -f "$DOCKERFILE" ]; then
  echo "ERROR: ./${DOCKERFILE} not found next to this script." >&2
  exit 1
fi

if [ ! -f "$BIAS_FILE" ]; then
  echo "ERROR: bias file ./${BIAS_FILE} not found." >&2
  echo "       Set BIAS_FILE to the bias file in the build context." >&2
  exit 1
fi

for t in $TARGETS; do
  case "$t" in
    salad|modal) ;;
    *) echo "unknown target '$t' — use salad | modal" >&2; exit 1 ;;
  esac

  p="$(payload_for "$t")"
  if [ ! -f "$p" ]; then
    echo "ERROR: ./${p} not found — that file is the [${t}] app payload." >&2
    exit 1
  fi
done

echo "== bonsai25 combined thin overlay (app + KV bias) =="
echo "   base version: v0.1 (fixed)"
echo "   output version: ${VERSION}${TAG_SUFFIX}"
echo "   variant: ${VARIANT}"
echo "   targets: ${TARGETS}"
echo "   bias file: ${BIAS_FILE}"
echo "   note: docker login ghcr.io must be done before running this script"

docker buildx create --name bonsai25 --driver docker-container --use >/dev/null 2>&1 \
  || docker buildx use bonsai25
docker buildx inspect --bootstrap >/dev/null

build_one() {
  local t="$1"
  local payload base tag mode

  payload="$(payload_for "$t")"
  base="${REGISTRY}/${REPO}:${t}-${VARIANT}-v0.1"
  tag="${REGISTRY}/${REPO}:${t}-${VARIANT}-${VERSION}${TAG_SUFFIX}"

  echo "==> [${t}] preflight base image: ${base}"
  docker buildx imagetools inspect "${base}" >/dev/null

  mode="--push"
  [ "${LOCAL}" = "1" ] && mode="--load"

  echo "==> [${t}] building ${tag} from ${base}"
  echo "    app payload: ${payload}; bias file: ${BIAS_FILE}"

  docker buildx build --platform "${PLATFORM}" \
    -f "${DOCKERFILE}" \
    --build-arg "BASE=${base}" \
    --build-arg "BIAS_FILE=${BIAS_FILE}" \
    --target "swap-${t}" \
    --provenance=false --sbom=false \
    -t "${tag}" "${mode}" .

  if [ "${LOCAL}" = "1" ]; then
    echo "==> [${t}] loaded locally: ${tag}"
  else
    docker buildx imagetools inspect "${tag}" >/dev/null
    echo "==> [${t}] pushed and verified: ${tag}"
  fi
}

for t in $TARGETS; do
  build_one "$t"
done

echo
echo "== done =="

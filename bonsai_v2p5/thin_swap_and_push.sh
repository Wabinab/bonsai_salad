#!/usr/bin/env bash
# thin_swap_and_push.sh — swap the CURRENT app onto the already-pushed serving
# image as a one-layer overlay, then push. NO compile, NO GPU, NO Verda box:
# the base image is pulled from GHCR as-is, only /app/app.py changes
# (entrypoint.sh + ENTRYPOINT untouched). Runs on any machine with docker
# buildx in well under a minute. This is the adoption path for the README
# section 9 stream lifecycle when a full rebuild (init_build_and_push.sh) is
# not an option.
#
# DEFAULT: MODAL ONLY. The modal target ships app_modal.py — the modal-only
# variant — as /app/app.py; salad is NOT touched (its image keeps whatever
# app.py it was built with). Pass TARGETS explicitly to also swap salad (which
# uses the plain app.py).
#
# Usage (docker login FIRST — this script never logs in):
#   ./thin_swap_and_push.sh                                  # MODAL only, overwrites its -v0.1 tag
#   TARGETS="salad modal" ./thin_swap_and_push.sh            # also swap salad (plain app.py)
#   TARGETS=modal TAG_SUFFIX=-r2 ./thin_swap_and_push.sh     # push ...-v0.1-r2 instead of overwriting
#   LOCAL=1 ./thin_swap_and_push.sh                          # --load for a local docker-run check, no push
#   PIN=0 ./thin_swap_and_push.sh                            # inherit the base env, don't pin BONSAI_PLATFORM
#
# Knobs (env): REGISTRY=ghcr.io/wabinab  REPO=bonsai25  VERSION=v0.1
#              VARIANT=ptq1-mtp|ptq1|pq2|pq2-mtp  TARGETS="modal" | "salad modal"
#              TAG_SUFFIX=""  PIN=1|0  LOCAL=0|1
set -euo pipefail
cd "$(dirname "$0")"

REGISTRY="${REGISTRY:-ghcr.io/wabinab}"
REPO="${REPO:-bonsai25}"
VERSION="${VERSION:-v0.1}"
VARIANT="${VARIANT:-ptq1-mtp}"
TARGETS="${TARGETS:-modal}"   # default: modal only — salad untouched
TAG_SUFFIX="${TAG_SUFFIX:-}"
PIN="${PIN:-1}"        # 1 = also bake BONSAI_PLATFORM=<target> (safe on any base vintage)
LOCAL="${LOCAL:-0}"    # 1 = --load into the local docker daemon instead of --push
PLATFORM="linux/amd64"

payload_for() {  # $1 = target name -> the app file swapped into /app/app.py
  case "$1" in
    modal) echo "app_modal.py" ;;   # modal-only variant (README section 9)
    salad) echo "app.py" ;;         # plain app.py, salad rotate policy
  esac
}

if [ ! -f Dockerfile.thin_combined ]; then
  echo "ERROR: ./Dockerfile.thin_combined not found next to this script." >&2
  echo "       Run this from the bonsai25 project folder." >&2
  exit 1
fi

echo "== bonsai25 thin swap (app overlay, no rebuild) =="
echo "   base tags ${REGISTRY}/${REPO}:<target>-${VARIANT}-v0.1"
echo "   targets   ${TARGETS}   (default is MODAL ONLY — salad untouched)"
for t in $TARGETS; do
  echo "   payload   [${t}] $(payload_for "$t") ($(wc -c < "$(payload_for "$t")" 2>/dev/null || echo MISSING) bytes), entrypoint untouched"
done
echo "   pin=${PIN}  local=${LOCAL}  suffix='${TAG_SUFFIX}'"
echo "   note: docker login ghcr.io must be done BEFORE this script (it never logs in)"

for t in $TARGETS; do
  p="$(payload_for "$t")"
  if [ ! -f "$p" ]; then
    echo "ERROR: ./${p} not found — that file IS the [${t}] payload." >&2
    exit 1
  fi
done

docker buildx create --name bonsai25 --driver docker-container --use >/dev/null 2>&1 \
  || docker buildx use bonsai25
docker buildx inspect --bootstrap >/dev/null

swap_one() {  # $1 = target name
  local t="$1" base tag mode target_args=() p
  p="$(payload_for "$t")"
  base="${REGISTRY}/${REPO}:${t}-${VARIANT}-v0.1"
  tag="${REGISTRY}/${REPO}:${t}-${VARIANT}-${VERSION}${TAG_SUFFIX}"
  echo "==> [${t}] preflight base image: ${base}"
  docker buildx imagetools inspect "${base}" >/dev/null   # fails fast on a wrong/absent tag
  if [ "${PIN}" = "1" ]; then target_args=( --target "swap-${t}" ); fi
  mode="--push"; [ "${LOCAL}" = "1" ] && mode="--load"
  echo "==> [${t}] building + ${mode#--}ing ${tag}  (${p} overlay$( [ "${PIN}" = "1" ] && printf ', BONSAI_PLATFORM=%s' "${t}"))"
  docker buildx build --platform "${PLATFORM}" -f Dockerfile.thin_combined \
    --build-arg "BASE=${base}" \
    ${target_args[@]+"${target_args[@]}"} \
    --provenance=false --sbom=false \
    -t "${tag}" ${mode} .
  if [ "${LOCAL}" = "1" ]; then
    echo "==> [${t}] loaded locally: ${tag}"
  else
    docker buildx imagetools inspect "${tag}" >/dev/null \
      && echo "==> [${t}] pushed + verified ${tag}"
  fi
}

for t in $TARGETS; do
  case "$t" in
    salad|modal) swap_one "$t" ;;
    *) echo "unknown target '$t' — use salad | modal" >&2; exit 1 ;;
  esac
done

echo
echo "== done. verify the swap actually landed =="
modal_tag="${REGISTRY}/${REPO}:modal-${VARIANT}-${VERSION}${TAG_SUFFIX}"
echo "  offline check (any machine with the image):"
echo "    docker run --rm --entrypoint sh ${modal_tag} -c \\"
echo "      'grep -c RESUMABLE_STREAM /app/app.py && head -2 /app/app.py'   # >= 1 and 'MODAL-ONLY' = app_modal.py is in"
echo "  line-by-line diff against the base image's old app.py:"
echo "    docker run --rm --entrypoint cat ${modal_tag} /app/app.py > /tmp/old_app.py && diff /tmp/old_app.py app_modal.py"
echo "  after deploying (no docker needed):"
echo "    curl https://<deployment-host>/live               # -> {\"status\":\"ok\",\"rev\":\"app-resumable-v3-modal\"}"
echo "  salad was NOT touched by this run${TAG_SUFFIX:+ (suffix '${TAG_SUFFIX}' applies to modal only)}."
echo "  stream contract + per-target policy: README section 9."

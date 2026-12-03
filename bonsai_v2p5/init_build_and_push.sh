#!/usr/bin/env bash
# init_build_and_push.sh — Bonsai 2.5 27B INITIAL build + push, one call.
#
# Builds and pushes the SERVING images into one umbrella repo, one versioned
# tag per deployment target + variant + version (no :latest anywhere):
#
#     ghcr.io/wabinab/bonsai25:salad-ptq1-mtp-v0.1
#     ghcr.io/wabinab/bonsai25:modal-ptq1-mtp-v0.1
#
# Same repo + identical layer order means the layers that don't depend on
# CUDA_ARCHS (apt, venv, helper tools, the model GGUF) are byte-identical
# between the two builds — SOURCE_DATE_EPOCH pins file timestamps so those
# layers get the same digest and the registry stores those bytes once.
#
# NOT included by design (run later by hand — README sections 3-4):
#   * KV-bias factory build + run   (Dockerfile.bias + bias-entrypoint.sh)
#   * Dockerfile.thin rebake        (bakes a finished bias into the image)
#
# Target profiles (this split is why the old v2 image died on A100: the salad
# profile has no sm_80):
#
#   salad  residential: RTX 30 / 40 / 50 series      -> CUDA_ARCHS 86;89;120
#          (RTX 20 = sm_75 deliberately out, too old)
#   modal  industrial: A100 (80), A10 (86), L4/L40S (89), H100/H200 (90),
#          RTX Pro 6000 Blackwell (120)              -> CUDA_ARCHS 80;86;89;90;120
#          (no B200/B300 sm_100/sm_110 — not lending those)
#
# Runs fine on a GPU-LESS builder (e.g. Verda 16 vCPU / 64 GB): compilation is
# CPU-only by design (GGML_NATIVE=OFF, explicit archs), JOBS defaults to 16.
#
# Usage (docker login FIRST — this script never logs in):
#   ./init_build_and_push.sh                       # ptq1-mtp, v0.1, both targets
#   VERSION=v0.2 VARIANT=pq2-mtp ./init_build_and_push.sh
#   TARGETS=salad ./init_build_and_push.sh         # one target only
#   WITH_KERNELS=1 ./init_build_and_push.sh        # + in-testing "+kernels" images
#
# Knobs (env): REGISTRY=ghcr.io/wabinab  REPO=bonsai25  VERSION=v0.1
#              VARIANT=ptq1-mtp|ptq1|pq2|pq2-mtp  TARGETS="salad modal"
#              WITH_MMPROJ=1|0  WITH_KERNELS=0|1  JOBS=16
#              CUDA_VERSION=13.5.0  SOURCE_DATE_EPOCH=0
set -euo pipefail
cd "$(dirname "$0")"

REGISTRY="${REGISTRY:-ghcr.io/wabinab}"
REPO="${REPO:-bonsai25}"
VERSION="${VERSION:-v0.1}"
VARIANT="${VARIANT:-ptq1-mtp}"
TARGETS="${TARGETS:-salad modal}"
WITH_MMPROJ="${WITH_MMPROJ:-1}"
WITH_KERNELS="${WITH_KERNELS:-0}"
JOBS="${JOBS:-16}"
CUDA_VERSION="${CUDA_VERSION:-13.5.0}"
SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-0}"
PLATFORM="linux/amd64"

RELEASE_REF="prism-b12232-f702476"   # latest release tag (pin, don't chase branch tips)
KERNELS_REF="40fc5cf85"              # testing_build source of presets/llama.cpp/mtp-cuda.json

SALAD_ARCHS="86;89;120"              # RTX 30 / 40 / 50
MODAL_ARCHS="80;86;89;90;120"        # A100 / A10 / L4+L40S / H100+H200 / RTX Pro 6000

case "$VARIANT" in
  ptq1)     VARG="Ternary-Bonsai-2.5-27B-PTQ1_0.gguf" ;;
  ptq1-mtp) VARG="Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf" ;;
  pq2)      VARG="Ternary-Bonsai-2.5-27B-PQ2_0.gguf" ;;
  pq2-mtp)  VARG="Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf" ;;
  *) echo "unknown VARIANT '$VARIANT' — use ptq1 | ptq1-mtp | pq2 | pq2-mtp" >&2; exit 1 ;;
esac
if [ "$WITH_MMPROJ" = "1" ]; then MMFLAG=1; else MMFLAG=0; fi
BIAS_NAME="${VARG%.gguf}-kv-bias.gguf"   # what make_kv_bias.sh will produce for this VARG

echo "== bonsai25 init build =="
echo "   repo     ${REGISTRY}/${REPO}"
echo "   variant  ${VARIANT}  (${VARG})"
echo "   version  ${VERSION}   mmproj=${MMFLAG}   kernels=${WITH_KERNELS}"
echo "   jobs=${JOBS}  cuda=${CUDA_VERSION}  source_date_epoch=${SOURCE_DATE_EPOCH}"
echo "   note: docker login ghcr.io must be done BEFORE this script (it never logs in)"

# One persistent builder. Container driver = proper cache + registry push from a
# GPU-less machine. Create once per machine, reuse afterwards.
docker buildx create --name bonsai25 --driver docker-container --use >/dev/null 2>&1 \
  || docker buildx use bonsai25
docker buildx inspect --bootstrap >/dev/null
echo "== build host disk =="
df -h .

build_one() {  # $1 target name, $2 archs, $3 tag suffix ("" or "-kernels")
  local target="$1" archs="$2" suffix="$3"
  local tag="${REGISTRY}/${REPO}:${target}-${VARIANT}-${VERSION}${suffix}"
  echo "==> [${target}] building + pushing ${tag}  (CUDA_ARCHS=${archs})"
  local args=(
    --platform "${PLATFORM}"
    -f Dockerfile
    --build-arg "REPO=https://github.com/PrismML-Eng/llama.cpp"
    --build-arg "CUDA_ARCHS=${archs}"
    --build-arg "JOBS=${JOBS}"
    --build-arg "VARG=${VARG}"
    --build-arg "WITH_MMPROJ=${MMFLAG}"
    --provenance=false
    --sbom=false
  )
  if [ "$suffix" = "-kernels" ]; then
    # in-testing "+kernels" combo per mtp-cuda.json testing_build.
    # UNRELEASED — may move/break. Toolkit pinned at 12.8.0 (covers sm_80..sm_120).
    args+=(
      --build-arg "CUDA_VERSION=12.8.1"
      --build-arg "UBUNTU=24.04"
      --build-arg "REF=${KERNELS_REF}"
      --build-arg "CMAKE_EXTRA=-DGGML_CUDA_CCCL_VERSION=v3.4.3"
      --build-arg "TEST_KERNELS=1"
    )
  else
    args+=( --build-arg "REF=${RELEASE_REF}" )
    if [ -n "$CUDA_VERSION" ]; then args+=( --build-arg "CUDA_VERSION=${CUDA_VERSION}" ); fi
    if [ -n "$SOURCE_DATE_EPOCH" ]; then args+=( --build-arg "SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH}" ); fi
  fi
  docker buildx build "${args[@]}" -t "$tag" --push .
  docker buildx imagetools inspect "$tag" >/dev/null && echo "==> [${target}] pushed + verified ${tag}"
}

for t in $TARGETS; do
  case "$t" in
    salad) build_one salad "$SALAD_ARCHS" "" ;;
    modal) build_one modal "$MODAL_ARCHS" "" ;;
    *)     echo "unknown target '$t' — use salad | modal" >&2; exit 1 ;;
  esac
done

if [ "$WITH_KERNELS" = "1" ]; then
  for t in $TARGETS; do
    case "$t" in
      salad) build_one salad "$SALAD_ARCHS" "-kernels" ;;
      modal) build_one modal "$MODAL_ARCHS" "-kernels" ;;
    esac
  done
fi

echo
echo "== done. pushed tags =="
for t in $TARGETS; do
  echo "  ${REGISTRY}/${REPO}:${t}-${VARIANT}-${VERSION}"
  if [ "$WITH_KERNELS" = "1" ]; then
    echo "  ${REGISTRY}/${REPO}:${t}-${VARIANT}-${VERSION}-kernels"
  fi
done
echo
echo "== next steps are MANUAL by design (README sections 3-4) =="
echo "  1) KV-bias factory image (seconds, no compiling) — BASE should be the image"
echo "     whose arch list covers the GPU machine you'll run the factory on;"
echo "     the modal image is the superset:"
echo "     docker buildx build --platform ${PLATFORM} -f Dockerfile.bias \\"
echo "       --build-arg BASE=${REGISTRY}/${REPO}:modal-${VARIANT}-${VERSION} \\"
echo "       -t ${REGISTRY}/${REPO}:bias-${VARIANT}-${VERSION} --push ."
echo "  2) Run it ONCE on any NVIDIA machine (README section 3) to produce ${BIAS_NAME}"
echo "     (bind-mount -v \$(pwd):/out, or BIAS_UPLOAD_URL on ephemeral hosts)."
echo "  3) Commit the bias file to GitHub, then rebake per target (README section 4):"
echo "     docker buildx build --platform ${PLATFORM} -f Dockerfile.thin \\"
echo "       --build-arg BASE=${REGISTRY}/${REPO}:salad-${VARIANT}-${VERSION} \\"
echo "       --build-arg BIAS_FILE=${BIAS_NAME} \\"
echo "       -t ${REGISTRY}/${REPO}:salad-${VARIANT}-${VERSION}-biased --push ."
echo "  4) First-boot smoke test on the deployment: hit /v3/handshake and expect"
echo "     models: [bonsai-2-25-27b]."

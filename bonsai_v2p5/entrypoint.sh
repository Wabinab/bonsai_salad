#!/usr/bin/env bash
set -u
cd /app

# Image input: BONSAI_MMPROJ stays baked in the image so the projector only
# participates when you ask for it. Deploy-time control from Salad env:
#   BONSAI_MMPROJ=off (or 0, or empty)  -> force-disable, no projector
#   file absent (projector-less build)  -> auto-disable, build still boots
#   path exists                          -> projector passed to the server
# The demo documents a CPU-offload method for the vision tower; whatever knob
# start_llama_server.sh exposes for it composes with this env — check its
# --help / the Bonsai-demo README for the exact flag name.
case "${BONSAI_MMPROJ:-}" in
  ""|off|0) unset BONSAI_MMPROJ ;;
  *) [ -f "${BONSAI_MMPROJ}" ] || unset BONSAI_MMPROJ ;;
esac

# In-testing CUDA kernels ("+kernels" column). Flag set matches the
# presets/llama.cpp/mtp-cuda.json testing_build profiles. These env vars are
# no-ops on a binary built from the released ref, so leaving TEST_KERNELS=1 on
# a released image is harmless — but the speedup only appears on the testing build.
#   GGML_CUDA_PTQ1_J128 : H100/H200 only  -> default off (Salad has none)
#   GGML_CUDA_ARN_PRE   : fused add-and-norm; off on RTX 4090 -> default off,
#                         enable with -e GGML_CUDA_ARN_PRE=1 on Hopper/Blackwell
if [ "${TEST_KERNELS:-0}" = "1" ]; then
  export LLAMA_MTP_PREFILL_LEAN=1
  export GGML_CUDA_GDN_L8P=1
  export GGML_CUDA_FWHT_MMQ=1
  export GGML_CUDA_FWHT_MMQ_GLU=1
  export GGML_CUDA_ARN_PRE="${GGML_CUDA_ARN_PRE:-0}"
  export GGML_CUDA_PTQ1_J128="${GGML_CUDA_PTQ1_J128:-0}"
fi

# --parallel 1 = one request slot (vendor-documented for single-user / limited VRAM;
# also caps KV growth at BONSAI_CTX=262144). Drafting is BONSAI_SPECULATIVE=auto
# (default): on automatically for the -mtp files on CUDA.
/opt/Bonsai-demo/scripts/start_llama_server.sh --alias bonsai-2-25-27b --parallel 1 &
LLAMA=$!
python /app/app.py &
API=$!
trap 'kill $LLAMA $API 2>/dev/null' TERM INT
wait -n
code=$?
kill $LLAMA $API 2>/dev/null
exit $(( code == 0 ? 1 : code ))   # either child dying = unhealthy; Salad restarts the container

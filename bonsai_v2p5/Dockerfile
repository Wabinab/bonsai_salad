# syntax=docker/dockerfile:1
# Bonsai 2.5 27B — one Dockerfile, 4 variants via --build-arg VARG.
# (Normal path: ./init_build_and_push.sh — README section 1. Manual examples:
#
#   released build (latest release binaries-equivalent source):
#     docker build --build-arg REPO=https://github.com/PrismML-Eng/llama.cpp \
#                  --build-arg REF=prism-b12232-f702476 \
#                  --build-arg VARG=Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
#                  -t ghcr.io/wabinab/bonsai25:salad-ptq1-mtp-v0.1 .
#
#   in-testing "+kernels" build (unreleased, see mtp-cuda.json testing_build):
#     docker build --build-arg CUDA_VERSION=12.8.0 \
#                  --build-arg REPO=https://github.com/PrismML-Eng/llama.cpp \
#                  --build-arg REF=40fc5cf85 \
#                  --build-arg CMAKE_EXTRA=-DGGML_CUDA_CCCL_VERSION=v3.4.3 \
#                  --build-arg TEST_KERNELS=1 \
#                  --build-arg VARG=Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
#                  -t ghcr.io/wabinab/bonsai25:salad-ptq1-mtp-v0.1-kernels .
#
# VARG must be an exact filename in prism-ml/Ternary-Bonsai-2.5-27B-GGUF:
#   ...-PTQ1_0.gguf  |  ...-PTQ1_0-mtp.gguf  |  ...-PQ2_0.gguf  |  ...-PQ2_0-mtp.gguf
# The -mtp files carry the built-in draft head; BONSAI_SPECULATIVE defaults to
# "auto" in start_llama_server.sh and turns drafting on for them on CUDA.
# Q2_0/stock llama.cpp intentionally out of scope.

ARG CUDA_VERSION=13.5.0
ARG UBUNTU=26.04

# ---------- stage 1: compile (no GPU needed) ----------
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU} AS build
ARG REPO
ARG REF
ARG JOBS=8
ARG CUDA_ARCHS="86;89;120"
ARG CMAKE_EXTRA=""
RUN apt-get update && apt-get install -y --no-install-recommends \
    git cmake build-essential ca-certificates libssl-dev libcurl4-openssl-dev \
 && rm -rf /var/lib/apt/lists/*
RUN test -n "$REPO" && test -n "$REF" \
 && git clone "$REPO" /src && git -C /src checkout "$REF"
WORKDIR /src
# Remove any stale UI dist so the OFF flags are actually respected.
RUN rm -rf build tools/ui/dist
# Explicit archs (no GPU to autodetect). NATIVE=OFF so the CPU code runs on any node.
# llama-kv-mean-center is needed only by the bias-builder image; keeping it in the
# same build costs nothing and lets Dockerfile.bias reuse this stage verbatim.
RUN cmake -B build -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" ${CMAKE_EXTRA} \
      -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_WEBUI=OFF \
 && cmake --build build --config Release -j${JOBS} \
      --target llama-server llama-kv-mean-center
RUN git clone --depth 1 https://github.com/PrismML-Eng/Bonsai-demo.git /demo && rm -rf /demo/.git

# ---------- stage 2: runtime ----------
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU}
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv curl ca-certificates libgomp1 libcurl4t64 libssl3t64 \
 && rm -rf /var/lib/apt/lists/*

# Shared layers first: identical across all 4 VARG builds, so they cache.
RUN curl -fL --retry 5 https://github.com/Wabinab/web-searcher-for-modal/releases/download/v0.3.0/web-searcher -o /usr/local/bin/web-searcher \
 && curl -fL --retry 5 https://github.com/Wabinab/mlkem-generator/releases/download/v0.2.0/mlkem-generator -o /usr/local/bin/mlkem-generator \
 && chmod +x /usr/local/bin/web-searcher /usr/local/bin/mlkem-generator
RUN python3 -m venv /venv && /venv/bin/pip install --no-cache-dir \
    fastapi uvicorn openai httpx requests claw-compactor cryptography

# ---- the big, per-variant layer: last shared layer, validated before network ----
ARG VARG=Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
RUN set -eux; \
    case "$VARG" in \
      Ternary-Bonsai-2.5-27B-PTQ1_0.gguf|Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf|Ternary-Bonsai-2.5-27B-PQ2_0.gguf|Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf) ;; \
      *) echo "UNKNOWN VARG: $VARG. Use one of: Ternary-Bonsai-2.5-27B-{PTQ1_0,PQ2_0}{,-mtp}.gguf" >&2; exit 1 ;; \
    esac; \
    mkdir -p /models; \
    curl -fL --retry 5 --retry-delay 5 -o "/models/$VARG" \
      "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/$VARG"

# Optional image input (vision projector, ~0.9 GiB disk, ~0.9 GiB VRAM per image).
# WITH_MMPROJ=1 --build-arg to enable. entrypoint.sh drops BONSAI_MMPROJ when the
# file is absent, so a projector-less build still boots.
ARG WITH_MMPROJ=0
RUN if [ "$WITH_MMPROJ" = "1" ]; then \
      curl -fL --retry 5 --retry-delay 5 -o /models/Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf \
        "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf"; \
    fi

ENV BONSAI_GGUF=/models/${VARG}
# TEST_KERNELS=1 makes entrypoint.sh export the in-testing kernel env flags
# (GGML_CUDA_GDN_L8P / FWHT_MMQ / FWHT_MMQ_GLU / LLAMA_MTP_PREFILL_LEAN).
# Only meaningful with a binary compiled from the testing ref (40fc5cf85 + CCCL v3.4.3).
ARG TEST_KERNELS=0
ENV LD_LIBRARY_PATH=/opt/llama/bin PATH=/venv/bin:$PATH \
    BONSAI_FAMILY=bonsai25 BONSAI_MODEL=27B \
    BONSAI_KV4=1 BONSAI_CTX=262144 BONSAI_NGL=999 BONSAI_HOST=127.0.0.1 \
    PORT=8081 UVICORN_HOST=:: \
    TEST_KERNELS=${TEST_KERNELS} \
    BONSAI_MMPROJ=/models/Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf

COPY --from=build /src/build/bin/ /opt/llama/bin/
COPY --from=build /demo /opt/Bonsai-demo
RUN mkdir -p /opt/Bonsai-demo/bin && ln -s /opt/llama/bin /opt/Bonsai-demo/bin/cuda \
 && chmod +x /opt/Bonsai-demo/scripts/*.sh
# Fail the build on missing shared libs. libcuda is injected by the driver at runtime, so ignore it.
RUN if ldd /opt/llama/bin/llama-server | grep 'not found' | grep -v libcuda; then echo MISSING LIBS; exit 1; fi

WORKDIR /app
COPY entrypoint.sh app.py /app/
RUN chmod +x /app/entrypoint.sh
ENTRYPOINT ["/app/entrypoint.sh"]

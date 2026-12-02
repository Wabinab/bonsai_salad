# CPU:   docker build -t oxr .
# CUDA:  docker buildx build --build-arg VARIANT=linux-x86_64-cuda-bundled --build-arg BAKE_MODELS=1 -t oxr-cuda .
# Bake the 4.4GB model into the image (faster cold start, huge image): --build-arg BAKE_MODELS=1
FROM ubuntu:24.04
ARG VARIANT=linux-x86_64
ARG BAKE_MODELS=0

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates python3 python3-pip libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && pip3 install --break-system-packages --no-cache-dir fastapi uvicorn python-multipart

WORKDIR /opt/crisp
RUN curl -fsSL https://github.com/CrispStrobe/CrispEmbed/releases/latest/download/crispembed-${VARIANT}.tar.gz | tar xz

# fetch.sh sits before app.py/entrypoint.sh so editing those never re-downloads the models
COPY fetch.sh ./
RUN chmod +x fetch.sh && if [ "$BAKE_MODELS" = 1 ]; then ./fetch.sh; fi
COPY app.py entrypoint.sh ./
RUN chmod +x entrypoint.sh

# Setting the license variable means you accepted the OXR license terms (see licenses/oxr-LICENSE)
ENV CRISPEMBED_OXR=1 CRISPEMBED_OXR_NATIVE_DOC=1 CRISPEMBED_ACCEPT_OXR_LICENSE=1 \
    LD_LIBRARY_PATH=/opt/crisp THREADS=12
# GPU test: set CRISPEMBED_OXR_GPU=1 and GPU_BACKEND=cuda

EXPOSE 8000
ENTRYPOINT ["./entrypoint.sh"]

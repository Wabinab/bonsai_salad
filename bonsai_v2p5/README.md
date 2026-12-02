# Bonsai 2.5 27B on Salad — build cheat sheet

Files: `Dockerfile` (4 model variants), `entrypoint.sh`, `Dockerfile.bias` +
`bias-entrypoint.sh` (one-off KV-bias factory), `Dockerfile.thin` (bias overlay),
`app.py` (FastAPI proxy, patched for 2.5).

**TL;DR: the KV-bias is OPTIONAL for VRAM.** `BONSAI_KV4=1` alone shrinks the KV
cache ~3.5x and is what makes ctx 262144 fit. The bias only improves the quality
of that 4-bit cache. Ship without it, add it whenever.

## 0. Login once (Salad pulls from a registry)

```bash
echo $GHCR_PAT | docker login ghcr.io -u wabinab --password-stdin
# fresh buildx builder (once per machine):
docker buildx create --name salad --use || docker buildx use salad
```

## 1. Serving image (released build — recommended default)

A100 = sm_80 (this is why your v2 image died on A100: "86;89;120" has no 80).
H100 = sm_90. Archs below cover A100, 4090/5090, and everything between.

```bash
docker buildx build --platform linux/amd64 -f Dockerfile \
  --build-arg REPO=https://github.com/PrismML-Eng/llama.cpp \
  --build-arg REF=prism-b12232-f702476 \
  --build-arg CUDA_ARCHS="80;86;89;90;120" \
  --build-arg VARG=Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  -t ghcr.io/wabinab/bonsai25-ptq1-mtp:latest --push .

# swap VARG: ...-PTQ1_0.gguf | ...-PQ2_0.gguf | ...-PQ2_0-mtp.gguf
# add --build-arg WITH_MMPROJ=1 for image input (~0.9 GiB disk + VRAM per image)
# local test instead of push: replace -t/--push with --load and run locally
```

## 2. "+kernels" image (in-testing, fastest possible)

Per `presets/llama.cpp/mtp-cuda.json` testing_build (status: not released):

```bash
docker buildx build --platform linux/amd64 -f Dockerfile \
  --build-arg CUDA_VERSION=12.8.0 \
  --build-arg REPO=https://github.com/PrismML-Eng/llama.cpp \
  --build-arg REF=40fc5cf85 \
  --build-arg CMAKE_EXTRA=-DGGML_CUDA_CCCL_VERSION=v3.4.3 \
  --build-arg TEST_KERNELS=1 \
  --build-arg CUDA_ARCHS="80;86;89;90;120" \
  --build-arg VARG=Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  -t ghcr.io/wabinab/bonsai25-ptq1-mtp-kernels:latest --push .
```

- entrypoint.sh exports `LLAMA_MTP_PREFILL_LEAN=1 GGML_CUDA_GDN_L8P=1
  GGML_CUDA_FWHT_MMQ=1 GGML_CUDA_FWHT_MMQ_GLU=1` when TEST_KERNELS=1.
- `GGML_CUDA_PTQ1_J128=1` = H100/H200 only; `GGML_CUDA_ARN_PRE=1` = not on
  RTX 4090 — both default off, enable per deployment with `-e`.
- Toolkit per preset: 12.4 for Hopper/A100/4090, 12.8 for Blackwell;
  12.8.0 covers all listed archs. Unreleased combo — may move/break.

## 3. KV-bias factory (run ONCE, on any NVIDIA GPU machine)

`Dockerfile.bias` is a thin overlay on your own GHCR serving image: it reuses
the already-compiled `llama-server` + `llama-kv-mean-center`, the demo scripts,
and the baked model — no compiling, build takes seconds.

```bash
docker buildx build --platform linux/amd64 -f Dockerfile.bias \
  --build-arg BASE=ghcr.io/wabinab/bonsai25-ptq1-mtp:prism-b12232-f702476 \
  -t ghcr.io/wabinab/bonsai25-bias:latest --push .
```

Then, from an empty folder on a GPU machine (same arch family as BASE):

```bash
cd /tmp/bias && docker run --rm --gpus all -v $(pwd):/out ghcr.io/wabinab/bonsai25-bias
# -> file appears in /tmp/bias on that machine (the -v bind mount IS the folder)
# better calibration on your workload:
docker run --rm --gpus all -v $(pwd):/out -v $(pwd)/corpus.txt:/corpus.txt \
  ghcr.io/wabinab/bonsai25-bias /corpus.txt
```

No GPU machine? Two ephemeral-host options:
- RunPod/Vast one-off GPU box: same `docker run` command, file lands via mount.
- Salad itself: deploy `ghcr.io/wabinab/bonsai25-bias` with 1 GPU and env
  `BIAS_UPLOAD_URL=https://tmpfiles.org/api/v1/upload` +
  `BIAS_UPLOAD_MODE=multipart`; the container uploads the bias and prints the
  link in the logs — download it on your machine, then stop the deployment.

## 4. Thin overlay (commit bias to the repo, then bake)

```bash
cp /tmp/bias/Ternary-Bonsai-2.5-27B-*-kv-bias.gguf .
git add Ternary-Bonsai-2.5-27B-PTQ1_0-mtp-kv-bias.gguf && git commit -m kv-bias && git push

docker buildx build --platform linux/amd64 -f Dockerfile.thin \
  --build-arg BASE=ghcr.io/wabinab/bonsai25-ptq1-mtp:latest \
  --build-arg BIAS_FILE=Ternary-Bonsai-2.5-27B-PTQ1_0-mtp-kv-bias.gguf \
  -t ghcr.io/wabinab/bonsai25-ptq1-mtp-biased:latest --push .
```

The server picks up `<Model>-kv-bias.gguf` in /models/ automatically when
`BONSAI_KV4=1`. Bias is model-specific: redo section 3-4 only when VARG changes.

## 5. Runtime facts baked into the image

| Env | Value | Why |
| --- | --- | --- |
| BONSAI_FAMILY / BONSAI_MODEL | bonsai25 / 27B | script model selection |
| BONSAI_CTX | 262144 | full context (script caps at 262144) |
| BONSAI_KV4 | 1 | Q4_0 KV cache, ~3.5x smaller KV (fits 262K) |
| BONSAI_NGL | 999 | offload everything |
| BONSAI_SPECULATIVE | unset (auto) | drafting auto-on for -mtp files on CUDA |
| BONSAI_GGUF | /models/<VARG> | explicit file |
| PORT | 8081 | llama-server port; app.py proxies it |
| TEST_KERNELS | 0/1 | testing-kernel env flags in entrypoint.sh |

External listen port is 8000 (hardcoded in app.py startup) — set that as the
Salad container port. Internal llama port is PORT=8081.

## 6. VRAM budget at BONSAI_CTX=262144 (KV4 on)

- Weights (PTQ1_0): ~5.9 GB
- KV cache @ Q4_0: ~18 KiB/token x 262144 ≈ 4.6 GB (FP16 would be ~16 GB)
- mmproj (optional): ~0.9 GB + ~0.9 GB per image
- CUDA context + activations: ~1-1.5 GB

=> comfortable on 24 GB (RTX 4090, A100), workable on 16 GB without mmproj,
tight on 12 GB. Newer builds add a `pq2_0m` KV type (22-44% smaller than q4_0);
the demo scripts pass q4_0 for BONSAI_KV4, so it would need manual flags.

## 7. PTQ1_0 vs PQ2_0 — accuracy and Blackwell

- **Accuracy: identical.** The card says all packings are "the same ternary
  model" and reports the same perplexity on both builds. PTQ1_0 is just a
  denser encoding (1.76 bits/weight) of the same trits PQ2_0 stores in 2-bit
  slots; nothing in the card says PTQ1 is less accurate — it isn't.
- **Decode on Blackwell: PTQ1_0 wins big.** B200 plain decode 192 vs 149
  tokens/s; with MTP ~296-309. The MTP speed tables are measured on PTQ1_0.
- **Prefill on Blackwell: PQ2_0 slightly ahead** (B200 3376 vs 3228 pp2048).
  Same on H200/H100/L40S; PTQ1_0 prefill is ahead on the consumer cards.
- **Size:** PTQ1_0 is the smallest file (5.93 GB). PQ2_0 stores trits in 2-bit
  slots, so it is somewhat larger; the card doesn't publish its exact size.
  Fit difference is trivial next to the 4.6 GB KV cache.
- **Verdict for agentic serving (decode-dominated): keep PTQ1_0 everywhere,
  Blackwell included.** PQ2_0 only makes sense if a workload were
  prefill-dominated (huge prompts, tiny answers), and on Apple Metal/MLX.

## 8. Frontend request values for 2.5 (what changed vs the old profile)

The old profile was tuned for the Bonsai-2-era xyz deployment. The 2.5 card
changes exactly one sampling value; everything else carries over:

| Key | Old | Send | Why |
| --- | --- | --- | --- |
| temperature | 1.0 | 1.0 | card, thinking mode (unchanged) |
| top_p | 0.95 | 0.95 | card (unchanged) |
| top_k | 20 | 20 | card (unchanged) |
| min_p | 0.05 | **0.0** | the one real sampling change — see below |
| presence_penalty | 0.0 | 0.0 | card benchmarks use no penalties |
| max_tokens | 60000 | 60000 | demo: give a generous output limit; fits ctx |
| _max_tot_tokens | 202144 | 202144 | 202144 + 60000 = 262144 = BONSAI_CTX |
| _reasoning_efforts | ["medium","xhigh"] | same | app.py REASONING_EFFORTS; "low" acts like xhigh |
| name, url | old A100 app | new deployment | profile points at the dead app |
| handshake/chatPath | /v3/* | /v3/* | app.py endpoints unchanged |

**Why min_p flips to 0.0:** 0.05 was the Bonsai 2 27B thinking-mode value (and
is llama.cpp's own default), so old configs carried it over. The 2.5 card's
thinking-mode recommendation is `min_p=0.0` — llama.cpp would otherwise apply
0.05, which is why app.py sets 0.0 explicitly. But app.py lets the request body
override its defaults (`params = {**INFERENCE_DEFAULTS, **payload}`), so a
frontend sending 0.05 silently reintroduces it. Set 0.0 in the profile, or drop
the key entirely and let the backend default stand.

Corrected profile (name/url are placeholders for the new deployment):

```json
{
  "name": "bonsai25-ptq1-mtp",
  "url": "https://<new-deployment-host>",
  "handshakePath": "/v3/handshake",
  "chatPath": "/v3/chat/completions",
  "max_tokens": 60000,
  "temperature": 1.0,
  "top_p": 0.95,
  "top_k": 20,
  "min_p": 0.0,
  "presence_penalty": 0.0,
  "_reasoning_efforts": ["medium", "xhigh"],
  "_max_tot_tokens": 202144
}
```

- `name` is cosmetic unless your frontend matches the handshake's
  `models: ["bonsai-2-25-27b"]` (app.py MODEL_NAME / --alias).
- `url` must be the new deployment's endpoint (Salad container port 8000, or
  the new Modal app's `*.modal.run` URL); the old one is the dead A100 app.
- Keep `frequency_penalty` / `repeat_penalty` unset: card benchmarks used no
  penalties, and app.py already defaults `repeat_penalty` to 1.0.
- Per-request `reasoning_effort` must be `medium` or `xhigh`; app.py defaults
  to `xhigh` and silently maps anything else to `xhigh`.

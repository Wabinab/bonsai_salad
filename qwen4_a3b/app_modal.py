# DO NOT REMOVE TOP-LEVEL COMMENTS!!!
# # A10 (24 GB), IQ3_XXS baked — app name qwen4-35b-a10-iq3xxs
# modal deploy qwen4_a10.py

# # A10, IQ4_XS baked — app name qwen4-35b-a10-iq4xs
# VARIANT=iq4xs modal deploy qwen4_a10.py

# # other GPU, same images (e.g. L40S 48 GB) — app name qwen4-35b-l40s-iq3xxs
# GPU=L40S modal deploy qwen4_a10.py
# # or just:
# modal deploy yourscript.py

# Nothing is read from the local disk: app.py is fetched from GitHub while the image builds, the projector from HF.
# The ghcr image's entrypoint.sh and app.py are NOT used: llama-server and app.py are launched in serve() below.
import glob, os, subprocess, threading, time, urllib.request
import modal

# VARIANT and GPU only matter at deploy time (they pick the ghcr tag and the GPU). Inside the container
# they are NOT set, so nothing at runtime may depend on them: the quant comes from the image's own ENV.
VARIANT = os.environ.get('VARIANT', 'iq3xxs').strip().lower()
if VARIANT not in ('iq3xxs', 'iq4xs'):
    raise ValueError(f"VARIANT={VARIANT!r}; expected 'iq3xxs' or 'iq4xs'")
GPU = os.environ.get('GPU', 'A10')

IMAGE = f'ghcr.io/wabinab/qwen4-35b:cuda-{VARIANT}-v0.2'
APP_NAME = f'qwen4-35b-{GPU.lower()}-{VARIANT}'
# Raw URL of the Qwen4 app.py (the file next to this one in the outputs). EDIT THE PATH to where you commit it.
APP_URL = os.environ.get('QWEN4_APP_URL', 'https://raw.githubusercontent.com/Wabinab/bonsai_salad/refs/heads/main/qwen4/app.py')
MMPROJ_URL = 'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-BF16.gguf'

APP_PORT = 8000     # app.py: binds immediately (GATE_ON_LLAMA=0), answers 503 until llama is loaded
LLAMA_PORT = 8081   # llama-server (internal); app.py finds it through the PORT env baked in the image
GATE_PORT = 8001    # what Modal sees: closed until llama is healthy, then a TCP forward to APP_PORT

# Overridable at deploy time: CTX=65536 KV=q8_0 SPEC=0 modal deploy qwen4_a10.py
image_env = {
    'BONSAI_PLATFORM': 'modal',   # app.py policy: rotation off, never cancel a generation for lack of a listener
    'GATE_ON_LLAMA': '0',         # the port gate lives in this script (_gate), not in app.py
    **{k: os.environ[k] for k in ('CTX', 'KV', 'SPEC') if k in os.environ},
}

# Layers are cached top-down: the 1 GB projector is built once, a change to the env never redoes it,
# and the last layer is re-fetched on EVERY deploy so a pushed app.py is always picked up.
img = (
    modal.Image.from_registry(IMAGE, add_python='3.12').entrypoint([])
    .run_commands(f'mkdir -p /models && curl -fL --retry 5 -o /models/mmproj-BF16.gguf {MMPROJ_URL}')
    .env(image_env)
    .run_commands(f'mkdir -p /app && curl -fsSL -o /app/app.py {APP_URL}', force_build=True)
)

app = modal.App(APP_NAME)


def _gate():
    """Keep GATE_PORT closed until llama-server answers /health (200 = model loaded). Modal holds the
    request, and the container stays alive, until the port opens. Then a plain TCP forward to app.py,
    so SSE streams pass through untouched."""
    import asyncio
    while True:
        try:
            if urllib.request.urlopen(f'http://127.0.0.1:{LLAMA_PORT}/health', timeout=2).status == 200: break
        except Exception: pass
        time.sleep(2)

    async def pipe(r, w):
        try:
            while d := await r.read(65536):
                w.write(d); await w.drain()
        except Exception: pass
        finally: w.close()

    async def handle(cr, cw):
        try: sr, sw = await asyncio.open_connection('127.0.0.1', APP_PORT)
        except Exception: cw.close(); return
        await asyncio.gather(pipe(cr, sw), pipe(sr, cw))

    async def main():
        srv = await asyncio.start_server(handle, None, GATE_PORT)   # None = all interfaces, v4 and v6
        async with srv: await srv.serve_forever()
    asyncio.run(main())


@app.function(image=img, gpu=GPU, timeout=25*60, scaledown_window=2,
  max_containers=1, secrets=[modal.Secret.from_name('custom-secret')],
)
@modal.web_server(port=GATE_PORT, startup_timeout=900, requires_proxy_auth=True)  # must cover the whole model load
def serve():
    e = os.environ   # CTX / KV / SPEC / PORT are baked into the image as ENV
    gguf = sorted(glob.glob(f"/models/{e.get('QUANT') or '*'}/*-00001-of-*.gguf"))   # QUANT is baked into the image ENV
    if not gguf: raise RuntimeError(f"no first-shard GGUF for QUANT={e.get('QUANT')!r}; /models has {os.listdir('/models')}")
    llama = ['/opt/llama/bin/llama-server', '-m', gguf[0],
             '--alias', 'qwen4-35b-a3b', '-np', '1', '-ngl', '999', '-c', e.get('CTX', '131072'),
             '-ctk', e.get('KV', 'q4_0'), '-ctv', e.get('KV', 'q4_0'),
             '--load-mode', 'mmap', '--lazy-mode', 'on', '-ot', 'per_layer_token_embd=CPU',   # engram stays on SSD
             '--mmproj', '/models/mmproj-BF16.gguf', '--no-mmproj-offload',                    # projector on CPU
             '--host', '127.0.0.1', '--port', str(LLAMA_PORT)]
    if e.get('SPEC', '1') == '1': llama += ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '2']
    procs = [subprocess.Popen(llama),
             subprocess.Popen(['/venv/bin/python', '/app/app.py'], cwd='/app')]   # the venv has openai/httpx/fastapi

    def watchdog():
        while all(p.poll() is None for p in procs): time.sleep(1)
        os._exit(1)   # either child dying = unhealthy

    threading.Thread(target=watchdog, daemon=True).start()
    threading.Thread(target=_gate, daemon=True).start()

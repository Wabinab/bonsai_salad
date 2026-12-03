"""OXR OCR behind the same ML-KEM handshake as the chat backend. Runs inside the Modal container.
Use this to replace the entrypoint.sh of modal needs. 
"""
import base64, json, os, subprocess, tempfile, threading, time
from typing import Optional
from fastapi import FastAPI, Header, HTTPException

BIN = os.getenv("CRISP_BIN", "/opt/crisp/crispembed")
MLKEM = os.getenv("MLKEM", "/usr/local/bin/mlkem-generator")
M = os.getenv("MODELS_DIR", "/models")
REC, LAY = f"{M}/oxr-1.0-f16.gguf", f"{M}/oxr-1.0-dfine-layout-f32.gguf"
THREADS = os.getenv("THREADS", "4")
GPU = ["--gpu-backend", os.getenv("GPU_BACKEND", "cuda")]
CLI_ENV = {**os.environ, "LD_LIBRARY_PATH": "/opt/crisp:" + os.environ.get("LD_LIBRARY_PATH", "")}
MAX_IMAGE, SESSION_TTL = 25_000_000, 15 * 60   # decoded image bytes; seconds between handshake and request

LABELS = {n: i for i, n in enumerate(
    "caption footnote formula text page_footer page_header picture title table code_block stamp chemical_structure".split())}

api = FastAPI()
SESSIONS: dict = {}      # session id -> {'dk', 'client_ek', 'ts'}; RAM only, single use
lock = threading.Lock()  # one OCR at a time on the GPU


def _mlkem(*args, input_data=None) -> dict:
    p = subprocess.run([MLKEM, *args], input=input_data, capture_output=True, text=True)
    if p.returncode:
        try: detail = json.loads(p.stdout).get("error", p.stderr.strip())
        except Exception: detail = p.stderr.strip() or "unknown mlkem error"
        raise HTTPException(400, f"[mlkem]: {detail}")
    return json.loads(p.stdout)


def run(args) -> str:
    p = subprocess.run([BIN, *args], capture_output=True, text=True, env=CLI_ENV)
    if p.returncode or not p.stdout.strip():
        raise HTTPException(500, (p.stderr or p.stdout)[-500:])
    return p.stdout


def to_batch(regions) -> dict:
    """regions from `--layout --json` -> the OXR layout response (one page)."""
    def lid(label):
        k = label.lower().replace("-", "_").replace(" ", "_")
        if k not in LABELS: print(f"unknown layout label {label!r}, treating as text", flush=True)
        return LABELS.get(k, 3)
    return {"status": "success", "params": {}, "data": {
        "labels": [[lid(r["label"]) for r in regions]],
        "boxes": [[r["bbox"] for r in regions]],
        "scores": [[r["score"] for r in regions]]}}


def ocr_page(img: str, tmp: str, max_tokens: Optional[int]) -> str:
    regions = json.loads(run(["-m", LAY, "--layout", img, "--json", "--gpu-backend", "cpu"])
                         .strip().splitlines()[-1])["regions"]
    lj = f"{tmp}/layout.json"
    with open(lj, "w") as f: json.dump(to_batch(regions), f)
    opts = ["--oxr-doc-options", json.dumps({"max_new_tokens": max_tokens})] if max_tokens else []
    return run(["-m", REC, "--oxr-document", img, "--oxr-layout", lj,
                "--oxr-doc-format", "markdown", "-t", THREADS, *GPU, *opts])


@api.get("/live")
@api.get("/health")
def health():
    return {"status": "ok", "busy": lock.locked()}


@api.post("/v1/handshake")
def handshake(request: dict, x_session_id: str = Header()):
    ek = request.get("ek")
    if not ek: raise HTTPException(400, "Missing 'ek'")
    kg = _mlkem("keygen")
    now = time.time()
    for k in [k for k, v in SESSIONS.items() if now - v["ts"] > SESSION_TTL]: del SESSIONS[k]
    SESSIONS[x_session_id] = {"dk": kg["dk"], "client_ek": ek, "ts": now}
    return {"ek": kg["ek"], "models": ["oxr-1.0"]}


@api.post("/ocr")
def ocr(request: dict, x_session_id: str = Header()):
    s = SESSIONS.pop(x_session_id, None)   # single use
    if not s: raise HTTPException(400, "No handshake found. Call /v1/handshake first.")
    ct, em = request.get("ct"), request.get("em")
    if not ct or not em: raise HTTPException(400, "Missing ct/em.")
    plain = _mlkem("decapsulate-and-decrypt", "--from-stdin",
                   input_data=json.dumps({"dk": s["dk"], "ciphertext": ct, "encrypted_message": em}))["plaintext"]
    try:
        payload = json.loads(plain)
        img = base64.b64decode(payload["image"], validate=True)
        mt = payload.get("max_tokens"); mt = int(mt) if mt else None
    except Exception:
        raise HTTPException(400, "plaintext must be JSON with a base64 'image' (and optional integer 'max_tokens').")
    if len(img) > MAX_IMAGE: raise HTTPException(413, "image too large")
    ext = ".png" if img[:4] == b"\x89PNG" else ".jpg" if img[:2] == b"\xff\xd8" else None
    if not ext: raise HTTPException(400, "only PNG and JPEG images are supported")

    with lock, tempfile.TemporaryDirectory() as tmp:
        path = f"{tmp}/page{ext}"
        with open(path, "wb") as f: f.write(img)
        t0 = time.time()
        md = ocr_page(path, tmp, mt)
        secs = round(time.time() - t0, 1)
    print(f"[ocr] {len(img)} bytes -> {len(md)} chars in {secs}s", flush=True)

    # Encrypt the result to the client's key the same way the request came in (no other mlkem subcommand needed).
    result = {"markdown": md, "seconds": secs}
    enc = _mlkem("encapsulate-and-encrypt", "--from-stdin",
                 input_data=json.dumps({"ek": s["client_ek"], "plaintext": json.dumps(result)}))
    return {"type": "result", "ct": enc["ciphertext"], "em": enc["encrypted_message"]}
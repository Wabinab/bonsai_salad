import json, os, subprocess, tempfile, threading, time, sys
from pathlib import Path
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import PlainTextResponse

BIN = os.getenv("CRISP_BIN", "/opt/crisp/crispembed")
M = os.getenv("MODELS_DIR", "/models")
REC, LAY = f"{M}/{os.getenv('REC_GGUF', 'oxr-1.0-f16.gguf')}", f"{M}/oxr-1.0-dfine-layout-f32.gguf"
THREADS = os.getenv("THREADS", "12")
OPTS = os.getenv("DOC_OPTIONS")  # e.g. '{"full_overlap_dedupe": true}'
GPU = ["--gpu-backend", os.environ["GPU_BACKEND"]] if os.getenv("GPU_BACKEND") else []

# OXR class ids, in the order the native document route expects
LABELS = {n: i for i, n in enumerate(
    "caption footnote formula text page_footer page_header picture title table code_block stamp chemical_structure".split())}

app, lock = FastAPI(), threading.Lock()


def run(args):
    p = subprocess.run([BIN, *args], capture_output=True, text=True)
    if p.returncode or not p.stdout.strip():
        raise HTTPException(500, (p.stderr or p.stdout)[-2000:])
    return p.stdout


def to_batch(pages):
    """pages: list of region lists from `--layout --json` -> OXR layout response."""
    def lid(label):
        k = label.lower().replace("-", "_").replace(" ", "_")
        if k not in LABELS:
            print(f"unknown layout label {label!r}, treating as text", file=sys.stderr)
        return LABELS.get(k, 3)
    return {"status": "success", "params": {}, "data": {
        "labels": [[lid(r["label"]) for r in p] for p in pages],
        "boxes": [[r["bbox"] for r in p] for p in pages],
        "scores": [[r["score"] for r in p] for p in pages]}}


def doc_opts(max_tokens):
    o = json.loads(OPTS) if OPTS else {}
    if max_tokens:
        o["max_new_tokens"] = max_tokens
    return ["--oxr-doc-options", json.dumps(o)] if o else []


def ocr_page(img, tmp, fmt="markdown", max_tokens=None):
    regions = json.loads(run(["-m", LAY, "--layout", img, "--json", "--gpu-backend", "cpu"])
                         .strip().splitlines()[-1])["regions"]
    lj = f"{tmp}/layout.json"
    Path(lj).write_text(json.dumps(to_batch([regions])))
    out = run(["-m", REC, "--oxr-document", img, "--oxr-layout", lj, "--oxr-doc-format", fmt,
               "-t", THREADS, *GPU, *doc_opts(max_tokens)])
    if fmt == "markdown":
        return out
    try:
        return json.loads(out)
    except ValueError:
        return out


@app.get("/")
@app.get("/live")
@app.get("/health")
def health():
    return {"ok": True, "busy": lock.locked()}


@app.get("/debug")
def debug():  # open in a browser to see what the container actually has
    sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True, timeout=20).stdout[-1500:]
    return {"env": {k: v for k, v in os.environ.items() if k.startswith(("CRISPEMBED", "GPU_", "THREADS"))},
            "models": sh(f"ls -l {M}"), "gpu": sh("nvidia-smi -L"), "bin": sh(f"{BIN} --help 2>&1 | head -3")}


@app.post("/ocr")
def ocr(files: list[UploadFile], fmt: str = "markdown", raw: bool = False, max_tokens: int | None = None):
    out = []
    with lock, tempfile.TemporaryDirectory() as tmp:
        for i, f in enumerate(files):
            img = f"{tmp}/{i:04d}{Path(f.filename or '').suffix or '.png'}"
            Path(img).write_bytes(f.file.read())
            t0 = time.time()
            r = ocr_page(img, tmp, fmt, max_tokens)
            out.append({"page": i, "markdown" if fmt == "markdown" else "result": r,
                        "seconds": round(time.time() - t0, 1)})
    if raw:  # plain text, pages joined by a blank line
        return PlainTextResponse("\n\n".join(p.get("markdown") or json.dumps(p["result"], ensure_ascii=False) for p in out),
                                 media_type="text/markdown; charset=utf-8")
    return {"pages": out}
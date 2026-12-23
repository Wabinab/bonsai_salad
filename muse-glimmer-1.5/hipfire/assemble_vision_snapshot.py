#!/usr/bin/env python3
"""assemble_vision_snapshot.py — merge a separately-released perception encoder
into a complete model snapshot so hipfire's vision sidecar can be built.

Why: the .hfq sidecar must carry `config.vision_config` alongside the tower
weights. Building it from a stripped encoder-only directory loses that config
block; building it from the complete snapshot is only possible when the tower
tensors live inside it. This tool covers the third case: the tower ships as a
separate artifact directory (e.g. the Perception encoder release).

What it does (memory-safe — no tensor is ever decoded, RAM stays flat):

  1. OUT/<name>       symlink to every snapshot entry except config.json
  2. OUT/config.json  trunk config +  config["vision_config"] = encoder config
  3. OUT/vision_encoder.safetensors   encoder tensors, byte-level copied with
     keys renamed under --prefix (safetensors data regions are concatenated
     verbatim and header offsets rewritten — bf16/fp8/whatever just works)
  4. OUT/recommended_prefix.txt       the --include-prefix to quantize with

Then build the sidecar from the merged dir:

  hipfire-quantize --input OUT --include-vision --include-prefix <prefix> \
      --output <trunk-stem>-vision.hfq

Usage:
  python3 assemble_vision_snapshot.py --snapshot SRC --encoder ENC_DIR --out OUT
          [--config-key vision_config] [--prefix model.visual]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

E_OK, E_ERROR = 0, 2


def read_header_ex(path: Path):
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: truncated file")
        (hlen,) = struct.unpack("<Q", raw)
        if hlen < 2 or hlen > 100_000_000:
            raise ValueError(f"{path}: implausible header length")
        blob = f.read(hlen)
        if len(blob) != hlen:
            raise ValueError(f"{path}: truncated header")
        return json.loads(blob), hlen


def collect_plan(enc_files, prefix, existing_names):
    """Pass 1: read every encoder shard header, compute the renamed-key layout
    and the byte region each file contributes. Returns (plan, total_region)."""
    plan = []
    base = 0
    for f in enc_files:
        hdr, hlen = read_header_ex(f)
        data_start = 8 + hlen
        region = f.stat().st_size - data_start
        if region < 0:
            raise SystemExit(f"error: {f}: header larger than file")
        items = []
        for name, meta in hdr.items():
            if name == "__metadata__" or not isinstance(meta, dict):
                continue
            off = meta.get("data_offsets")
            if not off or len(off) != 2:
                raise SystemExit(f"error: {f}: tensor {name} missing data_offsets")
            b, e = int(off[0]), int(off[1])
            if b < 0 or e < b or e > region:
                raise SystemExit(f"error: {f}: tensor {name} offsets out of range")
            new_name = f"{prefix}{name}" if prefix else name
            if new_name in existing_names:
                raise SystemExit(f"error: duplicate tensor name after rename: {new_name}")
            existing_names.add(new_name)
            items.append((new_name, meta.get("dtype"), meta.get("shape"), b, e))
        items.sort(key=lambda t: t[3])
        plan.append({"file": f, "data_start": data_start, "region": region,
                     "base": base, "items": items})
        base += region
    return plan, base


def write_merged(plan, out_path: Path, meta_src: str):
    entries = {}
    for p in plan:
        for (name, dtype, shape, b, e) in p["items"]:
            entries[name] = {"dtype": dtype, "shape": shape,
                             "data_offsets": [p["base"] + b, p["base"] + e]}
    header = dict(entries)
    header["__metadata__"] = {"format": "pt",
                              "note": f"tower tensors assembled by assemble_vision_snapshot.py from {meta_src}"}
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * ((-(8 + len(blob))) % 8)
    with open(out_path, "wb") as out:
        out.write(struct.pack("<Q", len(blob)))
        out.write(blob)
        for p in plan:
            with open(p["file"], "rb") as src:
                src.seek(p["data_start"])
                left = p["region"]
                while left > 0:
                    chunk = src.read(min(8 << 20, left))
                    if not chunk:
                        raise SystemExit(f"error: short read from {p['file']}")
                    out.write(chunk)
                    left -= len(chunk)
    expected = 8 + len(blob) + sum(p["region"] for p in plan)
    got = out_path.stat().st_size
    if got != expected:
        raise SystemExit(f"error: {out_path}: size {got} != expected {expected}")
    return len(entries)


def link_snapshot(snapshot: Path, out: Path):
    for entry in sorted(snapshot.iterdir()):
        if entry.name == "config.json":
            continue
        dst = out / entry.name
        if dst.exists() or dst.is_symlink():
            continue
        dst.symlink_to(os.path.relpath(entry.resolve(), out.resolve()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", type=Path, required=True,
                    help="complete trunk snapshot (its config.json is kept)")
    ap.add_argument("--encoder", type=Path, required=True,
                    help="separately-shipped perception encoder dir (config.json + *.safetensors)")
    ap.add_argument("--out", type=Path, required=True, help="merged snapshot dir to create")
    ap.add_argument("--config-key", default="vision_config",
                    help="key injected into the trunk config (default: vision_config)")
    ap.add_argument("--prefix", default="model.visual.",
                    help="rename tower tensors under this dotted prefix "
                         "(default: model.visual. — pass '' to keep original names)")
    args = ap.parse_args()

    snapshot, encoder, out = args.snapshot, args.encoder, args.out
    if not snapshot.is_dir():
        print(f"error: snapshot dir not found: {snapshot}", file=sys.stderr)
        return E_ERROR
    if not (snapshot / "config.json").is_file():
        print(f"error: {snapshot}/config.json missing — need the complete snapshot",
              file=sys.stderr)
        return E_ERROR
    if not (encoder / "config.json").is_file():
        print(f"error: {encoder}/config.json missing — the encoder artifact must ship "
              "its own config", file=sys.stderr)
        return E_ERROR
    enc_files = sorted(encoder.rglob("*.safetensors"))
    if not enc_files:
        print(f"error: no *.safetensors under {encoder}", file=sys.stderr)
        return E_ERROR
    if out.resolve() == snapshot.resolve() or out.resolve() == encoder.resolve():
        print("error: --out must differ from --snapshot and --encoder", file=sys.stderr)
        return E_ERROR

    out.mkdir(parents=True, exist_ok=True)

    # 1) symlinks to every snapshot entry except config.json
    link_snapshot(snapshot, out)

    # 2) merged config: trunk + vision_config block from the encoder
    trunk_cfg = json.loads((snapshot / "config.json").read_text())
    enc_cfg = json.loads((encoder / "config.json").read_text())
    vision_cfg = enc_cfg.get(args.config_key, enc_cfg)
    if args.config_key in trunk_cfg:
        print(f"warning: {args.config_key} already present in the trunk config — overwriting",
              file=sys.stderr)
    trunk_cfg[args.config_key] = vision_cfg
    (out / "config.json").write_text(json.dumps(trunk_cfg, indent=2) + "\n")

    # 3) tower tensors, byte-level, renamed under the prefix
    existing = set()
    plan, total_region = collect_plan(enc_files, args.prefix, existing)
    st_out = out / "vision_encoder.safetensors"
    n_tensors = write_merged(plan, st_out, str(encoder))
    if n_tensors == 0:
        print(f"error: no tensors found in {encoder}", file=sys.stderr)
        return E_ERROR

    # 4) the prefix to quantize with
    prefix_out = args.prefix if args.prefix else _common_prefix(list(existing))
    (out / "recommended_prefix.txt").write_text(prefix_out + "\n")

    gb = total_region / 2**30
    print(f"merged snapshot : {out}")
    print(f"tower tensors   : {n_tensors} ({gb:.2f} GiB copied byte-level)")
    print(f"config key      : {args.config_key} <- {encoder}")
    print(f"quantize with   : --include-prefix {prefix_out}")
    print(f"next            : hipfire-quantize --input {out} --include-vision "
          f"--include-prefix {prefix_out} --output <trunk-stem>-vision.hfq")
    return E_OK


def _common_prefix(names):
    parts = [n.split(".") for n in names]
    prefix = []
    for group in zip(*parts):
        if len(set(group)) == 1:
            prefix.append(group[0])
        else:
            break
    return (".".join(prefix) + ".") if prefix else ""


if __name__ == "__main__":
    sys.exit(main())

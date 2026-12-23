#!/usr/bin/env python3
"""verify_drafter.py — locate & sanity-check the official DFlash drafter.

The Muse Glimmer 1.5 drafter ships as its own HF repo
(meta-models/Muse-Glimmer-1.5-30B-assistant): config.json + model.safetensors
(~5.5 GB BF16). Its HF config signature is:

    architectures: ["DFlash2DraftModel"]
    model_type:    "qwen3"        (drafter trunk reuses the Qwen3 layout)
    dflash_config: { block_size 16, target_layer_ids [1,13,25,37,49], ... }
    num_target_layers: 52         (must equal the trunk's layer count)
    vocab_size:    202048         (must equal the trunk's vocab)
    dtype:         "bfloat16"     (we want THIS copy; INT4/NVFP4 double-quantize)

"muse_glimmer_assistant" / hipfire arch id 23 are accepted as legacy signals —
they describe hipfire's internal mapping (see docs/architecture-ids.md), not
the HF config string.

If no standalone drafter directory exists, the snapshot's safetensors are
scanned for drafter-head-style tensor prefixes (draft*/dflash*/medusa*) — in
that case check `hipfire-quantize --help` for a heads-extraction flag instead.

Usage:
  python3 verify_drafter.py SNAPSHOT_DIR [--trunk-config PATH] [--json]

Exit codes: 0 found · 2 error · 3 not found · 4 only-quantized copies ·
            5 found but trunk cross-check FAILED
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

DRAFTER_MODELTYPE = "muse_glimmer_assistant"
HIPFIRE_ARCH_ID = 23
ARCH_FIELDS = ("arch", "arch_id", "model_arch", "hipfire_arch", "hipfire_arch_id")
QUANT_CFG_KEYS = ("quantization_config", "quant_config")
QUANT_PATH_RE = re.compile(r"int4|nvfp4|fp4|awq|gptq|quant", re.I)
BF16_PATH_RE = re.compile(r"bf16|fp16|f16|full", re.I)
DRAFTER_TENSOR_RE = re.compile(r"(^|\.)(draft|drafter|dflash|medusa|assistant)($|_)", re.I)

E_OK, E_ERROR, E_MISSING, E_AMBIGUOUS, E_CROSSCHECK = 0, 2, 3, 4, 5


def read_header(path: Path):
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("truncated")
        (hlen,) = struct.unpack("<Q", raw)
        if hlen < 2 or hlen > 100_000_000:
            raise ValueError("implausible header length")
        return json.loads(f.read(hlen))


def inspect_config(cfg: dict, dirpath: Path):
    archs = [str(a) for a in cfg.get("architectures", [])]
    mt = str(cfg.get("model_type", ""))
    dflash_block = isinstance(cfg.get("dflash_config"), dict)
    sig_arch = any("dflash" in a.lower() for a in archs)
    sig_mt = mt.lower() == DRAFTER_MODELTYPE
    num_arch = next((cfg[f] for f in ARCH_FIELDS if f in cfg), None)
    sig_num = num_arch in (HIPFIRE_ARCH_ID, str(HIPFIRE_ARCH_ID))
    signals = [n for n, on in (("dflash_config", dflash_block),
                               ("architectures=DFlash*", sig_arch),
                               (f"model_type={DRAFTER_MODELTYPE}", sig_mt),
                               (f"arch_id={HIPFIRE_ARCH_ID}", sig_num)) if on]
    hit = bool(signals)
    dtype = str(cfg.get("dtype", "")).lower()
    cfg_quant = any(k in cfg for k in QUANT_CFG_KEYS)
    path_quant = bool(QUANT_PATH_RE.search(dirpath.name))
    has_quant = cfg_quant or path_quant
    bf16 = (not has_quant) and (dtype in ("bfloat16", "bf16", "float16", "f16", ""))
    # the real drafter config carries num_target_layers at TOP level; older/
    # hypothetical layouts nest it inside dflash_config — accept both
    dflash = cfg.get("dflash_config") if isinstance(cfg.get("dflash_config"), dict) else {}
    num_target = cfg.get("num_target_layers")
    if num_target is None:
        num_target = dflash.get("num_target_layers")
    return {"hit": hit, "signals": signals, "model_type": mt,
            "architectures": archs, "dtype": dtype or None,
            "has_quant_config": cfg_quant, "quant_path": path_quant, "bf16": bf16,
            "num_target_layers": num_target,
            "vocab_size": cfg.get("vocab_size")
                          or (cfg.get("text_config") or {}).get("vocab_size")}


def crosscheck(drafter: dict, trunk_cfg: dict):
    t_vocab = trunk_cfg.get("vocab_size") or (trunk_cfg.get("text_config") or {}).get("vocab_size")
    t_layers = ((trunk_cfg.get("text_config") or {}).get("num_hidden_layers")
                or trunk_cfg.get("num_hidden_layers"))
    checks = []
    if t_vocab is not None and drafter.get("vocab_size") is not None:
        checks.append({"check": "vocab_size", "drafter": drafter["vocab_size"],
                       "trunk": t_vocab, "ok": drafter["vocab_size"] == t_vocab})
    if t_layers is not None and drafter.get("num_target_layers") is not None:
        checks.append({"check": "num_target_layers == trunk layers",
                       "drafter": drafter["num_target_layers"], "trunk": t_layers,
                       "ok": drafter["num_target_layers"] == t_layers})
    return checks


def scan_trunk_prefixes(root: Path):
    prefixes = {}
    for p in sorted(root.rglob("*.safetensors")):
        try:
            hdr = read_header(p)
        except Exception:
            continue
        for name in hdr:
            if name == "__metadata__":
                continue
            comps = name.split(".")
            for i, c in enumerate(comps):
                if DRAFTER_TENSOR_RE.search(c):
                    key = ".".join(comps[:i + 1])
                    prefixes[key] = prefixes.get(key, 0) + 1
                    break
    return prefixes


def report(result: dict, stream):
    if result["found"]:
        c = result["picked"]
        print(f"drafter: FOUND  {result['dir']}", file=stream)
        print(f"  signals          : {', '.join(c['signals'])}", file=stream)
        print(f"  architectures    : {c['architectures']}  model_type: {c['model_type']!r}"
              f"  dtype: {c['dtype']}", file=stream)
        print(f"  num_target_layers: {c['num_target_layers']}  vocab: {c['vocab_size']}",
              file=stream)
        print(f"  tokenizer in dir : {'yes' if result.get('tokenizer_present') else 'no'}"
              "  (quantize_glimmer15_extras.sh stages one from the trunk/base repo)",
              file=stream)
        for chk in result.get("crosscheck", []):
            status = "PASS" if chk["ok"] else "FAIL"
            print(f"  crosscheck {status}: {chk['check']}"
                  f" (drafter {chk['drafter']} vs trunk {chk['trunk']})", file=stream)
        print(f"next: hipfire-quantize --input <staged dir> --output <trunk-stem>-dflash.mq4"
              " --format mq4", file=stream)
    else:
        if result.get("reason"):
            print(f"drafter: NOT USABLE — {result['reason']}", file=stream)
            for c in result["candidates"]:
                print(f"    {c['dir']}  dtype={c['dtype']}"
                      f" quant_cfg={c['has_quant_config']} quant_path={c['quant_path']}",
                      file=stream)
        else:
            print("drafter: NOT FOUND — no config.json in the snapshot matches the DFlash"
                  " drafter signature", file=stream)
        if result.get("in_trunk_prefixes"):
            print("drafter-head-style tensor prefixes found in the trunk weights:",
                  file=stream)
            for k, v in sorted(result["in_trunk_prefixes"].items()):
                print(f"    {k}  ({v} tensors)", file=stream)
            print("next: check `hipfire-quantize --help` for a heads/drafter extraction"
                  " flag instead", file=stream)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("snapshot", type=Path, help="HF snapshot dir to search")
    ap.add_argument("--trunk-config", type=Path, default=None,
                    help="trunk config.json for vocab/layer-count cross-checks")
    ap.add_argument("--json", action="store_true",
                    help="machine JSON on stdout; human summary goes to stderr")
    args = ap.parse_args()

    root = args.snapshot
    if not root.is_dir():
        print(f"error: not a directory: {root}", file=sys.stderr)
        return E_ERROR

    trunk_cfg = None
    if args.trunk_config:
        try:
            trunk_cfg = json.loads(args.trunk_config.read_text())
        except Exception as e:
            print(f"warning: cannot read trunk config {args.trunk_config}: {e}",
                  file=sys.stderr)

    candidates = []
    for cp in sorted(root.rglob("config.json")):
        d = cp.parent
        try:
            cfg = json.loads(cp.read_text())
        except Exception:
            continue
        info = inspect_config(cfg, d)
        info["dir"] = str(d)
        info["safetensors"] = len(list(d.glob("*.safetensors")))
        if info["hit"] and info["safetensors"] > 0:
            candidates.append(info)

    result = {"found": False, "dir": None, "candidates": candidates,
              "in_trunk_prefixes": {}, "crosscheck": [], "snapshot": str(root)}

    rc = E_MISSING
    if candidates:
        bf16 = [c for c in candidates if c["bf16"]]
        if bf16:
            bf16.sort(key=lambda c: (0 if BF16_PATH_RE.search(Path(c["dir"]).name) else 1,
                                     len(Path(c["dir"]).parts), c["dir"]))
            pick = bf16[0]
            result.update(found=True, dir=pick["dir"], picked=pick,
                          model_type=pick["model_type"],
                          architectures=pick["architectures"], dtype=pick["dtype"],
                          num_target_layers=pick["num_target_layers"],
                          vocab_size=pick["vocab_size"], signals=pick["signals"],
                          tokenizer_present=(Path(pick["dir"]) / "tokenizer.json").is_file())
            if trunk_cfg:
                result["crosscheck"] = crosscheck(pick, trunk_cfg)
                if result["crosscheck"] and not all(c["ok"] for c in result["crosscheck"]):
                    rc = E_CROSSCHECK
                else:
                    rc = E_OK
            else:
                rc = E_OK
        else:
            result["reason"] = ("drafter configs found, but only quantized copies "
                                "(INT4/NVFP4) are present — the BF16 drafter is required")
            rc = E_AMBIGUOUS
    else:
        result["in_trunk_prefixes"] = scan_trunk_prefixes(root)
        rc = E_MISSING

    report(result, sys.stderr if args.json else sys.stdout)
    if args.json:
        print(json.dumps(result, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())

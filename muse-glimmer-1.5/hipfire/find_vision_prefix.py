#!/usr/bin/env python3
"""Suggest the --include-prefix for `hipfire-quantize --vision-only` on a HF snapshot.

Reads only safetensors *headers* (8-byte little-endian length + JSON) - no tensor
bytes are touched, so it is fast and safe even on a partially downloaded snapshot.

Reports (v0.3):
  * verdict: integrated | multi_prefix | separate_artifact | absent
  * a leak-aware suggested --include-prefix (full coverage of all vision-like
    tensors, zero non-vision tensors under it) + a params estimate,
  * tensors that look like an embedded drafter (draft / dflash / medusa / ...),
  * whether config.json carries `vision_config` and preprocessor_config.json exists,
  * encoder-like subdirectories (tower shipped as a separate artifact ->
    run assemble_vision_snapshot.py next).

Usage:
  python3 find_vision_prefix.py /path/to/snapshot                  # human-readable
  python3 find_vision_prefix.py /path/to/snapshot --print-prefix   # just the prefix
  python3 find_vision_prefix.py /path/to/snapshot --json           # machine-readable

Stdlib only. Exit codes: 0 = integrated (clean prefix), 3 = no clean prefix /
separate artifact / nothing vision-like, 2 = usage error.
"""

import argparse
import json
import re
import struct
import sys
from collections import Counter
from pathlib import Path

VISION_RE = re.compile(
    r"(visual|vision|percep|mmproj|mm(?=\.)|image|img|tower|clip|siglip|eva"
    r"|patch_embed|pos_embed|merger)",
    re.I,
)
DRAFT_RE = re.compile(r"(draft|dflash|assistant|eagle|mtp|medusa)", re.I)
ENCODER_DIRNAME_RE = re.compile(r"(vision|visual|perception|vit|encoder|clip)", re.I)
ENCODER_MODELTYPE_RE = re.compile(r"(vit|vision|visual|clip|perception|eva|siglip|deit)", re.I)
MAIN_MODEL_RE = re.compile(r"(glimmer|muse|llm|causal|assistant|qwen)", re.I)
MAX_DEPTH = 6

E_OK, E_ERROR, E_NONE = 0, 2, 3


def _under(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
        return True
    except ValueError:
        return False


def safetensors_header(path: Path) -> dict:
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n < 2 or n > 100_000_000:
            raise ValueError("implausible header length")
        blob = f.read(n)
        if len(blob) != n:
            raise ValueError("truncated header")
        return json.loads(blob)


def tensor_census(root: Path):
    """Return (names, shapes). Shapes come from shard headers where available.

    Nested subdirectories that carry their own config.json count as separate
    artifacts (a colocated drafter / perception-encoder release), not as part
    of this checkpoint — they are excluded from the census here and reported
    via encoder_dirs / verify_drafter.py instead.
    """
    shards = sorted(root.rglob("*.safetensors"))
    nested = [d for d in root.rglob("*")
              if d.is_dir() and d != root and (d / "config.json").is_file()]

    def excluded(p):
        return any(_under(p, d) for d in nested)

    shards = [s for s in shards if not excluded(s)]
    if not shards:
        sys.exit(f"error: no .safetensors files under {root}")
    names, shapes = [], {}
    for shard in shards:
        try:
            hdr = safetensors_header(shard)
        except Exception as exc:  # truncated / foreign file: skip, keep going
            print(f"warning: skipping {shard.name}: {exc}", file=sys.stderr)
            continue
        for k, meta in hdr.items():
            if k == "__metadata__" or not isinstance(meta, dict):
                continue
            names.append(k)
            shapes[k] = meta.get("shape")
    if not names:
        sys.exit(f"error: no tensor names found under {root}")
    return names, shapes


def common_dotted_prefix(names):
    """Longest common `a.b.` prefix of every name (always ends with a dot)."""
    parts = [n.split(".") for n in names]
    prefix = []
    for group in zip(*parts):
        if len(set(group)) == 1:
            prefix.append(group[0])
        else:
            break
    if not prefix:
        prefix = [parts[0][0]]
    return ".".join(prefix) + "."


def choose_prefix(vision_hits, other_names):
    """Full-coverage, zero-leak dotted prefix; prefers the shortest that is clean.
    Returns (prefix|None, leaks_of_fallback, ranked_candidates)."""
    cands = {common_dotted_prefix(vision_hits)}
    for n in vision_hits:
        comps = n.split(".")
        for d in range(1, min(len(comps), MAX_DEPTH) + 1):
            cands.add(".".join(comps[:d]) + ".")

    def leaks(c):
        return sum(1 for n in other_names if n.startswith(c))

    full = [c for c in cands if all(n.startswith(c) for n in vision_hits)]
    if not full:
        return None, 0, []
    full.sort(key=lambda c: (leaks(c), len(c)))
    best = full[0]
    ranked = sorted(full, key=lambda c: (leaks(c), len(c)))[:8]
    if leaks(best) == 0:
        return best, 0, ranked
    return best, leaks(best), ranked


def find_encoder_dirs(root: Path):
    out = []
    cfg_paths = list(root.glob("*/config.json")) + list(root.glob("*/*/config.json"))
    for cp in sorted(cfg_paths):
        d = cp.parent
        try:
            cfg = json.loads(cp.read_text())
        except Exception:
            continue
        mt = str(cfg.get("model_type", "")).lower()
        looks_enc = ((bool(ENCODER_MODELTYPE_RE.search(mt)) and not MAIN_MODEL_RE.search(mt))
                     or (bool(ENCODER_DIRNAME_RE.search(d.name.lower()))
                         and not MAIN_MODEL_RE.search(d.name.lower())))
        if looks_enc:
            out.append({"dir": str(d), "model_type": cfg.get("model_type"),
                        "safetensors": len(list(d.rglob("*.safetensors")))})
    return out


def fmt_params(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    return str(n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", help="HF snapshot dir (config.json + *.safetensors)")
    ap.add_argument("--print-prefix", action="store_true",
                    help="print only the suggested --include-prefix value")
    ap.add_argument("--json", action="store_true", help="machine-readable report")
    ap.add_argument("--verbose", action="store_true", help="list every vision-like tensor")
    args = ap.parse_args()

    root = Path(args.root)
    names, shapes = tensor_census(root)

    vision_hits = [n for n in names if VISION_RE.search(n)]
    other_names = [n for n in names if n not in set(vision_hits)]
    draft_hits = [n for n in names if DRAFT_RE.search(n)]
    encoders = find_encoder_dirs(root)

    prefix, leaks, ranked = (None, 0, [])
    if vision_hits:
        prefix, leaks, ranked = choose_prefix(vision_hits, other_names)

    def params_of(ns):
        total = 0
        for n in ns:
            s = shapes.get(n)
            if s:
                p = 1
                for d in s:
                    p *= d
                total += p
        return total

    if vision_hits and prefix and leaks == 0:
        verdict = "integrated"
    elif vision_hits:
        verdict = "multi_prefix"
    elif encoders:
        verdict = "separate_artifact"
    else:
        verdict = "absent"

    cfg = {}
    cfg_path = root / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text())
        except Exception as exc:
            print(f"warning: config.json unreadable: {exc}", file=sys.stderr)

    if args.print_prefix:
        if verdict == "integrated":
            print(prefix)
            return
        print(f"error: no clean --include-prefix derivable (verdict={verdict}); "
              "run this tool without --print-prefix for the full report", file=sys.stderr)
        sys.exit(E_NONE)

    if args.json:
        print(json.dumps({
            "root": str(root),
            "verdict": verdict,
            "model_type": cfg.get("model_type"),
            "config_has_vision_config": "vision_config" in cfg,
            "has_preprocessor_config": (root / "preprocessor_config.json").exists(),
            "n_tensors": len(names),
            "suggested_include_prefix": prefix,
            "prefix_leaks": leaks,
            "prefix_candidates": ranked,
            "vision_params_estimate": params_of(vision_hits),
            "n_vision_like": len(vision_hits),
            "n_draft_like": len(draft_hits),
            "draft_like_samples": draft_hits[:8],
            "encoder_dirs": encoders,
            "top_prefixes": Counter("." .join(n.split(".")[:2]) for n in names).most_common(15),
        }, indent=2))
        sys.exit(E_OK if verdict == "integrated" else E_NONE)

    print(f"root                     : {root}")
    print(f"model_type               : {cfg.get('model_type', '(config.json missing)')}")
    print(f"config has vision_config : {'vision_config' in cfg}")
    print(f"preprocessor_config.json : {(root / 'preprocessor_config.json').exists()}")
    print(f"total tensors            : {len(names)}")
    print("-- top-level prefixes (first two components) --")
    for b, c in Counter(".".join(n.split(".")[:2]) for n in names).most_common(15):
        print(f"  {c:7d}  {b}")
    if vision_hits:
        vparams = params_of(vision_hits)
        print(f"-- vision-like tensors: {len(vision_hits)} "
              f"(~{fmt_params(vparams)} params, ~{vparams * 2 / 2**30:.2f} GiB at bf16) --")
        if args.verbose:
            for n in sorted(vision_hits):
                print(f"    {n}  {shapes.get(n)}")
        else:
            for n in vision_hits[:10]:
                print(f"    {n}")
        if prefix:
            print(f"  suggested --include-prefix : {prefix!r}"
                  + ("" if leaks == 0 else f"  (!! {leaks} non-vision tensors also live under it)"))
            outside = [n for n in vision_hits if not n.startswith(prefix)]
            if outside:
                print(f"  note: {len(outside)} vision-like tensors sit OUTSIDE the suggested "
                      f"prefix, e.g. {outside[:3]} - inspect before trusting it")
            if ranked and (leaks or len(ranked) > 1):
                print("  full-coverage candidates (fewest leaks first):")
                for c in ranked:
                    lk = sum(1 for n in other_names if n.startswith(c))
                    print(f"    leaks={lk:<3} {c}")
        else:
            print("  no full-coverage prefix exists - the vision-like tensors do not "
                  "share a root component")
    else:
        print("-- no vision-like tensors found - the tower may ship separately --")
    if draft_hits:
        print(f"-- drafter-like tensors: {len(draft_hits)} (embedded in the trunk?) --")
        for n in draft_hits[:10]:
            print(f"    {n}")
    if encoders:
        print("-- encoder-like directories (tower ships separately?) --")
        for e in encoders:
            print(f"    {e['dir']}  (model_type={e['model_type']}, {e['safetensors']} safetensors)")

    print(f"verdict: {verdict}")
    if verdict == "integrated":
        print(f"next    : hipfire-quantize --input {root} --include-vision "
              f"--include-prefix {prefix} --output <trunk-stem>-vision.hfq")
    elif verdict == "multi_prefix":
        print("next    : set VISION_PREFIX to a full-coverage zero-leak candidate above, "
              "or inspect the naming first")
    elif verdict == "separate_artifact":
        print("next    : python3 assemble_vision_snapshot.py --snapshot <full snapshot> "
              "--encoder <encoder dir> --out <merged dir>; then quantize from the merged dir")
    else:
        print("next    : the perception encoder ships as a separate release artifact; "
              "point VISION_SRC / --encoder at it")

    sys.exit(E_OK if verdict == "integrated" else E_NONE)


if __name__ == "__main__":
    main()

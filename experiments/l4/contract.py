"""Announced L4 workloads, not a replacement for the official final evaluator."""
from pathlib import Path
import hashlib
import json
import math

SLOT_POINTS = {
    "gdn_prefill": {"64x512": 10, "1x16384": 5},
    "gdn_decode": {"512": 10, "64": 5},
    "gated_rmsnorm": {"1048576": 2, "1024": 2},
    "conv1d_prefill": {"64x512": 2, "1x16384": 1},
    "conv1d_decode": {"512": 2, "64": 1},
}
BENCH_SHAPES = {
    "gdn_prefill": [(64, 512), (1, 16384)],
    "gdn_decode": [512, 64],
    "gated_rmsnorm": [1048576, 1024],
    "conv1d_prefill": [(64, 512), (1, 16384)],
    "conv1d_decode": [512, 64],
}
SCENARIOS = {
    "prefill_b1_t4096": dict(kind="prefill", batch=1, prompt=4096, points=5),
    "prefill_b8_t512": dict(kind="prefill", batch=8, prompt=512, points=5),
    "prefill_b8_t4096": dict(kind="prefill", batch=8, prompt=4096, points=10),
    "decode_b1_ctx4096": dict(kind="decode", batch=1, prompt=4096, steps=32, points=10),
    "decode_b64_ctx1024": dict(kind="decode", batch=64, prompt=1024, steps=32, points=10),
}
DECODE_ROUNDS = 3
PREFILL_ROUNDS = 11
MODEL_ID = "Qwen/Qwen3.5-0.8B"

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def shape_name(s):
    return "x".join(map(str, s)) if isinstance(s, tuple) else str(s)

def source_digest(path):
    path = Path(path)
    h = hashlib.sha256()
    for p in sorted(path.rglob("*")):
        if p.is_file() and p.suffix in {".py", ".cu", ".cuh", ".cpp", ".h", ".hpp"} and not {
            ".git", ".build", "__pycache__"
        }.intersection(p.relative_to(path).parts):
            h.update(str(p.relative_to(path)).encode() + b"\0" + bytes.fromhex(sha(p)))
    return h.hexdigest()

def geomean(rows):
    vals = [float(r["speedup"]) for r in rows]
    return math.exp(sum(map(math.log, vals))/len(vals)) if vals and all(x > 0 and math.isfinite(x) for x in vals) else 0.

def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf8")
    tmp.replace(path)

def verify_handout(handout):
    manifest = json.loads(Path(__file__).with_name("handout_manifest.json").read_text())
    failures = [f for f, digest in manifest.items()
                if not (handout / f).is_file() or sha(handout/f) != digest]
    if failures:
        raise ValueError("Handout missing/different from supplied November sources: " + ", ".join(failures))
    return source_digest(handout/"gdnbench")

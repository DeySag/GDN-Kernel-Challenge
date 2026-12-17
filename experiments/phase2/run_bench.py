"""Run the untouched handout evaluator and preserve provenance and raw reports."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from report import inspect, KERNEL_SHAPES

ROOT = Path(__file__).resolve().parents[2]
V5 = "137cced3943f841d63cfab55d7ea4bf6e59ac5f4"


def capture(args, cwd=ROOT):
    try:
        p = subprocess.run(args, cwd=cwd, text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, check=False)
        return p.returncode, p.stdout.strip()
    except OSError as e:
        return 127, str(e)


def digest_tree(root, suffixes):
    h = hashlib.sha256()
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.suffix in suffixes and not any(
                p in (".build", "__pycache__", ".git") for p in f.relative_to(root).parts):
            h.update(str(f.relative_to(root)).encode() + b"\0")
            h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def tee(args, cwd, path):
    with path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(args, cwd=cwd, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True,
                              bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"}) as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--handout", type=Path, required=True)
    p.add_argument("--submission", type=Path, default=ROOT/"my_submission")
    p.add_argument("--label", required=True)
    p.add_argument("--expect-gpu", choices=("L4", "T4"), required=True)
    p.add_argument("--scope", choices=("all", "kernels", "e2e"), default="all")
    p.add_argument("--slots")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--require-v5", action="store_true")
    p.add_argument("--require-scoring-shapes", action="store_true")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--outdir", type=Path, default=ROOT/"benchmarks"/"phase2")
    a = p.parse_args()
    handout, sub = a.handout.resolve(), a.submission.resolve()
    if not (handout/"evaluate.py").is_file() or not (handout/"gdnbench").is_dir():
        p.error("handout must contain evaluate.py and gdnbench/")
    if not (sub/"solution.py").is_file():
        p.error("submission must contain solution.py")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.label) or not 1 <= a.repeat <= 5:
        p.error("invalid label or repeat (1–5)")
    slots = a.slots.split(",") if a.slots else None
    if slots and (a.scope == "e2e" or any(s not in KERNEL_SHAPES for s in slots)):
        p.error("invalid --slots")
    if a.require_v5:
        if sub != ROOT/"my_submission":
            p.error("--require-v5 requires the repository my_submission")
        rc, status = capture(["git", "diff", "--name-only", V5, "--", "my_submission"])
        rc2, untracked = capture(["git", "ls-files", "--others", "--exclude-standard", "--", "my_submission"])
        if rc or rc2 or status or untracked:
            p.error("V5 submission differs from the frozen commit; inspect git diff/status")
    rc, info = capture([sys.executable, "-c",
        "import torch,json; p=torch.cuda.get_device_properties(0); "
        "print(json.dumps(dict(gpu=p.name, capability=list(torch.cuda.get_device_capability(0)), "
        "vram_bytes=p.total_memory, torch=torch.__version__, cuda=torch.version.cuda)))"])
    if rc:
        p.error("CUDA preflight failed: " + info)
    try:
        gpu = json.loads(info.splitlines()[-1])
    except (ValueError, IndexError):
        p.error("Unexpected CUDA preflight output: " + info)
    if not re.search(r"\b" + a.expect_gpu + r"\b", gpu["gpu"]):
        p.error(f"Expected {a.expect_gpu}, found {gpu['gpu']}")
    rc, nvcc = capture(["nvcc", "--version"])
    if rc:
        p.error("nvcc missing: " + nvcc)
    print("GPU:", gpu)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = a.outdir.resolve()/f"{a.label}_{stamp}"
    run.mkdir(parents=True, exist_ok=False)
    meta = dict(label=a.label, gpu=gpu, nvcc=nvcc,
                nvidia_smi=capture(["nvidia-smi"])[1],
                git_commit=capture(["git", "rev-parse", "HEAD"])[1],
                git_status=capture(["git", "status", "--short"])[1],
                submission=str(sub), submission_sha256=digest_tree(sub, {".py",".cu",".cuh",".cpp",".h",".hpp"}),
                handout=str(handout), evaluator_sha256=hashlib.sha256((handout/"evaluate.py").read_bytes()).hexdigest(),
                gdnbench_sha256=digest_tree(handout/"gdnbench", {".py"}),
                dev_test_sha256=hashlib.sha256((handout/"data"/"dev_test_set.json").read_bytes()).hexdigest()
                    if (handout/"data"/"dev_test_set.json").exists() else None,
                parameters=vars(a), runs=[])
    def save():
        (run/"metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    save()
    bad = False
    for i in range(a.repeat):
        target = run/f"run_{i+1:02}.json"
        cmd = [sys.executable, str(handout/"evaluate.py"), str(sub), "--out", str(target)]
        if a.scope != "all":
            cmd.append("--kernels-only" if a.scope == "kernels" else "--e2e-only")
        if a.quick:
            cmd.append("--quick")
        if a.slots:
            cmd.extend(["--slots", a.slots])
        record = dict(command=cmd, report=target.name)
        meta["runs"].append(record)
        save()
        rc = tee(cmd, handout, target.with_suffix(".log"))
        record["returncode"] = rc
        if rc != 0 or not target.is_file():
            record["failure"] = "evaluator exited unsuccessfully or report missing"
            bad = True
        else:
            try:
                rep = json.loads(target.read_text())
                failures, missing = inspect(rep, a.scope, slots)
                if rep.get("gpu") != gpu["gpu"]:
                    failures.append("report GPU disagrees with preflight")
                record.update(failures=failures, missing_scoring_labels=missing)
                bad |= bool(failures or (a.require_scoring_shapes and missing))
            except (ValueError, TypeError, KeyError) as e:
                record["failure"] = str(e)
                bad = True
        save()
        if bad:
            break
    print("Artifacts:", run)
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()

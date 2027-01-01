"""Dedicated Modal runner for the L4 deployment; no credentials embedded."""
import io
import json
import pathlib
import time
import zipfile
import modal

HERE = pathlib.Path(__file__).resolve().parent
PAYLOAD = HERE / "payload"
ROOT = pathlib.Path("/root/gdn")
RESULTS = pathlib.Path("/results")
MODEL_META = RESULTS / "model_snapshot.json"
MODEL_ID = "Qwen/Qwen3.5-0.8B"
# Match the organizer's supplied GPU and Scoring document, not a guessed version.
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "ninja-build")
    .pip_install("torch==2.14.0", "safetensors", "huggingface_hub", "numpy")
    .env({"HF_HOME": "/models/hf", "MAX_JOBS": "4", "TORCH_CUDA_ARCH_LIST": "8.9",
          "PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(PAYLOAD, remote_path=str(ROOT), ignore=["**/__pycache__", "**/*.pyc", "**/.build", "**/*.so"])
)
weights = modal.Volume.from_name("qwen35-weights", create_if_missing=True)
results = modal.Volume.from_name("gdn-l4-results", create_if_missing=True)
app = modal.App("gdn-l4-v9-final")
V = {"/models": weights, "/results": results}

def command(args, run_dir, name, env=None):
    import subprocess
    import sys
    import os
    log = run_dir / (name + ".log")
    with log.open("w") as f:
        print("+", *args, flush=True)
        f.write(" ".join(map(str,args))+"\n")
        f.flush()
        with subprocess.Popen([str(x) for x in args], cwd=ROOT, env=env or os.environ.copy(),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              bufsize=1) as proc:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                f.write(line)
                f.flush()
            return proc.wait()

def archive(run_dir, stage, code):
    (run_dir/"status.json").write_text(json.dumps({"stage":stage,"returncode":code,"run_id":run_dir.name},indent=2))
    results.commit()
    out=io.BytesIO()
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
        for f in run_dir.rglob("*"):
            if f.is_file() and f.suffix not in (".so",".tmp"):
                z.write(f, f.relative_to(run_dir))
    return out.getvalue()

def new_dir(stage):
    import uuid
    run_dir=RESULTS/(time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())+"_"+stage+"_"+uuid.uuid4().hex[:8])
    run_dir.mkdir(parents=True,exist_ok=False)
    print("Persistent run:",run_dir,flush=True)
    return run_dir

@app.function(image=image, volumes=V, cpu=4, memory=8192, timeout=1800)
def prepare():
    """CPU-only: source checks, actual SM89 native compile, download once."""
    import sys
    import traceback
    from huggingface_hub import snapshot_download
    run_dir=new_dir("prepare")
    code=1
    try:
        py=sys.executable
        for args,name in [
            ([py,"experiments/l4_v8/verify_sources.py","--v7","my_submission"],"sources"),
            ([py,"experiments/l4_v8/test_offline.py"],"offline"),
            ([py,"experiments/l4_v8/offline_compile.py","--arch","sm_89","--new-only","--out",str(run_dir/"compile")],"compile")]:
            if command(args,run_dir,name):
                raise RuntimeError(name+" failed; fix before GPU runs")
        # No GPU is provisioned while fetching checkpoint. Preserve exact revision.
        snapshot=pathlib.Path(snapshot_download(MODEL_ID,allow_patterns=["config.json","*.safetensors","*.safetensors.index.json"]))
        if not (snapshot/"config.json").is_file() or not list(snapshot.glob("*.safetensors")):
            raise RuntimeError("Incomplete checkpoint")
        weights.commit()
        info={"model_id":MODEL_ID,"snapshot":str(snapshot),"revision":snapshot.name,
              "weight_files":sorted(p.name for p in snapshot.glob("*.safetensors"))}
        MODEL_META.write_text(json.dumps(info,indent=2))
        (run_dir/"model_snapshot.json").write_text(json.dumps(info,indent=2))
        print("MODEL_READY",info,flush=True)
        code=0
    except Exception:
        msg=traceback.format_exc()
        print(msg,flush=True)
        (run_dir/"error.log").write_text(msg)
    finally:
        # Compiled native binaries are only a CPU diagnostic, never shipped as submission.
        for f in (run_dir/"compile").rglob("*.so"):
            f.unlink()
    return archive(run_dir,"prepare",code)

@app.function(image=image, gpu="L4", volumes=V, cpu=4, memory=16384, timeout=2400)
def evaluate(stage: str, scope: str="all", slots: str="", quick: bool=False, disable_graph: bool=False):
    import os
    import sys
    import traceback
    import shutil
    run_dir=new_dir(stage)
    code=1
    try:
        if not MODEL_META.is_file():
            raise RuntimeError("Run --stage prepare successfully first")
        meta=json.loads(MODEL_META.read_text())
        path=pathlib.Path(meta["snapshot"])
        if not (path/"config.json").is_file():
            raise RuntimeError("Prepared model unavailable in mounted volume")
        env=os.environ.copy()
        env.update(GDN_MODEL_PATH=str(path), HF_HUB_OFFLINE="1", GDN_V8_DISABLE_GRAPH="1" if disable_graph else "0")
        shutil.copy2(MODEL_META,run_dir/"model_snapshot.json")
        if command(["nvidia-smi"],run_dir,"gpu",env) or command(["nvcc","--version"],run_dir,"nvcc",env):
            raise RuntimeError("GPU/toolkit diagnostic failed")
        if command([sys.executable,"-c","import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_properties(0)); assert torch.cuda.get_device_capability()==(8,9) and 'L4' in torch.cuda.get_device_name().split()"],run_dir,"torch",env):
            raise RuntimeError("L4 runtime diagnostic failed")
        if stage=="audit":
            args=[sys.executable,"-u","experiments/l4_v8/gpu_audit.py","--profile","auto","--scope","kernels","--out",str(run_dir/"report.json")]
        else:
            sub="my_submission_v9" if stage=="v9" else ("my_submission" if stage=="v7" else "my_submission_v8")
            profile={"v7":"v7","v8":"auto","v9":"auto","kernels":"kernels","backbone":"backbone"}[stage]
            args=[sys.executable,"-u","experiments/l4_v8/run_l4.py","--submission",sub,"--profile",profile,"--scope",scope,"--legacy-checks","--out",str(run_dir/"report.json")]
            if slots: args+=["--slots",*slots.split(",")]
            if quick: args+=["--quick"]
        (run_dir/"invocation.json").write_text(json.dumps({"args":args,"disable_graph":disable_graph},indent=2))
        code=command(args,run_dir,"evaluation",env)
    except Exception:
        msg=traceback.format_exc()
        print(msg,flush=True)
        (run_dir/"error.log").write_text(msg)
    return archive(run_dir,stage,code)

@app.local_entrypoint()
def main(stage: str="prepare", scope: str="all", slots: str="", quick: bool=False, disable_graph: bool=False):
    if stage not in ("prepare","audit","v7","v8","v9","kernels","backbone"):
        raise ValueError("Unknown stage")
    if scope not in ("all","kernels","e2e"):
        raise ValueError("Unknown scope")
    if any(x not in ("conv1d_prefill","conv1d_decode","gdn_prefill","gdn_decode","gated_rmsnorm") for x in slots.split(",") if x):
        raise ValueError("Invalid slots (comma separated, no spaces)")
    if stage in ("prepare","audit") and (scope!="all" or slots or quick or disable_graph):
        raise ValueError("These stages have fixed audit/preparation settings")
    data=prepare.remote() if stage=="prepare" else evaluate.remote(stage,scope,slots,quick,disable_graph)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        status=json.loads(z.read("status.json"))
        out=HERE/"results"/status["run_id"]
        out.mkdir(parents=True,exist_ok=False)
        z.extractall(out)
    print("LOCAL REPORT:",out,flush=True)
    if status["returncode"]:
        raise SystemExit(status["returncode"])

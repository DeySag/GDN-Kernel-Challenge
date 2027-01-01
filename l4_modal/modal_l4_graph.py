"""Independent Modal companion for the L4 graph diagnostic."""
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
app = modal.App("gdn-l4-graph-probe")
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

@app.function(image=image,gpu="L4",volumes=V,cpu=4,memory=16384,timeout=1800)
def graph_probe(cases: str, modes: str, no_timing: bool):
    import os
    import sys
    import shutil
    import traceback
    from hashlib import sha256
    run_dir=new_dir("graph_probe")
    code=1
    try:
        if not MODEL_META.is_file():
            raise RuntimeError("Prepared model missing; run the existing prepare stage only if needed")
        meta=json.loads(MODEL_META.read_text())
        path=pathlib.Path(meta["snapshot"])
        if not (path/"config.json").is_file():
            # Portable mount alias; revision must remain the prepared one.
            path=pathlib.Path("/models/hf/hub/models--Qwen--Qwen3.5-0.8B/snapshots")/meta["revision"]
        if not (path/"config.json").is_file():
            raise RuntimeError("Prepared model snapshot is unavailable")
        env=os.environ.copy()
        env.update(GDN_MODEL_PATH=str(path),HF_HUB_OFFLINE="1",GDN_V8_PROFILE="auto",GDN_V8_DISABLE_GRAPH="1")
        shutil.copy2(MODEL_META,run_dir/"model_snapshot.json")
        manifest=json.loads((ROOT/"experiments/l4_v8/VALIDATION.json").read_text())["source_sha256"]
        for name,h in manifest.items():
            if sha256((ROOT/name).read_bytes()).hexdigest()!=h:
                raise RuntimeError("Original V8 source changed: "+name)
        print("Frozen V8 source hashes verified:",len(manifest),flush=True)
        for args,name in [(["nvidia-smi"],"gpu"),(["nvcc","--version"],"nvcc")]:
            if command(args,run_dir,name,env): raise RuntimeError(name+" diagnostic failed")
        args=[sys.executable,"-u","experiments/l4_graph/graph_probe.py","--case",*cases.split(","),
              "--modes",*modes.split(","),"--out",str(run_dir/"report.json")]
        if no_timing: args+=["--no-timing"]
        (run_dir/"invocation.json").write_text(json.dumps({"args":args},indent=2))
        code=command(args,run_dir,"evaluation",env)
    except Exception:
        msg=traceback.format_exc()
        print(msg,flush=True)
        (run_dir/"error.log").write_text(msg)
    return archive(run_dir,"graph_probe",code)

@app.local_entrypoint()
def main(cases: str="b1,b64",
         modes: str="grouped_auto,native_auto,grouped_efficient,expanded_efficient,native_cudnn",
         no_timing: bool=False):
    allowed_cases={"small","b1","b64"}
    allowed_modes={"grouped_auto","native_auto","grouped_efficient","expanded_efficient","native_cudnn","grouped_math"}
    if not set(cases.split(","))<=allowed_cases or not set(modes.split(","))<=allowed_modes:
        raise ValueError("Unknown cases or modes; comma-separated without spaces")
    data=graph_probe.remote(cases,modes,no_timing)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        status=json.loads(z.read("status.json"))
        out=HERE/"results"/status["run_id"]
        out.mkdir(parents=True,exist_ok=False)
        z.extractall(out)
    print("LOCAL REPORT:",out,flush=True)
    if status["returncode"]: raise SystemExit(status["returncode"])

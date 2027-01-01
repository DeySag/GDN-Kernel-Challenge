#!/usr/bin/env python3
"""Create a clean, credential-free CloudPe payload from the local V7 tag."""
import argparse
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from contract import sha, source_digest, verify_handout

ROOT=Path(__file__).resolve().parents[2]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT)
    p.add_argument("--handout", type=Path)
    p.add_argument("--data", type=Path, help="if the original data/ is separate from handout/")
    p.add_argument("--out", type=Path, default=Path.home()/"gdn_l4_payload.tar.gz")
    a=p.parse_args()
    repo=a.repo.resolve()
    handout=(a.handout or repo/"handout").resolve()
    data=(a.data or (handout/"data" if (handout/"data").is_dir() else repo/"data")).resolve()
    out=a.out.expanduser().resolve()
    if out.exists():
        p.error(f"Refusing to overwrite {out}; choose a new --out or move old archive")
    manifest=json.loads(Path(__file__).with_name("handout_manifest.json").read_text())
    missing=[]
    for name,digest in manifest.items():
        f=(data/Path(name).relative_to("data")) if name.startswith("data/") else handout/name
        if not f.is_file() or sha(f)!=digest:
            missing.append(str(f))
    if missing:
        p.error("Original files missing/different: "+", ".join(missing))
    commit=subprocess.check_output(["git","rev-parse","v7.0^{commit}"],cwd=repo,text=True).strip()
    with tempfile.TemporaryDirectory(prefix="gdn_l4_payload_") as tmp:
        dest=Path(tmp)/"GDN-L4"
        dest.mkdir()
        archive=subprocess.check_output(["git","archive","--format=tar",commit,"my_submission"],cwd=repo)
        with tarfile.open(fileobj=io.BytesIO(archive)) as z:
            z.extractall(dest,filter="data")
        if not (dest/"my_submission"/"solution.py").is_file():
            raise RuntimeError("v7.0 tag does not contain tracked my_submission/solution.py")
        for name in manifest:
            f=(data/Path(name).relative_to("data")) if name.startswith("data/") else handout/name
            target=dest/"handout"/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(f,target)
        verify_handout(dest/"handout")
        shutil.copytree(Path(__file__).parent,dest/"experiments"/"l4",ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        (dest/"payload_info.json").write_text(json.dumps(dict(source_ref="v7.0", source_commit=commit,
            submission_sha256=source_digest(dest/"my_submission")),indent=2)+"\n")
        out.parent.mkdir(parents=True,exist_ok=True)
        partial=out.with_suffix(out.suffix+".tmp")
        try:
            with tarfile.open(partial,"w:gz") as z:
                z.add(dest,arcname="GDN-L4")
            partial.replace(out)
        finally:
            partial.unlink(missing_ok=True)
    print("Frozen source:",commit)
    print("Upload to CloudPe:",out)
    print("Size:",out.stat().st_size,"bytes; SHA256:",sha(out))
if __name__=="__main__":
    main()

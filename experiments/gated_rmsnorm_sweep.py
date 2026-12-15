#!/usr/bin/env python3
"""V4 Gated RMSNorm: independent experiment, validation, promotion and rollback driver.
Only this experiment's workspace/results and an explicitly promoted RMSNorm suffix are written.
"""
import argparse
import csv
import hashlib
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / 'my_submission'
SRC = ROOT / 'experiments/gated_rmsnorm'
WORK = ROOT / 'experiments/gated_rmsnorm_workspace'
EXP = WORK / 'submission'
OUT = ROOT / 'benchmarks/gated_rmsnorm'
MANIFEST = OUT / 'manifest.json'
MARK = '# === V4 GATED RMSNORM INTEGRATION ==='
SLOT = 'gated_rmsnorm'
SHAPES = ('16', '4096', '65536', '262144')
SOURCES = {1:'r1_organizer_control.cu',2:'r2_warp_vector.cu',3:'r3_subwarp.cu',4:'r4_cta_row.cu',5:'r5_grid_stride.cu',6:'r6_gate_math.cu'}


def cfg(v,t=128,w=32,p=4,cap=0,math=0):
    return dict(version=v,threads=t,width=w,vec=p,cap=cap,math=math)

R1 = [cfg(1,256,32,2)]
R2 = [cfg(2,t,32,p) for p,ts in [(4,(32,64,128,256)),(2,(64,128,256)),(1,(64,128,256))] for t in ts]
R3 = [cfg(3,t,w,p) for w,p in [(16,4),(16,8),(8,4),(8,8),(4,8)] for t in (128,256)]
R4 = [cfg(4,t,t,1) for t in (64,128)]
R5 = [cfg(5,t,w,p,cap) for t,w,p in [(128,32,4),(128,16,8)] for cap in (160,320,640)]
R6 = [cfg(6,t,w,p,math=m) for t,w,p in [(128,32,4),(128,16,8)] for m in (1,2)]
GROUPS = dict(r1=R1,r2=R2,r3=R3,r4=R4,r5=R5,r6=R6)


def label(c):
    if c['version']==1: return 'r1_organizer_control'
    return f"r{c['version']}_t{c['threads']}_w{c['width']}_v{c['vec']}_cap{c['cap']}_m{c['math']}"


def flags(c):
    if c['version']==1: return []
    if c['version']==4: return [f"-DRMS_THREADS={c['threads']}"]
    return [f'-DRMS_{macro}={c[key]}' for key,macro in [('threads','THREADS'),('width','WIDTH'),('vec','VEC'),('cap','CAP'),('math','MATH')]]


def base_text():
    text=(SUB/'solution.py').read_text().split(MARK,1)[0].rstrip()+'\n'
    for needle in ('-DDECODE_VERSION=6','-DPREFILL_VERSION=4','# === GDN DECODE SPRINT INTEGRATION ==='):
        if needle not in text: raise SystemExit('Expected promoted V3 solution.py; missing '+needle)
    # Never silently replace the three validated kernels.
    return text


def fingerprint(base):
    h=hashlib.sha256(base.encode())
    for p in sorted(SRC.glob('*.cu')):
        h.update(p.name.encode()); h.update(p.read_bytes())
    for p in sorted((SUB/'kernels').rglob('*.cu')):
        if 'gated_rmsnorm' not in p.relative_to(SUB/'kernels').parts:
            h.update(str(p.relative_to(SUB)).encode()); h.update(p.read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def integration(base,config):
    selected=config.get('adaptive',[config]); unique=[]; ids=[]
    for c in selected:
        if c not in unique: unique.append(c)
        ids.append(unique.index(c))
    # Broad workload classes, not equality checks against official test sizes.
    dispatch='0 if N <= 64 else (1 if N <= 8192 else (2 if N <= 131072 else 3))' if 'adaptive' in config else '0'
    wrapper=f'''
{MARK}
# FP32 intermediate arithmetic, BF16 input/output. Organiser control credited in its source.
import ctypes as _rms_ctypes
from pathlib import Path as _RMSPath
from gdnbench.cuda import load_cuda as _rms_load, ptr as _rms_ptr, stream as _rms_stream
_rms_dir = _RMSPath(__file__).resolve().parent / 'kernels' / 'gated_rmsnorm'
_rms_libraries = []
_rms_functions = []
for _rms_src, _rms_flags in zip({[SOURCES[c['version']] for c in unique]!r}, {[flags(c) for c in unique]!r}):
    _rms_lib = _rms_load([str(_rms_dir / _rms_src)], name='v4_rmsnorm', extra_flags=_rms_flags)
    _rms_libraries.append(_rms_lib)
    _rms_fn = _rms_lib.gated_rmsnorm_launch
    _rms_fn.argtypes = [_rms_ctypes.c_void_p]*4 + [_rms_ctypes.c_int, _rms_ctypes.c_float, _rms_ctypes.c_void_p]
    _rms_fn.restype = _rms_ctypes.c_int
    _rms_functions.append(_rms_fn)
_rms_dispatch = {ids!r}

def gated_rmsnorm(x, z, weight, eps):
    N = x.shape[0]
    y = torch.empty_like(x)
    if N == 0:
        return y
    if N > 2147483647:
        raise ValueError('Row count exceeds CUDA launcher int range')
    fn = _rms_functions[_rms_dispatch[{dispatch}]]
    err = fn(_rms_ptr(x), _rms_ptr(z), _rms_ptr(weight), _rms_ptr(y), N, eps, _rms_stream())
    if err:
        raise RuntimeError(f'Gated RMSNorm CUDA launch error: {{err}}')
    return y
'''
    return base.rstrip()+'\n\n'+wrapper


def manifest(): return json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}


def save(m):
    OUT.mkdir(parents=True,exist_ok=True)
    tmp=MANIFEST.with_suffix('.tmp'); tmp.write_text(json.dumps(m,indent=2)); tmp.replace(MANIFEST)
    rows=[]
    for key,e in m.items():
        row=dict(experiment=key,mode=e['mode'],passed=e['passed'],speedup=e.get('speedup',0),cases_passed=e.get('cases_passed'),cases_total=e.get('cases_total'),rel_l2_max=e.get('rel_l2_max'),max_rel_max=e.get('max_rel_max'),config=json.dumps(e['config'],sort_keys=True),error=e.get('error',''))
        for s in SHAPES:
            t=e.get('timing',{}).get(s,{})
            row['n'+s+'_us']=t.get('submission_us'); row['n'+s+'_speedup']=t.get('speedup')
        rows.append(row)
    if rows:
        with (OUT/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def prepare():
    if not (ROOT/'handout/evaluate.py').is_file(): raise SystemExit('Missing handout/evaluate.py')
    for f in SOURCES.values():
        if not (SRC/f).is_file(): raise SystemExit('Missing '+f)
    base=base_text(); OUT.mkdir(parents=True,exist_ok=True); WORK.mkdir(parents=True,exist_ok=True)
    shutil.copytree(SUB,EXP,dirs_exist_ok=True,ignore=shutil.ignore_patterns('.build','__pycache__','*.so','score.json'))
    shutil.copytree(SRC,EXP/'kernels/gated_rmsnorm',dirs_exist_ok=True,ignore=shutil.ignore_patterns('.build','__pycache__'))
    return base


def run(cmd,log):
    with log.open('w') as f:
        with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as p:
            for line in p.stdout: print(line,end='',flush=True);f.write(line);f.flush()
            return p.wait()


def execute(key,c,base,mode,force=False):
    m=manifest();fp=fingerprint(base);report=OUT/(key+'.json');log=OUT/(key+'.log')
    old=m.get(key,{})
    # Resume cache concerns developer-side benchmark reports only; never cached kernel outputs.
    if not force and old.get('passed') and old.get('fingerprint')==fp and old.get('config')==c and report.is_file():
        print(f"{key}: existing report {old['speedup']:.4f}x (use --force to rerun)");return old
    (EXP/'solution.py').write_text(integration(base,c));report.unlink(missing_ok=True)
    cmd=[sys.executable,'-u',str(ROOT/'handout/evaluate.py'),str(EXP),'--slots',SLOT,'--kernels-only','--out',str(report)]
    if mode=='quick':cmd.append('--quick')
    print(f'\n=== {key} ({mode}) {c} ===',flush=True)
    rc=run(cmd,log);e=dict(config=c,mode=mode,passed=False,speedup=0.0,returncode=rc,fingerprint=fp)
    try:
        if rc: raise RuntimeError(f'evaluator exited {rc}; inspect {log.name}')
        r=json.loads(report.read_text())['kernels'][SLOT];cases=r['correctness']
        e.update(passed=bool(r['passed']),speedup=float(r['speedup']),cases_passed=sum(bool(i['ok']) for i in cases),cases_total=len(cases),timing={str(t['shape']):dict(submission_us=t['submission_ms']*1000,baseline_us=t['baseline_ms']*1000,speedup=t['speedup']) for t in r['timing']})
        for field in ('rel_l2','max_rel'):
            vals=[t[field] for x in cases for t in x.get('metrics',[]) if isinstance(t.get(field),(float,int))]
            if vals:e[field+'_max']=max(vals)
        if r.get('timing_error'):e['error']=r['timing_error']
        if not all(s in e['timing'] for s in SHAPES): e['passed']=False
    except Exception as exc:e.update(passed=False,error=str(exc),speedup=0.0)
    m[key]=e;save(m);print(f"{key}: {'PASS' if e['passed'] else 'FAIL'} | {e['speedup']:.4f}x",flush=True);return e


def ranked(mode,static=False,include_repeats=False):
    fp=fingerprint(base_text())
    return sorted([(k,e) for k,e in manifest().items() if e.get('passed') and e['mode']==mode and e.get('fingerprint')==fp and (not static or 'adaptive' not in e['config']) and (include_repeats or '_repeat' not in k) and all(s in e.get('timing',{}) for s in SHAPES)],key=lambda a:a[1]['speedup'],reverse=True)


def leaderboard(mode):
    print(f'\n=== {mode.upper()} LEADERBOARD ===')
    for k,e in ranked(mode,include_repeats=True):
        t=' / '.join(f"{e['timing'][s]['submission_us']:.2f}" for s in SHAPES)
        print(f"{k:50s} {e['speedup']:.4f}x | N16/4096/65536/262144: {t} us")
    print('Saved:',OUT/'summary.csv')


def best_shape(candidates,s):return min(candidates,key=lambda a:a[1]['timing'][s]['submission_us'])


def choose(name):
    cand=ranked('full')
    if name:cand=[(k,e) for k,e in cand if k==name]
    if not cand:raise SystemExit('No matching passing full-mode candidate')
    return cand[0]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['smoke','controls',*GROUPS,'all','full','adaptive','repeat','promote','audit','e2e','rollback','status','ptxas'])
    ap.add_argument('--force',action='store_true');ap.add_argument('--name');ap.add_argument('--repeats',type=int,default=2)
    a=ap.parse_args()
    if a.stage=='status':leaderboard('quick');leaderboard('full');return
    if a.stage=='rollback':
        p=WORK/'solution_before_v4.py'
        if MARK not in (SUB/'solution.py').read_text():raise SystemExit('No V4 suffix to roll back')
        if not p.is_file():raise SystemExit('Missing V3 backup; restore from local V3 tag')
        (SUB/'solution.py').write_text(p.read_text());print('Restored V3 solution.py. Unused V4 sources/reports retained.');return
    if a.stage=='e2e':
        if MARK not in (SUB/'solution.py').read_text():raise SystemExit('Promote first')
        report=ROOT/'benchmarks/v4_combined_final.json';report.unlink(missing_ok=True)
        rc=run([sys.executable,'-u',str(ROOT/'handout/evaluate.py'),str(SUB),'--slots','conv1d_decode,conv1d_prefill,gdn_decode,gated_rmsnorm','--out',str(report)],OUT/'combined_final.log')
        if rc or not report.exists():raise SystemExit('Combined evaluator failed')
        r=json.loads(report.read_text());expected={'conv1d_decode','conv1d_prefill','gdn_decode','gated_rmsnorm'}
        if not expected<=set(r['kernels']) or not all(r['kernels'][k]['passed'] for k in expected) or not r['e2e']['correctness']['passed']:raise SystemExit('Combined regression FAILED; do not commit. Roll back or promote another candidate.')
        print('V4 combined regression PASS:',report);return
    base=prepare()
    if a.stage in ('smoke','controls'):
        e=execute(label(R1[0]),R1[0],base,'quick',a.force)
        if not e['passed']:raise SystemExit('Organiser control failed; inspect log before continuing')
        if a.stage=='controls':execute(label(R1[0])+'_full',R1[0],base,'full',a.force)
        if a.stage=='smoke':
            c=cfg(2,128,32,4);e=execute(label(c),c,base,'quick',a.force)
            if not e['passed']:raise SystemExit('Packed CUDA smoke failed; inspect log')
        leaderboard('quick');return
    if a.stage in GROUPS or a.stage=='all':
        groups=list(GROUPS.values()) if a.stage=='all' else [GROUPS[a.stage]]
        for group in groups:
            for c in group:
                e=execute(label(c),c,base,'quick',a.force)
                if c['version']==1 and not e['passed']:raise SystemExit('Control failed; inspect log')
        leaderboard('quick');return
    if a.stage=='full':
        cand=ranked('quick',static=True)
        if not cand:raise SystemExit('Run quick sweep first')
        finalists=dict(cand[:3]+[best_shape(cand,s) for s in SHAPES])
        for k,e in cand:
            if e['config']['version']==1:finalists[k]=e
        for k,e in finalists.items():execute(k+'_full',e['config'],base,'full',a.force)
        leaderboard('full');return
    if a.stage=='adaptive':
        cand=ranked('full',static=True)
        if not cand:raise SystemExit('Run full first')
        selected=[best_shape(cand,s)[1]['config'] for s in SHAPES]
        if all(c==selected[0] for c in selected):print('One configuration wins all measured shapes; adaptive dispatch unnecessary.')
        else:execute('r7_adaptive_full',{'adaptive':selected},base,'full',a.force)
        leaderboard('full');return
    k,e=choose(a.name)
    if a.stage=='repeat':
        if a.repeats<1:raise SystemExit('--repeats must be positive')
        es=[execute(f'{k}_repeat{i+1}',e['config'],base,'full',True) for i in range(a.repeats)]
        if not all(x['passed'] for x in es):raise SystemExit('Repeat failed; do not promote')
        print('Median repeat speedup:',statistics.median(x['speedup'] for x in es));return
    if a.stage=='audit':
        (EXP/'solution.py').write_text(integration(base,e['config']))
        rc=run([sys.executable,'-u',str(ROOT/'experiments/gated_rmsnorm_audit.py'),str(EXP)],OUT/(k+'_audit.log'))
        if rc:raise SystemExit('Audit failed; do not promote')
        (OUT/(k+'_audit.json')).write_text(json.dumps({'passed':True,'config':e['config'],'fingerprint':e['fingerprint']}));return
    if a.stage=='ptxas':
        nvcc=shutil.which('nvcc') or '/usr/local/cuda/bin/nvcc'
        for i,c in enumerate(e['config'].get('adaptive',[e['config']])):
            cmd=[nvcc,'-O3','-std=c++17','-arch=sm_75','-Xptxas=-v',*flags(c),'-c',str(SRC/SOURCES[c['version']]),'-o',str(WORK/f'ptxas_{i}.o')]
            if run(cmd,OUT/f'{k}_ptxas_{i}.log'):raise SystemExit('ptxas compile failed')
        return
    if a.stage=='promote':
        repeats=[r for name,r in manifest().items() if name.startswith(k+'_repeat') and r.get('fingerprint')==e['fingerprint'] and r['config']==e['config']]
        if not repeats or not all(r['passed'] for r in repeats):raise SystemExit('Passing repeat(s) required before promotion')
        audit=OUT/(k+'_audit.json')
        if not audit.exists() or json.loads(audit.read_text())!={'passed':True,'config':e['config'],'fingerprint':e['fingerprint']}:raise SystemExit('Run a passing audit on this candidate before promoting')
        (WORK/'solution_before_v4.py').write_text(base)
        dest=SUB/'kernels/gated_rmsnorm';dest.mkdir(parents=True,exist_ok=True)
        for f in {SOURCES[c['version']] for c in e['config'].get('adaptive',[e['config']])}:shutil.copy2(SRC/f,dest/f)
        tmp=SUB/'solution.py.v4tmp';tmp.write_text(integration(base,e['config']));tmp.replace(SUB/'solution.py')
        (OUT/'promoted.json').write_text(json.dumps({'name':k,**e,'repeat_median':statistics.median(r['speedup'] for r in repeats)},indent=2));print('Promoted',k)

if __name__=='__main__':main()

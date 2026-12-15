#!/usr/bin/env python3
"""V5 native CUDA experiment driver. Official evaluator unchanged; explicit promotion only."""
import argparse, csv, hashlib, json, shutil, statistics, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SUB=ROOT/'my_submission'; SRC=ROOT/'experiments/gdn_prefill_cuda_r6'
WORK=ROOT/'experiments/gdn_prefill_cuda_r6_workspace'; EXP=WORK/'submission'
OUT=ROOT/'benchmarks/gdn_prefill_cuda_r6'; MANIFEST=OUT/'manifest.json'
MARK='# === V5 GDN PREFILL INTEGRATION ==='; SLOT='gdn_prefill'
SHAPES=('1x4096','4x2048','1x16384')
SOURCES=('__init__.py','fp32_control.py','c1_prepare.cu','c2_fused_factors.cu','c3_split_recurrence.cu','c4_triangular.cu','c6_warp_mma.cu','c8_fused_rhs.cu','c9_fused_recurrence.cu','c11_reuse_recurrence.cu','c13_fused_factors_solve.cu','c15_lowreg_factors.cu','c16_vector_recurrence.cu')

def cfg(name,chunk=64,recur='native',factors='native',warps=4,solve='joint',rows=4):
    return dict(name=name,chunk=chunk,recur=recur,factors=factors,warps=warps,solve=solve,rows=rows)
C1=[cfg('c1_prep_c64',recur='torch',factors='torch',solve='split')]
C2=[cfg('c2_split_c32_w2',32,factors='torch',warps=2),cfg('c2_split_c64_w4',64,factors='torch',warps=4)]
C3=[cfg(f'c3_native_c{c}_w{w}',c,warps=w) for c,w in [(32,2),(64,4),(32,4),(64,8)]]
def solve_cfg(chunk,warps,mode,threads,rows=4):
    c=cfg(f'c4_c{chunk}_w{warps}_{mode}_t{threads}_r{rows}',chunk,warps=warps,solve=mode,rows=rows)
    c['solve_threads']=threads
    return c
C4=[solve_cfg(32,2,m,t) for m,t in [('register',64),('register',128),('shared',64),('shared',128),('left',64),('left',128)]]
C5=[solve_cfg(c,w,'register',t,r) for c,w,t,r in [(16,2,64,4),(16,4,64,4),(16,2,128,4),(32,4,64,4),(32,8,64,4),(64,4,64,4),(32,2,64,8)]]
for c in C5: c['name']=c['name'].replace('c4_', 'c5_', 1)
CONTROL=[dict(C4[1],name='c4_control_c32_w2_register_t128')]
def new_cfg(name,c=32,w=2,t=128,rhs=False,fused=False):
    x=solve_cfg(c,w,'register',t,4)
    x.update(name=name,fuse_rhs=rhs,fuse_recurrence=fused)
    return x
C8=[new_cfg('c8_rhs_c32_t128',rhs=True),new_cfg('c8_rhs_c32_t64',t=64,rhs=True),new_cfg('c8_rhs_c16_w4_t64',c=16,w=4,t=64,rhs=True)]
C9=[new_cfg('c9_fused_c32_w2',fused=True),new_cfg('c9_fused_c32_w4',w=4,fused=True),new_cfg('c9_fused_c64_w4',c=64,w=4,fused=True)]
C10=[new_cfg('c10_both_c32_w2',rhs=True,fused=True),new_cfg('c10_both_c32_w4',w=4,rhs=True,fused=True)]
CONTROL=[dict(C10[0],name='c10_control_c32_w2'),dict(C10[1],name='c10_control_c32_w4')]
def cnew(name,c=32,w=2,**kw):
    return dict(new_cfg(name,c=c,w=w,rhs=True,fused=True),**kw)
C11=[cnew(f'c11_pair_c32_w{w}',w=w,reuse_mode=0) for w in (2,4,8)]
C12=[cnew(f'c12_parallel_c32_w{w}',w=w,reuse_mode=1) for w in (4,8)]
C13=[cnew(f'c13_factors_c32_t{t}',factor_threads=t) for t in (128,256)]
C14=[cnew('c14_both_c32_pair_w2_t128',reuse_mode=0,factor_threads=128),cnew('c14_both_c32_parallel_w4_t256',w=4,reuse_mode=1,factor_threads=256)]
CONTROL=[dict(C11[1],name='c11_control_c32_w4'),dict(C11[0],name='c11_control_c32_w2')]
C15=[cnew(f'c15_{label}_c32_t{t}',w=4,reuse_mode=0,factor_threads=t,factor_mode=mode) for label,mode,t in [('volatile',0,128),('left',1,128),('left',1,256)]]
C16=[cnew(f'c16_vector_c{c}_w{w}',c=c,w=w,reuse_mode=0,vector_state=True) for c,w in [(32,2),(32,4),(16,4)]]
C17=[dict(C15[0],name='c17_volatile_vector_c32_w4',vector_state=True),dict(C15[1],name='c17_left_vector_c32_w4',vector_state=True)]
GROUPS=dict(control=CONTROL,c15=C15,c16=C16,c17=C17)

def label(c): return c['name']

def base_text():
    p=SUB/'solution.py'
    if not p.exists():raise SystemExit('Missing production my_submission/solution.py: restore v4_final.zip first')
    base=p.read_text().split(MARK,1)[0].rstrip()+'\n'
    for token in ('-DDECODE_VERSION=6','-DPREFILL_VERSION=4','# === GDN DECODE SPRINT INTEGRATION ===','# === V4 GATED RMSNORM INTEGRATION ==='):
        if token not in base:raise SystemExit('Expected promoted V4, missing '+token)
    return base

def fingerprint(base):
    h=hashlib.sha256(base.encode())
    for p in sorted(SRC.iterdir()):
        if not p.is_file() or p.suffix not in {'.py','.cu'}:continue
        h.update(p.name.encode());h.update(p.read_bytes())
    for p in sorted((SUB/'kernels').rglob('*')):
        if p.is_file() and p.suffix in {'.py','.cu','.cuh','.h'} and not {'gdn_prefill','gdn_prefill_cuda','gdn_prefill_cuda_r2','gdn_prefill_cuda_r3','gdn_prefill_cuda_r4','gdn_prefill_cuda_r5','gdn_prefill_cuda_r6'}.intersection(p.relative_to(SUB/'kernels').parts):
            h.update(str(p.relative_to(SUB)).encode());h.update(p.read_bytes())
    h.update(Path(__file__).read_bytes());return h.hexdigest()

def integration(base,config):
    return base.rstrip()+f"""

{MARK}
# Extended WY chunkwise recurrence; see Yang et al., ICLR 2025 and challenge reference.
from kernels.gdn_prefill_cuda_r6 import prefill as _v5_prefill
_v5_config = {config!r}

def gdn_prefill(qkv, a, b, A_log, dt_bias):
    return _v5_prefill(qkv,a,b,A_log,dt_bias,_v5_config)
"""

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
    for f in SOURCES:
        if not (SRC/f).is_file(): raise SystemExit('Missing '+f)
    base=base_text(); OUT.mkdir(parents=True,exist_ok=True); WORK.mkdir(parents=True,exist_ok=True)
    shutil.copytree(SUB,EXP,dirs_exist_ok=True,ignore=shutil.ignore_patterns('.build','__pycache__','*.so','score.json'))
    shutil.copytree(SRC,EXP/'kernels/gdn_prefill_cuda_r6',dirs_exist_ok=True,ignore=shutil.ignore_patterns('.build','__pycache__'))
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
        print(f"{k:50s} {e['speedup']:.4f}x | B1T4096/B4T2048/B1T16384: {t} us")
    print('Saved:',OUT/'summary.csv')


def best_shape(candidates,s):return min(candidates,key=lambda a:a[1]['timing'][s]['submission_us'])


def choose(name):
    cand=ranked('full')
    if name:cand=[(k,e) for k,e in cand if k==name]
    if not cand:raise SystemExit('No matching passing full-mode candidate')
    return cand[0]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['smoke',*GROUPS,'all','full','repeat','audit','promote','e2e','rollback','status','profile'])
    ap.add_argument('--force',action='store_true');ap.add_argument('--name');ap.add_argument('--repeats',type=int,default=2)
    a=ap.parse_args()
    if a.stage=='status':leaderboard('quick');leaderboard('full');return
    if a.stage=='rollback':
        p=WORK/'solution_before_v5.py'
        if not p.is_file():raise SystemExit('Missing backup; restore v4_final.zip')
        (SUB/'solution.py').write_text(p.read_text());print('V4 restored');return
    if a.stage=='e2e':
        if MARK not in (SUB/'solution.py').read_text():raise SystemExit('Promote first')
        OUT.mkdir(parents=True,exist_ok=True)
        report=ROOT/'benchmarks/v5_combined_final.json';report.unlink(missing_ok=True)
        rc=run([sys.executable,'-u',str(ROOT/'handout/evaluate.py'),str(SUB),'--out',str(report)],OUT/'combined_final.log')
        if rc or not report.exists():raise SystemExit('Combined evaluator failed')
        r=json.loads(report.read_text());expected={'conv1d_decode','conv1d_prefill','gdn_decode','gdn_prefill','gated_rmsnorm'}
        if not expected<=set(r['kernels']) or not all(r['kernels'][k]['passed'] for k in expected) or not r['e2e']['correctness']['passed']:raise SystemExit('Combined regression FAILED: restore V4 or try another finalist')
        print('V5 combined regression PASS:',report);return
    base=prepare()
    if a.stage=='smoke':
        for c in (CONTROL[0],C11[0]):
            e=execute(label(c),c,base,'quick',a.force)
            if not e['passed']:raise SystemExit('Candidate failed: inspect log before continuing')
        leaderboard('quick');return
    if a.stage in GROUPS or a.stage=='all':
        groups=list(GROUPS.values()) if a.stage=='all' else [GROUPS[a.stage]]
        for group in groups:
            for c in group:execute(label(c),c,base,'quick',a.force)
        leaderboard('quick');return
    if a.stage=='full':
        cand=ranked('quick',static=True)
        if not cand:raise SystemExit('Run quick experiments first')
        finalists=dict(cand[:3]+[best_shape(cand,s) for s in SHAPES])
        for k,e in finalists.items():execute(k+'_full',e['config'],base,'full',a.force)
        leaderboard('full');return
    if a.stage=='profile':
        c=next((c for group in GROUPS.values() for c in group if c['name']==a.name),None) if a.name else CONTROL[0]
        if c is None:raise SystemExit('Unknown configuration; use name without _full')
        rc=run([sys.executable,'-u',str(ROOT/'experiments/gdn_prefill_cuda_r6_profile.py'),json.dumps(c)],OUT/(label(c)+'_profile.log'))
        if rc:raise SystemExit('Profile failed')
        return
    k,e=choose(a.name)
    if a.stage=='repeat':
        if a.repeats<1:raise SystemExit('--repeats must be positive')
        es=[execute(f'{k}_repeat{i+1}',e['config'],base,'full',True) for i in range(a.repeats)]
        if not all(x['passed'] for x in es):raise SystemExit('Repeat failed')
        print('Median repeat speedup:',statistics.median(x['speedup'] for x in es));return
    if a.stage=='audit':
        (EXP/'solution.py').write_text(integration(base,e['config']))
        rc=run([sys.executable,'-u',str(ROOT/'experiments/gdn_prefill_cuda_r6_audit.py'),str(EXP)],OUT/(k+'_audit.log'))
        if rc:raise SystemExit('Audit failed')
        (OUT/(k+'_audit.json')).write_text(json.dumps({'passed':True,'config':e['config'],'fingerprint':e['fingerprint']}));return
    if a.stage=='promote':
        repeats=[r for name,r in manifest().items() if name.startswith(k+'_repeat') and r.get('fingerprint')==e['fingerprint'] and r['config']==e['config']]
        if not repeats or not all(r['passed'] for r in repeats):raise SystemExit('Passing repeats required')
        audit=OUT/(k+'_audit.json')
        if not audit.exists() or json.loads(audit.read_text())!={'passed':True,'config':e['config'],'fingerprint':e['fingerprint']}:raise SystemExit('Passing audit required')
        (WORK/'solution_before_v5.py').write_text(base)
        dest=SUB/'kernels/gdn_prefill_cuda_r6';dest.mkdir(parents=True,exist_ok=True)
        if e['speedup'] <= 1:raise SystemExit('Refusing to promote a slower-than-baseline candidate')
        for f in SOURCES:shutil.copy2(SRC/f,dest/f)
        tmp=SUB/'solution.py.v5tmp';tmp.write_text(integration(base,e['config']));tmp.replace(SUB/'solution.py')
        (OUT/'promoted.json').write_text(json.dumps({'name':k,**e,'repeat_median':statistics.median(r['speedup'] for r in repeats)},indent=2));print('Promoted',k)

if __name__=='__main__':main()

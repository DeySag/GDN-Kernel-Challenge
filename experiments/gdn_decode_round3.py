#!/usr/bin/env python3
"""GDN decode experiment driver; does not change handout or process-global CUDA settings.
Run from project root: python -u experiments/gdn_decode_sweep.py smoke
Stages: controls, d11, d12, d13, full, adaptive, repeat, promote, e2e.
Round I sources must already exist. Round I and II results remain untouched.
"""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / 'my_submission'
WORK = ROOT / 'experiments' / 'gdn_decode_workspace_round3'
EXP = WORK / 'submission'
OUT = ROOT / 'benchmarks' / 'gdn_decode_round3'
MANIFEST = OUT / 'manifest.json'
MARK = '# === GDN DECODE SPRINT INTEGRATION ==='
SLOT = 'gdn_decode'
SOURCES = ROOT / 'experiments/gdn_decode'
VARIANTS = {1: 'd1_fused.cu', 2: 'd2_register_tiled.cu', 3: 'd3_algebraic.cu', 4: 'd4_vectorized.cu', 6: 'd6_warp_reduction.cu', 7: 'd7_streaming.cu', 8: 'd8_precompute.cu', 9: 'd9_occupancy.cu', 11: 'd11_parallel_reduce.cu', 12: 'd12_factor_decay.cu', 13: 'd13_reload_state.cu'}
SHAPES = ('1', '32', '256')


def cfg(version, cols=32, rows=4, vec=1, alg=1):
    return dict(version=version, cols=cols, rows=rows, vec=vec, alg=alg)


def label(c):
    return ('d1_control' if c['version'] == 1 else
            f"d{c['version']}_c{c['cols']}_r{c['rows']}_v{c['vec']}_a{c['alg']}" + (f"_p{c['policy']}" if 'policy' in c else "") + (f"_m{c['minblocks']}" if 'minblocks' in c else ""))


D1 = cfg(1)
D2 = cfg(2, 32, 4, alg=0)
# Grid covers a range of CTA counts, thread counts and register footprints.
TILED = [cfg(v, c, r, alg=int(v == 3)) for v in (2, 3)
         for c, r in [(32, 4), (16, 4), (16, 8), (8, 8), (8, 16),
                      (32, 8), (16, 16), (32, 2)]]
VECTOR = [cfg(4, c, r, vec, alg) for c, r, vec in
          [(8, 8, 2), (16, 8, 2), (32, 8, 2), (8, 16, 2),
           (8, 8, 4), (8, 16, 4), (16, 8, 4), (16, 16, 4)]
          for alg in (0, 1)]


# Matched full-mode controls from Round I. Repeat under the current session conditions.
CONTROLS = [cfg(3,16,16,1,1), cfg(4,16,16,4,0), cfg(4,16,8,4,0)]
D6 = [cfg(6,c,r,v,a) for c,r,v in [(4,8,1),(4,8,2),(4,8,4),
       (8,4,1),(8,4,2),(8,8,2),(8,16,2),(8,16,4),(16,8,2),(16,16,1),(16,16,4)]
       for a in (0,1)]
D7 = [dict(cfg(7,c,r,v,a),policy=p) for c,r,v,a in [(16,16,4,0),(16,16,1,1)]
       for p in (1,2,3,4)]
D8 = [cfg(8,c,r,v,a) for c,r,v,a in [(16,16,1,1),(16,16,4,0),(16,8,4,0),(32,4,1,1),(8,16,1,1)]]
D9 = [dict(cfg(9,c,r,v,a),minblocks=m) for c,r,v,a in [(16,16,4,0),(16,16,1,1),
       (32,16,4,0),(16,32,4,0),(8,32,4,0),(8,32,1,1),(32,8,4,0)]
       for m in (1,2,4) if c*r*m<=1024]

D11 = [dict(cfg(11,c,r,v,a),minblocks=m) for c,r,v,a,m in [
    (16,16,1,1,1),(16,16,4,0,1),(32,16,4,0,1),(32,16,4,1,1),
    (16,8,4,0,1),(32,8,4,0,2)]]
D12 = [dict(cfg(12,c,r,v,a),minblocks=1) for c,r,v,a in [
    (16,16,1,1),(16,16,4,0),(32,16,4,0),(32,16,4,1),
    (16,16,4,1),(32,8,4,1)]]
D13 = [dict(cfg(13,c,r,v,a),minblocks=m) for c,r,v,a,m in [
    (16,16,1,1,2),(16,16,4,0,2),(32,16,4,0,1),
    (32,8,4,0,2),(32,4,4,0,4),(32,8,4,1,2)]]
CONTROL_SMALL = dict(cfg(9,16,16,1,1),minblocks=1)
CONTROL_LARGE = dict(cfg(9,32,16,4,0),minblocks=1)
CONTROL_MID = dict(cfg(9,16,16,4,0),minblocks=1)


def get_manifest():
    return json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}


def save_manifest(m):
    tmp = MANIFEST.with_suffix('.tmp')
    tmp.write_text(json.dumps(m, indent=2))
    tmp.replace(MANIFEST)
    rows = []
    for key, e in m.items():
        row = {'experiment': key, 'mode': e['mode'], 'passed': e['passed'],
               'speedup': e.get('speedup', 0), 'cases_passed': e.get('cases_passed'),
               'cases_total': e.get('cases_total'), 'state_rel_l2_max': e.get('state_rel_l2_max'),
               'state_max_rel_max': e.get('state_max_rel_max'), 'output_rel_l2_max': e.get('output_rel_l2_max'),
               'output_max_rel_max': e.get('output_max_rel_max'),
               'config': json.dumps(e['config'], sort_keys=True), 'error': e.get('error', '')}
        for s in SHAPES:
            t = e.get('timing', {}).get(s, {})
            row[f'b{s}_us'] = t.get('submission_us')
            row[f'b{s}_speedup'] = t.get('speedup')
        rows.append(row)
    if rows:
        with (OUT / 'summary.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def fingerprint(base):
    h = hashlib.sha256(base.encode())
    for name in VARIANTS.values():
        h.update(name.encode())
        h.update((SOURCES / name).read_bytes())
    return h.hexdigest()


def flags(c):
    names = dict(version='VERSION', cols='COLS', rows='ROWS', vec='VEC', alg='ALG')
    keys = () if c['version'] == 1 else ('cols', 'rows') if c['version'] in (2, 3) else ('cols', 'rows', 'vec', 'alg')
    result = [f'-DGDN_D_{names[k]}={c[k]}' for k in keys]
    if 'policy' in c: result.append(f"-DGDN_D_POLICY={c['policy']}")
    if 'minblocks' in c: result.append(f"-DGDN_D_MINBLOCKS={c['minblocks']}")
    return result


def integration(base, config):
    """Append overrides after the existing conv-final definitions.
    Backbone.__init__ resolves global slot names at runtime, not at class definition.
    A static candidate has one config; adaptive dispatch has small/medium/large.
    """
    if 'adaptive' in config:
        configs = config['adaptive']
        dispatch = '0 if B <= 4 else (1 if B <= 64 else 2)'
    else:
        configs = [config]
        dispatch = '0'
    # Deduplicate compile/load requests, while retaining the dispatch mapping.
    unique = []
    indices = []
    for c in configs:
        if c not in unique:
            unique.append(c)
        indices.append(unique.index(c))
    all_flags = [flags(c) for c in unique]
    all_sources = [VARIANTS[c['version']] for c in unique]
    prepared = [c['version']==8 for c in unique]
    wrapper = f'''
{MARK}
import ctypes as _gdn_ctypes
from pathlib import Path as _GDNPath
from gdnbench.cuda import load_cuda as _gdn_load, ptr as _gdn_ptr, stream as _gdn_stream
_gdn_dir = _GDNPath(__file__).resolve().parent / "kernels" / "gdn_decode"
_gdn_libs = []
_gdn_launchers = []
_gdn_prepared = {prepared!r}
for _gdn_name, _gdn_flags, _gdn_is_prepared in zip({all_sources!r}, {all_flags!r}, _gdn_prepared):
    _gdn_lib = _gdn_load([str(_gdn_dir / _gdn_name)], name="gdn_decode", extra_flags=_gdn_flags)
    _gdn_libs.append(_gdn_lib)
    _gdn_fn = _gdn_lib.launch_gdn_decode
    _gdn_fn.argtypes = [_gdn_ctypes.c_void_p] * 7 + [_gdn_ctypes.c_int] + [_gdn_ctypes.c_void_p] * (2 if _gdn_is_prepared else 1)
    _gdn_fn.restype = _gdn_ctypes.c_int
    _gdn_launchers.append(_gdn_fn)
_gdn_dispatch = {indices!r}

def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    B = qkv.shape[0]
    o = torch.empty((B, 16, 128), dtype=qkv.dtype, device=qkv.device)
    idx = _gdn_dispatch[{dispatch}]
    fn = _gdn_launchers[idx]
    args = (_gdn_ptr(qkv), _gdn_ptr(a), _gdn_ptr(b), _gdn_ptr(A_log),
            _gdn_ptr(dt_bias), _gdn_ptr(state), _gdn_ptr(o), B)
    if _gdn_prepared[idx]:
        scratch = torch.empty((B, 16, 260), dtype=torch.float32, device=qkv.device)
        err = fn(*args, _gdn_ptr(scratch), _gdn_stream())
    else:
        err = fn(*args, _gdn_stream())
    if err:
        raise RuntimeError(f"GDN decode CUDA launch error: {{err}}")
    return o
'''
    return base.split(MARK, 1)[0].rstrip() + '\n\n' + wrapper


def prepare_workspace():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    for name in VARIANTS.values():
        if not (SOURCES / name).is_file():
            raise SystemExit('Missing experimental source: ' + name)
    if not (ROOT / 'handout/evaluate.py').is_file():
        raise SystemExit('Missing handout/evaluate.py; run inside the project directory')
    base = (SUB / 'solution.py').read_text().split(MARK, 1)[0].rstrip() + '\n'
    # Prevent silently testing a stale dataset with old convolution integration.
    for expected in ('-DDECODE_VERSION=6', '-DPREFILL_VERSION=4', '-DPREFILL_TILE=4'):
        if expected not in base:
            raise SystemExit('Expected the conv-final solution.py; missing ' + expected)
    shutil.copytree(SUB, EXP, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('.build', '__pycache__', 'score.json', '*.so'))
    shutil.copytree(SOURCES, EXP / 'kernels/gdn_decode', dirs_exist_ok=True, ignore=shutil.ignore_patterns('.build', '__pycache__'))
    return base


def execute(key, config, base, mode, force=False):
    manifest = get_manifest()
    report = OUT / f'{key}.json'
    log = OUT / f'{key}.log'
    fp = fingerprint(base)
    if (not force and key in manifest and manifest[key]['passed'] and report.is_file()
            and manifest[key].get('fingerprint') == fp and manifest[key]['config'] == config):
        print(f"{key}: cached {manifest[key]['speedup']:.3f}x", flush=True)
        return manifest[key]
    (EXP / 'solution.py').write_text(integration(base, config))
    report.unlink(missing_ok=True)
    cmd = [sys.executable, '-u', str(ROOT / 'handout/evaluate.py'), str(EXP),
           '--slots', SLOT, '--kernels-only', '--out', str(report)]
    if mode == 'quick': cmd.append('--quick')
    print(f'\n=== {key} ({mode}) {config} ===', flush=True)
    # Stream evaluator output, preserving a full independent log.
    with log.open('w') as f:
        with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
            for line in p.stdout:
                print(line, end='', flush=True); f.write(line); f.flush()
            rc = p.wait()
    e = dict(config=config, mode=mode, passed=False, speedup=0.0, returncode=rc, fingerprint=fp)
    try:
        if rc != 0: raise RuntimeError(f'evaluator exited {rc}; see {log.name}')
        r = json.loads(report.read_text())['kernels'][SLOT]
        cases = r['correctness']
        e.update(passed=bool(r['passed']), speedup=float(r['speedup']),
                 cases_passed=sum(bool(c.get('ok')) for c in cases), cases_total=len(cases),
                 timing={str(t['shape']): dict(submission_us=t['submission_ms']*1000,
                                               baseline_us=t['baseline_ms']*1000,
                                               speedup=t['speedup']) for t in r['timing']})
        for index, name in ((0, 'output'), (1, 'state')):
            metrics = [m for c in cases for m in c.get('metrics', []) if m.get('index') == index]
            for field in ('rel_l2', 'max_rel'):
                values = [m[field] for m in metrics if isinstance(m.get(field), (float, int))]
                if values: e[f'{name}_{field}_max'] = max(values)
    except Exception as exc:
        e['error'] = str(exc)
    manifest[key] = e
    save_manifest(manifest)
    print(f"{key}: {'PASS' if e['passed'] else 'FAIL'} | {e['speedup']:.4f}x", flush=True)
    return e


def ranked(mode, static_only=False):
    base = (SUB / 'solution.py').read_text().split(MARK, 1)[0].rstrip() + '\n'
    fp = fingerprint(base)
    return sorted([(k, e) for k, e in get_manifest().items()
                   if e['passed'] and e['mode'] == mode and e.get('speedup', 0) > 0
                   and e.get('fingerprint') == fp
                   and (not static_only or 'adaptive' not in e['config'])
                   and all(s in e.get('timing', {}) for s in SHAPES)],
                  key=lambda ke: ke[1]['speedup'], reverse=True)


def per_shape(candidates, shape):
    # Compare measured absolute kernel latency, not a fluctuating baseline ratio.
    return min(candidates, key=lambda ke: ke[1]['timing'][shape]['submission_us'])


def leaderboard(mode):
    print(f'\n=== {mode.upper()} LEADERBOARD ===')
    for k, e in ranked(mode):
        times = ' / '.join(f"{e['timing'][s]['submission_us']:.2f}" for s in SHAPES)
        print(f"{k:35s} {e['speedup']:8.3f}x | B1/B32/B256: {times} us")
    print('Saved:', OUT / 'summary.csv')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['controls','d11','d12','d13','d6','d7','d8','d9','d1','d2','d3','d4','smoke','tiled','vector','full','adaptive','promote','repeat','e2e','status'])
    ap.add_argument('--force', action='store_true', help='rerun successful cached experiments')
    ap.add_argument('--name', help='explicit full-mode winner for promote or repeat')
    ap.add_argument('--quick', action='store_true', help='quick mode for e2e only')
    args = ap.parse_args()
    if args.stage == 'status':
        leaderboard('quick'); leaderboard('full'); return
    base = prepare_workspace()
    if args.stage == 'controls':
        for c in (CONTROL_SMALL,CONTROL_LARGE,CONTROL_MID):
            execute(label(c), c, base, 'quick', args.force)
            execute(label(c)+'_full', c, base, 'full', args.force)
        execute('d10_adaptive_full', {'adaptive':[CONTROL_SMALL,CONTROL_LARGE,CONTROL_LARGE]}, base, 'full', args.force)
        leaderboard('full')
    elif args.stage in ('d11','d12','d13'):
        for c in {'d11':D11,'d12':D12,'d13':D13}[args.stage]:
            execute(label(c), c, base, 'quick', args.force)
        leaderboard('quick')
    elif args.stage in ('d6','d7','d8','d9'):
        for c in {'d6':D6,'d7':D7,'d8':D8,'d9':D9}[args.stage]:
            execute(label(c), c, base, 'quick', args.force)
        leaderboard('quick')
    elif args.stage in ('d1','d2','d3','d4','smoke','tiled','vector'):
        configs = {'d1': [D1], 'd2': [c for c in TILED if c['version']==2],
                   'd3': [c for c in TILED if c['version']==3], 'd4': VECTOR,
                   'smoke': [D1, D2], 'tiled': TILED, 'vector': VECTOR}[args.stage]
        for c in configs:
            e = execute(label(c), c, base, 'quick', args.force)
            # Stop only if the control fails: all other failures are useful experiments.
            if args.stage in ('smoke','d1') and not e['passed']:
                raise SystemExit('Smoke checkpoint failed; inspect the log before the sweep.')
        leaderboard('quick')
    elif args.stage == 'full':
        cand = ranked('quick', static_only=True)
        if not cand: raise SystemExit('No passing quick candidates')
        finalists = dict(cand[:3] + [per_shape(cand, s) for s in SHAPES])
        if 'd1_control' in dict(cand): finalists['d1_control'] = dict(cand)['d1_control']
        for k, e in finalists.items():
            execute(k + '_full', e['config'], base, 'full', args.force)
        leaderboard('full')
    elif args.stage == 'adaptive':
        cand = ranked('full', static_only=True)
        if not cand: raise SystemExit('Run full before adaptive')
        chosen = [per_shape(cand, s)[1]['config'] for s in SHAPES]
        if all(c == chosen[0] for c in chosen):
            print('Same winner across all workload classes; adaptive variant unnecessary.')
        else:
            execute('d14_adaptive_full', {'adaptive': chosen}, base, 'full', args.force)
        leaderboard('full')
    elif args.stage in ('promote','repeat'):
        cand = ranked('full')
        if not cand: raise SystemExit('No passing full-mode candidates')
        if args.name:
            match = [(k, e) for k, e in cand if k == args.name]
            if not match: raise SystemExit('Requested candidate is not a passing full-mode run')
            key, e = match[0]
        else: key, e = cand[0]
        if args.stage == 'repeat':
            execute(key + '_repeat', e['config'], base, 'full', force=True)
            leaderboard('full'); return
        # Do not overwrite the conv-final baseline without an explicit promote command.
        (WORK / 'solution_before_gdn_decode.py').write_text(base)
        # Copy only winning source(s) into the submission; leave experiment sources independent.
        dest = SUB / 'kernels/gdn_decode'
        dest.mkdir(parents=True, exist_ok=True)
        selected = e['config'].get('adaptive', [e['config']])
        for name in {VARIANTS[c['version']] for c in selected}:
            shutil.copy2(SOURCES / name, dest / name)
        (SUB / 'solution.py').write_text(integration(base, e['config']))
        (OUT / 'promoted.json').write_text(json.dumps({'name': key, **e}, indent=2))
        print('Promoted:', key, e['config'])
    elif args.stage == 'e2e':
        if MARK not in (SUB / 'solution.py').read_text():
            raise SystemExit('Promote a passing kernel first')
        name = 'gdn_decode_e2e_quick' if args.quick else 'gdn_decode_e2e_full'
        report = OUT / f'{name}.json'
        report.unlink(missing_ok=True)
        cmd = [sys.executable, '-u', str(ROOT / 'handout/evaluate.py'), str(SUB),
               '--e2e-only', '--out', str(report)]
        if args.quick: cmd.append('--quick')
        with (OUT / f'{name}.log').open('w') as f:
            with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
                for line in p.stdout:
                    print(line, end='', flush=True); f.write(line); f.flush()
                rc=p.wait()
        if rc or not report.exists(): raise SystemExit('E2E execution failed; inspect log')
        r=json.loads(report.read_text())['e2e']
        if not r['correctness']['passed']: raise SystemExit('E2E correctness failed; do not commit this candidate')


if __name__ == '__main__':
    main()

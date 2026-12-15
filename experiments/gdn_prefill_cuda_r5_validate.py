"""CPU-only algebra/layout and integration checks; CUDA compilation not exercised."""
import importlib.util
from pathlib import Path
import numpy as np
rng=np.random.default_rng(20261215)
D,V=128,16
factor_tests=recurrence_tests=0
for C in (16,32):
    for trial in range(6):
        q=(rng.standard_normal((C,D))*.008).astype('e').astype('f')
        k=(rng.standard_normal((C,D))*.08).astype('e').astype('f')
        v=(rng.standard_normal((C,D))*.4).astype('e').astype('f')
        g=-rng.uniform(.001,.6,(C,)).astype('f'); beta=rng.uniform(0,1,(C,)).astype('f')
        G=np.cumsum(g,dtype='f'); F=np.exp(G); R=np.exp(G[-1]-G)
        decay=np.exp(G[:,None]-G[None,:])
        L=np.tril((k@k.T)*decay*beta[:,None],-1)
        P=np.tril((q@k.T)*decay).astype('e').astype('f')
        Q=(q*F[:,None]).astype('e').astype('f'); K=(k*R[:,None]).astype('e').astype('f')
        rhs=np.concatenate((v*beta[:,None],(k*beta[:,None])*F[:,None]),axis=1)
        sol=rhs.copy()
        for i in range(C):sol[i+1:]-=L[i+1:,i,None]*sol[i]
        U=sol[:,:D];W=sol[:,D:].astype('e').astype('f')
        for nt in (128,256):
            lt=np.zeros((C,C+1),dtype='f'); lt[:,:C]=L.T
            result=np.empty_like(sol)
            for tid in range(nt):
                for col in range(tid,2*D,nt):
                    x=((v[:,col] if col<D else k[:,col-D])*beta)*(1 if col<D else F)
                    for i in range(C):
                        result[i,col]=x[i]
                        x[i+1:]-=lt[i,i+1:C]*x[i]
            np.testing.assert_array_equal(result,sol)
            factor_tests+=1
        state=rng.normal(size=(D,D)).astype('f')*.1
        sh=state.astype('e').astype('f'); VN=(U-W@sh).astype('e').astype('f')
        expected_o=Q@sh+P@VN; expected_s=np.exp(G[-1])*state+K.T@VN
        for mode,warps in [(0,2),(0,4),(0,8),(1,4),(1,8)]:
            rtiles=list(range(0,C,16)); owners=[[] for _ in range(warps)]
            if mode==0:
                for w in range(warps):owners[w]=list(range(w*16,C,warps*16))
                assert sorted(sum(owners,[]))==rtiles
            else:
                group=warps//2
                for w in range(warps):owners[w]=list(range((w%group)*16,C,group*16))
                assert sorted(sum(owners[:group],[]))==rtiles
                assert sorted(sum(owners[group:],[]))==rtiles
            out=np.empty_like(expected_o);updated=np.empty_like(expected_s)
            for col in range(0,D,V):
                sl=slice(col,col+V); local=sh[:,sl]
                ws=np.empty((C,V),dtype='f');qs=np.empty_like(ws)
                for w,rows in enumerate(owners):
                    for r in rows:
                        rs=slice(r,r+16)
                        if mode==0 or w<warps//2:ws[rs]=W[rs]@local
                        if mode==0 or w>=warps//2:qs[rs]=Q[rs]@local
                vn=(U[:,sl]-ws).astype('e').astype('f')
                out[:,sl]=qs+P@vn
                updated[:,sl]=np.exp(G[-1])*state[:,sl]+K.T@vn
            np.testing.assert_allclose(out,expected_o,rtol=1e-5,atol=3e-6)
            np.testing.assert_allclose(updated,expected_s,rtol=1e-5,atol=3e-6)
            recurrence_tests+=1
root=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('runner',root/'gdn_prefill_cuda_r5_sweep.py'); runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
configs=[c for group in runner.GROUPS.values() for c in group]
assert len(configs)==len({c['name'] for c in configs})==11
for c in configs:compile(runner.integration('# base\n',c),c['name'],'exec')
for p in root.rglob('*.py'):compile(p.read_text(),str(p),'exec')
print(f'PASS: {factor_tests} factor/solver comparisons, {recurrence_tests} recurrence/output comparisons, {len(configs)} integration wrappers, Python syntax')

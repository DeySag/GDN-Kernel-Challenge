"""CPU algebra/layout checks only. Does not compile or execute CUDA."""
import numpy as np
rng=np.random.default_rng(93)
solver_count=0; recur_count=0
for C in (16,32,64):
  for case in range(6):
    k=(rng.normal(size=(C,128))*.07).astype(np.float16)
    v=(rng.normal(size=(C,128))*.2).astype(np.float16)
    q=(rng.normal(size=(C,128))*.01).astype(np.float16)
    g=-rng.random(C,dtype=np.float32)*.1; be=rng.random(C,dtype=np.float32)
    G=np.cumsum(g,dtype=np.float32); dec=np.exp(G)
    L=np.tril((k.astype('f')@k.astype('f').T)*np.exp(G[:,None]-G[None,:])*be[:,None],-1)
    R=np.concatenate((v.astype('f')*be[:,None],k.astype('f')*be[:,None]*dec[:,None]),axis=1)
    def solve(x):
      x=x.copy()
      for i in range(C):x[i+1:]-=L[i+1:,i,None]*x[i]
      return x
    expect=solve(R)
    for nt in (64,128):
      got=np.empty_like(R)
      for col in range(0,256,nt):
        if col<128:x=v[:,col:col+nt].astype('f')*be[:,None]
        else:x=k[:,col-128:col-128+nt].astype('f')*be[:,None]*dec[:,None]
        got[:,col:col+nt]=solve(x)
      np.testing.assert_array_equal(got,expect)
      solver_count+=1
    # Emulate separate snapshots and VN vs fused on-chip per-column-tile reconstruction.
    S=rng.normal(size=(128,128)).astype('f')*.1; sh=S.astype('e').astype('f')
    U=expect[:,:128];W=expect[:,128:].astype('e').astype('f')
    Q=(q.astype('f')*dec[:,None]).astype('e').astype('f')
    K=(k.astype('f')*np.exp(G[-1]-G)[:,None]).astype('e').astype('f')
    P=np.tril((q.astype('f')@k.astype('f').T)*np.exp(G[:,None]-G[None,:])).astype('e').astype('f')
    vn=(U-W@sh).astype('e').astype('f');out=Q@sh+P@vn;state=np.exp(G[-1])*S+K.T@vn
    for warps in (2,4,8):
      # Ensure each row tile and each state entry is uniquely assigned.
      rr=[r for w in range(warps) for r in range(16*w,C,16*warps)]
      dd=[r for w in range(warps) for r in range(16*w,128,16*warps)]
      assert sorted(rr)==list(range(0,C,16)) and sorted(dd)==list(range(0,128,16))
      indices=[t+i*warps*32 for t in range(warps*32) for i in range(128*16//(warps*32))];assert sorted(indices)==list(range(128*16))
      o=np.empty_like(out);s=np.empty_like(state)
      for col in range(0,128,16):
        sl=slice(col,col+16);x=sh[:,sl];z=(U[:,sl]-W@x).astype('e').astype('f')
        for r in rr:o[r:r+16,sl]=Q[r:r+16]@x+P[r:r+16]@z
        for d in dd:s[d:d+16,sl]=np.exp(G[-1])*S[d:d+16,sl]+K[:,d:d+16].T@z
      np.testing.assert_allclose(o,out,atol=2e-6,rtol=1e-5);np.testing.assert_allclose(s,state,atol=2e-6,rtol=1e-5)
      recur_count+=1
print(f'PASS: {solver_count} RHS/solve comparisons, {recur_count} recurrence/output comparisons and tile ownership checks')

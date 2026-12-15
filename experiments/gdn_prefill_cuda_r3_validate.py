"""CPU checks for the new MMA fragment indexing, packed layout and recurrence algebra.
Does not execute or validate GPU code or instruction rounding."""
import numpy as np
rng=np.random.default_rng(81)
g=np.arange(32)//4;t=np.arange(32)%4
rows=np.stack([g,g,g+8,g+8],axis=1);cols=np.stack([2*t,2*t+1,2*t,2*t+1],axis=1)
assert len(set(zip(rows.ravel(),cols.ravel())))==128
A=np.arange(128).reshape(16,8);B=np.arange(64).reshape(8,8)
assert len(set(zip(rows.ravel(),cols.ravel())))==A.size
assert len(set(zip(np.stack([2*t,2*t+1],axis=1).ravel(),np.repeat(g,2))))==B.size
for _ in range(20):
    x=rng.integers(0,65536,(8,8),dtype=np.uint32)
    p=x[g,2*t] | (x[g,2*t+1]<<16)
    a=p[(2*t)*4+g//2];b=p[(2*t+1)*4+g//2];shift=(g&1)*16
    got=((a>>shift)&65535)|(((b>>shift)&65535)<<16)
    expected=x[2*t,g] | (x[2*t+1,g]<<16)
    np.testing.assert_array_equal(got,expected)
# C++ pos<TILED> and row-major layouts must be bijective and recover each tile.
for C in (16,32,128):
    x=np.arange(3*C*128).reshape(3,C,128)
    packed=x.reshape(3,C,16,8).transpose(0,2,1,3).copy().ravel()
    for m in range(3):
        for tile in range(16):
            for r in range(C):
                z=(m*16+tile)*C*8+r*8
                np.testing.assert_array_equal(packed[z:z+8],x[m,r,tile*8:tile*8+8])
# Emulate MMA products using same k8 grouping and explicit lane ownership.
def dot(a,b):
    z=np.zeros((a.shape[0],b.shape[1]),np.float32)
    for k in range(0,a.shape[1],8): z+=a[:,k:k+8].astype(np.float32)@b[k:k+8].astype(np.float32)
    return z
for C in (16,32):
  for case in range(6):
    state=np.zeros((128,128),np.float32); tiled=state.copy()
    for n in range(4):
      w=(rng.normal(size=(C,128))*.05).astype(np.float16);k=(rng.normal(size=(C,128))*.05).astype(np.float16)
      u=(rng.normal(size=(C,128))*.2).astype(np.float32);q=(rng.normal(size=(C,128))*.04).astype(np.float16)
      p=np.tril(rng.normal(size=(C,C))*.03).astype(np.float16);dec=np.float32(.65+.05*n)
      sh=state.astype(np.float16);vn=(u-dot(w,sh)).astype(np.float16);y=dot(q,sh)+dot(p,vn);state=dec*state+dot(k.T,vn)
      out=np.empty_like(y)
      for col in range(0,128,8):
        ts=tiled[:,col:col+8].astype(np.float16)
        v=np.empty((C,8),np.float16)
        for r in range(0,C,16):
          d=dot(w[r:r+16],ts); v[r:r+16][rows,cols]=(u[r:r+16,col:col+8]-d)[rows,cols].astype(np.float16)
          # Scatter output with the accumulator's row/column layout after VN is complete below.
        for r in range(0,C,16):
          a=dot(q[r:r+16],ts)+dot(p[r:r+16],v)
          out[r:r+16,col:col+8][rows,cols]=a[rows,cols]
        for r in range(0,128,16):
          a=dot(k[:,r:r+16].T,v)
          tile=tiled[r:r+16,col:col+8];tile[rows,cols]=(dec*tile+a)[rows,cols]
      np.testing.assert_allclose(tiled,state,rtol=1e-5,atol=1e-6)
      np.testing.assert_allclose(out,y,rtol=1e-5,atol=1e-6)
print('PASS: 20 shuffle tests, packed-layout bijections, 48 recurrence/output chunk comparisons')

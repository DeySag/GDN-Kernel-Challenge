"""Executable CPU checks of algebra, mapping, policy and package Python syntax.

These do not simulate CUDA execution or prove GPU numerical correctness.
"""
import ast
import importlib.util
from pathlib import Path
import sys
import types
import os
from unittest.mock import patch
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SUB=ROOT/"my_submission_v8"
sys.path.insert(0,str(SUB))
from v8_policy import policy,prefill_policy,decode_candidate,rms_large,cap_for_mask

def bf16(x):
    """Round finite float32 values to BF16, round-to-nearest ties-to-even."""
    x=np.asarray(x,dtype=np.float32)
    u=x.view(np.uint32)
    bits=(u+np.uint32(0x7fff)+((u>>16)&1))&np.uint32(0xffff0000)
    return bits.view(np.float32)

def rel(x,y):
    return float(np.linalg.norm(x-y)/max(float(np.linalg.norm(y)),1e-12))

def softmax(x,axis=-1):
    m=np.max(x,axis=axis,keepdims=True)
    e=np.exp(x-m)
    return e/e.sum(axis=axis,keepdims=True)

class TestPolicy(unittest.TestCase):
    def test_dispatch(self):
        self.assertEqual(tuple(vars(policy((7,5),"auto")).values()),(False,False,False))
        self.assertEqual(tuple(vars(policy((8,9),"auto")).values()),(True,True,True))
        self.assertEqual(tuple(vars(policy((8,9),"v7")).values()),(False,False,False))
        self.assertEqual(tuple(vars(policy((7,5),"portable")).values()),(True,True,False))
        self.assertEqual(tuple(vars(policy((8,9),"kernels")).values()),(True,False,False))
        self.assertEqual(tuple(vars(policy((8,9),"backbone")).values()),(False,True,True))
        self.assertFalse(policy((8,9),"auto",disable_graph=True).graph)
        self.assertFalse(policy((8,0),"auto").kernels)
        with self.assertRaises(ValueError): policy((8,9),"invalid")

    def test_prefill_budget_and_coverage(self):
        for B,T in [(1,1),(2,37),(3,1000),(64,512),(1,16384),(8,4096),(64,1024),(64,4096)]:
            w,g=prefill_policy(B,T,16,58)
            self.assertIn(w,(2,4))
            self.assertTrue(1<=g<=B)
            covered=[i for lo in range(0,B,g) for i in range(lo,min(lo+g,B))]
            self.assertEqual(covered,list(range(B)))
            self.assertLessEqual(g*T,max(T,32768))
        self.assertEqual(prefill_policy(64,512,16,58),(2,64))
        self.assertEqual(prefill_policy(1,16384,16,58),(4,1))
        self.assertEqual(prefill_policy(64,1024,16,58),(2,32))
        self.assertFalse(decode_candidate(7))
        self.assertTrue(decode_candidate(64))
        self.assertTrue(decode_candidate(512))
        self.assertFalse(rms_large(8192))
        self.assertTrue(rms_large(1048576))

    def test_graph_capacity(self):
        for m in [1,2,31,32,33,512,4097,4128,1056]:
            cap=cap_for_mask(m)
            self.assertGreaterEqual(cap,m)
            self.assertLess(cap-m,8)
            self.assertEqual(cap%8,0)

class TestMathematics(unittest.TestCase):
    def test_decode_state_ownership(self):
        count=np.zeros((128,128),dtype=np.uint8)
        for cta in range(2):
            for tid in range(256):
                rg,cg=divmod(tid,16)
                for n in range(8):
                    row=rg+16*n
                    col=cta*64+cg*4
                    count[row,col:col+4]+=1
        np.testing.assert_array_equal(count,np.ones_like(count))

    def test_decode_pair_reduction_and_update(self):
        rng=np.random.default_rng(402)
        for case in range(8):
            # Leading units represent independent batch-head states.
            S=rng.normal(0,0.2,(5,128,128)).astype(np.float32)
            q=bf16(rng.normal(size=(5,128)))
            k=bf16(rng.normal(size=(5,128)))
            v=bf16(rng.normal(size=(5,128)))
            q=q/np.sqrt((q*q).sum(-1,keepdims=True)+1e-6)/np.sqrt(128.)
            k=k/np.sqrt((k*k).sum(-1,keepdims=True)+1e-6)
            q=q.astype(np.float32);k=k.astype(np.float32)
            decay=np.array([0.,1e-5,0.1,0.9,1.],dtype=np.float32)[:,None]
            beta=rng.uniform(0,1,(5,1)).astype(np.float32)
            decayed=S*decay[:,:,None]
            ref_d=(v-np.einsum("bi,bij->bj",k,decayed))*beta
            ref_s=decayed+k[:,:,None]*ref_d[:,None,:]
            ref_o=np.einsum("bi,bij->bj",q,ref_s)
            result_s=np.empty_like(S); result_o=np.empty_like(v)
            # Emulate CTA ownership and the exact grouping tree.
            for col in (0,64):
                held=decayed[:,:,col:col+64].reshape(5,8,16,64)
                kk=k.reshape(5,8,16,1)
                partial=(held*kk).sum(axis=1,dtype=np.float32) # R=16
                pairs=partial.reshape(5,8,2,64).sum(axis=2,dtype=np.float32)
                dot=pairs.sum(axis=1,dtype=np.float32)
                delta=(v[:,col:col+64]-dot)*beta
                updated=held+k.reshape(5,8,16,1)*delta[:,None,None,:]
                result_s[:,:,col:col+64]=updated.reshape(5,128,64)
                po=(updated*q.reshape(5,8,16,1)).sum(axis=1,dtype=np.float32)
                result_o[:,col:col+64]=po.reshape(5,8,2,64).sum(axis=2,dtype=np.float32).sum(axis=1,dtype=np.float32)
            self.assertLess(rel(result_s,ref_s),2e-6)
            self.assertLess(rel(result_o,ref_o),2e-6)
            self.assertLess(rel(bf16(result_o),bf16(ref_o)),2e-3)

    def test_grouped_attention_equivalence(self):
        rng=np.random.default_rng(130)
        for B,T,NH,NK,D in [(1,16,8,2,32),(3,40,8,2,256),(8,32,8,2,64),(4,21,8,1,32)]:
            G=NH//NK
            q=bf16(rng.normal(size=(B,NH,1,D)))
            k=bf16(rng.normal(size=(B,NK,T,D)));v=bf16(rng.normal(size=k.shape))
            # Arbitrary nonfinal cursor: exclude unwritten capacity.
            pos=T-5
            mask=np.where(np.arange(T)<=pos,0.,-np.inf).astype(np.float32)
            kr=np.repeat(k,G,axis=1);vr=np.repeat(v,G,axis=1)
            ref=softmax(q@kr.swapaxes(-1,-2)/np.sqrt(D)+mask)@vr
            qg=q.reshape(B*NK,1,G,D)
            kg=k.reshape(B*NK,1,T,D);vg=v.reshape(kg.shape)
            grouped=(softmax(qg@kg.swapaxes(-1,-2)/np.sqrt(D)+mask)@vg).reshape(B,NH,1,D)
            np.testing.assert_allclose(grouped,ref,rtol=2e-5,atol=2e-6)

    def test_register_norm_equivalence(self):
        rng=np.random.default_rng(212)
        for D in (512,768,1024,1536,2048):
            for add in (False,True):
                x=bf16(rng.normal(size=(3,D)));r=bf16(rng.normal(size=x.shape))
                w=bf16(rng.normal(0,0.2,size=D))
                # Reference reload vs retaining exactly the rounded values;
                # identical 256-lane grouping/FP32 arithmetic.
                h=bf16(r+x) if add else x.copy()
                accum=(h.reshape(3,D//256,256)**2).sum(axis=1,dtype=np.float32)
                ss=accum.sum(axis=1,keepdims=True,dtype=np.float32)
                inv=1/np.sqrt(ss/D+1e-6)
                ref=bf16((h*inv)*(1+w))
                regs=(bf16(r+x) if add else x).reshape(3,D//256,256).copy()
                acc=(regs*regs).sum(axis=1,dtype=np.float32).sum(axis=1,keepdims=True,dtype=np.float32)
                out=bf16((regs.reshape(3,D)*(1/np.sqrt(acc/D+1e-6)))*(1+w))
                np.testing.assert_array_equal(out,ref)
                np.testing.assert_array_equal(regs.reshape(3,D),h)

    def test_last_position_mlp(self):
        rng=np.random.default_rng(7)
        h=bf16(rng.normal(size=(3,17,32)))
        out=bf16(rng.normal(size=h.shape))
        Wg=bf16(rng.normal(size=(32,64))/np.sqrt(32))
        Wu=bf16(rng.normal(size=(32,64))/np.sqrt(32))
        Wd=bf16(rng.normal(size=(64,32))/np.sqrt(64))
        n=bf16(rng.normal(0,0.1,size=32));w=bf16(rng.normal(0,0.1,size=32))
        def norm(x,w):
            return bf16(x/np.sqrt((x*x).mean(axis=-1,keepdims=True)+1e-6)*(1+w))
        def finish(h,x):
            r=bf16(h+x); z=norm(r,n)
            g=bf16(z@Wg);u=bf16(z@Wu)
            y=bf16(bf16(g/(1+np.exp(-g)))*u)
            return norm(bf16(r+bf16(y@Wd)),w)
        ref=finish(h,out)[:,-1:]
        candidate=finish(h[:,-1:],out[:,-1:])
        np.testing.assert_allclose(candidate,ref,rtol=1e-3,atol=1e-3)

class TestActualDispatch(unittest.TestCase):
    """Import the entrypoint with tiny mocked dependencies, no CUDA required."""
    def _load(self, capability, profile):
        calls=[]
        def called(name):
            def f(*args):
                calls.append((name,args))
                return name
            return f
        old=types.ModuleType("v7_solution")
        for n in ("conv1d_prefill","conv1d_decode","gdn_decode","gdn_prefill","gated_rmsnorm"):
            setattr(old,n,called(n))
        old._v5_config={"warps":4}
        old._v5_prefill=called("native_prefill")
        old.Backbone=type("V7",(),{})
        old._rms_functions=[called("rms_small"),lambda *args: calls.append(("rms_large",args)) or 0]
        old._rms_ptr=lambda x:x
        old._rms_stream=lambda:None
        torch=types.ModuleType("torch")
        torch.cuda=types.SimpleNamespace(get_device_capability=lambda:capability,
            get_device_properties=lambda i:types.SimpleNamespace(multi_processor_count=58))
        torch.empty_like=lambda x:"allocated"
        native=types.ModuleType("v8_native"); native.gdn_decode=called("ada_decode")
        slots=types.ModuleType("gdnbench.slots"); slots.Slots=lambda **kw:kw
        backbone=types.ModuleType("v8_backbone"); backbone.AdaBackbone=type("Ada",(),{})
        v7b=types.ModuleType("v7_backbone"); v7b.V7Backbone=old.Backbone
        mods={"torch":torch,"v7_solution":old,"v8_native":native,
              "gdnbench.slots":slots,"v8_backbone":backbone,"v7_backbone":v7b}
        spec=importlib.util.spec_from_file_location("mock_v8_solution",SUB/"solution.py")
        mod=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,mods),patch.dict(os.environ,{"GDN_V8_PROFILE":profile,"GDN_V8_DISABLE_GRAPH":"0"}):
            spec.loader.exec_module(mod)
        return mod,old,calls
    def test_t4_entrypoint_preserves_v7(self):
        m,v,c=self._load((7,5),"auto")
        self.assertIs(m.Backbone,v.Backbone)
        self.assertIs(m.conv1d_prefill,v.conv1d_prefill)
        self.assertIs(m.conv1d_decode,v.conv1d_decode)
        q=types.SimpleNamespace(shape=(64,6144));g=types.SimpleNamespace(numel=lambda:16)
        self.assertEqual(m.gdn_decode(q,None,None,g,None,None),"gdn_decode")
        self.assertEqual(m.gdn_prefill(q,None,None,g,None),"gdn_prefill")
        self.assertEqual(m.gated_rmsnorm(q,None,None,1e-5),"gated_rmsnorm")
    def test_ada_entrypoint_routes_shapes(self):
        m,v,c=self._load((8,9),"auto")
        self.assertIsNot(m.Backbone,v.Backbone)
        g=types.SimpleNamespace(numel=lambda:16)
        for B,name in [(1,"gdn_decode"),(8,"ada_decode"),(64,"ada_decode"),(512,"ada_decode")]:
            q=types.SimpleNamespace(shape=(B,6144))
            self.assertEqual(m.gdn_decode(q,None,None,g,None,None),name)
        self.assertEqual(m.gdn_prefill(types.SimpleNamespace(shape=(64,512,6144)),None,None,g,None),"native_prefill")
        self.assertEqual(c[-1][1][-1]["warps"],2)
        self.assertEqual(m.gdn_prefill(types.SimpleNamespace(shape=(1,16384,6144)),None,None,g,None),"native_prefill")
        self.assertEqual(c[-1][1][-1]["warps"],4)
        self.assertEqual(m.gated_rmsnorm(types.SimpleNamespace(shape=(1024,128)),None,None,1e-5),"gated_rmsnorm")
        self.assertEqual(m.gated_rmsnorm(types.SimpleNamespace(shape=(1048576,128)),None,None,1e-5),"allocated")
        self.assertEqual(c[-1][0],"rms_large")

class TestSources(unittest.TestCase):
    def test_all_python_ast(self):
        for p in list(SUB.rglob("*.py"))+list(Path(__file__).parent.glob("*.py")):
            ast.parse(p.read_text(),filename=str(p))

    def test_compilation_manifest_and_l4_workloads(self):
        from offline_compile import JOBS,ptxas_resources
        from run_l4 import SHAPES,SCENARIOS,gmean
        for name,files,flags in JOBS:
            for src in files: self.assertTrue((SUB/src).is_file(),name)
        sample="ptxas info : Compiling entry function 'foo' for 'sm_89'\n0 bytes stack frame, 4 bytes spill stores, 8 bytes spill loads\nptxas info : Used 48 registers, 3336 bytes smem"
        self.assertEqual(ptxas_resources(sample),[dict(kernel="foo",registers=48,shared_bytes=3336,stack_bytes=0,spill_store_bytes=4,spill_load_bytes=8)])
        self.assertEqual(SHAPES["gdn_prefill"],[(64,512),(1,16384)])
        self.assertEqual(SHAPES["gdn_decode"],[512,64])
        self.assertEqual(len(SCENARIOS),5)
        self.assertEqual([s[-1] for s in SCENARIOS],[0,0,0,32,32])
        self.assertAlmostEqual(gmean([2,8]),4)

if __name__=="__main__":
    unittest.main(verbosity=2)

"""CPU-only layout/gate checks using NumPy; no claim of CUDA validation."""
import importlib.util
from contextlib import nullcontext
import sys
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import json
import numpy as np

path=Path(__file__).with_name("graph_probe.py")
spec=importlib.util.spec_from_file_location("graph_probe",path)
p=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)

class Tensor(np.ndarray):
    def contiguous(self):
        return np.ascontiguousarray(self).view(Tensor)
    def repeat_interleave(self,n,dim):
        return np.repeat(self,n,axis=dim).view(Tensor)

def tensor(a): return np.asarray(a).view(Tensor)

class FakeF:
    @staticmethod
    def scaled_dot_product_attention(q,k,v,attn_mask=None,is_causal=False,dropout_p=0.,scale=None,enable_gqa=False):
        assert not is_causal and dropout_p==0
        if q.shape[1]!=k.shape[1]:
            assert enable_gqa and q.shape[1]%k.shape[1]==0
            k=np.repeat(k,q.shape[1]//k.shape[1],axis=1)
            v=np.repeat(v,q.shape[1]//v.shape[1],axis=1)
        scores=np.matmul(q,np.swapaxes(k,-1,-2))*scale
        if attn_mask is not None: scores=scores+attn_mask
        e=np.exp(scores-scores.max(axis=-1,keepdims=True))
        return tensor(np.matmul(e/e.sum(axis=-1,keepdims=True),v))

class TestLayouts(unittest.TestCase):
    def test_all_modes_mask_and_group_order(self):
        attn=ModuleType("torch.nn.attention")
        attn.sdpa_kernel=lambda _:nullcontext()
        attn.SDPBackend=SimpleNamespace(EFFICIENT_ATTENTION=1,CUDNN_ATTENTION=2,MATH=3)
        for B in (1,3,8):
            for Hq,Hkv in ((8,2),(4,1),(4,4)):
                rng=np.random.default_rng(B+Hkv)
                D,T,valid=16,37,21
                q=tensor(rng.normal(size=(B,Hq,1,D)))
                k=tensor(rng.normal(size=(B,Hkv,T,D)))
                v=tensor(rng.normal(size=(B,Hkv,T,D)))
                # Tail has large, nonzero activations: mask must exclude them.
                k[:,:,valid:]*=10;v[:,:,valid:]*=10
                m=tensor(np.where(np.arange(T)<valid,0.,-np.inf).reshape(1,1,1,T))
                ref=FakeF.scaled_dot_product_attention(q,k[:,:,:valid],v[:,:,:valid],enable_gqa=True,scale=D**-0.5)
                with patch.dict(sys.modules,{"torch":ModuleType("torch"),"torch.nn":ModuleType("torch.nn"),"torch.nn.attention":attn}):
                    for mode in p.ALL_MODES:
                        ans=p.sdpa_variant(None,FakeF,q,k,v,m,mode)
                        self.assertEqual(ans.shape,ref.shape)
                        np.testing.assert_allclose(ans,ref,rtol=1e-12,atol=1e-12,err_msg=mode)

    def test_original_gate_rejects_even_one_wrong_argmax(self):
        m={"finite":True,"rel_l2":.002,"max_rel":.007,"top1_mismatches":0}
        self.assertTrue(p.logits_gate(m))
        for change in ({"top1_mismatches":1},{"rel_l2":.00401},{"max_rel":.01501},{"finite":False}):
            self.assertFalse(p.logits_gate(dict(m,**change)))
        self.assertFalse(p.logits_gate({"finite":False}))

    def test_atomic_json(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"report.json"
            p.save_json(path,{"passed":False})
            self.assertEqual(json.loads(path.read_text()),{"passed":False})
            p.save_json(path,{"passed":True})
            self.assertEqual(json.loads(path.read_text()),{"passed":True})
            self.assertFalse(path.with_suffix(".tmp").exists())

if __name__=="__main__": unittest.main(verbosity=2)

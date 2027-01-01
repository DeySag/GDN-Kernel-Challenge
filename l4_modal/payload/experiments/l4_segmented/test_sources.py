"""CPU source controls; no claim of CUDA execution."""
import ast
import hashlib
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[2]
V8=ROOT/"my_submission_v8"
V9=ROOT/"my_submission_v9"

class SourceChecks(unittest.TestCase):
    def test_only_backbone_entrypoint_changed(self):
        source={p.relative_to(V8) for p in V8.rglob("*") if p.is_file() and p.suffix in (".py",".cu",".cuh",".h")}
        dest={p.relative_to(V9) for p in V9.rglob("*") if p.is_file() and p.suffix in (".py",".cu",".cuh",".h")}
        self.assertEqual(dest-source,{Path("v9_segmented.py")})
        self.assertFalse(source-dest)
        for p in source-{Path("solution.py")}:
            self.assertEqual((V8/p).read_bytes(),(V9/p).read_bytes(),str(p))
        self.assertEqual((V9/"solution.py").read_text(),(V8/"solution.py").read_text().replace(
            "from v8_backbone import AdaBackbone","from v9_segmented import SegmentedBackbone as AdaBackbone"))

    def test_dynamic_attention_call(self):
        tree=ast.parse((V9/"v9_segmented.py").read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
               and n.func.attr=="scaled_dot_product_attention"]
        self.assertEqual(len(calls),1)
        self.assertEqual({k.arg for k in calls[0].keywords},{"is_causal","enable_gqa","scale"})
        args=[ast.unparse(a) for a in calls[0].args]
        self.assertEqual(args,["q","self.cache.k[i][:, :, :end]","self.cache.v[i][:, :, :end]"])

    def test_python_syntax(self):
        for p in V9.rglob("*.py"):
            ast.parse(p.read_text(),filename=str(p))

if __name__=="__main__":
    unittest.main(verbosity=2)

import unittest
from contract import *
from protocol import measure_pair

class TestContract(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual(set(BENCH_SHAPES),set(SLOT_POINTS))
        self.assertEqual(sum(sum(v.values()) for v in SLOT_POINTS.values()),40)
        self.assertEqual(sum(x["points"] for x in SCENARIOS.values()),40)
        for slot,shapes in BENCH_SHAPES.items():
            self.assertEqual(set(map(shape_name,shapes)),set(SLOT_POINTS[slot]))
        self.assertEqual(len(SCENARIOS),5)
        self.assertTrue(all(s["steps"]==32 for s in SCENARIOS.values() if s["kind"]=="decode"))

    def test_decode(self):
        for quick in (False,True):
            calls=[]
            def measure(side,seed):
                calls.append((side,seed))
                return (90 if side=="baseline" else 30)+seed
            result=measure_pair(SCENARIOS["decode_b64_ctx1024"],measure,quick)
            self.assertEqual(calls,[("baseline",1000),("submission",1000),
                ("baseline",0),("submission",0),("submission",1),("baseline",1),
                ("baseline",2),("submission",2)])
            self.assertEqual(result["rounds"],3)
            self.assertEqual(result["baseline_ms"],91)
            self.assertEqual(result["submission_ms"],31)
            self.assertAlmostEqual(result["speedup"],91/31)
            self.assertEqual(result["unit"],"ms per 32 decode steps")

    def test_prefill_rounds(self):
        for quick,n in [(True,3),(False,11)]:
            result=measure_pair(SCENARIOS["prefill_b8_t4096"],lambda side,seed:1.,quick)
            self.assertEqual(result["rounds"],n)
            self.assertEqual(result["speedup"],1.)

if __name__=="__main__":
    unittest.main()

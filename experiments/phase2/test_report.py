"""CPU-only report gate tests."""
import contextlib
import io
import unittest
from report import inspect, KERNEL_SHAPES, E2E_SCENARIOS

def fixture():
    timing = lambda label, value: {label: value, "baseline_ms": 2, "submission_ms": 1}
    return {"gpu": "NVIDIA L4", "kernels": {
        slot: {"provided": True, "passed": True,
               "timing": [timing("shape", v) for v in shapes]}
        for slot, shapes in KERNEL_SHAPES.items()},
        "e2e": {"correctness": {"passed": True}, "timing":
                [timing("scenario", v) for v in E2E_SCENARIOS]}}

class TestReport(unittest.TestCase):
    def check(self, rep, scope="all"):
        with contextlib.redirect_stdout(io.StringIO()):
            return inspect(rep, scope)

    def test_complete(self):
        self.assertEqual(self.check(fixture()), ([], []))

    def test_missing_shape(self):
        r = fixture()
        r["kernels"]["gdn_decode"]["timing"].pop()
        self.assertEqual(self.check(r)[1], ["gdn_decode:64"])

    def test_failed_correctness(self):
        r = fixture()
        r["e2e"]["correctness"]["passed"] = False
        self.assertTrue(self.check(r)[0])

    def test_nonfinite(self):
        r = fixture()
        r["kernels"]["gdn_decode"]["timing"][0]["submission_ms"] = float("nan")
        self.assertTrue(self.check(r)[0])

    def test_e2e_only(self):
        r = fixture()
        del r["kernels"]
        self.assertEqual(self.check(r, "e2e"), ([], []))

if __name__ == "__main__":
    unittest.main()

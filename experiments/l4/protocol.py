"""Whole-trajectory, alternating-order timings with a fresh prompt each round."""
import statistics
from contract import DECODE_ROUNDS, PREFILL_ROUNDS

def measure_pair(scenario, measure, quick=False):
    """measure(side, seed) returns full prefill or total 32-decode-step ms.
    Warmup is outside recorded samples; same seed feeds both sides.
    """
    for side in ("baseline", "submission"):
        measure(side, 1000)
    rounds = DECODE_ROUNDS if scenario["kind"] == "decode" else (3 if quick else PREFILL_ROUNDS)
    times = {"baseline": [], "submission": []}
    for r in range(rounds):
        order = ("baseline", "submission") if r % 2 == 0 else ("submission", "baseline")
        for side in order:
            times[side].append(measure(side, r))
    tb, ts = [statistics.median(times[n]) for n in ("baseline", "submission")]
    return dict(baseline_ms=tb, submission_ms=ts, speedup=tb/ts,
                rounds=rounds, samples_ms=times,
                unit="ms per 32 decode steps" if scenario["kind"]=="decode" else "ms per prefill")

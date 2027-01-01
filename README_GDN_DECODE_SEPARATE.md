# GDN Decode — separate experimental source files

Extract at repository root on the GDN decode branch based on conv-final. This patch does not modify my_submission. Each experiment is a standalone translation unit, with common preparation duplicated intentionally so each source can compile independently and the organizer's loader hashes the complete source. D2 and D3 retain a compile-time constant for their respective output order; D4 alone exposes vector width and algebra flags. D5 is a Python dispatch over measured winners, not a separate recurrence kernel.

Run from project root (single T4):

```bash
python -u experiments/gdn_decode_sweep.py d1
python -u experiments/gdn_decode_sweep.py d2
python -u experiments/gdn_decode_sweep.py d3
python -u experiments/gdn_decode_sweep.py d4
python -u experiments/gdn_decode_sweep.py full
python -u experiments/gdn_decode_sweep.py adaptive
python -u experiments/gdn_decode_sweep.py repeat
python -u experiments/gdn_decode_sweep.py status
```

D1 = 1 configuration, D2 = 8, D3 = 8, D4 = 16. Reports: benchmarks/gdn_decode_separate/. Temporary isolated submission: experiments/gdn_decode_workspace_separate/. `--force` reruns cached successful results (use after changing GPU/runtime). No handout files are modified.

After choosing a passing full-mode candidate, `promote --name NAME` copies only its source(s) into my_submission/kernels/gdn_decode/ and updates solution.py. The optional final consolidation into one gdn_decode.cu is deferred until results determine the required implementations; retest after consolidation. `e2e --quick` and `e2e` validate integration. The previous monolithic file, if present, is not used by this runner.

Python syntax and generated integration checked locally. No CUDA compiler/GPU available here; GPU correctness and performance must be verified on Kaggle. The sources are a refactor of the prior unvalidated GPU implementation; CPU emulation from the earlier version is not a GPU test. Credit the challenge recurrence and CUDA loader and disclose AI assistance as appropriate.

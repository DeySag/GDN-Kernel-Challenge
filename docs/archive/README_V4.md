# V4 — Gated RMSNorm experimental sprint

Overlay this archive on the existing **promoted V3** repository (after D14 combined validation). It contains no replacement `solution.py`, model weights, evaluator, or previous kernels. The original handout must be present at `handout/`. Run stages from repository root. Do not run stages concurrently against the same experimental workspace.

## Contract and rationale

`gated_rmsnorm(x,z,weight,eps)` returns a fresh BF16 `[N,128]` CUDA tensor. All inputs are read-only, FP32 intermediate math, current PyTorch CUDA stream. Reference: `handout/gdnbench/reference.py`, `settings.py`, and `kernel_bench.py`. Official timed N=16,4096,65536,262144; additional N=1,7,1000 and real activations. Output rel L2 <= .01 and max abs error / max abs reference <= .02. No evaluator changes. BF16 I/O and cached FP32 weights: logical minimum 768 bytes per row, ignoring weight fetches. Small N tests latency; large N tests throughput and gate arithmetic.

| Stage | Configurations | Hypothesis |
|---|---:|---|
| R1 | 1 | Organisers' fused warp-per-row example; kernel unchanged, alignment-safe launch fallback added. Credit `handout/examples/cuda_rmsnorm/gated_rmsnorm.cu`. |
| R2 | 10 | Warp per row; block geometry, 16/32/64-bit packed access, late gate loads. |
| R3 | 10 | Independent 4/8/16-thread subgroups; 64/128-bit packed access, fewer shuffles per group but more elements per lane. |
| R4 | 2 | 64/128 threads per row CTA for small N; shared cross-warp reduction trades synchronisation for row-level parallelism. |
| R5 | 6 | Grid-stride scheduling; 160/320/640 block caps are experimental scheduling parameters, not assumptions about valid shapes. |
| R6 | 4 | Fast reciprocal/division vs accurate expf; preserve FP32 arithmetic and BF16 RNE output. |
| R7 | conditional | Adaptive dispatch across broad row-count ranges, based on full-mode validated shape latencies. |

33 initial configurations including R1. All variants are separate self-contained CUDA translation units. R2/R3/R5/R6 share a deliberately repeated implementation so each source can be compiled independently with the loader's content fingerprint. Aligned vector paths use scalar fallback for offset contiguous views. No approximation to RMS or omission of SiLU. All GPU numerical and timing claims are pending actual runs.

## Kaggle execution

In the existing V3 Kaggle notebook, attach this archive as a dataset. Copy its `experiments` directory into the existing `/kaggle/working/GDN-Kernel-Challenge-v3/experiments` (unzip first if Kaggle keeps the ZIP intact). Then:

```bash
python -u experiments/gated_rmsnorm_sweep.py smoke
python -u experiments/gated_rmsnorm_sweep.py controls
python -u experiments/gated_rmsnorm_sweep.py r2
python -u experiments/gated_rmsnorm_sweep.py r3
python -u experiments/gated_rmsnorm_sweep.py r4
python -u experiments/gated_rmsnorm_sweep.py r5
python -u experiments/gated_rmsnorm_sweep.py r6
python -u experiments/gated_rmsnorm_sweep.py full
python -u experiments/gated_rmsnorm_sweep.py adaptive
```

Alternatively `all` runs all 33 quick configurations; successful matching reports can be resumed without retiming, `--force` reruns. No cached results are used inside kernels. `full` selects the top three aggregate candidates, per-shape winners, and organiser control. Inspect results in `benchmarks/gated_rmsnorm/summary.csv`, per-run JSON/logs, and `manifest.json`. Review measured speedups and absolute latencies; don't infer a causal bottleneck from a single close timing. All experiment stages use independent workspace `experiments/gated_rmsnorm_workspace/submission` and leave production untouched.

## Finalist verification

Choose a named full-mode candidate after inspecting the leaderboard. Replace `WINNER` with its exact name, no extension. All GPU tests must pass before committing.

```bash
python -u experiments/gated_rmsnorm_sweep.py repeat --name WINNER --repeats 2
python -u experiments/gated_rmsnorm_sweep.py audit --name WINNER
python -u experiments/gated_rmsnorm_sweep.py ptxas --name WINNER
python -u experiments/gated_rmsnorm_sweep.py promote --name WINNER
python -u experiments/gated_rmsnorm_sweep.py e2e
```

Promotion requires passing repeats and an audit for the same configuration/fingerprint. Audit checks 64 cases including empty/odd/offset rows, a non-default CUDA stream, changed eps, and finite input scales/gate range. `ptxas` is optional and targets T4 (`sm_75`). Promotion copies selected source files, saves the V3 solution backup, and appends only the V4 override. `e2e` runs all four optimised slots and the official full backbone comparison; writes `benchmarks/v4_combined_final.json`. If regression fails: `python experiments/gated_rmsnorm_sweep.py rollback` restores the V3 wrapper. No promotion or combined validation has been run during package generation.

Optional warmed memory reference: `python experiments/gated_rmsnorm_bandwidth.py`. This is not the evaluator's cold-cache timing, nor a hard limit. No Nsight counter permissions required.

## Local export after successful validation

Export `my_submission/solution.py`, `my_submission/kernels/gated_rmsnorm/`, `experiments/gated_rmsnorm/`, `experiments/gated_rmsnorm*.py`, `benchmarks/gated_rmsnorm/`, `benchmarks/v4_combined_final.json`. Exclude `.build`, `.so`, `__pycache__`, and the experiment workspace. Create `kernel/gated-rmsnorm` from `gdn-decode-final` locally once V3 is committed; commit/tag after official combined PASS. The final one-page documentation PDF is deferred until measured winner and verified performance are known.

## Local static validation

Python source and generated integration wrappers parsed. CPU emulation checked 61 geometry/formula cases (including scalar fallback) and 549 row-coverage cases. These are not CUDA compilation or GPU execution. No local nvcc or CUDA GPU is available. The first Kaggle smoke run is the compilation gate.

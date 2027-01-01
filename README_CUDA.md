# V5 — native CUDA round 1

Three families, seven configurations. Earlier Triton reports and V4 submission remain unchanged. `c1` replaces only input preparation (FP32); `c2` uses FP32 factor construction plus native split state propagation and output reconstruction; `c3` also fuses decay-weighted Gram construction and RHS preparation with WMMA, retaining PyTorch FP32 triangular solves. The native path uses FP16 matrix operands, FP32 recurrent state and FP32 WMMA accumulation. The experiment is not a claim of faster performance until the evaluator passes. Sources compile for the current GPU via the handout's `gdnbench.cuda` helper. No Triton dependency in the new package. GPU compilation and timing have not been performed locally.

Run from repo root:

```
python -u experiments/gdn_prefill_cuda_sweep.py c1
python -u experiments/gdn_prefill_cuda_sweep.py c2
python -u experiments/gdn_prefill_cuda_sweep.py c3
python -u experiments/gdn_prefill_cuda_sweep.py profile --name c3_native_c32_w2
```

Results: `benchmarks/gdn_prefill_cuda`. The production submission is not touched by sweeps. Promotion requires a passing full run, repeated full evaluation, extra audit and speedup >1; combined validation must be run afterward. Original mathematical formulation credited to Yang et al., Gated Delta Networks (ICLR 2025), and the handout. The native recurrence materializes half precision state snapshots, trading additional memory for chunk-level parallel output computation. No hardware measurements are included in this package.

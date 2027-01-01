# V5 CUDA Round II — native triangular solve

Round I's C32/W2 synthetic largest-shape profile: preparation 1.964 ms, Gram/transforms 4.159 ms, triangular solve/pack 17.498 ms, recurrence packing 0.002 ms, propagation 6.963 ms, reconstruction 3.687 ms. Focus: replace FP32 torch triangular solve and output packing with a native CUDA unit-lower triangular solver. The validated Round I prep, Gram and recurrence sources are copied unchanged. Previous experiment reports and V4 production solution remain untouched.

Each CTA handles a chunk and 64 or 128 independent RHS columns. Three FP32 methods: register-resident right-looking elimination, shared-memory right-looking elimination, and left-looking substitution. All write U in FP32 and W in FP16 directly. Each column is owned exclusively by one thread; synchronization only for the shared L initialization (and shared RHS initialization for right-looking). C4 tests 6 configurations with chunk=32 and 2 recurrence warps. C5 tests 7 additional geometries using the register solver; skip/reconsider if this solver loses in C4. A matched C3 control is available.

From repository root:
```
python -u experiments/gdn_prefill_cuda_r2_sweep.py control
python -u experiments/gdn_prefill_cuda_r2_sweep.py c4
python -u experiments/gdn_prefill_cuda_r2_sweep.py c5
python -u experiments/gdn_prefill_cuda_r2_sweep.py profile --name c4_c32_w2_register_t64_r4
```
Reports: `benchmarks/gdn_prefill_cuda_r2/`. `full`, `repeat --name <full-name>`, `audit --name <full-name>`, `promote --name <full-name>`, `e2e` available. Promotion requires passing full results, repeat and audit. Round II fixes an undefined-variable error in the previous runner's promotion path. No production changes before promotion.

Local checks: 54 CPU-emulated triangular solve and output packing checks, Python syntax and 17 integration wrappers. These are not GPU validation. CUDA compilation, SM75 register usage and correctness on real activations pending. Register solver may spill; compiler diagnostics and measured timing determine whether to retain it. No new external dependencies. Mathematical formulation credited to Yang et al. (Gated Delta Networks, ICLR 2025) and challenge reference.

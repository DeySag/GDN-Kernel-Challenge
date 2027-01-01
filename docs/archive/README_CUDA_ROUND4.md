# V5 CUDA Round IV — intermediate materialisation reduction

C4 remains the validated control. C8 removes the FP32 RHS buffer by generating its two halves inside the independent-column triangular solver, and computes forward/backward decay once per row in the factor stage. C9 uses the existing WMMA products but reconstructs each chunk's output on-chip before updating state, eliminating global Snap and VN buffers. C10 combines both. C9 intentionally trades chunk-parallel output work for reduced traffic; it is an experimental alternative, not an assumed improvement. U remains FP32; W, Qd, Kd, P and local WMMA operands remain FP16; final state is FP32 and outputs BF16.

At B1/T16384/H16/C32, RHS is 256 MiB, Snap 256 MiB, and VN 64 MiB. These are logical allocation sizes, not measured DRAM bytes. Removing each buffer eliminates its logical write and read.

## Run in existing Kaggle workspace
Extract the archive at the repository root (the same root containing handout and my_submission). Keep the promoted V4 base. The runner uses the unmodified official evaluator and independent reports in benchmarks/gdn_prefill_cuda_r4.

```sh
python -u experiments/gdn_prefill_cuda_r4_sweep.py control
python -u experiments/gdn_prefill_cuda_r4_sweep.py c8
python -u experiments/gdn_prefill_cuda_r4_sweep.py c9
python -u experiments/gdn_prefill_cuda_r4_sweep.py c10
```

For quick profiling, pass `profile --name <candidate>`; for full confirmation use `full`, then `repeat --name <candidate>_full`, `audit --name <candidate>_full`, `promote --name <candidate>_full` and `e2e`. Do not promote a candidate before comparing its full results with C4. GPU correctness is required.

Local validation: Python syntax and all nine integration wrappers checked; CPU algebra/layout emulation passed 36 independent RHS/solve comparisons and 54 recurrence/output comparisons across chunk sizes 16/32/64. CUDA compilation, performance and race/correctness checks on the actual GPU remain pending. No claim of speedup is made before measurement. C1/C2/C3/C4/C6 source files copied unchanged from Round III; new CUDA implementations are isolated in c8_fused_rhs.cu and c9_fused_recurrence.cu.

# V5 CUDA Round V — state operand reuse and chunk-local factors

Round IV C10 W2 is the confirmed fallback (5.6329x full; 3.3667 / 6.9211 / 13.5926 ms). Round V isolates two changes and tests their combination. The two C10 controls retain the original Round IV CUDA sources.

- C11: each warp loads the incoming state B fragment once and uses it for both W*S and Qd*S. Store Qd*S in an additional FP32 shared array (2 KiB for C32); reconstruct using the saved accumulator and P*VN. This does not reduce Tensor Core arithmetic, but avoids the second incoming-state fragment load. It may increase live registers and shared-memory pressure.
- C12: separate warp groups compute W*S and Qd*S concurrently; useful for C32/W4 where the old two projection loops had only two active warps each. This variant does not share B fragments across warp groups.
- C13: one block per chunk builds the same decay-weighted Gram products and directly solves both RHS groups. The strictly lower L matrix resides in padded, transposed shared memory; no global L tensor or RHS tensor. Two launch sizes, 128 and 256 threads. For B1T16384/H16/C32, L previously allocated 32 MiB; removal saves 64 MiB of logical write/read traffic, not measured DRAM traffic.
- C14: combines C11 or C12 with C13.

All variants preserve FP32 recurrent state and accumulation, FP16 WMMA operands, FP32 U, BF16 output and final FP32 state. All launch on the caller's current stream. Tails retain the existing padded chunk semantics. C13 supports C16/C32; the sweep tests C32 only. No evaluator changes, input changes, result caching or benchmark-specific dispatch.

## Run
Extract at repository root containing handout and promoted V4 my_submission. Separate experiments and reports under `experiments/gdn_prefill_cuda_r5_workspace` and `benchmarks/gdn_prefill_cuda_r5`.

```sh
python -u experiments/gdn_prefill_cuda_r5_sweep.py all
python -u experiments/gdn_prefill_cuda_r5_sweep.py full
```

The `all` stage runs both controls, C11 (3), C12 (2), C13 (2), C14 (2). To isolate a group use `control`, `c11`, `c12`, `c13` or `c14`. `full` selects the three best quick candidates and any additional per-shape winners. Re-run R4 independently if needed to confirm the C10 fallback. `profile --name <quick config name>` uses fixed synthetic seed, eight warmups, nine stage timing repetitions and nine whole-call timings. Do not compare synthetic stage medians directly to official real-activation timings. Use `repeat --name <full result name>`, `audit --name <full result name>`, `promote --name <full result name>`, `e2e` only after comparing full results to the R4 fallback. Promotion requires passing repeats and the audit.

## Local validation and limitations
24 CPU-emulated factor/solver comparisons and 60 CPU-emulated recurrence/output comparisons passed, including tile assignment checks. All 11 generated integration wrappers and all Python sources compiled as Python syntax. The seven previous CUDA source files are byte-for-byte unchanged. There is no local CUDA compiler or GPU; new CUDA kernels have not been compiled or tested for numerical correctness, races, register allocation or speed. No performance gain is assumed. The original C10 fallback is retained.

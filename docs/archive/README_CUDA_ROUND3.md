# V5 CUDA Round III — warp-owned MMA recurrence

Round II's leading configuration is C32/W2/register/T128/R4, 4.2438x quick, 10/10. Its synthetic B1T16384 profile shows 7.284 ms state propagation and 4.026 ms reconstruction (57.0% of 19.846 ms total). Round III keeps the existing preparation, factor and triangular-solve sources unchanged. It is a separate experiment package, not a production promotion.

## Architecture

`c6_warp_mma.cu` uses the documented NVIDIA `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` instruction (SM75+) with explicit fragment mapping. One warp owns a 128x8 FP32 state tile (32 persistent FP32 values per lane). Operands are rounded to FP16 as in C4, with FP32 MMA accumulation and FP32 state update. A shuffle path rearranges half-pairs from accumulator layout into the B-operand layout; an alternative stages the same operands in warp-private shared memory. There are no CTA-wide barriers in the new recurrence. Direct reconstruction maps one warp to a 16x8 output tile. Tile-major snapshots/VN store contiguous 8-column tiles rather than strided row-major tiles; both new kernels must be selected to use this layout. Buffer sizes are unchanged. C4's original WMMA implementation is retained as a control.

Reference for instruction and fragment mapping: NVIDIA PTX ISA https://docs.nvidia.com/cuda/archive/10.2/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma (section 9.7.13.4.2 in that edition). Original GDN/WY equations credited in the existing package.

## Run from repository root

```
python -u experiments/gdn_prefill_cuda_r3_sweep.py control
python -u experiments/gdn_prefill_cuda_r3_sweep.py c6
python -u experiments/gdn_prefill_cuda_r3_sweep.py c7
```

- `control`: remeasure the Round II winner in the new environment.
- `c6`: four recurrence configurations, retaining WMMA output reconstruction.
- `c7`: six output and intermediate-layout variants, including a WMMA-recurrence/direct-output control, and C16 comparison.
- `profile --name NAME`: stage profile of the named static configuration.
- `full`, `repeat --name NAME_full`, `audit --name NAME_full`, `promote --name NAME_full`, `e2e`: existing evaluator-driven finalist workflow. Only promote after passing full, repeats and audit. Compare against Round II full results before promotion. Results are isolated in `benchmarks/gdn_prefill_cuda_r3`.

The previous solution remains unchanged unless explicitly promoted. CUDA source compilation occurs on the actual GPU through the supplied loader. First compilation may take longer than ordinary benchmark runs. If compilation fails, send the compiler error; no need to run all the remaining configs.

## Validation and limitations

`python experiments/gdn_prefill_cuda_r3_validate.py` passes 20 shuffle checks, packed-layout checks and 48 CPU recurrence/output chunk comparisons. All 11 generated integration wrappers parse successfully. These are CPU mathematical/indexing checks, not GPU correctness tests or instruction-rounding emulation. No local CUDA compiler/GPU was available; actual register allocation, compilation, correctness and speedup are unverified. The 32 persistent FP32 elements per thread are a design count, not a compiler register count. The new path is not guaranteed to beat C4.

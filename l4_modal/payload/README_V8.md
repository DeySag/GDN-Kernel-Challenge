# V8 — final L4 architecture-adaptation sprint

**Status: candidate, not L4-validated.** V7 remains the measured Tesla T4 result (5.25× end-to-end on its four development scenarios; 58/58 kernel checks). No L4 speedup, throughput, score, or correctness measurement is claimed for V8.

The package is additive. The original `my_submission/` is not overwritten. `my_submission_v8/` is a complete submission, with the exact 26 files from the V7 tag (`48a2abb9ed311472543eb7a2c08015257bd55f5e`), except that the original entrypoint is preserved byte-for-byte as `v7_solution.py`. V8's new entrypoint selects the appropriate code by device architecture and tensor dimensions, not benchmark inputs or outputs.

## 1. Changes and engineering rationale

The organizers' scoring document targets NVIDIA L4, SM89, with 24 GB memory, much higher dense Tensor Core throughput and L2 capacity than T4, but slightly lower nominal external-memory bandwidth. Correctness is a hard gate: do not sacrifice it for theoretical performance.

| Area | V8 design | Why |
| --- | --- | --- |
| Conv1D prefill and decode | Exact V7 implementation | Already highly optimized, primarily memory-traffic limited; avoid speculative retuning without device measurements. |
| GDN decode | For B≥8 and supported layout: 256-thread CTAs, 2 per head, each owning 64 of 128 value columns; vector FP32 state accesses; pair row groups using warp shuffles; reuse shared reduction scratch. Small B retains V7. | More independent blocks and smaller synchronization groups, while reading/writing each FP32 state element once. Shared allocation reduced in source; actual ptxas registers and occupancy remain to be measured. |
| GDN prefill | Preserve C32 extended-WY, FP32 solve and FP16 WMMA/FP32 accumulation. Use two recurrent warps for short independent recurrences when grid parallelism is ample; retain four otherwise. Cap simultaneous factor-workspace tokens near 32,768 by splitting only independent batch sequences. | Large scoring batches stress scratch memory and occupancy. This does not introduce temporal boundaries or alter recurrence algebra. |
| Gated RMSNorm | Large-row workloads use established 128-thread/4-warp, vector-4 V7 kernel instead of one-warp CTAs. Small workloads retain existing dispatch. | Ada permits 24 resident blocks and 48 warps per SM; one-warp CTAs hit the block limit before the warp limit. Four-warp CTAs may improve latency hiding, subject to actual registers and bandwidth. |
| Backbone projections | Retain V7 packed GEMMs and native BF16 on SM89. | Ada Tensor Cores natively support BF16; T4 conversion choices should not be imposed on L4. |
| Residual RMSNorm | New width-templated kernel retains the BF16-rounded residual in registers through FP32 RMS reduction, rather than reloading the intermediate. | Avoids one read of per-token hidden activations. Keeps V7 rounding boundaries and zero-centred scaling. |
| Final layer | Last-position-only post-attention norms and MLP when last logits alone are requested. Attention, convolution, recurrent states and KV histories for all prompt positions are still computed. | Eliminates work that cannot affect returned logits or future caches; GEMM shape differences may change FP rounding. |
| Backbone CUDA Graphs | New Ada path: preserve BF16 KV, group queries by their KV head without explicitly replicating K/V, padded fixed-capacity mask, two-step eager-vs-graph audit with original cache restoration and genuine eager fallback. | Avoids repeated KV expansion and launch overhead. Mask may prevent some fused SDPA backends; performance and graph acceptance require GPU validation. |

Why we avoided FP8, low-bit state, entirely new WMMA math, aggressive approximate transcendentals, or untested asynchronous pipelines: one incorrect kernel or end-to-end result can forfeit all associated points. The stronger strategy is to retain existing numerical boundaries and introduce a limited set of architectural changes with clear controls.

## 2. Analytical estimates (not measurements)

The quantitative model is in `experiments/l4_v8/roofline.py` and `analytic_report.json`. It assumes peak 300 GB/s DRAM bandwidth, 121 TFLOP/s dense FP16/BF16 Tensor Core throughput, 30.3 TFLOP/s FP32, and 48 MiB L2. L4 vs T4 DRAM bandwidth is 300 vs 320 GB/s; dense FP16 is 121 vs 65 TFLOP/s.

| Scoring workload | Minimum modeled tensor bytes | Ideal time if transferred to/from DRAM |
| --- | ---: | ---: |
| GDN decode B64 | 135.27 MB | 0.451 ms |
| GDN decode B512 | 1082.16 MB | 3.607 ms |
| GDN prefill B64×512 | 603.98 MB | 2.013 ms |
| GDN prefill B1×16384 | 269.48 MB | 0.898 ms |
| Gated RMSNorm N1,048,576 | 805.31 MB | 2.684 ms |

These calculations omit some additional traffic and compute; cache-hit traffic does not have to reach DRAM. They are not absolute timing guarantees. For GDN decode B512, the FP32 state alone is 512 MiB, so reading and writing it dominates the traffic. The modeled static shared allocation of 512-thread D9 vs 256-thread Ada variant is approximately 17,932 vs 3,336 bytes. These are source-level estimates rather than ptxas measurements. At B64×1024, the modeled overlap of prefill factor tensors decreases from approximately 2,120 to 1,060 MiB per group; the entire process still requires other buffers and model memory.

Public architecture references:
- NVIDIA Ada GPU architecture whitepaper, Appendix D (T4 / L4): https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf
- NVIDIA Ada tuning guide (occupancy limits): https://docs.nvidia.com/cuda/ada-tuning-guide/index.html
- PyTorch SDPA API (mask and GQA semantics): https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html
- Challenge GPU and Scoring document, sections 3.1–3.2 (provided by organizers).

## 3. Install and validate locally (no GPU hours)

From WSL, download this ZIP to the normal Windows Downloads folder, then:

```bash
cd ~/GDN-Kernel-Challenge
git status --short
unzip -n /mnt/c/Users/sagni/Downloads/GDN_V8_L4_Final_Sprint.zip
python experiments/l4_v8/verify_sources.py --v7 my_submission
python experiments/l4_v8/test_offline.py
python experiments/l4_v8/offline_compile.py --arch sm_89
```

NumPy is required for the CPU math checks (install into your existing venv if absent). The compile-only script needs nvcc with SM89 support and a suitable host compiler, not a CUDA device, not PyTorch or model weights. It compiles the two new native libraries plus the V7 ctypes CUDA libraries with the original flags. V7's two PyTorch C++ extensions (v65_norm/v66_swiglu) need an actual compatible PyTorch build and are not included in that standalone compile-only check. Inspect `benchmarks/l4/v8_compile/sm_89/report.json` and per-library logs, especially register and spill counts. To compile only new native libraries, use `--new-only` instead of full compile.

Offline suite: 12/12 passed in the development workspace; all 26 original Git blobs verified; Python AST checks passed. No nvcc or GPU was available in the development workspace itself. The SM89 compile is therefore **pending**, not passed. The supplied script deliberately records failures and returns a nonzero code.

## 4. Optional T4 audit: only the changed paths

Restore the Kaggle T4 environment (existing handout, weights cache, and Python dependencies). Extract this ZIP at the root of your restored repository. Do not rerun V7 baseline benchmarks, since V8 auto mode deliberately selects the original V7 on T4. Instead run:

```bash
python -u experiments/l4_v8/gpu_audit.py --profile portable --scope all \
  --out benchmarks/l4/v8_t4_portable_audit.json
```

Portable mode intentionally enables the new schedules, native decode and residual norm, and last-position MLP on T4, but not the Ada-only graph and not Ada's BF16 Tensor Core behavior. It compares the changed math with the organizer's reference, checks an unaligned contiguous FP32 state, sequential recurrence, odd shapes, and development model logits. It is a correctness test, not a performance benchmark. The full large-shape audit (`--large`) should be reserved for L4 due to the T4's smaller memory. If a new library silently falls back at initialization, the native-availability audit explicitly fails rather than reporting that the new kernel passed.

If the session expires, save JSON output and download it before restarting. No result is claimed from this audit until it is actually executed.

## 5. If L4 access becomes available

Transfer the candidate directory, the original handout with its data and evaluator, and this experiment folder. Use a CUDA-compatible PyTorch installation and cached Qwen/Qwen3.5-0.8B weights, identical to the organizers' setup where possible. Verify the actual GPU with `nvidia-smi`.

The fresh runner covers the announced scoring shapes, including 64×512 GDN prefill, B512 GDN decode, million-row RMSNorm, B8×4096 model prefill and B64×1024-context model decode. It preserves the supplied handout on disk and reuses the official baseline/reference, correctness helper and kernel timing functions. For decode it times all 32 steps together, with three rounds and the median timings; prefill uses 11 rounds. It saves progressive reports; it is **a development approximation, never the official final score**.

Run **one** full development benchmark first, with legacy checks included but not legacy timings:

```bash
python -u experiments/l4_v8/run_l4.py --legacy-checks \
  --out benchmarks/l4/v8_l4_final.json 2>&1 | tee v8_l4_final.log
```

Look for `V8_NATIVE_READY` for both new native libraries and `V8_GRAPH_READY` at decode sizes. `V8_GRAPH_FALLBACK` indicates real eager decode is being used; it is not a graph performance result. Reports contain individual times (ms per 32 decode steps, not per step), measured speedups over the L4 reference, correctness and errors. The official competition score is relative to fastest correct competitors, not the geometric mean speedup.

Only if there is a regression, error, or remaining targeted optimization question, isolate one profile or slot. Examples:

```bash
# Compare candidate GDN decode vs V7 control only if the first run warrants it.
python -u experiments/l4_v8/run_l4.py --profile v7 --scope kernels --slots gdn_decode \
  --out benchmarks/l4/v7_l4_decode_control.json
# Isolate eager backbone if graph capture is the problem.
GDN_V8_DISABLE_GRAPH=1 python -u experiments/l4_v8/run_l4.py --scope e2e \
  --out benchmarks/l4/v8_l4_eager.json
```

Do not use T4 speedups to estimate a competition L4 score. If there is no L4 access, submit the architecture-adapted source only after the local compile check and as much T4 correctness testing as possible. There is still real risk of L4-specific numerical drift, unsupported compiler/runtime behavior, memory pressure, or slower execution. The organizers' hidden correctness evaluation is authoritative.

## 6. Profiles and rollback

Default profile `auto`:
- SM89: candidate kernels and backbone. A native candidate that cannot be built falls back to V7 prior to execution. Runtime kernel errors propagate; we never retry a possibly mutated state. Graph setup checks output and recurrent/KV state, restores original prompt state, and uses eager decode if its audit fails.
- SM75/other: V7 unchanged.

`GDN_V8_PROFILE=v7` selects the frozen original; `kernels` and `backbone` isolate one component on SM89, and `portable` is explicitly a development-only correctness path. `GDN_V8_DISABLE_GRAPH=1` disables new graph capture. On SM89 the candidate graph path uses automatic SDPA dispatch instead of mandatory new backend assumptions.

To commit without replacing the validated default:

```bash
git add my_submission_v8 experiments/l4_v8 README_V8.md
git diff --cached --stat
git commit -m "V8: Add SM89 architecture-adapted GDN kernels and backbone"
```

Submit `my_submission_v8/` if V8 is the chosen entrypoint. If the submission interface specifically requires the name `my_submission/`, create a **separate staging tree** or ZIP with that directory name; do not overwrite your local frozen V7 until explicitly committed. Include no compiled libraries, model weights, benchmarks, secrets, or environment caches in the evaluator artifact. The ZIP is a source package, not a scored submission report.

## 7. File map

- `my_submission_v8/solution.py`: official slot signatures and dispatch.
- `my_submission_v8/v7_solution.py` and original sources: immutable V7 fallback.
- `my_submission_v8/v8_policy.py`: pure scheduling rules.
- `my_submission_v8/v8_native.py`: optional native APIs, layout guards and build-failure fallback.
- `my_submission_v8/v8_backbone.py`: Ada backbone, final-position optimization and graph audit.
- `my_submission_v8/kernels/ada/`: native GDN decode and fused hidden RMSNorm.
- `experiments/l4_v8/`: verification, offline compiler, mathematical tests, GPU correctness audit, L4 runner, analytical results and provenance.

# V5 — GDN Prefill, initial experimental round

Derived from the challenge handout `gdnbench/reference.py` and Yang et al., *Gated Delta Networks: Improving Mamba2 with Delta Rule*, ICLR 2025. No FLA source code is copied. Uses PyTorch and Triton (as shipped with CUDA PyTorch on Linux). No global precision-setting changes, no caching results, no changes to the evaluator. Inputs are read only; output BF16 and final state FP32. The V4 solution is preserved until explicit promotion.

## Setup

Copy `experiments/` into the existing V4 project root (the Kaggle working directory may still be called `GDN-Kernel-Challenge-v3`). If the session expired, first restore `handout/` from the original dataset and the **entire** `my_submission/` from `v4_final.zip`; do not restore an earlier solution in its place. The model snapshot must be available to the handout (`GDN_MODEL_PATH` or HF cache). Run with GPU enabled. Triton JIT must be tested on the actual T4.

## First round

```
python -u experiments/gdn_prefill_sweep.py smoke
python -u experiments/gdn_prefill_sweep.py p1
python -u experiments/gdn_prefill_sweep.py p2
python -u experiments/gdn_prefill_sweep.py profile --name p2_c64_v32_w4
python -u experiments/gdn_prefill_sweep.py p3
python -u experiments/gdn_prefill_sweep.py p4
python -u experiments/gdn_prefill_sweep.py p5
```

Start with smoke and review the output; do not blindly run all groups. `p1` contains 4 FP32 controls (C=32/64/128, split RHS at 64). `p2` has 9 configurations (persistent chunk recurrence; chunk size, value tile, warps, and one compensated state operand). `p3` has 4 fused preparation variants. `p4` has 4 fused Gram variants. `p5` has 4 nilpotent-series inverse variants, restricted to C<=64. `all` runs all 25 configurations, but staged testing is preferred. Reports, errors and timings are in `benchmarks/gdn_prefill/`. Developer-only stage timing uses warmed synthetic data, not the official timing protocol.

## Full validation (only after reviewing first-round results)

```
python -u experiments/gdn_prefill_sweep.py full
python -u experiments/gdn_prefill_sweep.py status
python -u experiments/gdn_prefill_sweep.py repeat --name NAME_full --repeats 2
python -u experiments/gdn_prefill_sweep.py audit --name NAME_full
python -u experiments/gdn_prefill_sweep.py promote --name NAME_full
python -u experiments/gdn_prefill_sweep.py e2e
```

Select a passing full candidate, not a quick result. Audit covers odd lengths, offset-contiguous inputs and non-default CUDA streams. The official evaluator verifies real model activations and final state. Standalone precision success does not guarantee E2E correctness; use the full combined regression after promotion. Rollback restores the V4 solution.py backup. Production integration imports only the chosen implementation's modules. If the first-round timings suggest further opportunities, add new experiments before promotion.

## Mathematical notes

Gated recurrence: Sbar=exp(g)S; delta=beta(v-Sbar^T k); S=Sbar+k delta^T; o=S^T q. Within a chunk let G be the cumulative log-decay. L_ij=beta_i (k_i^T k_j) exp(G_i-G_j) for i>j. Solve (I+L)[U,W]=[beta*v,beta*k*exp(G)]. With P_ij=(q_i^T k_j)exp(G_i-G_j) for i>=j, Qd=q exp(G), Kd=k exp(G_last-G), cd=exp(G_last): Vnew=U-W S, O=Qd S+P Vnew, Snew=cd S+Kd^T Vnew. Padding tokens have zero q,k,v,beta,g. Each value-column tile has independent recurrence with the same factors, so persistent CTAs can retain FP32 state across chunks. FP16 is used as the matrix operand precision for Tensor Cores on T4; the official evaluator is decisive for accuracy.

P5 tests (I+L)^-1 = product of (I+M^(2^j)), M=-L, with j=0..log2(C)-1. A CPU arithmetic simulation at C=128 failed tolerances on one synthetic case, so no C128 doubling experiment is included. This is not an established stable replacement for the FP32 triangular solve.

## Local checks and limitations

Python syntax and 25 generated wrappers checked. Four FP32 controls were tested against the actual handout reference on CPU across five synthetic shapes (20/20 passed). The container has no CUDA GPU or Triton, so all GPU compile, timing and real activation tests remain pending. Mixed precision is experimental; no promised speedup. Source references: https://proceedings.iclr.cc/paper_files/paper/2025/hash/4904fad153f6434a7bcf04465d4be2cc-Abstract-Conference.html and https://triton-lang.org/main/python-api/generated/triton.language.dot.html. The production FLA implementation is a useful future comparison; this code does not depend on it.

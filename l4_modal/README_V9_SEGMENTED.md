# V9 segmented graph experiment (L4 only)

The previous probe showed bitwise identical graph vs static replay for all
supported masked layouts, but roughly 1–1.4% logit relative L2 error vs dynamic
eager, because masked SDPA selected a different backend. No candidate passed
the existing V8 audit. V9 keeps the dynamic eager GQA call and captures the
surrounding operations in multiple graphs. The five V8 kernels are unchanged.

## Run
Extract into the existing repository, where l4_modal/payload already includes
the original handout and V7/V8. Do not overwrite or promote those submissions.

    cd ~/GDN-Kernel-Challenge/l4_modal
    python payload/experiments/l4_segmented/test_sources.py
    modal run modal_l4_segmented.py

Uses the already prepared model snapshot and existing Modal result/weight
volumes. No checkpoint download or prepare is needed. L4 only. The test runs
only B1/context4096 and B64/context1024. A two-step prefill audit must pass,
then eight independent steps and every state tensor must pass the same V8
thresholds. Compare three paired 32-step medians vs identical V8 eager on
restored cache. Full organizer dev top-1/KL correctness is evaluated only if
at least one case exceeds 1.03x relative to eager. That check is a development
test, not hidden evaluation. No unchanged kernel or prefill benchmarks.

## Interpretation
V9_SEGMENTED_READY means two-step local gate passed, not promotion.
V9 TRAJECTORY PASS is independent eight-step validation.
V9 DECODE reports milliseconds per 32 steps, relative to V8 eager (NOT
organizer baseline).
V9_SEGMENTED_FALLBACK means graph discarded and original cache restored.
The completion line and JSON distinguish eligibility, timing and organizer
dev correctness. Retain V7 and V8 until V9 is shown to work and a winning
combination is compared with V7 in a final paired run. A positive result in
one case alone is not sufficient for unrestricted promotion.

## Limitations
Source control and Python syntax verified locally. No L4 or PyTorch runtime
available in the authoring environment; CUDA capture, memory consumption,
numerical equivalence and latency remain to be tested. Separate graphs have
independent pools for safety; seven graph launches plus six eager SDPA calls
may still be too expensive relative to eager, particularly at B64.

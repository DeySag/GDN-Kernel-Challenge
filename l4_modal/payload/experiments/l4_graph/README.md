# V8 L4 Graph Sprint — probe 1

This is an additive experimental package. It has no changes to the frozen V7,
V8 or handout files, and does not claim that any replacement graph works yet.

Extract the ZIP at the root of the repository containing the existing l4_modal/
directory (not inside that directory), with unzip -n. It adds only a separate
Modal entrypoint and experiments/l4_graph. Use the previously prepared
qwen35-weights and gdn-l4-results volumes. No repeat model download, V7 baseline
or full V8 benchmark is required.

    cd ~/GDN-Kernel-Challenge/l4_modal
    modal run modal_l4_graph.py

The job runs on one NVIDIA L4, with a 30-minute maximum function timeout.
Two cases: B1 after T4096 and B64 after T1024. Each gets one actual V8 prefill,
then exact restored state snapshots for all candidates.

Modes:
- grouped_auto: original V8 method, unmodified.
- native_auto: original BF16 query/KV head layout, native GQA, masked capacity.
- grouped_efficient: grouped query rows, forced efficient SDPA.
- expanded_efficient: physically repeated BF16 keys/values, forced efficient SDPA.
- native_cudnn: native GQA with cuDNN SDPA, if supported by software/hardware.

Optional grouped_math is a numerical control, not an assumed fast candidate.
Use only if requested after seeing the first results.

Each candidate is independently evaluated:
1. Isolated masked SDPA versus dynamic GQA on synthetic tensors; operator
   selection (if CPU profiler is available), normalized error.
2. Static eager versus genuine dynamic eager decode from restored prompt state.
3. Captured/replayed versus both eager paths, two distinguishable tokens,
   comparison of all conv/SSM/KV states. Original V8 normalized logits and
   all-row tie-aware top1 thresholds are unchanged. Extra exact-static
   replay tolerance checks match the original V7 graph audit.
4. For accepted layouts only, additional independent eight-step trajectory
   (aggregate top1/KL and all state tolerances). These comparisons are
   against V8 dynamic eager, not the organizer's model.
5. Only after passing those checks, run paired 32-step decode timings on the
   same initial cache, with distinct inputs in each of three rounds.
   Both event and wall timing are saved. These are targeted diagnostic
   measurements, not end-to-end scores.

A layout's eligibility is not production promotion. Final candidates require
full organizer development correctness and full scoring-shape validation.
A report with zero eligible modes is a successful diagnostic completion, not
evidence that graphs are validated.

Local output: l4_modal/results/<timestamp>_graph_probe_<id>/report.json and
evaluation.log. Remote persistence: gdn-l4-results volume, same run folder.
The script checks that all 32 V8 source SHA256 hashes still match the original.
The original V8 graph is exercised verbatim; experimental modes share its
projection, RoPE, cache write, mask and output gate.

Optional targeted invocation if requested:
    modal run modal_l4_graph.py --cases b1 --modes grouped_auto,native_auto
    modal run modal_l4_graph.py --cases b1 --modes grouped_math --no-timing

Offline tests: 3/3, including mathematical equivalence in NumPy of all six
layouts on nine batch/head configurations, nonzero masked tails, original
strict gate behavior and atomic report writes. No CUDA execution or Modal
launch was performed in the development workspace.

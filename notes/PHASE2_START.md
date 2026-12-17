# Phase II startup — V5 to backbone optimisation

## Freeze and baseline

- V5 integrated main commit: `137cced3943f841d63cfab55d7ea4bf6e59ac5f4`.
- Existing `part1-final` tag points to the V5 feature commit prior to the merge. Leave both untouched.
- New development branch: `phase2/backbone`. No kernel or submission changes in this setup commit.
- Required: writable checkout, organiser handout with `evaluate.py`, `gdnbench/`, `data/`, model weights, PyTorch and nvcc. Use the organiser-prescribed software versions for the L4. The handout is not tracked here.
- Run on an already authorised L4 research machine. The runner does not allocate cloud resources, configure billing, or download credentials. If only a T4 is available, use it for development and label its results T4.

## Start from an existing clean clone

```bash
git fetch origin
git switch --track origin/phase2/backbone  # first time only
git status --short
git log -1 --oneline
```

If the branch already exists locally, use `git switch phase2/backbone`. If a session expired, restore your usual authorised checkout first. Don't reset or overwrite local changes.

Set a path to the actual handout:

```bash
export HANDOUT=/absolute/path/to/handout
test -f "$HANDOUT/evaluate.py"
test -d "$HANDOUT/gdnbench"
nvidia-smi
nvcc --version
python "$HANDOUT/evaluate.py" --help
```

Read the current `gdnbench/settings.py` and `e2e_bench.py` to establish which scenarios are timed, whether decode uses 32-step rounds, and confirm the handout version. The December 2 evaluator is a development harness, not the final scoring harness. Do not alter it, change thresholds, or patch scoring workloads to claim competition results. If an updated evaluator is unavailable, use the old one and mark the results development-only.

## First run (L4)

```bash
python experiments/phase2/run_bench.py --handout "$HANDOUT" --expect-gpu L4 --label v5_l4_quick --quick --require-v5
python experiments/phase2/run_bench.py --handout "$HANDOUT" --expect-gpu L4 --label v5_l4_full --require-v5
```

Each run saves an isolated timestamped directory under `benchmarks/phase2/` containing metadata, original console log, evaluator JSON and pass/fail information. It records GPU/SM, torch/CUDA/nvcc, Git commit and source hashes. Exit codes are nonzero for failures even if the official evaluator returns zero. Repeat with `--repeat 2` after the first full pass if you need repeatability. Do not use `--share-weights` for scoring-equivalent runs.

If the updated scoring harness is available, add `--require-scoring-shapes` on the full run. This checks labels in the known JSON schema, not methodology or actual hidden test coverage. A different new report schema may need a parser update. Verify units and timing protocol yourself. Quick runs are not score estimates.

If on T4, use `--expect-gpu T4 --label v5_t4_quick` instead. Preserve the hardware distinction. Compare absolute latencies only for matching scenarios and timing units; do not compare old per-step decode to 32-step decode totals directly.

## Official workload checklist

| Slot | Scored workloads |
|---|---|
| GDN prefill | 64x512, 1x16384 |
| GDN decode | 512, 64 |
| Conv1D prefill | 64x512, 1x16384 |
| Conv1D decode | 512, 64 |
| gated RMSNorm | 1048576, 1024 |
| E2E | prefill_b1_t4096, prefill_b8_t512, prefill_b8_t4096, decode_b1_ctx4096, decode_b64_ctx1024 |

The scoring document requires correct outputs on all checks for a kernel. End-to-end is all or nothing. No competitive points can be calculated without the best valid times across teams.

## Phase II first experiment: profile, don't optimise blindly

Use the organiser's diagnostic slot ablation, not the scoring run:

```bash
mkdir -p benchmarks/phase2
python "$HANDOUT/profile_slots.py" "$PWD/my_submission" | tee benchmarks/phase2/v5_slot_profile.log
```

The null-slot profiler estimates the speedup ceiling of optimising only the five slots; its stub outputs are not valid model predictions. Never submit stub kernels, and don't treat its timings as official.

Then profile the actual backbone (synthetic tokens; PyTorch profiling overhead excluded from score):

```bash
python experiments/phase2/profile_backbone.py --handout "$HANDOUT" --kind decode --batch 1 --context 512 --steps 4 --out benchmarks/phase2/v5_decode_b1_trace.json
python experiments/phase2/profile_backbone.py --handout "$HANDOUT" --kind prefill --batch 1 --context 4096 --out benchmarks/phase2/v5_prefill_trace.json
```

Open the JSON traces in a compatible trace viewer; inspect operator table, launch count, GPU gaps, GEMMs, SDPA, cache operations and allocations. Profile at modest shapes first; scale to scoring shapes after establishing memory headroom. Profiler timings are diagnostics only.

## Candidate roadmap

- V6.0: independent control — current SlotBackbone using V5 slots.
- V6.1: concatenate compatible projections that share input (qkv/z/a/b, attention QKV, MLP gate/up where layouts permit); prepack weights once; validate each group independently. Track numerical effects and avoid blindly replacing all GEMMs at once.
- V6.2: preallocate attention KV/cache and remove avoidable conversions, copies and concatenations. Support variable prompt lengths, repeated prefill, B=1–64, up to 256 decode steps. Validate state/caches across token steps.
- V6.3: investigate CUDA Graph decode capture with fixed tensor addresses and dynamic positions represented on device. Ensure warmup/capture cannot advance the actual state twice; invalidate/rebuild on shape/capacity changes and support uncaptured fallback. Correctness before timing.
- V6.4: measure combined pipeline, then choose additional fusion based on the profile. Only after the backbone is stable, retune individual kernels for L4.

For each candidate: one change, one identifier, initial quick E2E correctness and timing, then full E2E, then combined regression when promoting. Keep source and benchmark logs paired with Git SHAs, compare against the same-device V5 reference and keep previous winner if a candidate regresses.

```bash
python experiments/phase2/run_bench.py --handout "$HANDOUT" --expect-gpu L4 --label v6_candidate --scope e2e --quick
```

Use T4 for inexpensive development, L4 for target-specific decisions. Do not enable process-global precision flags or alter the organiser's modules. Follow the rules of the current handout.

## What to send back first

1. GPU and software metadata from the first run.
2. Quick and full evaluator output/JSON (particularly correctness, five kernel times and E2E times).
3. Settings/scenario definitions if scoring labels are missing.
4. Slot profile and operator table for selecting the first V6 experiment.

The files have been syntax-checked and the report gate tested on synthetic reports. GPU execution and the updated handout API must still be validated on the target machine.

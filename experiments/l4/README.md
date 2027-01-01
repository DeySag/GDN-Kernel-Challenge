# L4 campaign: Phase III preparation (24 Dec 2026)

This is a **development** evaluator derived from the supplied November handout
and the organizers' later GPU/scoring PDF. It is not an official replacement,
nor does it predict the competition score. If a new official handout arrives,
use that unchanged for the official validation. Never submit these experiment
scripts as a modification of the organizers' reference.

## What's different

- Original handout files are validated by SHA-256 and never edited.
- The 10 announced kernel shapes are timed using the original correctness,
  numerical tolerances, cold-cache timing and interleaved repetitions.
- The original dev set remains the E2E correctness gate (tie-aware top-1 >= 0.98,
  mean KL <= 0.01). The hidden test set is unavailable.
- Five announced E2E shapes; each decode round uses a fresh seeded prompt,
  prefills outside the timing window, then times all 32 consecutive steps
  together with CUDA events. The reported latency is the median of 3 rounds,
  including quick mode; ratios are ratios of median latencies.
- Prefill uses 11 rounds full / 3 quick, retaining the November handout's
  repetition policy (the updated scoring PDF does not specify prefill rounds).
- Old timed shapes are not redundantly timed. Use --legacy-checks on final
  validation to retain their checks as well as the new shapes.
- JSON reports update after each scenario/slot and record point weights,
  absolute latencies, raw E2E samples, source hashes, GPU and memory metadata.
  The geometric mean is a diagnostic, not the 80-point performance score.

## Local WSL (no GPU or paid time)

From the repository root, extract the zip and run:
```bash
python -m unittest discover -s experiments/l4 -p 'test_*.py' -v
python experiments/l4/stage.py
```
The stage script exports tracked `my_submission/` from `v7.0` (not current
untracked files), the verified handout including the official dev data, and
these scripts to `~/gdn_l4_payload.tar.gz`. No weights, git credentials, virtual
environment, compiled caches, or secrets are bundled. It refuses to overwrite
an existing archive. If handout data is elsewhere use `--data /real/path/to/data`.
If the old handout is missing or altered, restore the original organizer ZIP.

Optional git commit (only these new scripts):
```bash
git add experiments/l4
git commit -m "Prepare L4 scoring-workload development benchmark runner"
```

## On the L4 system, only after provisioning

Choose a Linux CUDA **development** image. Target the organizer's documented
environment (Python 3.12, CUDA 13.0.2, torch 2.14.0). Record actual versions
and check compatibility; do not blindly replace an already suitable image.
PyTorch, safetensors, huggingface_hub, ninja and nvcc must be available; nvcc
must support sm_89. If the installed versions differ, report that difference.

Upload the single archive using the provider's actual SSH/SFTP instructions.
In the server terminal:
```bash
tar -xzf gdn_l4_payload.tar.gz
cd GDN-L4
nvidia-smi
python --version
nvcc --version
```
Use `python experiments/l4/preflight.py --download` after dependencies are
ready. It checks L4, compiler, BF16 and FP16 execution, and downloads the
checkpoint if absent (or uses GDN_MODEL_PATH if set). It does not run an
expensive evaluator. Do not start a benchmark until PREFLIGHT PASS.

## First measurement: unchanged V7, L4

```bash
mkdir -p benchmarks/l4
set -o pipefail
python -u experiments/l4/run.py --label v7_l4_control --quick \
  2>&1 | tee benchmarks/l4/v7_l4_control.log
```

This measures baseline vs V7 once in the new shapes. There is no need for
a separate baseline-vs-baseline run. Send the printed output and report.
Do not prematurely port the T4-specific FP16 projections/head.

## After interpreting the control

Run only the scopes being changed:
```bash
python -u experiments/l4/run.py --label prefill_probe --scope kernels --slots gdn_prefill --quick
python -u experiments/l4/run.py --label decode_probe --scope kernels --slots gdn_decode --quick
```
Add --submission pointing to a separate candidate; without it these would
repeat the same V7 run, so do **not** execute the examples without a changed
candidate. Only benchmark what the new candidate changes.

An optional isolated graph experiment is prepared. Only after the control:
```bash
python experiments/l4/make_candidate.py
python -u experiments/l4/run.py --label graph_probe --submission my_submission_l4_graph \
  --scope e2e --scenarios decode_b1_ctx4096,decode_b64_ctx1024 --quick
```
It changes only the V7 graph capability guard to allow sm_89. The original
graph capture/replay correctness audit is kept; the full dev set runs first.
The graph's FP16 static attention path may be slower, fail capture, or use
more memory on L4. Treat it as an experiment; inspect GRAPH_READY/FALLBACK
and compare latencies. Do not promote based on a single successful capture.

Only after selecting the winning combined candidate, perform a single full
validation with --legacy-checks (no --quick); use the actual winning
submission path, not necessarily the graph-only candidate.

For each report, summarize with:
```bash
python experiments/l4/summarize.py path/to/report.json
```
Replace that path with the actual reported path. Optional --against takes the
actual V7 control report; comparison only makes sense on the matched GPU,
software, checkpoint and protocol, preferably matched quick/full modes.

## Budget

Four hours maximum total rented time, including installation/downloads:
35 min provision/checkpoint/control; 40 min GDN prefill; 25 min GDN decode;
20 min other kernels; 60 min backbone; 35 min combined validation and export;
25 min contingency. The time allocations are estimates, not guarantees.
If provisioning is slow, cut the less important sweeps first. All ten kernel
workloads and five E2E scenarios must be covered by the final combined report.
Export reports as soon as each milestone completes. Check actual billing time
on CloudPe and terminate/deallocate the GPU at the end; closing SSH alone
does not guarantee billing stops.

## Validation status of this package

Python syntax, workload contract, decode-round schedule, prefill-round
schedule and archive builder are tested locally. Actual CUDA execution,
performance and memory use are untested until the L4 is available.

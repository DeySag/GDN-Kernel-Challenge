# L4 final validation — Modal
Run from WSL in your local repository, with its Python environment activated.
The package is self-contained; no GitHub credentials are needed and no repository files are overwritten (it lives under l4_modal).
The supplied development handout and its original data are included unmodified.
The image matches the organizer's specified CUDA 13.0.2 / Python 3.12 / PyTorch 2.14.0 stack.
If that stack fails to build, share the error rather than changing versions independently.

## Before spending
Check Modal Usage & Billing: if available, set out-of-pocket spend limit to $0 and workspace usage budget to a value within the current remaining credits (e.g. $10 total initial usage if no previous spend). Confirm the billing cycle and remaining credits.
Then from this directory:
```bash
python -m pip install -U modal
modal token info
# Only if not authenticated: modal setup
modal run modal_l4.py --stage prepare
```
CPU-only preparation uses no GPU, but CPU/image/storage usage may incur charges. It verifies V7 identity, runs 12 offline tests, compiles both new V8 native libraries for SM89 and downloads the model into the persistent qwen35-weights volume. It records the exact snapshot used. Do not run GPU stages until preparation passes.

## GPU stages
```bash
modal run modal_l4.py --stage audit
modal run modal_l4.py --stage v7
modal run modal_l4.py --stage v8
python compare.py
```
Run one at a time. Stop after failures, preserve the logs, and share them. The audit targets the new kernel paths and sequential state updates, not a repeated timing run. V7 and V8 each run the full development workload once; the runner checks old kernel shapes for correctness without timing those shapes. V7 is the exact tagged source, V8 is the SM89 candidate. Native build fallback and graph fallback must be examined in evaluation.log; a fallback is not proof of candidate-path execution. A numerical pass on development data is not a hidden test pass. No official score can be computed without competitor times.

Reports and logs are extracted to results/<run-id>/ locally, and saved in the persistent Modal Volume gdn-l4-results. GPU function timeout is 40 minutes, CPU timeout 30 minutes. All work uses a single L4 and no parallel GPU jobs. If the local CLI disconnects, list saved runs in the volume with:
```bash
modal volume ls gdn-l4-results /
# Recover a specific run (replace RUN_ID with the exact directory name):
modal volume get gdn-l4-results /RUN_ID ./recovered_RUN_ID
```
Only use a rerun to address a failure or an explicit ablation. Examples:
```bash
modal run modal_l4.py --stage v8 --scope kernels --slots gdn_decode
modal run modal_l4.py --stage v8 --scope e2e --disable-graph
modal run modal_l4.py --stage kernels --scope e2e
modal run modal_l4.py --stage backbone --scope e2e
```
Do not promote V8 or update the measured research claims before examining the results. The official final evaluator may differ; these are development-surrogate timings.

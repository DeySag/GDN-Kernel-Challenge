"""Diagnostic PyTorch trace of the actual V5 or candidate Backbone, not a score."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handout", required=True, type=Path)
    parser.add_argument("--submission", type=Path, default=ROOT/"my_submission")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--kind", choices=("decode", "prefill"), default="decode")
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    if min(a.batch, a.context, a.steps) < 1:
        parser.error("positive shapes required")
    handout = a.handout.resolve()
    if not (handout/"gdnbench").is_dir():
        parser.error("invalid handout")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sys.path.insert(0, str(handout))
    import torch
    from gdnbench import load_dims, load_submission, model_path
    from gdnbench.weights import load_weights
    from gdnbench.backbone import SlotBackbone

    path = model_path()
    dims = load_dims(path)
    weights = load_weights(path)
    sub = load_submission(str(a.submission.resolve()))
    bb = sub.backbone(weights, dims) if sub.backbone else SlotBackbone(weights, dims, sub.slots)
    g = torch.Generator(device="cpu").manual_seed(2718)
    prompt = torch.randint(dims.vocab, (a.batch, a.context), generator=g).cuda()
    continuation = torch.randint(dims.vocab, (a.steps+2, a.batch), generator=g).cuda()
    capacity = a.context + a.steps + 2
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        # Warm up using actual model calls, then rebuild cache with a new prefill.
        bb.prefill(prompt, capacity)
        if a.kind == "decode":
            for i in range(2):
                bb.decode(continuation[i])
            bb.prefill(prompt, capacity)
        torch.cuda.synchronize()
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True, profile_memory=True) as prof:
            if a.kind == "prefill":
                with torch.profiler.record_function("gdn_prefill_forward"):
                    result = bb.prefill(prompt, capacity)
            else:
                for i in range(a.steps):
                    with torch.profiler.record_function("gdn_decode_step"):
                        result = bb.decode(continuation[i+2])
            torch.cuda.synchronize()
    print("Diagnostic only; profiler overhead and synthetic tokens make this unusable as a score.")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Last logits shape:", tuple(result.shape))
    table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
    print(table)
    prof.export_chrome_trace(str(a.out))
    a.out.with_suffix(".txt").write_text(table)


if __name__ == "__main__":
    main()

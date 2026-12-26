"""Hold the model in 32, 16, 8 and 4 bits per weight and measure memory and speed.

32 and 16 bits are formats the GPU multiplies directly. For 8 and 4 bits the blocks'
matrices are swapped for QuantLinear, which keeps small integers and turns them back into
16-bit floats inside every call. So the 8-bit and 4-bit rows show the memory of a small
format and the speed of plain PyTorch reading it, not the speed of a kernel written to
multiply straight from the packed bytes.
"""

import gc
import json
import time
from pathlib import Path

import torch
from evaluate import CALIBRATION, HELD_OUT
from quant import swap_linears
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
CONTEXT, STEPS, PREFILL = 256, 24, 1024

tok = AutoTokenizer.from_pretrained(MODEL)
text = tok(HELD_OUT + CALIBRATION + HELD_OUT, return_tensors="pt").input_ids.to("cuda")
context, long_prompt = text[:, :CONTEXT], text[:, :PREFILL]  # (1, 256) and (1, 1024)


def now():
    torch.cuda.synchronize()  # wait for the GPU before reading the clock
    return time.perf_counter() * 1000


@torch.no_grad()
def measure(model):
    """Time of one decode step and of one prefill, and the tokens the model wrote."""
    for _ in range(2):  # warm up
        model(long_prompt)
    start = now()
    model(long_prompt)
    prefill_ms = now() - start

    out = model(context, use_cache=True)
    times, written = [], []
    for _ in range(STEPS):
        next_id = out.logits[:, -1].argmax(-1, keepdim=True)
        written.append(next_id.item())
        start = now()
        out = model(next_id, cache=out.cache, use_cache=True)  # one token
        times.append(now() - start)
    times = sorted(times)[: STEPS // 2]  # the faster half: other work on the machine adds time
    return sum(times) / len(times), prefill_ms, written


rows = []
for label, dtype, bits in [("32-bit float", torch.float32, 0), ("16-bit float", torch.bfloat16, 0),
                           ("8-bit integer", torch.bfloat16, 8),
                           ("4-bit integer", torch.bfloat16, 4)]:
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to("cuda").eval()
    if bits:
        swap_linears(model, bits)
    gc.collect()
    torch.cuda.empty_cache()
    stored = sum(t.numel() * t.element_size()
                 for t in list(model.parameters()) + list(model.buffers()))
    on_gpu = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    decode_ms, prefill_ms, written = measure(model)
    peak = torch.cuda.max_memory_allocated()
    print(label + ":", round(stored / 2**30, 2), "GB of weights,", round(on_gpu / 2**30, 2),
          "GB in use on the GPU")
    print("  decode:", round(decode_ms, 1), "ms per token,", round(1000 / decode_ms),
          "tokens per second | prefill of", PREFILL, "tokens:", round(prefill_ms), "ms")
    rows.append({"label": label, "stored_bytes": stored, "gpu_bytes": on_gpu, "peak_bytes": peak,
                 "decode_ms": decode_ms, "prefill_ms": prefill_ms, "written": written})
    del model

# How far does each one write the same text as the 16-bit model the weights came from?
print()
reference = rows[1]["written"]
for row in rows:
    same = [a == b for a, b in zip(row["written"], reference, strict=True)]
    row["same_until"] = same.index(False) if False in same else STEPS
    print(row["label"] + ": the first", row["same_until"], "of", STEPS,
          "tokens are the ones the 16-bit model wrote")

result = {"model": MODEL, "context": CONTEXT, "steps": STEPS, "prefill_tokens": PREFILL,
          "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))

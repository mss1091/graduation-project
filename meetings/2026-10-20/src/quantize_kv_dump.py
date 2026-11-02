"""Step 3a: quantize the KV cache dump from Step 2c and measure the error.

Keys and values are both quantized two ways, per channel and per token, at 4 and 2 bits.
KIVI quantizes keys per channel and values per token; here we measure which grouping gives
the smaller error on real cache data.
This is simulated quantization (quantize, then dequantize right away), so it saves no memory.
Every number is quantized; KIVI's fp16 residual of recent tokens is not used here.
Run dump_kv_cache.py first. This script does not need a GPU.
Choose the dataset with an argument:
    python src/quantize_kv_dump.py wikitext2
    python src/quantize_kv_dump.py c4
"""

import csv
import os
import sys

import torch

GROUP_SIZE = 32  # numbers that share one min and one scale
BITS = [4, 2]

if len(sys.argv) != 2 or sys.argv[1] not in ["wikitext2", "c4"]:
    sys.exit("usage: python src/quantize_kv_dump.py wikitext2|c4")
DATASET = sys.argv[1]


def quantize_dequantize(tensor, bits, mode):
    # tensor has shape [8 heads, tokens, 128 channels].
    # per_channel: a group is GROUP_SIZE consecutive tokens of one channel.
    # per_token:   a group is GROUP_SIZE consecutive channels of one token.
    # Both groupings use groups of the same size, so they store the same number of
    # mins and scales, and the comparison is fair.
    x = tensor.float()
    if mode == "per_channel":
        x = x.transpose(1, 2)  # [heads, channels, tokens]: now the tokens are next to each other
    shape = x.shape
    groups = x.reshape(-1, GROUP_SIZE)  # one row per group

    # Each group gets its own range [minimum, maximum], split into 2^bits levels.
    minimum = groups.amin(dim=1, keepdim=True)
    maximum = groups.amax(dim=1, keepdim=True)
    levels = 2**bits - 1  # 15 steps for 4 bits, 3 steps for 2 bits
    scale = (maximum - minimum).clamp(min=1e-8) / levels  # clamp avoids dividing by 0

    # Quantize: the index of the nearest level, an integer from 0 to levels.
    indices = torch.round((groups - minimum) / scale).clamp(0, levels)
    # Dequantize: back to a number in the original range.
    restored = indices * scale + minimum

    restored = restored.reshape(shape)
    if mode == "per_channel":
        restored = restored.transpose(1, 2)  # back to [heads, tokens, channels]
    return restored


def relative_error(original, restored):
    # Size of the error compared with the size of the original numbers (0.01 = 1%).
    original = original.float()
    return ((original - restored).norm() / original.norm()).item()


dump = torch.load(f"results/kv_dump_{DATASET}.pt")
layers = list(dump["layers"].keys())
print(f"dataset: {DATASET}, layers: {layers}, group size: {GROUP_SIZE}")
print("relative error (smaller is better)\n")
print("layer | kind   | bits | per channel | per token | better")

rows = []
for layer in layers:
    for kind in ["keys", "values"]:
        tensor = dump["layers"][layer][kind]
        for bits in BITS:
            channel_error = relative_error(tensor, quantize_dequantize(tensor, bits, "per_channel"))
            token_error = relative_error(tensor, quantize_dequantize(tensor, bits, "per_token"))
            # Call it a tie if the two errors differ by less than 2%, so noise does not pick a winner.
            if abs(channel_error - token_error) < 0.02 * min(channel_error, token_error):
                better = "about equal"
            elif channel_error < token_error:
                better = "per channel"
            else:
                better = "per token"
            print(f"{layer:5d} | {kind:6s} | {bits:4d} | {channel_error:11.4f} | {token_error:9.4f} | {better}")
            rows.append({"layer": layer, "kind": kind, "bits": bits, "per_channel_error": channel_error,
                         "per_token_error": token_error, "better": better})

output_path = f"results/quant_error_{DATASET}.csv"
os.makedirs("results", exist_ok=True)
with open(output_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"\nWrote {output_path}")

"""Step 3c: real bit packing of the KV cache, to measure the real memory reduction.

Chunked prefill to 32k tokens. At 8k, 16k, 24k and 32k, the whole cache is quantized with the
KIVI grouping (keys per channel, values per token) and the indices are packed into bytes:
2 numbers per byte at 4 bits, 4 numbers per byte at 2 bits. Each group of 32 numbers also stores
its min and scale in fp16 (4 bytes per 32 numbers = 1 extra bit per number).
Expected size: (bits + 1) / 16 of the fp16 cache, so 31.25% at 4 bits and 18.75% at 2 bits.
This measures storage. The model does not attend to the packed cache directly: to use it, each
layer would unpack it back to fp16 just before attention (KIVI does that with its own GPU kernels).
"""

import csv
import os

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
CHECKPOINTS = [8192, 16384, 24576, 32768]  # pack and measure the cache at these lengths
NUM_TOKENS = CHECKPOINTS[-1]
CHUNK_SIZE = 1024
GROUP_SIZE = 32  # numbers that share one min and one scale
BITS = [4, 2]
NUMBERS_PER_TOKEN = 2 * 28 * 8 * 128  # (key + value) x layers x KV heads x head_dim
GIB = 1024**3


def quantize(tensor, bits, mode):
    # The same steps as quantize_dequantize() in Step 3a, but it stops after rounding and
    # returns the integer indices (0 to 2^bits - 1) with the min and scale of every group.
    # tensor has shape [8 heads, tokens, 128 channels].
    x = tensor.float()
    if mode == "per_channel":
        x = x.transpose(1, 2)  # [heads, channels, tokens]: now the tokens are next to each other
    groups = x.reshape(-1, GROUP_SIZE)  # one row per group

    minimum = groups.amin(dim=1, keepdim=True)
    maximum = groups.amax(dim=1, keepdim=True)
    levels = 2**bits - 1
    scale = (maximum - minimum).clamp(min=1e-8) / levels
    indices = torch.round((groups - minimum) / scale).clamp(0, levels).to(torch.uint8)
    # min and scale are stored in fp16 (2 bytes each).
    return indices, minimum.half(), scale.half()


def pack_bits(indices, bits):
    # Put 8 / bits indices into each byte: index 0 in the lowest bits, index 1 next to it, ...
    # Example at 4 bits: indices 3 and 10 -> 3 + (10 << 4) = 3 + 160 = 163 in one byte.
    per_byte = 8 // bits
    rows = indices.reshape(-1, per_byte)
    packed = torch.zeros(rows.shape[0], dtype=torch.uint8, device=indices.device)
    for i in range(per_byte):
        packed |= rows[:, i] << (bits * i)
    return packed


def unpack_bits(packed, bits):
    # The reverse of pack_bits: shift each index back down and keep only its bits.
    per_byte = 8 // bits
    mask = 2**bits - 1
    columns = [(packed >> (bits * i)) & mask for i in range(per_byte)]
    return torch.stack(columns, dim=1).reshape(-1, GROUP_SIZE)


def dequantize(indices, minimum, scale, mode, shape):
    # Back to numbers in the original range, in the original shape [heads, tokens, channels].
    heads, tokens, channels = shape
    restored = indices.float() * scale.float() + minimum.float()
    if mode == "per_channel":
        return restored.reshape(heads, channels, tokens).transpose(1, 2)
    return restored.reshape(heads, tokens, channels)


def quantize_dequantize(tensor, bits, mode):
    # The reference from Step 3a (with min and scale kept in fp32), to check the packed version.
    x = tensor.float()
    if mode == "per_channel":
        x = x.transpose(1, 2)
    shape = x.shape
    groups = x.reshape(-1, GROUP_SIZE)
    minimum = groups.amin(dim=1, keepdim=True)
    maximum = groups.amax(dim=1, keepdim=True)
    levels = 2**bits - 1
    scale = (maximum - minimum).clamp(min=1e-8) / levels
    indices = torch.round((groups - minimum) / scale).clamp(0, levels)
    restored = (indices * scale + minimum).reshape(shape)
    if mode == "per_channel":
        restored = restored.transpose(1, 2)
    return restored


def cache_size_bytes(cache):
    # Add up the bytes of every key and value tensor in every layer (the fp16 cache).
    total = 0
    for layer in cache.layers:
        total += layer.keys.numel() * layer.keys.element_size()
        total += layer.values.numel() * layer.values.element_size()
    return total


def pack_cache(cache, bits):
    # Pack every key and value tensor with the KIVI grouping: keys per channel, values per token.
    # Returns a list of (packed, minimum, scale, mode, original) for every tensor.
    # The original is a view of the fp16 cache, so keeping it in the list uses no new memory.
    # All temporary tensors are local variables, so they are freed when this function returns.
    packed_cache = []
    for layer in cache.layers:
        # [0] drops the batch dimension: [8 heads, tokens, 128 channels].
        for tensor, mode in [(layer.keys[0], "per_channel"), (layer.values[0], "per_token")]:
            indices, minimum, scale = quantize(tensor, bits, mode)
            packed_cache.append((pack_bits(indices, bits), minimum, scale, mode, tensor))
    return packed_cache


def check_packed_cache(packed_cache, bits):
    # Packing must lose nothing, and dequantizing must match Step 3a up to the rounding of
    # min and scale to fp16. Returns (indices exact?, largest difference to Step 3a).
    indices_exact = True
    max_difference = 0.0
    for packed, minimum, scale, mode, tensor in packed_cache:
        unpacked = unpack_bits(packed, bits)
        indices_exact = indices_exact and torch.equal(unpacked, quantize(tensor, bits, mode)[0])
        restored = dequantize(unpacked, minimum, scale, mode, tensor.shape)
        difference = (restored - quantize_dequantize(tensor, bits, mode)).abs().max().item()
        max_difference = max(max_difference, difference)
    return indices_exact, max_difference


tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cuda")

# Join the WikiText-2 test split into one long text and keep the first NUM_TOKENS tokens.
# The dataset does not matter here: the size depends only on the number of tokens (Step 2b).
dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
text = "\n\n".join(dataset["text"])
input_ids = tokenizer(text, return_tensors="pt").input_ids[:, :NUM_TOKENS].to("cuda")

rows = []
cache = None  # the first call creates the cache
with torch.no_grad():
    for start in range(0, NUM_TOKENS, CHUNK_SIZE):
        chunk = input_ids[:, start : start + CHUNK_SIZE]
        outputs = model(chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = outputs.past_key_values

        seq_len = cache.layers[0].keys.shape[2]
        if seq_len not in CHECKPOINTS:
            continue

        fp16_bytes = cache_size_bytes(cache)
        for bits in BITS:
            # 1. Pack the whole cache and measure it. The only new memory that is still in use
            #    after pack_cache returns is the packed cache itself.
            memory_before = torch.cuda.memory_allocated()
            packed_cache = pack_cache(cache, bits)
            allocated_bytes = torch.cuda.memory_allocated() - memory_before

            # Real size of the packed cache: 1 byte per packed byte, 2 bytes per fp16 min and scale.
            packed_bytes = sum(p.numel() + m.numel() * 2 + s.numel() * 2 for p, m, s, _, _ in packed_cache)
            formula_bytes = seq_len * NUMBERS_PER_TOKEN * (bits + 32 / GROUP_SIZE) / 8

            # 2. Correctness check, after the measurement, so it cannot change the numbers above.
            indices_exact, max_difference = check_packed_cache(packed_cache, bits)

            rows.append({
                "tokens": seq_len,
                "bits": bits,
                "fp16_gib": fp16_bytes / GIB,
                "formula_gib": formula_bytes / GIB,
                "packed_gib": packed_bytes / GIB,
                "allocated_gib": allocated_bytes / GIB,
                "percent_of_fp16": 100 * packed_bytes / fp16_bytes,
                "indices_exact": indices_exact,
                "max_difference": max_difference,
            })
            print(f"packed {seq_len} tokens at {bits} bits")
            del packed_cache  # free the packed copy before the next one

# Print a table and save it as CSV.
columns = list(rows[0].keys())
print(" | ".join(columns))
for row in rows:
    print(" | ".join(f"{row[c]:.3f}" if isinstance(row[c], float) else str(row[c]) for c in columns))

output_path = "results/kv_packed_memory.csv"
os.makedirs("results", exist_ok=True)
with open(output_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {output_path}")

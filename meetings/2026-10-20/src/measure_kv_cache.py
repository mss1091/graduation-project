"""Step 1b/1c: run 32k tokens through the model and measure the KV cache at 8k, 16k, 24k and 32k.

Expected: tokens x 114,688 bytes per token, so 0.875, 1.75, 2.625 and 3.5 GiB.
"""

import csv
import os

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
CHECKPOINTS = [8192, 16384, 24576, 32768]  # measure the cache at these lengths
NUM_TOKENS = CHECKPOINTS[-1]
CHUNK_SIZE = 1024
BYTES_PER_TOKEN = 2 * 28 * 8 * 128 * 2  # (key + value) x layers x KV heads x head_dim x fp16 bytes
GIB = 1024**3


def cache_size_bytes(cache):
    # Add up the bytes of every key and value tensor in every layer.
    total = 0
    for layer in cache.layers:
        total += layer.keys.numel() * layer.keys.element_size()
        total += layer.values.numel() * layer.values.element_size()
    return total


tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cuda")
weights_bytes = torch.cuda.memory_allocated()

# Join the WikiText-2 test split into one long text and keep the first NUM_TOKENS tokens.
dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
text = "\n\n".join(dataset["text"])
input_ids = tokenizer(text, return_tensors="pt").input_ids[:, :NUM_TOKENS].to("cuda")

# Chunked prefill: feed the tokens CHUNK_SIZE at a time. Each chunk adds its keys and
# values to the same cache. One pass over all tokens runs out of memory, because the
# T4 cannot use FlashAttention, so attention can build a full score table of
# 24 heads x tokens x tokens in fp32 (6 GiB at 8k). Chunks keep that table small.
# logits_to_keep=1 computes logits only for the last token. Without it, the logits for
# a chunk would take 1,024 x 128,256 vocab x 2 bytes = 0.25 GiB, which we never use.
rows = []
cache = None  # the first call creates the cache
with torch.no_grad():
    for start in range(0, NUM_TOKENS, CHUNK_SIZE):
        chunk = input_ids[:, start : start + CHUNK_SIZE]
        outputs = model(chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = outputs.past_key_values

        seq_len = cache.layers[0].keys.shape[2]
        if seq_len in CHECKPOINTS:
            rows.append(
                {
                    "tokens": seq_len,
                    "weights_gib": weights_bytes / GIB,
                    "formula_cache_gib": seq_len * BYTES_PER_TOKEN / GIB,
                    "measured_cache_gib": cache_size_bytes(cache) / GIB,
                    # Everything on the GPU that is not weights: the cache plus small leftovers.
                    "non_weight_gib": (torch.cuda.memory_allocated() - weights_bytes) / GIB,
                    # Highest memory use so far, including temporary buffers.
                    "peak_gib": torch.cuda.max_memory_allocated() / GIB,
                }
            )
            print(f"measured at {seq_len} tokens")

# Print a table and save it as CSV.
columns = list(rows[0].keys())
print(" | ".join(columns))
for row in rows:
    print(" | ".join(f"{row[c]:.3f}" if c != "tokens" else str(row[c]) for c in columns))

os.makedirs("results", exist_ok=True)
with open("results/kv_cache_growth.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
print("Wrote results/kv_cache_growth.csv")

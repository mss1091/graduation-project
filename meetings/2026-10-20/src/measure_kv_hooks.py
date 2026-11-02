"""Step 2a: count the KV cache bytes with forward hooks and compare them with the cache and the formula.

A hook on k_proj and v_proj in every layer adds up the bytes of the keys and values the model
produces. At 8k, 16k, 24k and 32k tokens, the hook count, the cache size and the formula
(tokens x 114,688 bytes) should all be equal.

Step 2b: the same measurement on C4. Choose the dataset with an argument:
    python src/measure_kv_hooks.py wikitext2
    python src/measure_kv_hooks.py c4
"""

import csv
import os
import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
CHECKPOINTS = [8192, 16384, 24576, 32768]  # compare the three measurements at these lengths
NUM_TOKENS = CHECKPOINTS[-1]
CHUNK_SIZE = 1024
BYTES_PER_TOKEN = 2 * 28 * 8 * 128 * 2  # (key + value) x layers x KV heads x head_dim x fp16 bytes
GIB = 1024**3

if len(sys.argv) != 2 or sys.argv[1] not in ["wikitext2", "c4"]:
    sys.exit("usage: python src/measure_kv_hooks.py wikitext2|c4")
DATASET = sys.argv[1]


def load_text(name):
    # Returns one long text made of the dataset's documents joined together.
    if name == "wikitext2":
        dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    else:
        # Full C4 is hundreds of GB, so we load only the first of the 8 files of its English
        # validation set (about 40 MB) and keep its first 500 documents (more than 32k tokens).
        dataset = load_dataset(
            "allenai/c4", data_files="en/c4-validation.00000-of-00008.json.gz", split="train"
        )
        dataset = dataset.select(range(500))
    return "\n\n".join(dataset["text"])


def cache_size_bytes(cache):
    # Add up the bytes of every key and value tensor in every layer.
    total = 0
    for layer in cache.layers:
        total += layer.keys.numel() * layer.keys.element_size()
        total += layer.values.numel() * layer.values.element_size()
    return total


tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cuda")

# Bytes of keys and values produced so far, counted by the hooks.
hook_bytes = 0


def count_bytes_hook(module, inputs, output):
    # PyTorch calls this after every forward pass of the layer it is attached to.
    # output has shape [batch, chunk_tokens, 8 KV heads x 128] = [1, 1024, 1024], fp16.
    # Keys get the position encoding (RoPE) after k_proj, before they are stored in the cache.
    # RoPE changes the numbers but not the size, so the byte count is the same.
    global hook_bytes
    hook_bytes += output.numel() * output.element_size()


# One hook on k_proj and one on v_proj in each of the 28 layers: 56 hooks.
for layer in model.model.layers:
    layer.self_attn.k_proj.register_forward_hook(count_bytes_hook)
    layer.self_attn.v_proj.register_forward_hook(count_bytes_hook)

# Tokenize the text and keep the first NUM_TOKENS tokens.
text = load_text(DATASET)
input_ids = tokenizer(text, return_tensors="pt").input_ids[:, :NUM_TOKENS].to("cuda")
if input_ids.shape[1] < NUM_TOKENS:
    sys.exit(f"the {DATASET} text has only {input_ids.shape[1]} tokens, need {NUM_TOKENS}")
print(f"dataset: {DATASET}, tokens used: {input_ids.shape[1]}")

# Chunked prefill, the same as in Step 1 (see measure_kv_cache.py for why we use chunks).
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
                    "formula_gib": seq_len * BYTES_PER_TOKEN / GIB,
                    "hooks_gib": hook_bytes / GIB,
                    "cache_gib": cache_size_bytes(cache) / GIB,
                    # True only if all three are exactly the same number of bytes.
                    "all_equal": hook_bytes == cache_size_bytes(cache) == seq_len * BYTES_PER_TOKEN,
                }
            )
            print(f"measured at {seq_len} tokens")

# Print a table and save it as CSV.
columns = list(rows[0].keys())
print(" | ".join(columns))
for row in rows:
    print(" | ".join(f"{row[c]:.3f}" if isinstance(row[c], float) else str(row[c]) for c in columns))

output_path = f"results/kv_hooks_{DATASET}.csv"
os.makedirs("results", exist_ok=True)
with open(output_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {output_path}")

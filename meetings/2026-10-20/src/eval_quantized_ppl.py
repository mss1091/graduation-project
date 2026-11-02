"""Step 3b: perplexity of the model when it reads a quantized KV cache.

Chunked prefill over 8,192 tokens. After each chunk enters the cache, its keys and values are
quantized and dequantized once, in place. The next chunks then attend to the quantized past,
so the quantization effect shows up in their loss. A chunk still sees its own tokens in fp16,
like KIVI's fp16 residual of recent tokens.
To see whether differences are real or noise, this runs on 4 different segments of 8,192 tokens
and reports the average and the spread over the segments.
This is simulated quantization (quantize, then dequantize right away), so it saves no memory.
Choose the dataset with an argument:
    python src/eval_quantized_ppl.py wikitext2
    python src/eval_quantized_ppl.py c4
"""

import csv
import math
import os
import statistics
import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
NUM_TOKENS = 8192  # tokens per segment
NUM_SEGMENTS = 4  # segments 0-8k, 8k-16k, 16k-24k and 24k-32k of the text
CHUNK_SIZE = 1024
GROUP_SIZE = 32  # numbers that share one min and one scale

# (name, bits, key grouping, value grouping). bits None means no quantization.
CONFIGS = [
    ("fp16", None, None, None),
    ("kivi", 4, "per_channel", "per_token"),
    ("all_per_channel", 4, "per_channel", "per_channel"),
    ("all_per_token", 4, "per_token", "per_token"),
    ("kivi", 2, "per_channel", "per_token"),
    ("all_per_channel", 2, "per_channel", "per_channel"),
    ("all_per_token", 2, "per_token", "per_token"),
]

if len(sys.argv) != 2 or sys.argv[1] not in ["wikitext2", "c4"]:
    sys.exit("usage: python src/eval_quantized_ppl.py wikitext2|c4")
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


def quantize_dequantize(tensor, bits, mode):
    # The same function as in quantize_kv_dump.py (Step 3a).
    # tensor has shape [8 heads, tokens, 128 channels].
    # per_channel: a group is GROUP_SIZE consecutive tokens of one channel.
    # per_token:   a group is GROUP_SIZE consecutive channels of one token.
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
    return restored.to(tensor.dtype)


def perplexity(model, input_ids, bits, key_mode, value_mode):
    nll_sum = 0.0  # total negative log-likelihood over the counted predictions
    count = 0
    cache = None  # the first call creates the cache
    with torch.no_grad():
        for start in range(0, NUM_TOKENS, CHUNK_SIZE):
            end = start + CHUNK_SIZE
            chunk = input_ids[:, start:end]
            # labels=chunk makes the model return the average loss of predicting each next
            # token inside the chunk (CHUNK_SIZE - 1 predictions).
            outputs = model(chunk, past_key_values=cache, use_cache=True, labels=chunk)
            cache = outputs.past_key_values

            # The first chunk has no past to read, so it is the same in every configuration.
            if start > 0:
                predictions = chunk.shape[1] - 1
                nll_sum += outputs.loss.item() * predictions
                count += predictions

            # Quantize the keys and values this chunk just added, once, in place.
            # [0] drops the batch dimension: [8 heads, CHUNK_SIZE tokens, 128 channels].
            if bits is not None:
                for layer in cache.layers:
                    new_keys = layer.keys[0, :, start:end, :]
                    new_values = layer.values[0, :, start:end, :]
                    layer.keys[0, :, start:end, :] = quantize_dequantize(new_keys, bits, key_mode)
                    layer.values[0, :, start:end, :] = quantize_dequantize(new_values, bits, value_mode)
    return math.exp(nll_sum / count)


tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cuda")

def config_label(name, bits, key_mode, value_mode):
    if bits is None:
        return "fp16"
    return f"{name}, {bits}-bit (keys {key_mode}, values {value_mode})"


# Tokenize the text and keep the first NUM_SEGMENTS x NUM_TOKENS tokens.
total_tokens = NUM_SEGMENTS * NUM_TOKENS
text = load_text(DATASET)
input_ids = tokenizer(text, return_tensors="pt").input_ids[:, :total_tokens].to("cuda")
if input_ids.shape[1] < total_tokens:
    sys.exit(f"the {DATASET} text has only {input_ids.shape[1]} tokens, need {total_tokens}")
print(f"dataset: {DATASET}, {NUM_SEGMENTS} segments of {NUM_TOKENS} tokens, group size: {GROUP_SIZE}")

rows = []  # one row per segment and config
for segment in range(NUM_SEGMENTS):
    print(f"\nsegment {segment} (tokens {segment * NUM_TOKENS} to {(segment + 1) * NUM_TOKENS})")
    segment_ids = input_ids[:, segment * NUM_TOKENS : (segment + 1) * NUM_TOKENS]
    for name, bits, key_mode, value_mode in CONFIGS:
        ppl = perplexity(model, segment_ids, bits, key_mode, value_mode)
        # Each segment is compared with its own fp16 perplexity (the first config).
        if bits is None:
            segment_fp16 = ppl
        increase = 100 * (ppl / segment_fp16 - 1)
        print(f"  {config_label(name, bits, key_mode, value_mode):60s} perplexity {ppl:8.3f}  "
              f"({increase:+7.1f}% vs. fp16)")
        rows.append({"segment": segment, "config": name, "bits": bits if bits else 16,
                     "key_mode": key_mode or "-", "value_mode": value_mode or "-",
                     "perplexity": ppl, "increase_percent": increase})

# Summary over the segments: average and spread (standard deviation) of the increase.
print(f"\nsummary over {NUM_SEGMENTS} segments (increase vs. fp16 of the same segment)")
for name, bits, key_mode, value_mode in CONFIGS:
    increases = [r["increase_percent"] for r in rows if r["config"] == name and r["bits"] == (bits or 16)]
    ppls = [r["perplexity"] for r in rows if r["config"] == name and r["bits"] == (bits or 16)]
    print(f"  {config_label(name, bits, key_mode, value_mode):60s} perplexity {statistics.mean(ppls):8.3f}  "
          f"increase {statistics.mean(increases):+7.1f}% +- {statistics.stdev(increases):5.1f}")

# Direct comparison per segment: is KIVI better than all per token?
for bits in [4, 2]:
    kivi = [r["perplexity"] for r in rows if r["config"] == "kivi" and r["bits"] == bits]
    per_token = [r["perplexity"] for r in rows if r["config"] == "all_per_token" and r["bits"] == bits]
    wins = sum(k < t for k, t in zip(kivi, per_token))
    print(f"  {bits}-bit: KIVI has a lower perplexity than all_per_token in {wins} of {NUM_SEGMENTS} segments")

output_path = f"results/ppl_{DATASET}.csv"
os.makedirs("results", exist_ok=True)
with open(output_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"\nWrote {output_path}")

"""Step 2: KIVI quantization while keeping the first and/or the last tokens in fp16.

Four versions, at 4 and 2 bits:
- plain:      every token is quantized (as soon as a full group of GROUP_SIZE tokens exists)
- keep_first: the first KEEP_FIRST tokens are never quantized ("attention sinks", StreamingLLM)
- keep_last:  the newest KEEP_LAST tokens stay in fp16; a token is quantized only when it is
              older than that (KIVI's recent window, "residual")
- keep_both:  both of the above
Keys per channel and values per token, group size 32, like KIVI.

Chunked prefill with small chunks of 32 tokens (one group). With large chunks (1,024 in Step 1),
every chunk sees itself in fp16, which acts like a hidden recent window and would hide the effect
of keep_last. 32-token chunks are close to real token-by-token generation.

Simulated quantization (quantize, then dequantize right away, kept in fp16): it saves no memory,
but Step 1a showed it gives the same perplexity as the real packed cache (within 0.2%) and it is
much faster. The memory of each version is given by the formula (column cache_percent_of_fp16).
Choose the dataset with an argument:
    python src/eval_keep_first_last.py wikitext2
    python src/eval_keep_first_last.py c4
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
CHUNK_SIZE = 32  # tokens fed to the model at once
GROUP_SIZE = 32  # numbers that share one min and one scale
KEEP_FIRST = 4  # first tokens kept in fp16 (StreamingLLM uses 4)
KEEP_LAST = 128  # newest tokens kept in fp16 (KIVI uses 128)

# (version, bits, first tokens kept, last tokens kept). bits 16 means no quantization.
CONFIGS = [("fp16", 16, 0, 0)]
for bits in [4, 2]:
    CONFIGS += [
        ("plain", bits, 0, 0),
        ("keep_first", bits, KEEP_FIRST, 0),
        ("keep_last", bits, 0, KEEP_LAST),
        ("keep_both", bits, KEEP_FIRST, KEEP_LAST),
    ]

if len(sys.argv) != 2 or sys.argv[1] not in ["wikitext2", "c4"]:
    sys.exit("usage: python src/eval_keep_first_last.py wikitext2|c4")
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
    # The same function as in last meeting's Step 3b.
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


def quantize_ready_tokens(cache, quantized_until, length, bits, keep_last):
    # Quantize, in place, every full group of GROUP_SIZE tokens that may now be quantized.
    # quantized_until: the first token that is not quantized yet.
    # length: the number of tokens in the cache.
    # A token may be quantized once it is not among the newest keep_last tokens.
    # Returns the new quantized_until.
    while quantized_until + GROUP_SIZE <= length - keep_last:
        start, end = quantized_until, quantized_until + GROUP_SIZE
        for layer in cache.layers:
            # [0] drops the batch dimension: [8 heads, GROUP_SIZE tokens, 128 channels].
            keys = layer.keys[0, :, start:end, :]
            values = layer.values[0, :, start:end, :]
            layer.keys[0, :, start:end, :] = quantize_dequantize(keys, bits, "per_channel")
            layer.values[0, :, start:end, :] = quantize_dequantize(values, bits, "per_token")
        quantized_until = end
    return quantized_until


def perplexity(model, input_ids, bits, keep_first, keep_last):
    nll_sum = 0.0  # total negative log-likelihood over the counted predictions
    count = 0
    cache = None  # the first call creates the cache
    # The first keep_first tokens are never quantized: quantization starts after them.
    quantized_until = keep_first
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

            if bits != 16:
                quantized_until = quantize_ready_tokens(cache, quantized_until, end, bits, keep_last)
    return math.exp(nll_sum / count)


def cache_percent_of_fp16(bits, keep_first, keep_last):
    # Memory of the cache from the formula, as a percentage of the fp16 cache, at NUM_TOKENS tokens.
    # Kept tokens: 16 bits per number. Quantized tokens: bits per number + 32 bits (fp16 min and
    # scale) per group of GROUP_SIZE numbers.
    if bits == 16:
        return 100.0
    kept = keep_first + keep_last
    quantized = NUM_TOKENS - kept
    bits_per_token_number = (kept * 16 + quantized * (bits + 32 / GROUP_SIZE)) / NUM_TOKENS
    return 100 * bits_per_token_number / 16


def config_label(version, bits):
    if bits == 16:
        return "fp16"
    return f"{version}, {bits}-bit"


tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cuda")

# Tokenize the text and keep the first NUM_SEGMENTS x NUM_TOKENS tokens.
total_tokens = NUM_SEGMENTS * NUM_TOKENS
text = load_text(DATASET)
input_ids = tokenizer(text, return_tensors="pt").input_ids[:, :total_tokens].to("cuda")
if input_ids.shape[1] < total_tokens:
    sys.exit(f"the {DATASET} text has only {input_ids.shape[1]} tokens, need {total_tokens}")
print(f"dataset: {DATASET}, {NUM_SEGMENTS} segments of {NUM_TOKENS} tokens, chunks of {CHUNK_SIZE}, "
      f"keep first {KEEP_FIRST}, keep last {KEEP_LAST}")

rows = []  # one row per segment and config
for segment in range(NUM_SEGMENTS):
    print(f"\nsegment {segment} (tokens {segment * NUM_TOKENS} to {(segment + 1) * NUM_TOKENS})")
    segment_ids = input_ids[:, segment * NUM_TOKENS : (segment + 1) * NUM_TOKENS]
    for version, bits, keep_first, keep_last in CONFIGS:
        ppl = perplexity(model, segment_ids, bits, keep_first, keep_last)
        # Each segment is compared with its own fp16 perplexity (the first config).
        if bits == 16:
            segment_fp16 = ppl
        increase = 100 * (ppl / segment_fp16 - 1)
        print(f"  {config_label(version, bits):18s} perplexity {ppl:8.3f}  ({increase:+6.1f}% vs. fp16)")
        rows.append({"segment": segment, "version": version, "bits": bits,
                     "keep_first": keep_first, "keep_last": keep_last,
                     "cache_percent_of_fp16": cache_percent_of_fp16(bits, keep_first, keep_last),
                     "perplexity": ppl, "increase_percent": increase})

# Summary over the segments: average and spread (standard deviation) of the increase.
print(f"\nsummary over {NUM_SEGMENTS} segments (increase vs. fp16 of the same segment)")
for version, bits, keep_first, keep_last in CONFIGS:
    selected = [r for r in rows if r["version"] == version and r["bits"] == bits]
    ppls = [r["perplexity"] for r in selected]
    increases = [r["increase_percent"] for r in selected]
    print(f"  {config_label(version, bits):18s} perplexity {statistics.mean(ppls):8.3f}  "
          f"increase {statistics.mean(increases):+6.1f}% +- {statistics.stdev(increases):4.1f}  "
          f"cache {cache_percent_of_fp16(bits, keep_first, keep_last):5.2f}% of fp16")

# Per segment: is each version better than plain KIVI? (to tell real effects from noise)
print()
for bits in [4, 2]:
    plain = [r["perplexity"] for r in rows if r["version"] == "plain" and r["bits"] == bits]
    for version in ["keep_first", "keep_last", "keep_both"]:
        other = [r["perplexity"] for r in rows if r["version"] == version and r["bits"] == bits]
        wins = sum(o < p for o, p in zip(other, plain))
        print(f"  {bits}-bit: {version} has a lower perplexity than plain in {wins} of {NUM_SEGMENTS} segments")

output_path = f"results/keep_first_last_{DATASET}.csv"
os.makedirs("results", exist_ok=True)
with open(output_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"\nWrote {output_path}")

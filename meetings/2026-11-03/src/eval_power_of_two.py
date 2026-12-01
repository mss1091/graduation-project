"""Step 3: power-of-2 quantization of the KV cache, compared with KIVI.

Three quantizers, all with the KIVI grouping (keys per channel, values per token, group size 32):
- kivi:        2^bits evenly spaced levels between the group's min and max. Dequantize:
               index x scale + min, which needs a multiplication.
- pow2_scale:  (variant a) the same, but the scale is rounded UP to a power of 2 (1/2, 1/4, ...).
               Multiplying by 2^k is a bit shift in hardware. Rounding up means some levels
               above the max stay unused, so the error is a bit larger.
- pow2_levels: (variant b) logarithmic quantization. One bit is the sign, the other bits choose
               a magnitude: 0 or peak / 2^k, where peak is the group's largest absolute value.
               4-bit: 0, peak/64, peak/32, ..., peak/2, peak. 2-bit: 0 and peak.
               The levels are dense near 0 and coarse for large values.
Each quantizer runs plain, and with keep_both (first 4 and last 128 tokens in fp16, the best
version of Step 2), at 4 and 2 bits.

Same setup as Step 2: chunks of 32 tokens, simulated quantization, 4 segments of 8,192 tokens.
Memory per group of 32 numbers (formula, column cache_percent_of_fp16):
kivi: fp16 min + fp16 scale = 32 bits. pow2_scale: fp16 min + 8-bit exponent = 24 bits.
pow2_levels: fp16 peak = 16 bits.
Choose the dataset with an argument:
    python src/eval_power_of_two.py wikitext2
    python src/eval_power_of_two.py c4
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
KEEP = {"plain": (0, 0), "keep_both": (4, 128)}  # (first tokens, last tokens) kept in fp16
METHODS = ["kivi", "pow2_scale", "pow2_levels"]
GROUP_BITS = {"kivi": 32, "pow2_scale": 24, "pow2_levels": 16}  # extra bits stored per group

# (method, keep, bits). bits 16 means no quantization.
CONFIGS = [("fp16", "plain", 16)]
for bits in [4, 2]:
    for keep in KEEP:
        for method in METHODS:
            CONFIGS.append((method, keep, bits))

if len(sys.argv) != 2 or sys.argv[1] not in ["wikitext2", "c4"]:
    sys.exit("usage: python src/eval_power_of_two.py wikitext2|c4")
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


def quantize_groups(groups, bits, method):
    # groups: one row per group of GROUP_SIZE numbers (fp32). Returns the dequantized numbers.
    if method == "pow2_levels":
        # Variant (b): sign x (0 or peak / 2^k).
        peak = groups.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)  # clamp avoids dividing by 0
        num_magnitudes = 2 ** (bits - 1)  # one bit is the sign: 8 magnitudes at 4 bits, 2 at 2 bits
        # Magnitudes relative to the peak: 0, then 2^-(num_magnitudes - 2), ..., 1/4, 1/2, 1.
        # 4 bits: [0, 1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1]. 2 bits: [0, 1].
        exponents = torch.arange(num_magnitudes - 2, -1, -1, device=groups.device)
        magnitudes = torch.cat([torch.zeros(1, device=groups.device), 2.0 ** (-exponents.float())])
        # For every number, pick the nearest magnitude (compare with all of them, keep the closest).
        relative = groups.abs() / peak  # between 0 and 1
        nearest = (relative.unsqueeze(-1) - magnitudes).abs().argmin(dim=-1)
        return torch.sign(groups) * magnitudes[nearest] * peak

    # kivi and pow2_scale: evenly spaced levels between min and max.
    minimum = groups.amin(dim=1, keepdim=True)
    maximum = groups.amax(dim=1, keepdim=True)
    levels = 2**bits - 1  # 15 steps for 4 bits, 3 steps for 2 bits
    scale = (maximum - minimum).clamp(min=1e-8) / levels
    if method == "pow2_scale":
        # Variant (a): round the scale up to the next power of 2. Up, not to the nearest:
        # a smaller scale could not reach the max with the available levels.
        scale = 2.0 ** torch.ceil(torch.log2(scale))
    indices = torch.round((groups - minimum) / scale).clamp(0, levels)
    return indices * scale + minimum


def quantize_dequantize(tensor, bits, mode, method):
    # tensor has shape [8 heads, tokens, 128 channels].
    # per_channel: a group is GROUP_SIZE consecutive tokens of one channel.
    # per_token:   a group is GROUP_SIZE consecutive channels of one token.
    x = tensor.float()
    if mode == "per_channel":
        x = x.transpose(1, 2)  # [heads, channels, tokens]: now the tokens are next to each other
    shape = x.shape
    restored = quantize_groups(x.reshape(-1, GROUP_SIZE), bits, method).reshape(shape)
    if mode == "per_channel":
        restored = restored.transpose(1, 2)  # back to [heads, tokens, channels]
    return restored.to(tensor.dtype)


def quantize_ready_tokens(cache, quantized_until, length, bits, keep_last, method):
    # The same as in Step 2: quantize, in place, every full group of GROUP_SIZE tokens that is
    # not among the newest keep_last tokens. Returns the first token that is not quantized yet.
    while quantized_until + GROUP_SIZE <= length - keep_last:
        start, end = quantized_until, quantized_until + GROUP_SIZE
        for layer in cache.layers:
            # [0] drops the batch dimension: [8 heads, GROUP_SIZE tokens, 128 channels].
            keys = layer.keys[0, :, start:end, :]
            values = layer.values[0, :, start:end, :]
            layer.keys[0, :, start:end, :] = quantize_dequantize(keys, bits, "per_channel", method)
            layer.values[0, :, start:end, :] = quantize_dequantize(values, bits, "per_token", method)
        quantized_until = end
    return quantized_until


def perplexity(model, input_ids, method, keep, bits):
    keep_first, keep_last = KEEP[keep]
    nll_sum = 0.0  # total negative log-likelihood over the counted predictions
    count = 0
    cache = None  # the first call creates the cache
    quantized_until = keep_first  # the first keep_first tokens are never quantized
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
                quantized_until = quantize_ready_tokens(cache, quantized_until, end, bits, keep_last, method)
    return math.exp(nll_sum / count)


def cache_percent_of_fp16(method, keep, bits):
    # Memory of the cache from the formula, as a percentage of the fp16 cache, at NUM_TOKENS tokens.
    # Kept tokens: 16 bits per number. Quantized tokens: bits per number + the extra bits per group.
    if bits == 16:
        return 100.0
    kept = sum(KEEP[keep])
    quantized = NUM_TOKENS - kept
    bits_per_number = (kept * 16 + quantized * (bits + GROUP_BITS[method] / GROUP_SIZE)) / NUM_TOKENS
    return 100 * bits_per_number / 16


def config_label(method, keep, bits):
    if bits == 16:
        return "fp16"
    return f"{method}, {keep}, {bits}-bit"


tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cuda")

# Tokenize the text and keep the first NUM_SEGMENTS x NUM_TOKENS tokens.
total_tokens = NUM_SEGMENTS * NUM_TOKENS
text = load_text(DATASET)
input_ids = tokenizer(text, return_tensors="pt").input_ids[:, :total_tokens].to("cuda")
if input_ids.shape[1] < total_tokens:
    sys.exit(f"the {DATASET} text has only {input_ids.shape[1]} tokens, need {total_tokens}")
print(f"dataset: {DATASET}, {NUM_SEGMENTS} segments of {NUM_TOKENS} tokens, chunks of {CHUNK_SIZE}")

rows = []  # one row per segment and config
for segment in range(NUM_SEGMENTS):
    print(f"\nsegment {segment} (tokens {segment * NUM_TOKENS} to {(segment + 1) * NUM_TOKENS})")
    segment_ids = input_ids[:, segment * NUM_TOKENS : (segment + 1) * NUM_TOKENS]
    for method, keep, bits in CONFIGS:
        ppl = perplexity(model, segment_ids, method, keep, bits)
        # Each segment is compared with its own fp16 perplexity (the first config).
        if bits == 16:
            segment_fp16 = ppl
        increase = 100 * (ppl / segment_fp16 - 1)
        print(f"  {config_label(method, keep, bits):30s} perplexity {ppl:9.3f}  ({increase:+7.1f}% vs. fp16)")
        rows.append({"segment": segment, "method": method, "keep": keep, "bits": bits,
                     "cache_percent_of_fp16": cache_percent_of_fp16(method, keep, bits),
                     "perplexity": ppl, "increase_percent": increase})

# Summary over the segments: average and spread (standard deviation) of the increase.
print(f"\nsummary over {NUM_SEGMENTS} segments (increase vs. fp16 of the same segment)")
for method, keep, bits in CONFIGS:
    selected = [r for r in rows if r["method"] == method and r["keep"] == keep and r["bits"] == bits]
    ppls = [r["perplexity"] for r in selected]
    increases = [r["increase_percent"] for r in selected]
    print(f"  {config_label(method, keep, bits):30s} perplexity {statistics.mean(ppls):9.3f}  "
          f"increase {statistics.mean(increases):+7.1f}% +- {statistics.stdev(increases):5.1f}  "
          f"cache {cache_percent_of_fp16(method, keep, bits):5.2f}% of fp16")

# Per segment: is each power-of-2 variant better than KIVI with the same keep and bits?
print()
for bits in [4, 2]:
    for keep in KEEP:
        kivi = [r["perplexity"] for r in rows if r["method"] == "kivi" and r["keep"] == keep and r["bits"] == bits]
        for method in ["pow2_scale", "pow2_levels"]:
            other = [r["perplexity"] for r in rows if r["method"] == method and r["keep"] == keep and r["bits"] == bits]
            wins = sum(o < k for o, k in zip(other, kivi))
            print(f"  {bits}-bit, {keep}: {method} has a lower perplexity than kivi in {wins} of {NUM_SEGMENTS} segments")

output_path = f"results/power_of_two_{DATASET}.csv"
os.makedirs("results", exist_ok=True)
with open(output_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"\nWrote {output_path}")

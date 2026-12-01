"""Step 4: two more fixed-precision quantizers, compared with KIVI.

All with the KIVI grouping (keys per channel, values per token, group size 32):
- kivi:      2^bits evenly spaced levels between the group's min and max (asymmetric).
             Stores a min and a scale per group.
- symmetric: evenly spaced levels centered on 0, from -peak to +peak (peak = largest absolute
             value of the group). Stores only a scale per group, no min, so dequantizing is
             index x scale, without the addition. 4-bit: indices -7 to 7. 2-bit: indices -1, 0, 1.
- mxfp4:     the OCP Microscaling standard (MX), used by AMD, Intel, NVIDIA and others.
             Each number is a tiny 4-bit float (FP4 E2M1: a sign and one of the magnitudes
             0, 0.5, 1, 1.5, 2, 3, 4, 6), and each group of 32 shares one power-of-2 scale.
             It exists only at 4 bits.
All run with keep_both (first 4 and last 128 tokens in fp16, the best version of Step 2).

Same setup as Steps 2 and 3: chunks of 32 tokens, simulated quantization, 4 segments of 8,192 tokens.
Memory per group of 32 numbers (formula, column cache_percent_of_fp16):
kivi: fp16 min + fp16 scale = 32 bits. symmetric: fp16 scale = 16 bits. mxfp4: 8-bit exponent = 8 bits.
Choose the dataset with an argument:
    python src/eval_fixed_precision.py wikitext2
    python src/eval_fixed_precision.py c4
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
GROUP_SIZE = 32  # numbers that share one scale
KEEP_FIRST = 4  # first tokens kept in fp16
KEEP_LAST = 128  # newest tokens kept in fp16
GROUP_BITS = {"kivi": 32, "symmetric": 16, "mxfp4": 8}  # extra bits stored per group
FP4_MAGNITUDES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]  # all magnitudes of an FP4 E2M1 number

# (method, bits). bits 16 means no quantization.
CONFIGS = [("fp16", 16), ("kivi", 4), ("symmetric", 4), ("mxfp4", 4), ("kivi", 2), ("symmetric", 2)]

if len(sys.argv) != 2 or sys.argv[1] not in ["wikitext2", "c4"]:
    sys.exit("usage: python src/eval_fixed_precision.py wikitext2|c4")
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
    peak = groups.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)  # clamp avoids dividing by 0

    if method == "symmetric":
        # Levels -max_index x scale ... 0 ... +max_index x scale, with max_index = 2^(bits-1) - 1:
        # 7 at 4 bits (15 levels), 1 at 2 bits (3 levels: -peak, 0, peak).
        max_index = 2 ** (bits - 1) - 1
        scale = peak / max_index
        indices = torch.round(groups / scale).clamp(-max_index, max_index)
        return indices * scale

    if method == "mxfp4":
        # Shared scale: a power of 2 chosen so that the peak lands between 4 and 8 (FP4's largest
        # magnitude is 6 = 1.5 x 2^2, hence the "- 2"). This is the rule of the MX standard.
        scale = 2.0 ** (torch.floor(torch.log2(peak)) - 2)
        scaled = (groups / scale).clamp(-6, 6)  # numbers above 6 are cut to 6 (MX does the same)
        # Round each number to the nearest FP4 magnitude, keep its sign.
        magnitudes = torch.tensor(FP4_MAGNITUDES, device=groups.device)
        nearest = (scaled.abs().unsqueeze(-1) - magnitudes).abs().argmin(dim=-1)
        return torch.sign(scaled) * magnitudes[nearest] * scale

    # kivi: evenly spaced levels between min and max (the same as Steps 2 and 3).
    minimum = groups.amin(dim=1, keepdim=True)
    maximum = groups.amax(dim=1, keepdim=True)
    levels = 2**bits - 1  # 15 steps for 4 bits, 3 steps for 2 bits
    scale = (maximum - minimum).clamp(min=1e-8) / levels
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


def quantize_ready_tokens(cache, quantized_until, length, bits, method):
    # The same as in Steps 2 and 3: quantize, in place, every full group of GROUP_SIZE tokens that
    # is not among the newest KEEP_LAST tokens. Returns the first token that is not quantized yet.
    while quantized_until + GROUP_SIZE <= length - KEEP_LAST:
        start, end = quantized_until, quantized_until + GROUP_SIZE
        for layer in cache.layers:
            # [0] drops the batch dimension: [8 heads, GROUP_SIZE tokens, 128 channels].
            keys = layer.keys[0, :, start:end, :]
            values = layer.values[0, :, start:end, :]
            layer.keys[0, :, start:end, :] = quantize_dequantize(keys, bits, "per_channel", method)
            layer.values[0, :, start:end, :] = quantize_dequantize(values, bits, "per_token", method)
        quantized_until = end
    return quantized_until


def perplexity(model, input_ids, method, bits):
    nll_sum = 0.0  # total negative log-likelihood over the counted predictions
    count = 0
    cache = None  # the first call creates the cache
    quantized_until = KEEP_FIRST  # the first KEEP_FIRST tokens are never quantized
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
                quantized_until = quantize_ready_tokens(cache, quantized_until, end, bits, method)
    return math.exp(nll_sum / count)


def cache_percent_of_fp16(method, bits):
    # Memory of the cache from the formula, as a percentage of the fp16 cache, at NUM_TOKENS tokens.
    # Kept tokens: 16 bits per number. Quantized tokens: bits per number + the extra bits per group.
    if bits == 16:
        return 100.0
    kept = KEEP_FIRST + KEEP_LAST
    quantized = NUM_TOKENS - kept
    bits_per_number = (kept * 16 + quantized * (bits + GROUP_BITS[method] / GROUP_SIZE)) / NUM_TOKENS
    return 100 * bits_per_number / 16


def config_label(method, bits):
    if bits == 16:
        return "fp16"
    return f"{method}, {bits}-bit"


tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cuda")

# Tokenize the text and keep the first NUM_SEGMENTS x NUM_TOKENS tokens.
total_tokens = NUM_SEGMENTS * NUM_TOKENS
text = load_text(DATASET)
input_ids = tokenizer(text, return_tensors="pt").input_ids[:, :total_tokens].to("cuda")
if input_ids.shape[1] < total_tokens:
    sys.exit(f"the {DATASET} text has only {input_ids.shape[1]} tokens, need {total_tokens}")
print(f"dataset: {DATASET}, {NUM_SEGMENTS} segments of {NUM_TOKENS} tokens, chunks of {CHUNK_SIZE}, "
      f"keep first {KEEP_FIRST} and last {KEEP_LAST}")

rows = []  # one row per segment and config
for segment in range(NUM_SEGMENTS):
    print(f"\nsegment {segment} (tokens {segment * NUM_TOKENS} to {(segment + 1) * NUM_TOKENS})")
    segment_ids = input_ids[:, segment * NUM_TOKENS : (segment + 1) * NUM_TOKENS]
    for method, bits in CONFIGS:
        ppl = perplexity(model, segment_ids, method, bits)
        # Each segment is compared with its own fp16 perplexity (the first config).
        if bits == 16:
            segment_fp16 = ppl
        increase = 100 * (ppl / segment_fp16 - 1)
        print(f"  {config_label(method, bits):16s} perplexity {ppl:9.3f}  ({increase:+7.1f}% vs. fp16)")
        rows.append({"segment": segment, "method": method, "bits": bits,
                     "cache_percent_of_fp16": cache_percent_of_fp16(method, bits),
                     "perplexity": ppl, "increase_percent": increase})

# Summary over the segments: average and spread (standard deviation) of the increase.
print(f"\nsummary over {NUM_SEGMENTS} segments (increase vs. fp16 of the same segment)")
for method, bits in CONFIGS:
    selected = [r for r in rows if r["method"] == method and r["bits"] == bits]
    ppls = [r["perplexity"] for r in selected]
    increases = [r["increase_percent"] for r in selected]
    print(f"  {config_label(method, bits):16s} perplexity {statistics.mean(ppls):9.3f}  "
          f"increase {statistics.mean(increases):+7.1f}% +- {statistics.stdev(increases):5.1f}  "
          f"cache {cache_percent_of_fp16(method, bits):5.2f}% of fp16")

# Per segment: is each method better than KIVI with the same bits?
print()
for method, bits in [("symmetric", 4), ("mxfp4", 4), ("symmetric", 2)]:
    kivi = [r["perplexity"] for r in rows if r["method"] == "kivi" and r["bits"] == bits]
    other = [r["perplexity"] for r in rows if r["method"] == method and r["bits"] == bits]
    wins = sum(o < k for o, k in zip(other, kivi))
    print(f"  {bits}-bit: {method} has a lower perplexity than kivi in {wins} of {NUM_SEGMENTS} segments")

output_path = f"results/fixed_precision_{DATASET}.csv"
os.makedirs("results", exist_ok=True)
with open(output_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"\nWrote {output_path}")

"""Step 1: perplexity of MXFP4 with the exact rules of the OCP MX specification v1.1.

The hardware (Verilog) of this meeting follows these rules, so these numbers are the quality of our hardware.
Meeting 2 (Step 4) already measured MXFP4, but its ties (a number exactly between two FP4 sizes) went to the
smaller size, which is not an MX rule. Here the rounding is exact and has two settings, the same two that
software can select in the hardware (both 0 = plain MX after reset):
- ROUND_MODE: "even" = ties to the even size (required by the spec), "away" = ties to the larger size.
- EXPADJ_EN: the spec's optional scale adjustment (scale x 2 when the peak would round up past 6).
Configs: fp16, the 4 setting combinations, and meeting 2's old rule ("down": ties to the smaller size),
all measured in the same run, so their differences are not caused by run-to-run noise.

Same setup as meeting 2, Step 4: keep_both (first 4 and last 128 tokens in fp16), chunks of 32 tokens,
keys grouped per channel and values per token (group size 32), simulated quantization, 4 segments of 8,192 tokens.
Memory per group of 32 numbers: 32 x 4 bits + one 8-bit E (the same for every config, the settings change no bits).
Choose the dataset with an argument:
    python src/eval_mx_ppl.py wikitext2
    python src/eval_mx_ppl.py c4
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
GROUP_SIZE = 32  # numbers that share one E (fixed by the MX spec)
KEEP_FIRST = 4  # first tokens kept in fp16
KEEP_LAST = 128  # newest tokens kept in fp16
E_BITS = 8  # bits of the shared scale E per group
CODE_BITS = 4  # bits per number

# The 8 sizes of an FP4 (E2M1) number. Its 3-bit size code is the position in this list (000 to 111).
FP4_SIZES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E_BIAS = 127  # E is stored as (scale exponent + 127)
E_NAN = 255  # the E code that means NaN (11111111)

# (label, round_mode, expadj). round_mode None means fp16, no quantization.
CONFIGS = [
    ("fp16", None, False),
    ("mx_even", "even", False),  # plain MX: the hardware's default
    ("mx_even_expadj", "even", True),
    ("mx_away", "away", False),
    ("mx_away_expadj", "away", True),
    ("old_down", "down", False),  # meeting 2's rule
]

if len(sys.argv) != 2 or sys.argv[1] not in ["wikitext2", "c4"]:
    sys.exit("usage: python src/eval_mx_ppl.py wikitext2|c4")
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


def mx_quantize(groups, round_mode, expadj):
    # groups: fp16 tensor [number of groups, 32]. Returns, exactly as the hardware outputs them:
    # e_codes [groups] (8-bit E, 0 to 255) and codes [groups, 32] (4-bit codes: sign bit, then 3-bit size).
    # float64 holds every fp16 number exactly, and every step below (dividing by a power of 2,
    # comparing distances) is exact in float64, so no rounding error sneaks in.
    x = groups.double()
    magnitude = x.abs()
    peak = magnitude.amax(dim=1)

    # floor(log2(peak)), exactly: frexp writes peak = mantissa x 2^exponent with mantissa in [0.5, 1).
    mantissa, exponent = torch.frexp(peak)
    floor_log2 = exponent - 1
    if expadj:
        # Spec, Eq. 4: +1 if rounding the peak to FP4 precision (1 mantissa bit) carries it to the next
        # power of 2. Its significand (2 x mantissa, between 1 and 2) then is 1.75 or more. Exactly 1.75 is
        # a tie between 1.5 and 2.0 that goes to 2.0 both with "even" and with "away".
        floor_log2 = floor_log2 + (2 * mantissa >= 1.75).long()
    scale_exponent = floor_log2 - 2  # 2 = the exponent of FP4's largest size (6 = 1.5 x 2^2)

    # Divide by the scale (a power of 2, so exact) and find the nearest FP4 size of every number.
    scaled = magnitude / torch.pow(2.0, scale_exponent.double()).unsqueeze(1)
    sizes = torch.tensor(FP4_SIZES, dtype=torch.float64, device=groups.device)
    distance = (scaled.unsqueeze(-1) - sizes).abs()  # [groups, 32, 8]
    is_nearest = distance == distance.amin(dim=-1, keepdim=True)
    # A tie is always between two neighbouring sizes: one with an even code, one with an odd code.
    # Among the nearest sizes, pick the one with the highest priority:
    position = torch.arange(8, device=groups.device)
    if round_mode == "even":
        priority = 2 - position % 2  # even codes 2, odd codes 1
    elif round_mode == "away":
        priority = position + 1  # the larger size
    else:  # "down", meeting 2's rule
        priority = 8 - position  # the smaller size
    size_code = (is_nearest * priority).argmax(dim=-1)
    # Numbers above 6 have 6 as their nearest size, so they are cut to 6 (the spec's clamping).

    sign = torch.signbit(x).long()  # the sign bit of the fp16 number (also 1 for -0)
    codes = sign * 8 + size_code
    e_codes = scale_exponent + E_BIAS

    # Special groups (the spec leaves the codes and the zero group's E to us; our choices):
    zero = peak == 0
    e_codes[zero] = 0
    codes[zero] = 0
    special = ~torch.isfinite(x).all(dim=1)  # a NaN or an infinity in the group
    e_codes[special] = E_NAN
    codes[special] = 0
    return e_codes, codes


def mx_dequantize(e_codes, codes):
    # e_codes [groups], codes [groups, 32] -> fp16 tensor [groups, 32]: FP4 size x 2^(E - 127), with the sign.
    sizes = torch.tensor(FP4_SIZES, dtype=torch.float64, device=codes.device)
    value = sizes[codes % 8] * torch.pow(2.0, (e_codes - E_BIAS).double()).unsqueeze(1)
    value = torch.where(codes >= 8, -value, value)  # -0.0 stays -0.0
    value[e_codes == E_NAN] = float("nan")
    # The conversion to fp16 rounds to the nearest fp16 number (ties to even), too large becomes +-inf.
    # For codes made by mx_quantize from fp16 numbers without expAdj, the result always fits fp16 exactly.
    # With expAdj, a peak of 57344 or more (significand 1.75 at the largest exponent) comes back as 65536 -> inf.
    return value.to(torch.float16)


def quantize_dequantize(tensor, mode, round_mode, expadj):
    # tensor has shape [8 heads, tokens, 128 channels], fp16.
    # per_channel: a group is GROUP_SIZE consecutive tokens of one channel.
    # per_token:   a group is GROUP_SIZE consecutive channels of one token.
    x = tensor
    if mode == "per_channel":
        x = x.transpose(1, 2)  # [heads, channels, tokens]: now the tokens are next to each other
    shape = x.shape
    e_codes, codes = mx_quantize(x.reshape(-1, GROUP_SIZE), round_mode, expadj)
    restored = mx_dequantize(e_codes, codes).reshape(shape)
    if mode == "per_channel":
        restored = restored.transpose(1, 2)  # back to [heads, tokens, channels]
    return restored


def quantize_ready_tokens(cache, quantized_until, length, round_mode, expadj):
    # The same as in meeting 2: quantize, in place, every full group of GROUP_SIZE tokens that
    # is not among the newest KEEP_LAST tokens. Returns the first token that is not quantized yet.
    while quantized_until + GROUP_SIZE <= length - KEEP_LAST:
        start, end = quantized_until, quantized_until + GROUP_SIZE
        for layer in cache.layers:
            # [0] drops the batch dimension: [8 heads, GROUP_SIZE tokens, 128 channels].
            keys = layer.keys[0, :, start:end, :]
            values = layer.values[0, :, start:end, :]
            layer.keys[0, :, start:end, :] = quantize_dequantize(keys, "per_channel", round_mode, expadj)
            layer.values[0, :, start:end, :] = quantize_dequantize(values, "per_token", round_mode, expadj)
        quantized_until = end
    return quantized_until


def perplexity(model, input_ids, round_mode, expadj):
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

            if round_mode is not None:
                quantized_until = quantize_ready_tokens(cache, quantized_until, end, round_mode, expadj)
    return math.exp(nll_sum / count)


def cache_percent_of_fp16(round_mode):
    # Memory of the cache from the formula, as a percentage of the fp16 cache, at NUM_TOKENS tokens.
    # Kept tokens: 16 bits per number. Quantized tokens: 4 bits per number + 8 bits of E per group of 32.
    if round_mode is None:
        return 100.0
    kept = KEEP_FIRST + KEEP_LAST
    quantized = NUM_TOKENS - kept
    bits_per_number = (kept * 16 + quantized * (CODE_BITS + E_BITS / GROUP_SIZE)) / NUM_TOKENS
    return 100 * bits_per_number / 16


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
    for label, round_mode, expadj in CONFIGS:
        ppl = perplexity(model, segment_ids, round_mode, expadj)
        # Each segment is compared with its own fp16 perplexity (the first config).
        if round_mode is None:
            segment_fp16 = ppl
        increase = 100 * (ppl / segment_fp16 - 1)
        print(f"  {label:16s} perplexity {ppl:9.3f}  ({increase:+7.2f}% vs. fp16)")
        rows.append({"segment": segment, "config": label, "round_mode": round_mode or "",
                     "expadj": int(expadj), "cache_percent_of_fp16": cache_percent_of_fp16(round_mode),
                     "perplexity": ppl, "increase_percent": increase})

# Summary over the segments: average and spread (standard deviation) of the increase.
print(f"\nsummary over {NUM_SEGMENTS} segments (increase vs. fp16 of the same segment)")
for label, round_mode, expadj in CONFIGS:
    selected = [r for r in rows if r["config"] == label]
    ppls = [r["perplexity"] for r in selected]
    increases = [r["increase_percent"] for r in selected]
    print(f"  {label:16s} perplexity {statistics.mean(ppls):9.3f}  "
          f"increase {statistics.mean(increases):+7.2f}% +- {statistics.stdev(increases):5.2f}  "
          f"cache {cache_percent_of_fp16(round_mode):5.2f}% of fp16")

# Per segment: is each other config better than plain MX (mx_even)?
print()
plain = [r["perplexity"] for r in rows if r["config"] == "mx_even"]
for label, round_mode, expadj in CONFIGS[2:]:
    other = [r["perplexity"] for r in rows if r["config"] == label]
    wins = sum(o < p for o, p in zip(other, plain))
    same = sum(o == p for o, p in zip(other, plain))
    print(f"  {label:16s} lower perplexity than mx_even in {wins} of {NUM_SEGMENTS} segments "
          f"(exactly equal in {same})")

output_path = f"results/mx_ppl_{DATASET}.csv"
os.makedirs("results", exist_ok=True)
with open(output_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"\nWrote {output_path}")

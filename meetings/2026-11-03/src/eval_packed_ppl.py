"""Step 1a: perplexity of the model when the packed KV cache is its only cache.

Last meeting (Step 3) measured quality with simulated quantization (quantize, then dequantize right
away, kept in fp16) and memory with real packing, separately. Here the model really runs on the
packed cache:
- old tokens are stored packed (KIVI grouping: keys per channel, values per token);
- before attention, each layer unpacks them into a temporary fp16 copy, uses it, and drops it;
- the newest tokens stay in fp16 until there are GROUP_SIZE of them, then they are packed too
  (KIVI does the same: per-channel key groups need GROUP_SIZE tokens).

Same setup as Step 3b of last meeting (chunked prefill, chunks of 1,024 tokens, 4 segments of
8,192 tokens), with fp16, simulated KIVI and packed KIVI side by side. Packed and simulated should
give almost the same perplexity: the only difference is that the packed cache stores min and scale
in fp16 instead of fp32. If they match, the packed cache works.
Choose the dataset with an argument:
    python src/eval_packed_ppl.py wikitext2
    python src/eval_packed_ppl.py c4
"""

import csv
import math
import os
import statistics
import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache, DynamicLayer

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
NUM_LAYERS = 28
NUM_TOKENS = 8192  # tokens per segment
NUM_SEGMENTS = 4  # segments 0-8k, 8k-16k, 16k-24k and 24k-32k of the text
CHUNK_SIZE = 1024
GROUP_SIZE = 32  # numbers that share one min and one scale

# (method, bits). method is "fp16", "simulated" (last meeting's Step 3b) or "packed" (new).
CONFIGS = [
    ("fp16", 16),
    ("simulated", 4),
    ("packed", 4),
    ("simulated", 2),
    ("packed", 2),
]

if len(sys.argv) != 2 or sys.argv[1] not in ["wikitext2", "c4"]:
    sys.exit("usage: python src/eval_packed_ppl.py wikitext2|c4")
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


# ---------------------------------------------------------------------------------------------
# Simulated quantization: the same function as in last meeting's Step 3b.
# ---------------------------------------------------------------------------------------------

def quantize_dequantize(tensor, bits, mode):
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


# ---------------------------------------------------------------------------------------------
# Real packing: quantize, pack_bits, unpack_bits and dequantize are copied from last meeting's
# Step 3c (pack_kv_cache.py).
# ---------------------------------------------------------------------------------------------

def quantize(tensor, bits, mode):
    # The same steps as quantize_dequantize(), but it stops after rounding and returns the
    # integer indices (0 to 2^bits - 1) with the min and scale of every group.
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


def pack_block(tensor, bits, mode):
    # Pack a block of tokens. tensor has shape [1, 8 heads, tokens, 128 channels].
    # [0] drops the batch dimension, because quantize() expects [heads, tokens, channels].
    indices, minimum, scale = quantize(tensor[0], bits, mode)
    return {"packed": pack_bits(indices, bits), "minimum": minimum, "scale": scale,
            "mode": mode, "shape": tensor[0].shape}


def unpack_block(block, bits):
    # The reverse of pack_block: a temporary fp16 tensor [1, 8 heads, tokens, 128 channels].
    indices = unpack_bits(block["packed"], bits)
    restored = dequantize(indices, block["minimum"], block["scale"], block["mode"], block["shape"])
    return restored.half().unsqueeze(0)  # unsqueeze(0) adds the batch dimension back


class PackedKVLayer(DynamicLayer):
    # The cache of one model layer. Old tokens are stored packed, in blocks. The newest tokens
    # are stored in fp16 (in self.keys and self.values) until there are GROUP_SIZE of them.
    # The model calls update() once per layer and forward pass; it gets back the full keys and
    # values (all tokens, in fp16) to compute attention with.

    def __init__(self, bits):
        super().__init__()
        self.bits = bits
        self.num_tokens = 0  # all tokens of this layer: packed + fp16
        self.packed_keys = []  # one packed block per entry
        self.packed_values = []

    def lazy_initialization(self, key_states, value_states):
        # Called by the first update(). Starts with no fp16 tokens: empty tensors with the right
        # shape [1, 8 heads, 0 tokens, 128 channels], so that torch.cat works with them.
        super().lazy_initialization(key_states, value_states)
        batch, heads, _, channels = key_states.shape
        self.keys = key_states.new_empty(batch, heads, 0, channels)
        self.values = value_states.new_empty(batch, heads, 0, channels)

    def update(self, key_states, value_states, *args, **kwargs):
        # key_states and value_states are the new tokens: [1, 8 heads, new tokens, 128 channels].
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self.num_tokens += key_states.shape[2]

        # 1. The keys and values for attention: unpack the old blocks into a temporary fp16 copy,
        #    then add the fp16 tokens and the new tokens. The copy is freed after attention,
        #    because nothing keeps a reference to it.
        old_keys = [unpack_block(block, self.bits) for block in self.packed_keys]
        old_values = [unpack_block(block, self.bits) for block in self.packed_values]
        all_keys = torch.cat(old_keys + [self.keys, key_states], dim=2)
        all_values = torch.cat(old_values + [self.values, value_states], dim=2)

        # 2. Store the new tokens: pack every full group of GROUP_SIZE fp16 tokens as one new
        #    block, keep the rest (fewer than GROUP_SIZE tokens) in fp16.
        #    Keys per channel and values per token, like KIVI.
        recent_keys = torch.cat([self.keys, key_states], dim=2)
        recent_values = torch.cat([self.values, value_states], dim=2)
        num_to_pack = (recent_keys.shape[2] // GROUP_SIZE) * GROUP_SIZE
        if num_to_pack > 0:
            self.packed_keys.append(pack_block(recent_keys[:, :, :num_to_pack], self.bits, "per_channel"))
            self.packed_values.append(pack_block(recent_values[:, :, :num_to_pack], self.bits, "per_token"))
        # .clone() copies the leftover tokens into a small new tensor. A slice alone would keep
        # the whole recent tensor (including the packed tokens) alive in memory.
        self.keys = recent_keys[:, :, num_to_pack:].clone()
        self.values = recent_values[:, :, num_to_pack:].clone()

        return all_keys, all_values

    def get_seq_length(self):
        # The model asks this to know where the new tokens start (positions and attention mask).
        return self.num_tokens


def perplexity(model, input_ids, method, bits):
    nll_sum = 0.0  # total negative log-likelihood over the counted predictions
    count = 0
    if method == "packed":
        cache = Cache(layers=[PackedKVLayer(bits) for _ in range(NUM_LAYERS)])
    else:
        cache = None  # the first call creates a normal fp16 cache (DynamicCache)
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

            # Simulated (last meeting's Step 3b): quantize the keys and values this chunk just
            # added, once, in place. The packed cache needs nothing here: update() did it.
            if method == "simulated":
                for layer in cache.layers:
                    new_keys = layer.keys[0, :, start:end, :]
                    new_values = layer.values[0, :, start:end, :]
                    layer.keys[0, :, start:end, :] = quantize_dequantize(new_keys, bits, "per_channel")
                    layer.values[0, :, start:end, :] = quantize_dequantize(new_values, bits, "per_token")
    return math.exp(nll_sum / count)


def config_label(method, bits):
    if method == "fp16":
        return "fp16"
    return f"{method} KIVI, {bits}-bit"


tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cuda")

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
    for method, bits in CONFIGS:
        ppl = perplexity(model, segment_ids, method, bits)
        # Each segment is compared with its own fp16 perplexity (the first config).
        if method == "fp16":
            segment_fp16 = ppl
        increase = 100 * (ppl / segment_fp16 - 1)
        print(f"  {config_label(method, bits):25s} perplexity {ppl:8.3f}  ({increase:+6.1f}% vs. fp16)")
        rows.append({"segment": segment, "method": method, "bits": bits,
                     "perplexity": ppl, "increase_percent": increase})

# Summary over the segments: average and spread (standard deviation) of the increase.
print(f"\nsummary over {NUM_SEGMENTS} segments (increase vs. fp16 of the same segment)")
for method, bits in CONFIGS:
    selected = [r for r in rows if r["method"] == method and r["bits"] == bits]
    ppls = [r["perplexity"] for r in selected]
    increases = [r["increase_percent"] for r in selected]
    print(f"  {config_label(method, bits):25s} perplexity {statistics.mean(ppls):8.3f}  "
          f"increase {statistics.mean(increases):+6.1f}% +- {statistics.stdev(increases):4.1f}")

# The correctness check: packed vs. simulated in every segment.
for bits in [4, 2]:
    simulated = [r["perplexity"] for r in rows if r["method"] == "simulated" and r["bits"] == bits]
    packed = [r["perplexity"] for r in rows if r["method"] == "packed" and r["bits"] == bits]
    largest = max(100 * abs(p / s - 1) for p, s in zip(packed, simulated))
    print(f"  {bits}-bit: largest difference packed vs. simulated over the segments: {largest:.3f}%")

output_path = f"results/packed_ppl_{DATASET}.csv"
os.makedirs("results", exist_ok=True)
with open(output_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"\nWrote {output_path}")

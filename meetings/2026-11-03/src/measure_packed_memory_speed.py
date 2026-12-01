"""Step 1b: real GPU memory and speed of the model running on the packed KV cache.

For each context length (8k, 16k, 32k tokens) and each cache (fp16, packed 4-bit, packed 2-bit):
1. Prefill: feed the context in chunks of 1,024 tokens (timed).
2. Memory: the cache size counted from its tensors, the formula, and the GPU counter
   (memory in use minus the model weights). Also the peak: the most memory used at any moment,
   which includes the temporary fp16 copy of the unpacked layer and the attention computations.
3. Decoding: generate DECODE_TOKENS new tokens one by one, each fed back in (timed).
The packed cache is the same as in Step 1a (PackedKVLayer). Unpacking is done with plain PyTorch
operations, not with special GPU kernels like KIVI's, so the speed is an upper bound of the cost.
"""

import csv
import os
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache, DynamicLayer

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
NUM_LAYERS = 28
LENGTHS = [8192, 16384, 32768]  # context lengths to test
CHUNK_SIZE = 1024
DECODE_TOKENS = 32  # new tokens generated one by one after the prefill
GROUP_SIZE = 32  # numbers that share one min and one scale
CONFIGS = [("fp16", 16), ("packed", 4), ("packed", 2)]  # (method, bits)
NUMBERS_PER_TOKEN = 2 * 28 * 8 * 128  # (key + value) x layers x KV heads x head_dim
GIB = 1024**3


# ---------------------------------------------------------------------------------------------
# The packed cache: copied from Step 1a (eval_packed_ppl.py), which copied the first four
# functions from last meeting's Step 3c.
# ---------------------------------------------------------------------------------------------

def quantize(tensor, bits, mode):
    # Returns the integer indices (0 to 2^bits - 1) with the min and scale of every group.
    # tensor has shape [8 heads, tokens, 128 channels].
    # per_channel: a group is GROUP_SIZE consecutive tokens of one channel.
    # per_token:   a group is GROUP_SIZE consecutive channels of one token.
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


# ---------------------------------------------------------------------------------------------
# Measuring
# ---------------------------------------------------------------------------------------------

def counted_cache_bytes(cache, method):
    # The size of the cache, added up from its own tensors.
    total = 0
    for layer in cache.layers:
        # fp16 tokens: all tokens for the fp16 cache, the newest < GROUP_SIZE for the packed one.
        total += layer.keys.numel() * layer.keys.element_size()
        total += layer.values.numel() * layer.values.element_size()
        if method == "packed":
            for block in layer.packed_keys + layer.packed_values:
                # 1 byte per packed byte, 2 bytes per fp16 min and scale.
                total += block["packed"].numel() + block["minimum"].numel() * 2 + block["scale"].numel() * 2
    return total


def formula_cache_bytes(tokens, bits):
    # fp16: 2 bytes per number. Packed: bits per number + 32 bits (min and scale) per group.
    if bits == 16:
        return tokens * NUMBERS_PER_TOKEN * 2
    return tokens * NUMBERS_PER_TOKEN * (bits + 32 / GROUP_SIZE) / 8


def run_one(model, input_ids, method, bits, weights_bytes):
    # Prefill input_ids, measure memory, then decode DECODE_TOKENS tokens. Returns one result row.
    tokens = input_ids.shape[1]
    if method == "packed":
        cache = Cache(layers=[PackedKVLayer(bits) for _ in range(NUM_LAYERS)])
    else:
        cache = None  # the first call creates a normal fp16 cache (DynamicCache)

    with torch.no_grad():
        # 1. Prefill, timed. synchronize() waits until the GPU has really finished its work,
        #    otherwise the timer would stop too early.
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start_time = time.perf_counter()
        for start in range(0, tokens, CHUNK_SIZE):
            chunk = input_ids[:, start : start + CHUNK_SIZE]
            # logits_to_keep=1: only the prediction for the last token is computed, so the large
            # logits of the whole chunk do not take memory.
            outputs = model(chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = outputs.past_key_values
        torch.cuda.synchronize()
        prefill_seconds = time.perf_counter() - start_time
        prefill_peak = torch.cuda.max_memory_allocated() - weights_bytes

        # 2. Memory right after the prefill. Memory in use minus the weights is the cache
        #    (plus a few small tensors like outputs.logits, a few KB).
        measured = torch.cuda.memory_allocated() - weights_bytes
        counted = counted_cache_bytes(cache, method)

        # 3. Decoding, timed: always take the most likely next token and feed it back in.
        next_token = outputs.logits[:, -1:].argmax(dim=-1)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start_time = time.perf_counter()
        for _ in range(DECODE_TOKENS):
            outputs = model(next_token, past_key_values=cache, use_cache=True)
            next_token = outputs.logits[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()
        decode_seconds = time.perf_counter() - start_time
        decode_peak = torch.cuda.max_memory_allocated() - weights_bytes

    return {
        "tokens": tokens,
        "method": method,
        "bits": bits,
        "formula_gib": formula_cache_bytes(tokens, bits) / GIB,
        "counted_gib": counted / GIB,
        "measured_gib": measured / GIB,
        "prefill_peak_gib": prefill_peak / GIB,
        "decode_peak_gib": decode_peak / GIB,
        "prefill_seconds": prefill_seconds,
        "decode_ms_per_token": 1000 * decode_seconds / DECODE_TOKENS,
    }


tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cuda")

# Join the WikiText-2 test split into one long text and keep the first max(LENGTHS) tokens.
# The dataset does not matter for memory and speed: they depend only on the number of tokens.
dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
text = "\n\n".join(dataset["text"])
input_ids = tokenizer(text, return_tensors="pt").input_ids[:, : max(LENGTHS)].to("cuda")

# Memory in use now: the model weights (and the small input_ids). Everything above it is cache.
torch.cuda.synchronize()
weights_bytes = torch.cuda.memory_allocated()
print(f"weights: {weights_bytes / GIB:.3f} GiB")

# Warm-up: the first forward pass on a GPU is slow (it loads its kernels), so do one that is
# not measured. Otherwise the first measured configuration would look slower than it is.
run_one(model, input_ids[:, :CHUNK_SIZE], "packed", 4, weights_bytes)

rows = []
for tokens in LENGTHS:
    for method, bits in CONFIGS:
        row = run_one(model, input_ids[:, :tokens], method, bits, weights_bytes)
        rows.append(row)
        print(f"{tokens:6d} tokens, {method:6s} {bits:2d}-bit: cache {row['measured_gib']:.3f} GiB "
              f"(formula {row['formula_gib']:.3f}), prefill peak {row['prefill_peak_gib']:.3f} GiB, "
              f"prefill {row['prefill_seconds']:.1f} s, decode {row['decode_ms_per_token']:.1f} ms/token")
        # Free this cache before the next run, so runs do not affect each other.
        torch.cuda.empty_cache()

# Print a table and save it as CSV.
columns = list(rows[0].keys())
print("\n" + " | ".join(columns))
for row in rows:
    print(" | ".join(f"{row[c]:.3f}" if isinstance(row[c], float) else str(row[c]) for c in columns))

output_path = "results/packed_memory_speed.csv"
os.makedirs("results", exist_ok=True)
with open(output_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {output_path}")

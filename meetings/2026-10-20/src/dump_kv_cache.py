"""Step 2c: run 8k tokens through the model and save the KV cache of 3 layers to a file.

The file is used in Step 2d to look at the values inside the cache.
Choose the dataset with an argument:
    python src/dump_kv_cache.py wikitext2
    python src/dump_kv_cache.py c4
"""

import os
import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
NUM_TOKENS = 8192
CHUNK_SIZE = 1024
LAYERS_TO_SAVE = [0, 13, 27]  # first, middle and last layer
MIB = 1024**2

if len(sys.argv) != 2 or sys.argv[1] not in ["wikitext2", "c4"]:
    sys.exit("usage: python src/dump_kv_cache.py wikitext2|c4")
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


tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cuda")

# Tokenize the text and keep the first NUM_TOKENS tokens.
text = load_text(DATASET)
input_ids = tokenizer(text, return_tensors="pt").input_ids[:, :NUM_TOKENS].to("cuda")
if input_ids.shape[1] < NUM_TOKENS:
    sys.exit(f"the {DATASET} text has only {input_ids.shape[1]} tokens, need {NUM_TOKENS}")
print(f"dataset: {DATASET}, tokens used: {input_ids.shape[1]}")

# Chunked prefill, the same as in Step 1 (see measure_kv_cache.py for why we use chunks).
cache = None  # the first call creates the cache
with torch.no_grad():
    for start in range(0, NUM_TOKENS, CHUNK_SIZE):
        chunk = input_ids[:, start : start + CHUNK_SIZE]
        outputs = model(chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = outputs.past_key_values

# Copy the chosen layers to the CPU. [0] drops the batch dimension, so each tensor has
# shape [8 KV heads, 8192 tokens, 128 channels]. The keys already have RoPE applied,
# because the cache stores them that way.
dump = {"dataset": DATASET, "layers": {}}
for i in LAYERS_TO_SAVE:
    dump["layers"][i] = {
        "keys": cache.layers[i].keys[0].cpu(),
        "values": cache.layers[i].values[0].cpu(),
    }
    print(f"layer {i}: keys {list(dump['layers'][i]['keys'].shape)}, "
          f"values {list(dump['layers'][i]['values'].shape)}, dtype {dump['layers'][i]['keys'].dtype}")

output_path = f"results/kv_dump_{DATASET}.pt"
os.makedirs("results", exist_ok=True)
torch.save(dump, output_path)
print(f"Wrote {output_path} ({os.path.getsize(output_path) / MIB:.1f} MiB)")

"""Step 1a: load the model in fp16 and measure how much GPU memory the weights use.

Expected: about 5.98 GiB.
"""

import os

import torch
from transformers import AutoModelForCausalLM

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
GIB = 1024**3

# GPU memory in use before the model is loaded (should be 0).
before = torch.cuda.memory_allocated()

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cuda")

# GPU memory in use after loading. The difference is the weights.
after = torch.cuda.memory_allocated()
measured = after - before

# Check: every parameter in fp16 takes 2 bytes.
num_params = sum(p.numel() for p in model.parameters())
expected = num_params * 2

lines = [
    f"parameters: {num_params:,}",
    f"expected weights (params x 2 bytes): {expected / GIB:.2f} GiB",
    f"measured weights (memory_allocated): {measured / GIB:.2f} GiB",
]

report = "\n".join(lines)
print(report)

os.makedirs("results", exist_ok=True)
with open("results/weights_memory.txt", "w") as f:
    f.write(report + "\n")
print("Wrote results/weights_memory.txt")

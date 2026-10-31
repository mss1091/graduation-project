"""Sanity check: print library versions and the GPU, then write a small file to results/.

If the output file shows up in Google Drive, the whole Colab pipeline works.
"""

import os
from datetime import datetime

import torch
import transformers
from huggingface_hub import whoami
from transformers import AutoConfig

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"

# Both calls fail with an error if the Hugging Face login or the model access is missing.
# AutoConfig downloads only the small config.json, not the model weights.
hf_user = whoami()["name"]
config = AutoConfig.from_pretrained(MODEL_ID)

lines = [
    f"time: {datetime.now().isoformat(timespec='seconds')}",
    f"torch: {torch.__version__}",
    f"transformers: {transformers.__version__}",
    f"cuda available: {torch.cuda.is_available()}",
]
if torch.cuda.is_available():
    lines.append(f"gpu: {torch.cuda.get_device_name(0)}")
lines.append(f"hf user: {hf_user}")
lines.append(
    f"model config: {config.num_hidden_layers} layers, "
    f"{config.num_key_value_heads} KV heads, head_dim {config.head_dim}"
)

report = "\n".join(lines)
print(report)

os.makedirs("results", exist_ok=True)
with open("results/env_check.txt", "w") as f:
    f.write(report + "\n")
print("Wrote results/env_check.txt")

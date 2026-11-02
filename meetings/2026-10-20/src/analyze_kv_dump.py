"""Step 2d: find where the large values in the KV cache dump from Step 2c are: in channels or in tokens.

For each layer, for keys and for values:
- per channel: the largest |value| of each of the 1024 channels (8 KV heads x 128) over all tokens
- per token: the largest |value| of each of the 8,192 tokens over all heads and channels
"max / median" says how much the largest one stands out from a typical one. KIVI quantizes keys
per channel, because a few key channels are much larger than the rest.
Run dump_kv_cache.py first. This script does not need a GPU.
Choose the dataset with an argument:
    python src/analyze_kv_dump.py wikitext2
    python src/analyze_kv_dump.py c4
"""

import csv
import os
import sys

import matplotlib.pyplot as plt
import torch

HEAD_DIM = 128
TOP_N = 5  # how many of the largest key channels to print

# Colors: blue for keys, orange for values, light gray for the head boundaries.
KEY_COLOR = "#2a78d6"
VALUE_COLOR = "#eb6834"
TEXT_COLOR = "#0b0b0b"
GRID_COLOR = "#e4e3df"

if len(sys.argv) != 2 or sys.argv[1] not in ["wikitext2", "c4"]:
    sys.exit("usage: python src/analyze_kv_dump.py wikitext2|c4")
DATASET = sys.argv[1]


def channel_abs_max(tensor):
    # tensor has shape [8 heads, tokens, 128 channels].
    # amax over dim 1 (tokens) gives [8, 128]: the largest |value| of each channel.
    # flatten() puts the 8 heads one after another: index = head * 128 + channel.
    return tensor.float().abs().amax(dim=1).flatten()


def token_abs_max(tensor):
    # amax over dims 0 and 2 (heads and channels) gives one number per token.
    return tensor.float().abs().amax(dim=(0, 2))


def max_over_median(numbers):
    # How much the largest number stands out from a typical (median) one.
    return (numbers.max() / numbers.median()).item()


def draw(ax, numbers, color, title, xlabel):
    # One panel: a bar per channel or a line over the tokens.
    if len(numbers) == 8 * HEAD_DIM:
        ax.bar(range(len(numbers)), numbers.tolist(), width=1.0, color=color)
        # Dotted lines between the 8 heads.
        for head in range(1, 8):
            ax.axvline(head * HEAD_DIM, color=GRID_COLOR, linewidth=1, linestyle=":")
    else:
        ax.plot(numbers.tolist(), color=color, linewidth=0.6)
    ax.set_xlim(0, len(numbers))
    ax.set_ylim(0, None)
    ax.set_title(title, color=TEXT_COLOR, fontsize=10)
    ax.set_xlabel(xlabel, color=TEXT_COLOR)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


dump = torch.load(f"results/kv_dump_{DATASET}.pt")
layers = list(dump["layers"].keys())
num_tokens = dump["layers"][layers[0]]["keys"].shape[1]
print(f"dataset: {DATASET}, tokens: {num_tokens}, layers: {layers}")

# Two figures with the same layout: rows are layers, columns are keys and values.
fig_channels, axes_channels = plt.subplots(len(layers), 2, figsize=(11, 2.6 * len(layers)), sharey="row")
fig_tokens, axes_tokens = plt.subplots(len(layers), 2, figsize=(11, 2.6 * len(layers)), sharey="row")
csv_rows = []

for row, layer in enumerate(layers):
    print(f"\nlayer {layer}:")
    for col, kind in enumerate(["keys", "values"]):
        tensor = dump["layers"][layer][kind]
        channels = channel_abs_max(tensor)
        tokens = token_abs_max(tensor)
        channel_ratio = max_over_median(channels)
        token_ratio = max_over_median(tokens)

        print(f"  {kind:6s}: max |value| {channels.max().item():6.2f}, "
              f"max / median per channel {channel_ratio:4.1f}, per token {token_ratio:4.1f}")
        if kind == "keys":
            # The largest key channels as (head, channel), to compare the two datasets.
            top = torch.topk(channels, TOP_N).indices.tolist()
            print(f"          largest key channels (head, channel): "
                  f"{[(i // HEAD_DIM, i % HEAD_DIM) for i in top]}")

        csv_rows.append({"layer": layer, "kind": kind, "max_abs": channels.max().item(),
                         "channel_ratio": channel_ratio, "token_ratio": token_ratio})

        color = KEY_COLOR if kind == "keys" else VALUE_COLOR
        draw(axes_channels[row][col], channels, color,
             f"layer {layer}, {kind} (max / median = {channel_ratio:.1f})", "channel (8 heads x 128)")
        draw(axes_tokens[row][col], tokens, color,
             f"layer {layer}, {kind} (max / median = {token_ratio:.1f})", "token position")
    axes_channels[row][0].set_ylabel("max |value|", color=TEXT_COLOR)
    axes_tokens[row][0].set_ylabel("max |value|", color=TEXT_COLOR)

fig_channels.suptitle(f"Largest |value| per channel over {num_tokens} tokens ({DATASET})",
                      color=TEXT_COLOR, fontsize=12)
fig_tokens.suptitle(f"Largest |value| per token over all channels ({DATASET})", color=TEXT_COLOR, fontsize=12)

os.makedirs("results", exist_ok=True)
for fig, name in [(fig_channels, "channels"), (fig_tokens, "tokens")]:
    fig.tight_layout()
    png_path = f"results/kv_{name}_{DATASET}.png"
    fig.savefig(png_path, dpi=200)
    print(f"Wrote {png_path}")

csv_path = f"results/kv_analysis_{DATASET}.csv"
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
    writer.writeheader()
    writer.writerows(csv_rows)
print(f"Wrote {csv_path}")

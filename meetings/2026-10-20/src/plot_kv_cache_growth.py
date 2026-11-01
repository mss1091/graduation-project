"""Step 1d: plot KV cache memory against context length from results/kv_cache_growth.csv.

Run measure_kv_cache.py first. This script does not need a GPU.
"""

import csv

import matplotlib.pyplot as plt

BYTES_PER_TOKEN = 2 * 28 * 8 * 128 * 2  # same formula as in measure_kv_cache.py
GIB = 1024**3

# Colors: blue for the cache, orange for the peak, gray for the weights (a reference line).
CACHE_COLOR = "#2a78d6"
PEAK_COLOR = "#eb6834"
WEIGHTS_COLOR = "#52514e"
TEXT_COLOR = "#0b0b0b"
GRID_COLOR = "#e4e3df"

with open("results/kv_cache_growth.csv") as f:
    rows = list(csv.DictReader(f))

tokens = [int(row["tokens"]) for row in rows]
measured_cache = [float(row["measured_cache_gib"]) for row in rows]
peak = [float(row["peak_gib"]) for row in rows]
weights = float(rows[0]["weights_gib"])

# The formula as a straight line from 0 tokens to the longest context.
formula_x = [0, tokens[-1]]
formula_y = [x * BYTES_PER_TOKEN / GIB for x in formula_x]

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.axhline(weights, color=WEIGHTS_COLOR, linewidth=1.5, linestyle="--", label="model weights (fp16)")
ax.plot(tokens, peak, color=PEAK_COLOR, linewidth=2, marker="o", markersize=8, label="peak GPU memory")
ax.plot(formula_x, formula_y, color=CACHE_COLOR, linewidth=2, label="KV cache, formula (112 KiB per token)")
ax.plot(tokens, measured_cache, color=CACHE_COLOR, linestyle="none", marker="o", markersize=8,
        markeredgecolor="white", markeredgewidth=2, label="KV cache, measured")

# Label the last value of each line directly, so the numbers can be read without the axis.
ax.annotate(f"{weights:.2f} GiB", (tokens[-1], weights), xytext=(8, 6), textcoords="offset points",
            color=TEXT_COLOR, fontsize=9)
ax.annotate(f"{peak[-1]:.2f} GiB", (tokens[-1], peak[-1]), xytext=(8, -3), textcoords="offset points",
            color=TEXT_COLOR, fontsize=9)
ax.annotate(f"{measured_cache[-1]:.2f} GiB", (tokens[-1], measured_cache[-1]), xytext=(8, -3),
            textcoords="offset points", color=TEXT_COLOR, fontsize=9)

ax.set_xticks([0] + tokens)
ax.set_xticklabels(["0"] + [f"{t // 1024}k" for t in tokens])
ax.set_xlim(0, tokens[-1] * 1.12)  # room for the labels on the right
ax.set_ylim(0, max(peak) * 1.15)
ax.set_xlabel("context length (tokens)", color=TEXT_COLOR)
ax.set_ylabel("GPU memory (GiB)", color=TEXT_COLOR)
ax.set_title("KV cache memory grows linearly with context length\nLlama-3.2-3B-Instruct, fp16, T4",
             color=TEXT_COLOR, fontsize=11)

# Keep the grid and the frame light, so the data stands out.
ax.grid(axis="y", color=GRID_COLOR, linewidth=1)
ax.set_axisbelow(True)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=9)

fig.tight_layout()
fig.savefig("results/kv_cache_growth.png", dpi=200)
print("Wrote results/kv_cache_growth.png")

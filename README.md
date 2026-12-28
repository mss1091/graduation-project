# On-The-Fly Dynamic KV Cache Compactor

ITU Computer Engineering senior project by Mehmet Sait Sever, advised by Ayse Yilmazer.
It studies how much memory the KV cache uses during LLM inference and how to compress it,
using `meta-llama/Llama-3.2-3B-Instruct`. Inference only, no training.

## Results

The results of each advisor meeting are published at https://mss1091.github.io/graduation-project/

## Layout

Work is organized by advisor meeting (every two weeks). Each meeting gets a folder named
after its date, holding the work toward the goals set in that meeting.

| Path | Contents |
|---|---|
| `colab/setup_colab_environment.ipynb` | Sets up a Colab session and checks that everything works |
| `src/` | Shared scripts (environment check) |
| `meetings/YYYY-MM-DD/` | Work after the meeting on that date: one notebook per step and its scripts in `src/`; from meeting 3 also `rtl/` (Verilog designs, testbenches and their test files, run in Vivado) |
| `results/` | Outputs, not tracked by git (a link to Google Drive on Colab), also inside each meeting folder |
| `docs/` | The results website (GitHub Pages): one page per meeting, with the result files it reads |

On Google Drive, the outputs of a meeting go to `MyDrive/kv-cache-project/meetings/YYYY-MM-DD/results`.

## Getting started on Colab

1. Add `GITHUB_TOKEN` and `HF_TOKEN` to Colab Secrets and enable notebook access for both.
2. Open `colab/setup_colab_environment.ipynb`, choose a T4 GPU runtime, and run all cells.
3. The last cell prints your Hugging Face username and the model config,
   and saves `env_check.txt` to `MyDrive/kv-cache-project/results`.

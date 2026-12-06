# Mamba vs Transformer: memory and speed as the context grows

Demo of the Group 4 presentation *Beyond the Transformer: SSMs, Mamba & hybrids*
(NLP (TALN), Master AI & Data Science).

We run two language models of the same size on the same prompts and measure, as the prompt grows from 1K to 32K tokens:

| | Pythia-1.4B (Transformer) | Mamba-1.4B (selective SSM) |
|---|---|---|
| Hugging Face id | `EleutherAI/pythia-1.4b` | `state-spaces/mamba-1.4b-hf` |
| Memory kept between tokens | KV cache, grows with the context | fixed-size state |
| Tokenizer | GPT-NeoX | GPT-NeoX (the same) |

Because the two models share a tokenizer, they receive exactly the same prompt token ids.

## What is measured

For each model and each context length `L`, `benchmark.py`:

1. builds a prompt of exactly `L` token ids (fixed seed);
2. generates 64 new tokens with greedy decoding (batch 1, float16);
3. records:
   - **memory held per sequence**: GPU memory allocated after the prompt, minus the weights. This is the KV cache for Pythia and the SSM state for Mamba. The formula's prediction is stored next to it;
   - **decode speed**: 1 / median time between two generated tokens;
   - **prefill time**: time to the first token;
   - peak memory during prefill and during decoding.

A CUDA out-of-memory error is stored as a result (`"OOM"`), not a crash.

## Repository layout

```
benchmark.py            the benchmark (models, lengths, VRAM cap; writes results/*.json)
chunked_scan.py         memory-bounded selective scan for the pure-PyTorch Mamba path
plot.py                 memory and speed charts from a results file
tests/                  checks that the chunked scan matches the transformers reference
make_notebook.py        generates mamba_demo_colab.ipynb from the files above
mamba_demo_colab.ipynb  the whole demo as one Google Colab notebook
results/                our runs: results.json, run.log and charts (laptop); colab/ (Tesla T4)
docs/bibliography.md    the 20 papers behind the presentation
requirements.txt        pinned versions
```

## Installation

You need Python 3.10 or newer and an NVIDIA GPU with CUDA. The benchmark stops if CUDA is not available.

```bash
git clone <repository-url>
cd mamba-vs-transformer-demo
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux / macOS: source .venv/bin/activate

# 1. PyTorch with CUDA: pick the command for your CUDA version on https://pytorch.org, e.g.
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
# 2. Everything else
pip install -r requirements.txt
```

The models are downloaded from Hugging Face the first time you run (about 5.2 GB for Mamba-1.4B and 2.8 GB for Pythia-1.4B). No account or token is needed.

**Optional, Linux only: the fused Mamba kernels.** `pip install mamba-ssm causal-conv1d` installs the CUDA kernels that give Mamba its real speed. Without them, `transformers` falls back to a pure-PyTorch scan: the results are correct but slower.
- These kernels do not exist on Windows.
- On Colab we tried to install them, but they were not usable in our run.
- So **both of our runs use the pure-PyTorch scan**.

## Reproducing our results

```bash
python -m pytest -q tests                                   # 1. the chunked scan equals the reference (CPU, seconds)
python benchmark.py --quick --out results/scratch.json      # 2. smoke test: 1K and 2K tokens, a few minutes
python benchmark.py --lengths 1024 2048 4096 8192 16384 32768 --vram-gb 6 --out results/scratch_full.json
                                                            # 3. the full sweep (about 15 min on our laptop)
python plot.py --results results/scratch_full.json          # 4. memory and speed charts next to the json
```

Passing `--out` keeps our shipped `results/results.json` unchanged. Without it, `benchmark.py` overwrites that file.

| Option | Meaning |
|---|---|
| `--models mamba pythia` | models to run (also `mamba-2.8b`, and `llama` = Llama-3.2-1B, which needs Hugging Face access) |
| `--lengths ...` | context lengths in tokens |
| `--new-tokens 64` | tokens generated per run |
| `--vram-gb 6` | behave like a GPU with this much memory (e.g. 6 on a 15 GB T4, to match a 6 GB laptop) |
| `--vram-cap 0.92` | fraction of that memory PyTorch may use. Past it we record OOM instead of letting Windows spill silently into slow shared memory |
| `--no-kernels` | ignore `mamba_ssm` / `causal_conv1d` even if installed, and use the pure-PyTorch scan |
| `--quick` | 1K and 2K tokens, 32 new tokens |
| `--out path.json` | where to write the results |

### On Google Colab

1. Open `mamba_demo_colab.ipynb` in Colab and choose *Runtime → Change runtime type → T4 GPU*.
2. Choose *Runtime → Run all*.

The notebook writes the code, runs the tests and the benchmark, draws the charts, and downloads `mamba_results.zip`. It takes about 25 minutes. If you edit a `.py` file, regenerate the notebook with `python make_notebook.py`.

## Our results

GB means GiB (2³⁰ bytes). Pythia was trained on 2,048-token contexts, so beyond 2K these runs measure cost, not output quality.

### Laptop: RTX 3050 6 GB, Windows 11, 2026-12-04 (`results/results.json`, log in `results/run.log`)

| Context | Pythia KV cache | Pythia decode | Mamba state | Mamba decode | Mamba prefill |
|---:|---:|---:|---:|---:|---:|
| 1K | 0.20 GB | 21.4 tok/s | 8 MB | 7.8 tok/s | 11.8 s |
| 2K | 0.38 GB | 24.8 tok/s | 8 MB | 8.4 tok/s | 22.2 s |
| 4K | 0.76 GB | 20.0 tok/s | 8 MB | 7.5 tok/s | 43.1 s |
| 8K | 1.51 GB | 13.9 tok/s | 8 MB | 8.4 tok/s | 82.1 s |
| 16K | OOM (needs 3.0 GB) | – | 8 MB | 7.2 tok/s | 184.7 s |
| 32K | OOM (needs 6.0 GB) | – | 9 MB | 6.5 tok/s | 342.6 s |

### Google Colab: Tesla T4 15 GB, Linux, 2026-12-05 (`results/colab/`)

| Context | Pythia KV cache | Pythia decode | Mamba state | Mamba decode | Mamba prefill |
|---:|---:|---:|---:|---:|---:|
| 1K | 0.20 GB | 33.5 tok/s | 8 MB | 12.1 tok/s | 6.4 s |
| 2K | 0.38 GB | 14.3 tok/s* | 8 MB | 14.9 tok/s | 13.6 s |
| 4K | 0.76 GB | 33.6 tok/s | 8 MB | 12.7 tok/s | 27.2 s |
| 8K | 1.51 GB | 22.8 tok/s | 8 MB | 15.0 tok/s | 53.7 s |
| 16K | 3.01 GB | 13.2 tok/s | 8 MB | 15.0 tok/s | 107.0 s |
| 32K | 6.01 GB | 7.0 tok/s | 9 MB | 15.0 tok/s | 217.0 s |

\* A single noisy run. The trend is clean from 4K on.

### What this shows

- **Memory:**
  - Pythia's KV cache matches the formula `2 × layers × d_model × 2 bytes × L` (24 layers, d_model 2048, so 192 KB per token).
  - It runs out of memory on the 6 GB GPU at 16K tokens.
  - Mamba's state stays at about 8 MB from 1K to 32K: the SSM state plus the convolution window, 7.3 MB by formula, plus small allocator buffers.
  - Some runs measure about 16 MB instead, for example our Colab `results_torch.json` and a later `--quick` check on the laptop. That is exactly twice as much, which suggests the state is kept in float32 in those runs. Either way the size does not change with the context.
- **Decode speed:**
  - Transformer decoding slows down as the context grows, because every new token reads the whole cache: from 33.5 to 7.0 tok/s on the T4.
  - Mamba's decoding is flat, because every token costs the same.
  - On the T4, Mamba is faster from 16K on and **2.1× faster at 32K**, with a state about 700× smaller than the KV cache.

### What it does not show

- **The paper's absolute speed.** The Mamba paper reports about 5× the generation throughput of a same-size Transformer. That needs the fused CUDA kernels, which we could not use. Our pure-PyTorch scan launches many small GPU kernels, so it is limited by kernel-launch overhead.
- **Mamba's prefill.** It is slow here (343 s at 32K on the laptop) for the same reason.

## Implementation notes

- **`chunked_scan.py`:**
  - The reference scan in `transformers` builds a `(batch, d_inner, L, N)` float32 tensor. That is 8 GiB at 32K tokens for Mamba-1.4B.
  - Our scan computes the same recurrence `chunk` tokens at a time and carries the state between chunks, so extra memory is O(chunk) instead of O(L).
  - Without it, Mamba cannot reach 32K tokens on 6 GB.
  - It is installed only when `mamba_ssm` is absent, and `tests/test_chunked_scan.py` checks it against the reference.
- **`torch.cuda.set_per_process_memory_fraction`** turns Windows' silent spill into shared system memory into a real OOM, so the Transformer's limit is visible.
- **The first `put` of the streamer is the prompt.** The first generated token splits each run into a prefill phase and a decode phase, both for timing and for memory.
- **Warm-up:** a 512-token warm-up run comes first, so CUDA initialisation and GPU clock ramp-up do not land in the first measurement.

"""Write mamba_demo_colab.ipynb: the whole demo as one Google Colab notebook.

The notebook embeds the current benchmark.py, chunked_scan.py, plot.py and the tests, so
rerun this script after editing any of them:

    python make_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "mamba_demo_colab.ipynb"
EMBED = ["chunked_scan.py", "benchmark.py", "plot.py", "tests/test_chunked_scan.py"]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def embedded(rel: str) -> dict:
    body = (HERE / rel).read_text(encoding="utf-8")
    return code(f"%%writefile demo/{rel}\n{body}")


CELLS = [
    md("""
# Beyond the Transformer: Mamba vs Transformer benchmark (Group 4, Part 4)

This notebook reruns the whole demo on a Colab GPU and writes every number reported in the presentation and the report.

**It measures, for Mamba-1.4B and Pythia-1.4B (the same size, the same tokenizer), as the prompt grows:**
- **Memory** kept between generated tokens: the Transformer's KV cache against Mamba's fixed SSM state.
- **Decode speed** (tokens/s) and **prefill time** (time to the first token).
- **Out-of-memory** errors, stored as results.

**Before you start:** *Runtime → Change runtime type → T4 GPU* (any NVIDIA GPU works). Then *Runtime → Run all*.

**Time:** about 10 min to install the fast Mamba kernels (longer if they must compile), then about 10 to 15 min of benchmarks.

**Outputs:** files in `demo/results/`, downloaded as `mamba_results.zip` at the end:
- `results.json`: the main run (our copy is in `results/colab/results.json`).
- `results_torch.json`: Mamba without the fused kernels (the Windows path), for comparison.
- `memory.png`, `speed.png`, `compare_speed.png`: the charts.
- `summary.csv`: every run as a table.
"""),
    md("## 1. Settings"),
    code("""
# Context lengths in tokens. These are the lengths on the slides.
LENGTHS = [1024, 2048, 4096, 8192, 16384, 32768]
NEW_TOKENS = 64            # tokens generated per run (decode speed is the median over these)

# The slides tell the story of a 6 GB laptop GPU (RTX 3050). A T4 has 15 GB.
# 6    -> cap the GPU at 6 GB: Pythia runs out of memory as it did on the laptop.
# None -> use the whole GPU.
VRAM_GB = 6

INSTALL_FAST_KERNELS = True   # mamba-ssm + causal-conv1d: Mamba's real speed (Linux + CUDA only)
RUN_TORCH_MAMBA = True        # also run Mamba without kernels (slow scan in plain PyTorch)
TORCH_MAMBA_LENGTHS = [1024, 2048, 4096, 8192]   # kept short: that path reads the prompt slowly
"""),
    md("## 2. Check the GPU"),
    code("""
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
import torch
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> T4 GPU, then run again."
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "|", torch.cuda.get_device_name())
"""),
    md("## 3. Install the Python packages\nThese are the versions the demo was tested with. Colab already has PyTorch, NumPy and Matplotlib."),
    code("""
!pip install -q "transformers==5.25.1" "accelerate==1.15.0" pytest pandas
"""),
    md("""
## 4. Install Mamba's fused CUDA kernels (optional, recommended)

These are the hardware-aware kernels from the paper: they run the scan in on-chip memory instead of writing the expanded state to GPU memory.
Without them, Mamba falls back to a slow pure-PyTorch scan (the Windows run on the slides).

pip first tries a prebuilt wheel. If none matches Colab's PyTorch, it compiles from source, which can take 20+ minutes.
If this step fails, set `INSTALL_FAST_KERNELS = False`: the rest of the notebook still runs.
"""),
    code("""
import os, subprocess, sys, time
if INSTALL_FAST_KERNELS:
    t0 = time.time()
    env = dict(os.environ, MAMBA_KEEP_CUDA_BUILD="TRUE")
    cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "causal-conv1d", "mamba-ssm"]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-3000:])
    print(f"pip finished in {time.time() - t0:.0f} s, exit code {r.returncode}")
"""),
    md("Check that the kernels really run on this GPU."),
    code("""
import torch
FAST = False
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    from causal_conv1d import causal_conv1d_fn
    b, d, n, L = 1, 64, 16, 300
    g = torch.Generator(device="cuda").manual_seed(0)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    x, dt, z = r(b, d, L), r(b, d, L), r(b, d, L)
    A, B, C, D, bias = -torch.exp(r(d, n)), r(b, n, L), r(b, n, L), r(d), r(d)
    y_fast = selective_scan_fn(x, dt, A, B, C, D, z, bias, delta_softplus=True)
    causal_conv1d_fn(r(b, d, L), r(d, 4), None, activation="silu")
    FAST = True
    print("Fused kernels OK on", torch.cuda.get_device_name())
except Exception as exc:
    print("Fused kernels NOT available: Mamba will use the pure-PyTorch scan.")
    print("Reason:", type(exc).__name__, str(exc)[:500])
"""),
    md("## 5. Write the demo files\nThese are the same files as in the repository's `demo/` folder."),
    code("""
import os
os.makedirs("demo/tests", exist_ok=True)
os.makedirs("demo/results", exist_ok=True)
"""),
    *[embedded(rel) for rel in EMBED],
    md("## 6. Tests\nThe memory-saving chunked scan must give the same output and final state as the reference scan in `transformers`, and the fused kernel must agree with it."),
    code("""
!cd demo && python -m pytest -q tests
"""),
    code("""
if FAST:
    import sys; sys.path.insert(0, "demo")
    from chunked_scan import chunked_selective_scan
    y_ref = chunked_selective_scan(x, dt, A, B, C, D, z, bias, delta_softplus=True)
    err = (y_fast.float() - y_ref.float()).abs().max().item()
    print(f"max |fused kernel - chunked scan| = {err:.2e}")
    assert err < 1e-2, "the fused kernel and the chunked scan disagree"
"""),
    md("""
## 7. Main benchmark: Pythia-1.4B vs Mamba-1.4B

This run writes `results.json`, which the slides read. Mamba uses the fused kernels if step 4 worked.
Out-of-memory is recorded as `OOM`; it is a result, not a crash.
"""),
    code("""
vram = f"--vram-gb {VRAM_GB}" if VRAM_GB else ""
lengths = " ".join(map(str, LENGTHS))
kflag = "" if FAST else "--no-kernels"   # a half-installed mamba-ssm must not be used
!cd demo && python benchmark.py --models pythia mamba --lengths {lengths} --new-tokens {NEW_TOKENS} {vram} {kflag} --out results/results.json
"""),
    md("""
## 8. Mamba without the fused kernels (comparison)

This is the path Windows takes: the scan runs in plain PyTorch, one token at a time.
The state stays just as small; only the speed changes. This is why the laptop numbers on the slides are slow.
"""),
    code("""
if RUN_TORCH_MAMBA:
    tl = " ".join(map(str, TORCH_MAMBA_LENGTHS))
    !cd demo && python benchmark.py --models mamba --no-kernels --lengths {tl} --new-tokens {NEW_TOKENS} {vram} --out results/results_torch.json
"""),
    md("## 9. Charts"),
    code("""
!cd demo && python plot.py --results results/results.json
from IPython.display import Image, display
display(Image("demo/results/memory.png"), Image("demo/results/speed.png"))
"""),
    code("""
import json, matplotlib.pyplot as plt

def ok_runs(path, model):
    d = json.load(open(path))
    return sorted((r for r in d["runs"] if r["model"] == model and r["status"] == "ok"), key=lambda r: r["context"])

kern = json.load(open("demo/results/results.json"))["env"]["mamba_kernels"]
lines = [("demo/results/results.json", "pythia", "Pythia-1.4B (Transformer)", "#E8732C"),
         ("demo/results/results.json", "mamba", f"Mamba-1.4B ({kern})", "#F2C14E")]
if RUN_TORCH_MAMBA:
    lines.append(("demo/results/results_torch.json", "mamba", "Mamba-1.4B (pure PyTorch)", "#8A7A55"))
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
for path, model, label, color in lines:
    rs = ok_runs(path, model)
    ax.plot([r["context"] for r in rs], [r["decode_tok_s"] for r in rs], "o-", color=color, label=label)
ax.set_xscale("log", base=2); ax.set_ylim(bottom=0)
ax.set_xlabel("context length (tokens)"); ax.set_ylabel("decode speed (tokens / s)")
ax.set_title("Decode speed: Transformer vs Mamba, with and without the fused kernels")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("demo/results/compare_speed.png"); plt.show()
"""),
    md("## 10. Summary"),
    code("""
import pandas as pd

def table(path, tag):
    d = json.load(open(path))
    df = pd.DataFrame(d["runs"]); df.insert(0, "run", tag)
    return df, d["env"]

df, env = table("demo/results/results.json", "main")
frames = [df]
if RUN_TORCH_MAMBA:
    frames.append(table("demo/results/results_torch.json", "mamba, no kernels")[0])
all_runs = pd.concat(frames, ignore_index=True)
print(json.dumps(env, indent=1))
cols = ["run", "model", "context", "status", "prefill_s", "decode_tok_s", "state_gb", "cache_gb_theory", "decode_peak_gb", "weights_gb"]
all_runs[cols]
"""),
    code("""
main = all_runs[all_runs.run == "main"]
p = main[main.model == "pythia"].set_index("context")
m = main[main.model == "mamba"].set_index("context")
print(f"GPU: {env['gpu']} | VRAM allowed: {env['vram_gb']} GB | Mamba kernels: {env['mamba_kernels']}\\n")
for L in LENGTHS:
    pr, mr = p.loc[L], m.loc[L]
    both = pr.status == "ok" and mr.status == "ok"
    if both:
        print(f"L={L:>6}: KV cache {pr.state_gb * 1024:8,.0f} MB vs SSM state {mr.state_gb * 1024:5.1f} MB"
              f" ({pr.state_gb / mr.state_gb:,.0f}x) | decode {pr.decode_tok_s:5.1f} vs {mr.decode_tok_s:5.1f} tok/s"
              f" (Mamba {mr.decode_tok_s / pr.decode_tok_s:.2f}x) | prefill {pr.prefill_s:.2f} vs {mr.prefill_s:.2f} s")
    else:
        print(f"L={L:>6}: Pythia {pr.status} (its KV cache alone would need {pr.cache_gb_theory:.2f} GB) | Mamba {mr.status}"
              + (f", state {mr.state_gb * 1024:.1f} MB, {mr.decode_tok_s:.1f} tok/s" if mr.status == "ok" else ""))
oom = p[p.status == "OOM"].index
print(f"\\nFirst context where the Transformer runs out of memory: {oom.min() if len(oom) else 'none'}")
print(f"Longest context Mamba ran: {m[m.status == 'ok'].index.max()}")
"""),
    md("## 11. Download everything"),
    code("""
import shutil
all_runs.to_csv("demo/results/summary.csv", index=False)
shutil.make_archive("mamba_results", "zip", "demo/results")
try:
    from google.colab import files
    files.download("mamba_results.zip")
except ImportError:
    print("Not on Colab: the archive is mamba_results.zip")
"""),
    md("""
### Comparing with our run
Our Colab results are in `results/colab/` of the repository. To redraw the charts from your own run,
unzip `mamba_results.zip` and run `python plot.py --results results.json`.
The GPU and the VRAM the run was allowed are recorded in `results.json` under `env`.
"""),
]


def main() -> None:
    nb = {
        "cells": CELLS,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(CELLS)} cells -> {OUT.name}")


if __name__ == "__main__":
    main()

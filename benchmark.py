"""Mamba vs Transformer: generation speed and VRAM as the context grows.

For every (model, context length) pair we
  1. build a prompt of exactly L token ids (same ids for every model: Mamba and
     Pythia share the GPT-NeoX tokenizer),
  2. call ``generate`` for ``--new-tokens`` greedy tokens,
  3. record prefill time (time to first token), decode speed (tokens/s after the
     first token) and memory: the KV cache / SSM state held after the prompt, plus
     the peaks during prefill and decoding.
A CUDA out-of-memory error is a result, not a crash: it is stored as "OOM".

Usage:
    python benchmark.py                                  # default: mamba + pythia, 2K/8K/32K tokens
    python benchmark.py --lengths 1024 2048 4096 --new-tokens 32
    python benchmark.py --models mamba llama             # Llama-3.2-1B needs HF access
    python benchmark.py --vram-gb 6                      # behave like a 6 GB card on a bigger GPU
    python benchmark.py --no-kernels                     # force the pure-PyTorch Mamba scan
"""

from __future__ import annotations

import sys

if "--no-kernels" in sys.argv:  # hide the fused CUDA kernels before transformers looks for them
    for _mod in ("mamba_ssm", "causal_conv1d", "selective_scan_cuda", "causal_conv1d_cuda"):
        sys.modules[_mod] = None  # makes "import _mod" raise ImportError

import argparse
import datetime as dt
import gc
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM
from transformers.generation.streamers import BaseStreamer

import chunked_scan

MODELS = {
    "mamba": "state-spaces/mamba-1.4b-hf",
    "mamba-2.8b": "state-spaces/mamba-2.8b-hf",
    "pythia": "EleutherAI/pythia-1.4b",
    "llama": "meta-llama/Llama-3.2-1B",
}
GiB = 1024**3


@dataclass(frozen=True)
class Run:
    model: str
    context: int
    status: str                 # "ok", "OOM" or "error"
    prefill_s: float | None     # time to first token
    decode_tok_s: float | None  # 1 / median time between generated tokens
    prefill_peak_gb: float | None   # peak while reading the prompt (activations included)
    state_gb: float | None      # memory kept after the prompt, minus weights: KV cache or SSM state
    decode_peak_gb: float | None    # peak while generating
    weights_gb: float
    cache_gb_theory: float      # KV cache or SSM state predicted by the formula
    error: str | None = None


class TokenClock(BaseStreamer):
    """Timestamps every token ``generate`` emits (the first ``put`` is the prompt).

    On the first generated token it also snapshots GPU memory, which splits the
    run into a prefill phase and a decode phase.
    """

    def __init__(self) -> None:
        self.stamps: list[float] = []
        self._seen_prompt = False
        self.prefill_peak = 0.0
        self.after_prefill = 0.0

    def put(self, value: torch.Tensor) -> None:
        if not self._seen_prompt:
            self._seen_prompt = True
            return
        self.stamps.append(time.perf_counter())
        if len(self.stamps) == 1:
            torch.cuda.synchronize()
            self.prefill_peak = torch.cuda.max_memory_allocated()
            self.after_prefill = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()

    def end(self) -> None:
        pass


def format_run(run: "Run") -> str:
    """One console line per run. An OOM line says how much the cache alone would have needed."""
    if run.status == "ok":
        return (f"  L={run.context:>6}  ok   prefill={run.prefill_s:>7.2f}s  decode={run.decode_tok_s:>5.2f} tok/s  "
                f"state={run.state_gb:.4f} GB (theory {run.cache_gb_theory:.3f})  decode_peak={run.decode_peak_gb:.3f} GB")
    if run.status == "OOM":
        return f"  L={run.context:>6}  OOM  KV cache alone would need {run.cache_gb_theory:.2f} GB"
    return f"  L={run.context:>6}  error  [{run.error}]"


def cache_bytes(cfg, context: int) -> float:
    """Memory that must persist between decoding steps, in bytes (fp16)."""
    if getattr(cfg, "model_type", "") == "mamba":
        d_inner = cfg.intermediate_size
        per_layer = d_inner * cfg.state_size + d_inner * cfg.conv_kernel  # ssm state + conv window
        return cfg.num_hidden_layers * per_layer * 2
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    kv_heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    return 2 * cfg.num_hidden_layers * kv_heads * head_dim * context * 2  # K and V, 2 bytes each


def prompt_ids(length: int, vocab: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1000, min(vocab, 50000), (1, length), generator=g)


def free() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def measure(model, ids: torch.Tensor, new_tokens: int) -> dict:
    clock = TokenClock()
    free()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.generate(
        ids.to("cuda"),
        attention_mask=torch.ones_like(ids).to("cuda"),
        max_new_tokens=new_tokens,
        min_new_tokens=new_tokens,
        do_sample=False,
        streamer=clock,
        pad_token_id=0,
    )
    torch.cuda.synchronize()
    gaps = sorted(b - a for a, b in zip(clock.stamps, clock.stamps[1:]))
    return {
        "prefill_s": clock.stamps[0] - t0,
        "decode_tok_s": 1.0 / gaps[len(gaps) // 2],
        "prefill_peak": clock.prefill_peak / GiB,
        "after_prefill": clock.after_prefill / GiB,
        "decode_peak": torch.cuda.max_memory_allocated() / GiB,
    }


def bench_model(name: str, lengths: list[int], new_tokens: int, on_run) -> list[Run]:
    repo = MODELS[name]
    print(f"\n== {name}  ({repo})", flush=True)
    free()
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float16).to("cuda").eval()
    weights = torch.cuda.memory_allocated() / GiB
    vocab = model.config.vocab_size
    with torch.inference_mode():
        measure(model, prompt_ids(512, vocab), 32)  # warm-up: kernels, allocator, GPU clocks
        runs = []
        for L in lengths:
            theory = round(cache_bytes(model.config, L + new_tokens) / GiB, 4)
            try:
                m = measure(model, prompt_ids(L, vocab), new_tokens)
                run = Run(name, L, "ok", round(m["prefill_s"], 3), round(m["decode_tok_s"], 2),
                          round(m["prefill_peak"], 3), round(m["after_prefill"] - weights, 4),
                          round(m["decode_peak"], 3), round(weights, 3), theory)
            except torch.OutOfMemoryError:
                run = Run(name, L, "OOM", None, None, None, None, None, round(weights, 3), theory)
            except Exception as exc:  # keep the sweep going, keep the reason
                run = Run(name, L, "error", None, None, None, None, None, round(weights, 3), theory,
                          f"{type(exc).__name__}: {exc}"[:300])
            free()
            print(format_run(run), flush=True)
            runs.append(run)
            on_run(run)
    del model
    free()
    return runs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["mamba", "pythia"], choices=sorted(MODELS))
    ap.add_argument("--lengths", nargs="+", type=int, default=[2048, 8192, 32768])
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--out", type=Path, default=Path("results/results.json"))
    ap.add_argument("--vram-cap", type=float, default=0.92,
                    help="fraction of dedicated VRAM PyTorch may use; past it we record OOM instead of "
                         "letting the Windows driver spill into (very slow) shared memory")
    ap.add_argument("--vram-gb", type=float, default=None,
                    help="act as if the GPU had only this much VRAM (e.g. 6 on a 15 GB Colab T4, to match a 6 GB laptop)")
    ap.add_argument("--no-kernels", action="store_true",
                    help="ignore the fused mamba_ssm / causal_conv1d kernels and use the pure-PyTorch chunked scan")
    ap.add_argument("--quick", action="store_true", help="short preset for a live demo: 1024 and 2048 tokens")
    args = ap.parse_args()
    if args.quick:
        args.lengths, args.new_tokens = [1024, 2048], 32

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required for this benchmark.")
    total_gb = torch.cuda.get_device_properties(0).total_memory / GiB
    args.vram_gb = min(args.vram_gb or total_gb, total_gb)
    torch.cuda.set_per_process_memory_fraction(args.vram_cap * args.vram_gb / total_gb)
    patched = chunked_scan.install()
    print(f"GPU: {torch.cuda.get_device_name()} | chunked Mamba scan: {'on' if patched else 'off (official kernels)'}")

    runs: list[Run] = []

    def save(run: Run | None = None) -> None:
        if run is not None:
            runs.append(run)
        report = make_report(args, patched, runs)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for m in args.models:
        bench_model(m, args.lengths, args.new_tokens, save)
    print(f"\nSaved {args.out}")


def make_report(args, patched: bool, runs: list[Run]) -> dict:
    return {
        "env": {
            "gpu": torch.cuda.get_device_name(),
            "vram_gb": round(args.vram_gb, 2),   # the VRAM the run was allowed (capped with --vram-gb)
            "vram_physical_gb": round(torch.cuda.get_device_properties(0).total_memory / GiB, 2),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "python": platform.python_version(),
            "os": platform.platform(),
            "dtype": "float16",
            "new_tokens": args.new_tokens,
            "mamba_kernels": "pure PyTorch (chunked scan)" if patched else "mamba_ssm CUDA",
            "date": dt.date.today().isoformat(),
        },
        "vram_cap": args.vram_cap,
        "runs": [asdict(r) for r in runs],
    }


if __name__ == "__main__":
    main()

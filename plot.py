"""Draw the two benchmark charts (memory and decode speed) from results/results.json.

    python plot.py                       # writes results/memory.png and results/speed.png
    python plot.py --results other.json  # any file written by benchmark.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"pythia": "#E8732C", "mamba": "#F2C14E", "llama": "#C9BEFF", "mamba-2.8b": "#8FE3A0"}


def load_runs(path: Path) -> tuple[dict, dict[str, list[dict]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    by_model: dict[str, list[dict]] = {}
    for run in data["runs"]:
        by_model.setdefault(run["model"], []).append(run)
    return data, {m: sorted(r, key=lambda x: x["context"]) for m, r in by_model.items()}


def plot_memory(data: dict, runs: dict[str, list[dict]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for model, rs in runs.items():
        ok = [r for r in rs if r["status"] == "ok"]
        ax.plot([r["context"] for r in ok], [r["state_gb"] for r in ok], "o-", color=COLORS.get(model), label=f"{model} (measured)")
        ax.plot([r["context"] for r in rs], [r["cache_gb_theory"] for r in rs], "--", color=COLORS.get(model), alpha=.5, label=f"{model} (formula)")
        for r in rs:
            if r["status"] != "ok":
                ax.annotate("OOM", (r["context"], r["cache_gb_theory"]), color="#FF5038", ha="center", va="bottom", fontweight="bold")
    free = data["env"]["vram_gb"] * data["vram_cap"] - next(iter(runs.values()))[0]["weights_gb"]
    ax.axhline(free, color="#FF5038", ls=":", label=f"VRAM left after weights ≈ {free:.1f} GB")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("context length (tokens)")
    ax.set_ylabel("memory held per sequence (GiB)")
    ax.set_title("KV cache vs SSM state during generation")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_speed(runs: dict[str, list[dict]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for model, rs in runs.items():
        ok = [r for r in rs if r["status"] == "ok"]
        ax.plot([r["context"] for r in ok], [r["decode_tok_s"] for r in ok], "o-", color=COLORS.get(model), label=model)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("context length (tokens)")
    ax.set_ylabel("decode speed (tokens / s)")
    ax.set_title("Generation speed vs context length")
    ax.set_ylim(bottom=0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path(__file__).parent / "results" / "results.json")
    args = ap.parse_args()
    if not args.results.exists():
        raise SystemExit(f"{args.results} not found: run benchmark.py first")
    data, runs = load_runs(args.results)
    out_dir = args.results.parent
    plot_memory(data, runs, out_dir / "memory.png")
    plot_speed(runs, out_dir / "speed.png")
    print(f"wrote {out_dir / 'memory.png'} and {out_dir / 'speed.png'}")


if __name__ == "__main__":
    main()

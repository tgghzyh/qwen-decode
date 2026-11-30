"""Plot measured time to first token from prefill_benchmark.py JSON."""

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-label", help="display name for the model and weight format")
    args = parser.parse_args()
    data = json.loads(args.results.read_text(encoding="utf-8"))
    series = {}
    for row in data["cases"]:
        series.setdefault(row["chunk"], {})[row["input_length"]] = row["ttft_ms"]
    if 1 not in series or len(series) < 2:
        parser.error("expected scalar and chunked timings")
    lengths = sorted(series[1])
    if any(sorted(values) != lengths for values in series.values()):
        parser.error("input lengths must match for every chunk size")

    fig, ax = plt.subplots(figsize=(8.4, 4.6), layout="constrained")
    for chunk, values in sorted(series.items()):
        times = [[ms / 1000 for ms in values[length]] for length in lengths]
        label = "Token by token" if chunk == 1 else f"Chunk of up to {chunk} tokens"
        line, = ax.plot(lengths, [median(samples) for samples in times], marker="o", label=label)
        ax.fill_between(lengths, list(map(min, times)), list(map(max, times)),
                        color=line.get_color(), alpha=0.14)
        last = median(times[-1])
        ax.annotate(f"{last:.2f} s", (lengths[-1], last), xytext=(-10, -4),
                    textcoords="offset points", ha="right", va="top", color=line.get_color(),
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(lengths, labels=list(map(str, lengths)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda seconds, _: f"{seconds:g}"))
    ax.grid(axis="y", which="major", alpha=0.25)
    ax.set(xlabel="Prompt length (tokens)", ylabel="Time to first token (s, log scale)")
    model_label = args.model_label or data["model"]
    ax.set_title(f'{model_label}  |  {data["gpu"]["name"]}', loc="left", fontweight="bold")
    ax.legend(frameon=False)
    fig.savefig(args.output, dpi=160, facecolor="white")


if __name__ == "__main__":
    main()

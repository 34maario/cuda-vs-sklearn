"""Draws the benchmark figures from the CSV files in results/."""
import os

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
LABELS = {"batch": "batch size", "hidden": "hidden neurons", "samples": "training samples"}
STYLES = {  # label, color, marker
    "sklearn": ("scikit-learn", "#f47230", "s"),
    "basic": ("CUDA basic", "#00b894", "o"),
    "tiled": ("CUDA tiled", "#f2a600", "^"),
    "fused": ("CUDA fused", "#6a4ce2", "D"),
}


def clean(ax):
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    fig.savefig(os.path.join(RESULTS, name), dpi=150, bbox_inches="tight")
    print("results/" + name)


def three_panels(title, ylabel):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    fig.suptitle(title)
    for ax, sweep in zip(axes, LABELS):
        ax.set_xscale("log")
        ax.set_xlabel(LABELS[sweep])
        clean(ax)
    axes[0].set_ylabel(ylabel)
    return fig, axes


def draw(ax, x, y, version):
    label, color, marker = STYLES[version]
    ax.plot(x, y, color=color, marker=marker, markersize=7, linewidth=2, label=label)
    ax.set_xticks(x, [str(v) for v in x])
    ax.minorticks_off()


def sweep_figures():
    data = pd.read_csv(os.path.join(RESULTS, "sweep.csv"))
    tables = {}
    for sweep in LABELS:
        part = data[data["sweep"] == sweep]
        tables[sweep] = (part.pivot(index=sweep, columns="version", values="seconds"),
                         part.pivot(index=sweep, columns="version", values="gpu_seconds"))

    fig, axes = three_panels("Time to train 2 epochs, copies included", "seconds")
    for ax, sweep in zip(axes, LABELS):
        for version in ("sklearn", "basic", "fused"):
            draw(ax, tables[sweep][0].index, tables[sweep][0][version], version)
        ax.set_yscale("log")
    axes[0].legend(edgecolor="none", framealpha=1)
    save(fig, "sweep_time.png")

    fig, axes = three_panels("Speedup vs scikit-learn, 2 epochs, copies included", "times faster")
    for ax, sweep in zip(axes, LABELS):
        seconds = tables[sweep][0]
        for version in ("basic", "fused"):
            draw(ax, seconds.index, seconds["sklearn"] / seconds[version], version)
        ax.axhline(1, color="#888888", linewidth=1, linestyle="--")
    axes[0].legend(edgecolor="none", framealpha=1)
    save(fig, "sweep_speedup.png")

    fig, axes = three_panels("GPU time: improvement over the basic version", "times faster than basic")
    for ax, sweep in zip(axes, LABELS):
        gpu = tables[sweep][1]
        for version in ("tiled", "fused"):
            draw(ax, gpu.index, gpu["basic"] / gpu[version], version)
        ax.axhline(1, color="#888888", linewidth=1, linestyle="--")
    axes[0].legend(edgecolor="none", framealpha=1)
    save(fig, "sweep_versions.png")


def matmul_figure():
    data = pd.concat([pd.read_csv(os.path.join(RESULTS, f"matmul_{t}.csv")) for t in (16, 32)])
    fig, ax = plt.subplots(figsize=(7, 4))
    lines = [("basic", 16, "basic", "#00b894", "o", "-"), ("tiled", 16, "tiled, 16 x 16", "#f2a600", "^", "-"),
             ("tiled", 32, "tiled, 32 x 32", "#f2a600", "v", "--")]
    for version, tile, label, color, marker, style in lines:
        part = data[(data["version"] == version) & (data["tile"] == tile)]
        ax.plot(part["N"], part["gflops"], color=color, marker=marker, linestyle=style,
                markersize=7, linewidth=2, label=label)
    ax.set_xscale("log")
    ax.set_xticks(part["N"], [str(n) for n in part["N"]])
    ax.minorticks_off()
    ax.set_ylim(bottom=0)
    ax.set_xlabel("N (matrices of N x N)")
    ax.set_ylabel("GFLOP/s")
    ax.set_title("Speed of the matrix multiplication")
    clean(ax)
    ax.legend(frameon=False)
    save(fig, "matmul.png")


def kernel_figure():
    data = pd.read_csv(os.path.join(RESULTS, "kernel_times.csv"))
    # In the fused version, "matmul" also includes the bias and ReLU.
    groups = {"matmul": "#257de0", "SGD": "#f47230", "other kernels": "#00b894", "gaps": "#b5b5b5"}

    def group(part):
        return "matmul" if "*" in part else part if part in groups else "other kernels"

    data["group"] = data["part"].map(group)
    table = data.pivot_table(index="version", columns="group", values="us_per_batch", aggfunc="sum")
    fig, ax = plt.subplots(figsize=(8, 2.8))
    versions = ["fused", "tiled", "basic"]
    left = pd.Series(0.0, index=versions)
    for name, color in groups.items():
        values = table.loc[versions, name]
        bars = ax.barh(versions, values, left=left, color=color, edgecolor="white", linewidth=2, label=name)
        ax.bar_label(bars, [f"{v:.0f}" if v >= 4 else "" for v in values], label_type="center", color="#0b0b0b")
        left += values
    ax.set_xlabel("microseconds per batch (measured with nsys)")
    ax.set_title("Where the time goes, MNIST", pad=28)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=4, loc="lower left", bbox_to_anchor=(0, 1))
    save(fig, "kernel_times.png")


if __name__ == "__main__":
    sweep_figures()
    matmul_figure()
    kernel_figure()

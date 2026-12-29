"""Profiles one training epoch with nsys: time of each kernel and of the gaps between them.

Usage: python mlp/kernel_times.py     (after compiling bin/train)
"""
import os
import sqlite3
import subprocess

import pandas as pd

import config
from data import load_mnist, save_problem
from mlp_numpy import init_params

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FOLDER = os.path.join(ROOT, "data", "nsys")  # apart, so it does not overwrite the results of MNIST

# Kernels of one batch, in order. For each matmul: M, N, K.
B, H = config.BATCH, config.HIDDEN
FORWARD = [("X * W1", (B, H, 784)), ("bias, ReLU", None), ("bias, ReLU", None),
           ("a1 * W2", (B, 10, H)), ("bias, ReLU", None)]
# layer_fused also adds the bias and applies ReLU.
FORWARD_FUSED = [("X * W1", (B, H, 784)), ("a1 * W2", (B, 10, H))]
REST = [("softmax, loss", None), ("softmax, loss", None),
        ("other backward", None), ("d2 * W2^T", (B, H, 10)), ("other backward", None),
        ("X^T * d1", (784, H, B)), ("a1^T * d2", (H, 10, B)),
        ("other backward", None), ("other backward", None),
        ("SGD", None), ("SGD", None), ("SGD", None), ("SGD", None)]


def profile(version):
    """Runs train with nsys and returns all its kernels, in order."""
    report = os.path.join(FOLDER, version)
    subprocess.run(["nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                    "--force-overwrite=true", "-o", report, os.path.join(ROOT, "bin", "train"), ".", version],
                   cwd=FOLDER, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["nsys", "export", "--type=sqlite", "--force-overwrite=true",
                    "--output", f"{report}.sqlite", f"{report}.nsys-rep"],
                   check=True, stdout=subprocess.DEVNULL)
    query = """SELECT k.start, k.end, s.value AS name
               FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
               ORDER BY k.start"""
    with sqlite3.connect(f"{report}.sqlite") as con:
        return pd.read_sql_query(query, con)


def last_epoch(kernels, steps, n_batches):
    """Kernels of the last training epoch. Each batch ends with 4 launches of sgd."""
    last = kernels.index[kernels["name"] == "sgd"][-1]
    n = len(steps) * n_batches
    epoch = kernels.loc[last - n + 1:last].reset_index(drop=True)
    # In every batch, only the last 4 kernels must be sgd.
    is_sgd = (epoch["name"] == "sgd").to_numpy().reshape(n_batches, len(steps))
    assert is_sgd[:, -4:].all() and not is_sgd[:, :-4].any(), "unexpected order of kernels"
    return epoch


def analyse(version, n_batches):
    steps = (FORWARD_FUSED if version == "fused" else FORWARD) + REST
    epoch = last_epoch(profile(version), steps, n_batches)
    epoch["us"] = (epoch["end"] - epoch["start"]) / 1000
    epoch["position"] = epoch.index % len(steps)
    total = (epoch["end"].iloc[-1] - epoch["start"].iloc[0]) / 1000

    rows = []
    for label in dict.fromkeys(name for name, _ in steps):
        positions = [i for i, (name, _) in enumerate(steps) if name == label]
        times = epoch[epoch["position"].isin(positions)]["us"]
        row = {"version": version, "part": label, "us_per_batch": times.sum() / n_batches}
        size = steps[positions[0]][1]
        if size is not None:
            M, N, K = size
            seconds = times.median() / 1e6
            row["gflops"] = 2 * M * N * K / seconds / 1e9
            # Bandwidth it would need if every read went to global memory.
            row["gb_per_s_without_reuse"] = 8 * M * N * K / seconds / 1e9
        rows.append(row)
    rows.append({"version": version, "part": "gaps", "us_per_batch": (total - epoch["us"].sum()) / n_batches})
    table = pd.DataFrame(rows)
    table["percent"] = 100 * table["us_per_batch"] / table["us_per_batch"].sum()
    return table


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist(config.SEED)
    params = init_params(784, H, 10, config.SEED)
    os.makedirs(os.path.join(FOLDER, "results"), exist_ok=True)
    save_problem(FOLDER, X_train, y_train, X_test, y_test, params, B, 1, config.LR)  # 1 epoch
    n_batches = -(-len(y_train) // B)  # rounded up
    table = pd.concat([analyse(v, n_batches) for v in ("basic", "tiled", "fused")])
    table.to_csv(os.path.join(ROOT, "results", "kernel_times.csv"), index=False)
    print(table.round(1).to_string(index=False, na_rep=""))

"""Changes one size at a time and measures scikit-learn and the three CUDA versions.

Usage: python mlp/benchmark.py            all, writes results/sweep.csv
       python mlp/benchmark.py --cpu      only scikit-learn, writes results/sweep_cpu.csv
"""
import os
import subprocess
import sys

import pandas as pd

from baseline_sklearn import make_model
from data import make_synthetic, median_time, save_problem
from mlp_numpy import init_params

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FOLDER = os.path.join(ROOT, "data", "bench")
LR = 0.001  # small, so random data never gives overflow; it does not change the time

EPOCHS = 2

# (batch, hidden, samples)
SWEEPS = {
    "batch": [(b, 128, 20480) for b in (8, 32, 128, 512, 2048)],
    "hidden": [(128, h, 20480) for h in (8, 32, 128, 512, 2048)],
    "samples": [(128, 128, n) for n in (200, 1000, 5000, 20000, 60000)],
}


def run_cuda(version):
    """Runs train in data/bench, so it does not overwrite the results of MNIST."""
    os.makedirs(os.path.join(FOLDER, "results"), exist_ok=True)
    subprocess.run([os.path.join(ROOT, "bin", "train"), ".", version],
                   cwd=FOLDER, check=True, stdout=subprocess.DEVNULL)
    summary = pd.read_csv(os.path.join(FOLDER, "results", f"cuda_{version}_summary.csv"))
    return summary["seconds"][0], summary["gpu_seconds"][0]


def main():
    only_cpu = "--cpu" in sys.argv
    rows = []
    for sweep, cases in SWEEPS.items():
        for batch, hidden, samples in cases:
            X, y = make_synthetic(samples, 784, 10)
            _, seconds = median_time(lambda: make_model(hidden, batch, LR, EPOCHS).fit(X, y))
            times = {"sklearn": (seconds, None)}
            if not only_cpu:
                params = init_params(784, hidden, 10)
                save_problem(FOLDER, X, y, X[:100], y[:100], params, batch, EPOCHS, LR)
                for version in ("basic", "tiled", "fused"):
                    times[version] = run_cuda(version)
            for version, (total, gpu) in times.items():
                rows.append([sweep, batch, hidden, samples, EPOCHS, version, total, gpu])
            print(f"{sweep}: batch {batch}, hidden {hidden}, samples {samples}:",
                  ", ".join(f"{v} {t[0]:.4f} s" for v, t in times.items()), flush=True)

    columns = ["sweep", "batch", "hidden", "samples", "epochs", "version", "seconds", "gpu_seconds"]
    name = "sweep_cpu.csv" if only_cpu else "sweep.csv"
    pd.DataFrame(rows, columns=columns).to_csv(os.path.join(ROOT, "results", name), index=False)


if __name__ == "__main__":
    main()

# results

CSV files with the measured times, and the plots made from them.

| File | Content |
|---|---|
| `mnist.csv` | MNIST, 10 epochs, all versions |
| `sweep.csv` | scikit-learn and CUDA for several sizes, 2 epochs |
| `sweep_cpu.csv` | the same sizes, scikit-learn on a laptop |
| `matmul_16.csv`, `matmul_32.csv` | matrix multiplication alone, tiles of 16 and 32 |
| `kernel_times.csv` | time of each kernel, with `nsys` |

Everything was measured in Colab with a Tesla T4 on 29 December 2026, except the laptop times. The times are the median of 5 runs, except in `kernel_times.csv`, which comes from one profiled epoch.

`sweep_cpu.csv` has only scikit-learn, measured on a laptop with an AMD Ryzen 7 7730U (8 cores, 16 threads).

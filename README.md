# Accelerating scikit-learn with CUDA

Project for **Introduction to CUDA** (AGH, winter 2026/27), Team 2.

How much faster can a classic scikit-learn model run when we write it ourselves in CUDA, and what does the speedup depend on?

We implement three scikit-learn models from scratch in CUDA and run them on the T4 GPU in Google Colab. For each model we compare scikit-learn (CPU) with our own CUDA version (GPU), first a simple kernel and then an optimized one, checking that the results match.

The focus is on why some models gain more than others: memory-bound vs compute-bound work, and the data size where the GPU starts to win.

| Model | Compared with | Team member |
|---|---|---|
| K-means | `KMeans` | Joaquín Grau |
| k-NN | `KNeighborsClassifier` | Jorge Espuelas |
| MLP (neural network) | `MLPClassifier` | Mario González |

## Structure

| Folder | Content |
|---|---|
| `common/` | error checking, timer, matrix multiplication and binary files, shared by all models |
| `kmeans/`, `knn/`, `mlp/` | one folder per model |
| `notebooks/` | Colab notebooks that compile and run the code |
| `results/` | measured times and plots |

## Results so far

**MLP**, trained on MNIST for 10 epochs. Median of 5 runs, copies between CPU and GPU included:

| Version | Time | Speedup |
|---|---|---|
| scikit-learn, Colab CPU (1 core, 2 threads) | 11.12 s | 1x |
| CUDA, basic | 0.652 s | 17.1x |
| CUDA, optimized | 0.581 s | 19.1x |

All versions reach 97.1 % accuracy. The speedup depends on the CPU: compared with scikit-learn on a laptop with 8 cores (6.50 s), it is 11.2x. Details in [mlp/README.md](mlp/README.md).

K-means and k-NN are work in progress.

## How to run

Open [the MLP notebook in Colab](https://colab.research.google.com/github/34maario/cuda-vs-sklearn/blob/mlp/notebooks/mlp_colab.ipynb), select a T4 GPU and run all the cells. It takes about 15 minutes.

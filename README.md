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
| `common/` | error checking, timer and test kernel shared by all models |
| `kmeans/`, `knn/`, `mlp/` | one folder per model |
| `notebooks/` | Colab notebooks that compile and run the code |
| `results/` | measured times and plots |

*Work in progress: code, notebooks and results will be added here.*

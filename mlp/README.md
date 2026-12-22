# MLP

CUDA version of scikit-learn's `MLPClassifier`, by Mario González.

One hidden layer with ReLU, softmax with cross-entropy, and mini-batch SGD, all in float32.

| File | Content |
|---|---|
| `config.py` | settings shared by all versions |
| `data.py` | loads MNIST, makes synthetic data and saves results |
| `mlp_numpy.py` | reference in NumPy, used to check the CUDA version |
| `test_numpy.py` | checks the gradients of the reference |
| `baseline_sklearn.py` | trains `MLPClassifier` with the same settings |
| `export_data.py` | saves two batches, the weights and the NumPy results in `data/` |
| `kernels_basic.h` | forward in CUDA: bias, ReLU, softmax and loss |
| `test_forward.cu` | compares the CUDA forward with NumPy |

```bash
python mlp/test_numpy.py
python mlp/mlp_numpy.py
python mlp/baseline_sklearn.py
```

Check the CUDA forward, from the root of the repo:

```bash
mkdir -p bin
python mlp/export_data.py
nvcc -O3 -std=c++17 -arch=sm_75 mlp/test_forward.cu -o bin/test_forward
./bin/test_forward data/forward_first
./bin/test_forward data/forward_last
```

*Backward and training in CUDA are work in progress.*

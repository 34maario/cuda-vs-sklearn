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
| `export_data.py` | saves two batches, the weights and the NumPy results of one step in `data/` |
| `export_mnist.py` | saves all of MNIST and the initial weights in `data/mnist` |
| `net.h` | sizes and GPU memory of the network |
| `kernels_basic.h` | forward, backward and SGD in CUDA |
| `test_utils.h` | code shared by the two tests |
| `test_forward.cu` | compares the CUDA forward with NumPy |
| `test_backward.cu` | compares the CUDA gradients and new weights with NumPy |
| `train.cu` | trains on MNIST in CUDA and saves loss, accuracy and time in `results/` |

```bash
python mlp/test_numpy.py
python mlp/mlp_numpy.py
python mlp/baseline_sklearn.py
```

Check the CUDA code, from the root of the repo:

```bash
mkdir -p bin
python mlp/export_data.py
nvcc -O3 -std=c++17 -arch=sm_75 mlp/test_forward.cu -o bin/test_forward
nvcc -O3 -std=c++17 -arch=sm_75 mlp/test_backward.cu -o bin/test_backward
for batch in first_batch last_batch; do
    ./bin/test_forward data/$batch
    ./bin/test_backward data/$batch
done
```

Train in CUDA:

```bash
python mlp/export_mnist.py
nvcc -O3 -std=c++17 -arch=sm_75 mlp/train.cu -o bin/train
./bin/train data/mnist
```

*The optimized version is work in progress.*

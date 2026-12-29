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
| `kernels.h` | the kernels of the network |
| `steps.h` | forward, backward and SGD, in the three versions |
| `test_utils.h` | code shared by the two tests |
| `test_forward.cu` | compares the CUDA forward with NumPy |
| `test_backward.cu` | compares the CUDA gradients and new weights with NumPy |
| `train.cu` | trains on MNIST in CUDA and saves loss, accuracy and time in `results/` |
| `benchmark.py` | times of scikit-learn and CUDA for several sizes |
| `kernel_times.py` | time of each kernel, with `nsys` |
| `plots.py` | draws the figures |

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
    ./bin/test_forward data/$batch basic
    ./bin/test_backward data/$batch basic
done
```

Train in CUDA:

```bash
python mlp/export_mnist.py
nvcc -O3 -std=c++17 -arch=sm_75 mlp/train.cu -o bin/train
./bin/train data/mnist basic
```

The last argument of the tests and of `train` is the version:

- `basic`: one thread per output element, reading from global memory
- `tiled`: matrix multiplication with shared memory
- `fused`: like `tiled`, with matmul, bias and ReLU in one kernel

The tile is 16 x 16. Compile with `-DTILE=32` to try another size.

Benchmarks, after compiling `bin/train`:

```bash
python mlp/benchmark.py
nvcc -O3 -std=c++17 -arch=sm_75 common/bench_matmul.cu -o bin/bench_matmul_16
nvcc -O3 -std=c++17 -arch=sm_75 -DTILE=32 common/bench_matmul.cu -o bin/bench_matmul_32
./bin/bench_matmul_16 > results/matmul_16.csv
./bin/bench_matmul_32 > results/matmul_32.csv
python mlp/kernel_times.py
python mlp/plots.py
```

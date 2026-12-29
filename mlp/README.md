# MLP

CUDA version of scikit-learn's `MLPClassifier`, by Mario González.

One hidden layer with ReLU, softmax with cross-entropy, and mini-batch SGD, all in float32.

## Results

Tesla T4 in Google Colab, 29 December 2026. Every time is the median of 5 runs after a warm-up, and includes the copies between CPU and GPU.

**MNIST, 10 epochs, batch 128, 128 hidden neurons**

| Version | Accuracy | Time | vs scikit-learn, Colab | vs scikit-learn, laptop |
|---|---|---|---|---|
| scikit-learn, Colab (Xeon 2.0 GHz, 1 core, 2 threads) | 0.9714 | 11.12 s | 1x | |
| scikit-learn, laptop (Ryzen 7 7730U, 8 cores, 16 threads) | 0.9709 | 6.50 s | | 1x |
| our NumPy version, Colab | 0.9714 | 4.83 s | 2.3x | |
| CUDA basic | 0.9713 | 0.652 s | 17.1x | 10.0x |
| CUDA tiled | 0.9713 | 0.621 s | 17.9x | 10.5x |
| CUDA fused | 0.9713 | 0.581 s | 19.1x | 11.2x |

All versions start from the same weights and see the data in the same order. The loss of each epoch differs by less than 0.00001 in Colab.

**Changing the size**

![Speedup vs scikit-learn](../results/sweep_speedup.png)

- The GPU wins in every size we measured, even with 200 samples (9x). Starting the program and CUDA is not included.
- More hidden neurons give more speedup: from 3.4x with 8 to 20.1x with 2048.
- Large batches give less, because scikit-learn improves more than CUDA.

**Basic or optimized?**

![Improvement over the basic version](../results/sweep_versions.png)

Shared memory only helps when the matrices are large enough. With 32 neurons or fewer, or batches of 32 or fewer, the basic version needs less GPU time. For the matrix multiplication alone, with N = 2048, tiles of 32 x 32 are 1.9 times faster than the basic version.

![Matrix multiplication](../results/matmul.png)

**Where the time goes**

![Time of each part](../results/kernel_times.png)

Two matrix multiplications, the ones with the 784 inputs, take about 60 % of the time. The gaps between kernels take 10 to 16 %, measured with `nsys`, which makes them longer.

**Memory or compute?** The best speed is 974 GFLOP/s, 12 % of the theoretical peak of the T4, so compute is not the limit. Reading less from global memory helps, and the speed drops when the matrices do not fit in the L2 cache. This suggests that memory is the limit, but we did not measure it with hardware counters.

**Limits of the comparison**

- Colab has a slow CPU. That is why the laptop is also in the table.
- The laptop times change between runs, by up to 25 % in the sweeps of batch and neurons, and more in the smallest cases.
- The CUDA version only covers what we needed: one hidden layer and plain SGD.

## Files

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

## How to run

The notebook `notebooks/mlp_colab.ipynb` does all of this. To do it by hand, from the root of the repo, start with the CPU versions:

```bash
python mlp/test_numpy.py
python mlp/mlp_numpy.py
python mlp/baseline_sklearn.py
```

Check the CUDA code:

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

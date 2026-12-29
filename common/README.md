# common

Code shared by the three models.

- `cuda_utils.h`: `CUDA_CHECK` (stops with a message if a CUDA call fails) and `CudaTimer` (kernel time with `cudaEvent`).
- `matmul.h`: matrix multiplication, basic and tiled with shared memory, also with A or B transposed.
- `bench_matmul.cu`: speed of the matrix multiplication for several sizes.
- `binary_io.h`: reads binary files saved by NumPy with `tofile`, and copies them to the GPU.
- `test_vector_add.cu`: small program to check that the compiler and the GPU work.

```bash
mkdir -p bin
nvcc -O3 -std=c++17 -arch=sm_75 common/test_vector_add.cu -o bin/test_vector_add
./bin/test_vector_add
```

From another folder, include it with `#include "../common/cuda_utils.h"`.

Call the timer in this order: `create()`, `start()`, `stop_ms()`, `destroy()`. `start()` and `stop_ms()` can be repeated.

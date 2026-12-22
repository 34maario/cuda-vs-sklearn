#include <algorithm>
#include <vector>
#include "cuda_utils.h"

__global__ void vector_add(const float* a, const float* b, float* c, int n)
{
    int first = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = first; i < n; i += stride)
        c[i] = a[i] + b[i];
}

int main()
{
    const int n = 1000003;  // not a multiple of the block size, on purpose
    const int block = 256;
    const int grid = 128;
    const size_t bytes = n * sizeof(float);

    std::vector<float> a(n), b(n), c(n, 0.0f);
    for (int i = 0; i < n; i++) {
        a[i] = i % 1000 + 1;
        b[i] = 10 * a[i];
    }

    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

    // warm-up, not measured
    vector_add<<<grid, block>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CudaTimer timer;
    timer.create();
    float times[5];
    for (int r = 0; r < 5; r++) {
        timer.start();
        vector_add<<<grid, block>>>(d_a, d_b, d_c, n);
        CUDA_CHECK(cudaGetLastError());
        times[r] = timer.stop_ms();
    }
    timer.destroy();
    std::sort(times, times + 5);

    CUDA_CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < n; i++)
        if (c[i] != a[i] + b[i]) errors++;

    printf("n = %d, median kernel time = %.4f ms\n", n, times[2]);
    printf("c[0..2] = %.0f %.0f %.0f (expected 11 22 33)\n", c[0], c[1], c[2]);
    printf("%s: %d wrong elements\n", errors == 0 ? "PASS" : "FAIL", errors);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return errors == 0 ? 0 : 1;
}

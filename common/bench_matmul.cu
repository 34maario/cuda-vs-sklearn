// Speed of the basic and the tiled matmul for square matrices of several sizes.
// Usage: ./bench_matmul > results/matmul_16.csv
#include <algorithm>
#include <vector>
#include "binary_io.h"
#include "matmul.h"

void launch(bool tiled, const float* A, const float* B, float* C, int N)
{
    if (tiled)
        launch_matmul_tiled(A, B, C, N, N, N, false, false);
    else
        launch_matmul_basic(A, B, C, N, N, N);
}

int main()
{
    const int max_N = 2048;
    std::vector<float> host((size_t)max_N * max_N);
    for (size_t i = 0; i < host.size(); i++) host[i] = (i % 100) / 100.0f;
    float* A = copy_to_gpu(host);
    float* B = copy_to_gpu(host);
    float* C = copy_to_gpu(host);

    CudaTimer timer;
    timer.create();
    printf("tile,version,N,ms,gflops\n");
    for (int i = 0; i < 20; i++) launch(true, A, B, C, max_N);  // warm-up, not measured
    CUDA_CHECK(cudaDeviceSynchronize());

    for (bool tiled : {false, true}) {
        for (int N = 32; N <= max_N; N *= 2) {
            double flops = 2.0 * N * N * N;
            // Small matrices are too fast to time one by one.
            int launches = std::max(1, std::min(1000, (int)(2e9 / flops)));
            float times[5];
            for (int r = -1; r < 5; r++) {  // r = -1 is the warm-up of this size
                timer.start();
                for (int i = 0; i < launches; i++) launch(tiled, A, B, C, N);
                float ms = timer.stop_ms() / launches;
                if (r >= 0) times[r] = ms;
            }
            std::sort(times, times + 5);
            printf("%d,%s,%d,%.5f,%.1f\n", TILE, tiled ? "tiled" : "basic", N, times[2],
                   flops / times[2] / 1e6);
        }
    }
    timer.destroy();
    CUDA_CHECK(cudaFree(A));
    CUDA_CHECK(cudaFree(B));
    CUDA_CHECK(cudaFree(C));
    return 0;
}

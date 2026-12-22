// Runs the forward in CUDA and compares every result with NumPy.
// Usage: ./test_forward data/forward_first
#include <algorithm>
#include <cmath>
#include "../common/binary_io.h"
#include "kernels_basic.h"

const float TOLERANCE = 1e-5f;

float* new_gpu_array(int n)
{
    float* p;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(float)));
    return p;
}

// Returns true if all the elements are close to the ones saved by NumPy.
bool compare(const std::string& folder, const char* name, const float* device, int n)
{
    std::vector<float> expected(n), result(n);
    read_file(folder + "/" + name + ".bin", expected.data(), n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(result.data(), device, n * sizeof(float), cudaMemcpyDeviceToHost));

    float largest = 0.0f;
    int wrong = 0;
    for (int i = 0; i < n; i++) {
        float error = std::fabs(result[i] - expected[i]);
        largest = std::max(largest, error);
        if (!(error <= TOLERANCE)) wrong++;  // written like this, NaN is also wrong
    }
    printf("%-5s  largest error = %.1e, wrong = %d of %d\n", name, largest, wrong, n);
    return wrong == 0;
}

int main(int argc, char** argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s folder\n", argv[0]);
        return 1;
    }
    std::string folder = argv[1];

    int m;
    Net net;
    FILE* f = fopen((folder + "/sizes.txt").c_str(), "r");
    if (f == nullptr || fscanf(f, "%d %d %d %d", &m, &net.n_in, &net.n_hidden, &net.n_out) != 4) {
        fprintf(stderr, "Cannot read %s/sizes.txt\n", folder.c_str());
        return 1;
    }
    fclose(f);
    printf("%s: batch %d, network %d-%d-%d\n", folder.c_str(), m, net.n_in, net.n_hidden, net.n_out);

    const size_t F = sizeof(float);
    float* X = (float*)load_to_gpu(folder + "/X.bin", m * net.n_in * F);
    int* y = (int*)load_to_gpu(folder + "/y.bin", m * sizeof(int));
    net.W1 = (float*)load_to_gpu(folder + "/W1.bin", net.n_in * net.n_hidden * F);
    net.b1 = (float*)load_to_gpu(folder + "/b1.bin", net.n_hidden * F);
    net.W2 = (float*)load_to_gpu(folder + "/W2.bin", net.n_hidden * net.n_out * F);
    net.b2 = (float*)load_to_gpu(folder + "/b2.bin", net.n_out * F);
    net.z1 = new_gpu_array(m * net.n_hidden);
    net.a1 = new_gpu_array(m * net.n_hidden);
    net.z2 = new_gpu_array(m * net.n_out);
    net.probs = new_gpu_array(m * net.n_out);
    net.loss = new_gpu_array(1);

    // warm-up, not measured
    forward_basic(net, X, y, m);
    CUDA_CHECK(cudaDeviceSynchronize());

    CudaTimer timer;
    timer.create();
    float times[5];
    for (int r = 0; r < 5; r++) {
        timer.start();
        forward_basic(net, X, y, m);
        times[r] = timer.stop_ms();
    }
    timer.destroy();
    std::sort(times, times + 5);

    bool ok = compare(folder, "z1", net.z1, m * net.n_hidden);
    ok = compare(folder, "a1", net.a1, m * net.n_hidden) && ok;
    ok = compare(folder, "probs", net.probs, m * net.n_out) && ok;
    ok = compare(folder, "loss", net.loss, 1) && ok;

    float loss;
    CUDA_CHECK(cudaMemcpy(&loss, net.loss, F, cudaMemcpyDeviceToHost));
    printf("loss = %.6f, median forward time = %.4f ms\n", loss, times[2]);
    printf("%s\n", ok ? "PASS" : "FAIL");

    for (float* p : {X, net.W1, net.b1, net.W2, net.b2, net.z1, net.a1, net.z2, net.probs, net.loss})
        CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(y));
    return ok ? 0 : 1;
}

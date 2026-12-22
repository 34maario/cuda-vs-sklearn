#pragma once

#include <algorithm>
#include <cmath>
#include "../common/binary_io.h"
#include "kernels_basic.h"

// Largest error allowed, relative to the largest value of the array.
const float TOLERANCE = 1e-5f;

// One case saved by export_data.py, already in GPU memory.
struct TestCase {
    std::string folder;
    int m;      // samples in the batch
    float lr;
    float* X;
    int* y;
    Net net;
};

inline float* load_floats(const std::string& folder, const char* name, int n)
{
    return (float*)load_to_gpu(folder + "/" + name + ".bin", n * sizeof(float));
}

inline float* new_gpu_array(int n)
{
    float* p;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(float)));
    return p;
}

inline TestCase load_case(const std::string& folder)
{
    TestCase t;
    Net& net = t.net;
    t.folder = folder;
    FILE* f = fopen((folder + "/config.txt").c_str(), "r");
    if (f == nullptr ||
        fscanf(f, "%d %d %d %d %f", &t.m, &net.n_in, &net.n_hidden, &net.n_out, &t.lr) != 5) {
        fprintf(stderr, "Cannot read %s/config.txt\n", folder.c_str());
        exit(EXIT_FAILURE);
    }
    fclose(f);
    printf("%s: batch %d, network %d-%d-%d\n", folder.c_str(), t.m, net.n_in, net.n_hidden, net.n_out);

    int w1 = net.n_in * net.n_hidden;
    int w2 = net.n_hidden * net.n_out;

    t.X = load_floats(folder, "X", t.m * net.n_in);
    t.y = (int*)load_to_gpu(folder + "/y.bin", t.m * sizeof(int));
    net.W1 = load_floats(folder, "W1", w1);
    net.b1 = load_floats(folder, "b1", net.n_hidden);
    net.W2 = load_floats(folder, "W2", w2);
    net.b2 = load_floats(folder, "b2", net.n_out);

    net.z1 = new_gpu_array(t.m * net.n_hidden);
    net.a1 = new_gpu_array(t.m * net.n_hidden);
    net.z2 = new_gpu_array(t.m * net.n_out);
    net.probs = new_gpu_array(t.m * net.n_out);
    net.loss = new_gpu_array(1);
    net.d1 = new_gpu_array(t.m * net.n_hidden);
    net.d2 = new_gpu_array(t.m * net.n_out);
    net.dW1 = new_gpu_array(w1);
    net.db1 = new_gpu_array(net.n_hidden);
    net.dW2 = new_gpu_array(w2);
    net.db2 = new_gpu_array(net.n_out);
    return t;
}

inline void free_case(TestCase& t)
{
    Net& n = t.net;
    for (float* p : {t.X, n.W1, n.b1, n.W2, n.b2, n.z1, n.a1, n.z2, n.probs, n.loss,
                     n.d1, n.d2, n.dW1, n.db1, n.dW2, n.db2})
        CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(t.y));
}

// Returns true if all the elements are close to the ones saved by NumPy.
inline bool compare(const TestCase& t, const char* name, const float* device, int n)
{
    std::vector<float> expected(n), result(n);
    read_file(t.folder + "/" + name + ".bin", expected.data(), n * sizeof(float));
    CUDA_CHECK(cudaMemcpy(result.data(), device, n * sizeof(float), cudaMemcpyDeviceToHost));

    float largest = 0.0f;
    for (float v : expected)
        largest = std::max(largest, std::fabs(v));

    float worst = 0.0f;
    int wrong = 0;
    for (int i = 0; i < n; i++) {
        float error = std::fabs(result[i] - expected[i]) / largest;
        worst = std::max(worst, error);
        if (!(error <= TOLERANCE)) wrong++;  // written like this, NaN is also wrong
    }
    printf("%-7s largest value = %.1e, relative error = %.1e, wrong = %d of %d\n",
           name, largest, worst, wrong, n);
    return wrong == 0;
}

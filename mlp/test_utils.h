#pragma once

#include <algorithm>
#include <cmath>
#include "../common/binary_io.h"
#include "steps.h"

// Largest error allowed, relative to the largest value of the array.
const float TOLERANCE = 1e-5f;

// The GPU needs some time to reach its full speed.
const int WARM_UP = 1000;

// One case saved by export_data.py, already in GPU memory.
struct TestCase {
    std::string folder;
    int m;      // samples in the batch
    float lr;
    float* X;
    int* y;
    float* loss;
    Net net;
};

// Fills an array of the GPU with a file of the case.
inline void load_weights(const TestCase& t, const char* name, float* device, int n)
{
    std::vector<float> host = read_file<float>(t.folder + "/" + name + ".bin", n);
    CUDA_CHECK(cudaMemcpy(device, host.data(), n * sizeof(float), cudaMemcpyHostToDevice));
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

    t.X = copy_to_gpu(read_file<float>(folder + "/X.bin", t.m * net.n_in));
    t.y = copy_to_gpu(read_file<int>(folder + "/y.bin", t.m));
    t.loss = new_gpu_array(1);
    alloc_net(net, t.m);
    load_weights(t, "W1", net.W1, net.n_in * net.n_hidden);
    load_weights(t, "b1", net.b1, net.n_hidden);
    load_weights(t, "W2", net.W2, net.n_hidden * net.n_out);
    load_weights(t, "b2", net.b2, net.n_out);
    return t;
}

inline void free_case(TestCase& t)
{
    free_net(t.net);
    CUDA_CHECK(cudaFree(t.X));
    CUDA_CHECK(cudaFree(t.y));
    CUDA_CHECK(cudaFree(t.loss));
}

// Returns true if all the elements are close to the ones saved by NumPy.
inline bool compare(const TestCase& t, const char* name, const float* device, int n)
{
    std::vector<float> expected = read_file<float>(t.folder + "/" + name + ".bin", n);
    std::vector<float> result(n);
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

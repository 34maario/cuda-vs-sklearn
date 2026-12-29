#pragma once

#include <string>
#include <vector>
#include "cuda_utils.h"

// Reads a binary file of n values of type T. Stops if its size is not the expected one.
template <typename T>
std::vector<T> read_file(const std::string& path, size_t n)
{
    std::vector<T> data(n);
    FILE* f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        fprintf(stderr, "Cannot open %s\n", path.c_str());
        exit(EXIT_FAILURE);
    }
    size_t got = fread(data.data(), sizeof(T), n, f);
    bool more = fgetc(f) != EOF;
    fclose(f);
    if (got != n || more) {
        fprintf(stderr, "Wrong size: %s (expected %zu values)\n", path.c_str(), n);
        exit(EXIT_FAILURE);
    }
    return data;
}

// Copies a vector into new GPU memory. Free it with cudaFree.
template <typename T>
T* copy_to_gpu(const std::vector<T>& host)
{
    T* device;
    size_t bytes = host.size() * sizeof(T);
    CUDA_CHECK(cudaMalloc(&device, bytes));
    CUDA_CHECK(cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice));
    return device;
}

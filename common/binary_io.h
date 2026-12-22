#pragma once

#include <string>
#include <vector>
#include "cuda_utils.h"

// Reads a whole binary file. Stops if its size is not the expected one.
inline void read_file(const std::string& path, void* data, size_t bytes)
{
    FILE* f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        fprintf(stderr, "Cannot open %s\n", path.c_str());
        exit(EXIT_FAILURE);
    }
    size_t got = fread(data, 1, bytes, f);
    bool more = fgetc(f) != EOF;
    fclose(f);
    if (got != bytes || more) {
        fprintf(stderr, "Wrong size: %s (expected %zu bytes)\n", path.c_str(), bytes);
        exit(EXIT_FAILURE);
    }
}

// Reads a binary file into new GPU memory. Free it with cudaFree.
inline void* load_to_gpu(const std::string& path, size_t bytes)
{
    std::vector<char> host(bytes);
    read_file(path, host.data(), bytes);
    void* device;
    CUDA_CHECK(cudaMalloc(&device, bytes));
    CUDA_CHECK(cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice));
    return device;
}

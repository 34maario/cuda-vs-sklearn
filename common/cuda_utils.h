#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                  \
    do {                                                                  \
        cudaError_t err_ = (call);                                        \
        if (err_ != cudaSuccess) {                                        \
            fprintf(stderr, "CUDA error \"%s\" at %s:%d\n  in: %s\n",     \
                    cudaGetErrorString(err_), __FILE__, __LINE__, #call); \
            exit(EXIT_FAILURE);                                           \
        }                                                                 \
    } while (0)

// Measures GPU time between start() and stop_ms() with CUDA events.
struct CudaTimer {
    cudaEvent_t begin, end;

    void create()
    {
        CUDA_CHECK(cudaEventCreate(&begin));
        CUDA_CHECK(cudaEventCreate(&end));
    }

    void start() { CUDA_CHECK(cudaEventRecord(begin)); }

    float stop_ms()
    {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventRecord(end));
        CUDA_CHECK(cudaEventSynchronize(end));
        CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
        return ms;
    }

    void destroy()
    {
        CUDA_CHECK(cudaEventDestroy(begin));
        CUDA_CHECK(cudaEventDestroy(end));
    }
};

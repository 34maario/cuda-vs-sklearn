#pragma once

#include "cuda_utils.h"

// C (M x N) = A (M x K) * B (K x N), all row-major.
// One thread computes one element of C, reading from global memory.
__global__ void matmul_basic(const float* A, const float* B, float* C, int M, int N, int K)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++)
            sum += A[row * K + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

inline void launch_matmul_basic(const float* A, const float* B, float* C, int M, int N, int K)
{
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);  // rounded up, to cover all of C
    matmul_basic<<<grid, block>>>(A, B, C, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}

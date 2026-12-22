#pragma once

#include "cuda_utils.h"

// All matrices are row-major. C is M x N, and K is the size that disappears.
// One thread computes one element of C, reading from global memory.

// C = A * B, with A (M x K) and B (K x N)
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

// C = A^T * B, with A (K x M) and B (K x N)
__global__ void matmul_basic_At(const float* A, const float* B, float* C, int M, int N, int K)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++)
            sum += A[k * M + row] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

// C = A * B^T, with A (M x K) and B (N x K)
__global__ void matmul_basic_Bt(const float* A, const float* B, float* C, int M, int N, int K)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++)
            sum += A[row * K + k] * B[col * K + k];
        C[row * N + col] = sum;
    }
}

// Blocks of 16 x 16 threads that cover an M x N matrix, rounded up.
inline dim3 matmul_grid(int M, int N) { return dim3((N + 15) / 16, (M + 15) / 16); }

inline void launch_matmul_basic(const float* A, const float* B, float* C, int M, int N, int K)
{
    matmul_basic<<<matmul_grid(M, N), dim3(16, 16)>>>(A, B, C, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}

inline void launch_matmul_basic_At(const float* A, const float* B, float* C, int M, int N, int K)
{
    matmul_basic_At<<<matmul_grid(M, N), dim3(16, 16)>>>(A, B, C, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}

inline void launch_matmul_basic_Bt(const float* A, const float* B, float* C, int M, int N, int K)
{
    matmul_basic_Bt<<<matmul_grid(M, N), dim3(16, 16)>>>(A, B, C, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}

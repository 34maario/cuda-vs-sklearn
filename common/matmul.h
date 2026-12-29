#pragma once

#include "cuda_utils.h"

// All matrices are row-major. C is M x N, and K is the size that disappears.
// In all the kernels, one thread computes one element of C.

// ---- Basic: every thread reads its row and its column from global memory ----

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

// ---- Tiled: the threads of a block share the data they read ----

#ifndef TILE
#define TILE 16   // to try another size: nvcc -DTILE=32 ...
#endif

// C = A * B. With transA or transB, that matrix is stored transposed:
// A is K x M instead of M x K, and B is N x K instead of K x N.
__global__ void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K,
                             bool transA, bool transB)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * TILE + tx;
    int row = blockIdx.y * TILE + ty;
    float sum = 0.0f;

    for (int start = 0; start < K; start += TILE) {
        // Each thread copies one element of A and one of B. Outside the matrix, 0.
        int ka = start + tx;
        int kb = start + ty;
        As[ty][tx] = 0.0f;
        Bs[ty][tx] = 0.0f;
        if (row < M && ka < K)
            As[ty][tx] = transA ? A[ka * M + row] : A[row * K + ka];
        if (col < N && kb < K)
            Bs[ty][tx] = transB ? B[col * K + kb] : B[kb * N + col];
        __syncthreads();  // wait until the tiles are complete

        for (int k = 0; k < TILE; k++)
            sum += As[ty][k] * Bs[k][tx];
        __syncthreads();  // wait before the next tiles replace these
    }
    if (row < M && col < N)
        C[row * N + col] = sum;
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

// Blocks of TILE x TILE threads that cover an M x N matrix, rounded up.
inline dim3 tiled_grid(int M, int N) { return dim3((N + TILE - 1) / TILE, (M + TILE - 1) / TILE); }

inline void launch_matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K,
                                bool transA, bool transB)
{
    matmul_tiled<<<tiled_grid(M, N), dim3(TILE, TILE)>>>(A, B, C, M, N, K, transA, transB);
    CUDA_CHECK(cudaGetLastError());
}

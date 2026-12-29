#pragma once

#include <cfloat>
#include "../common/matmul.h"

// Z (M x N): adds b[j] to column j.
__global__ void add_bias(float* Z, const float* b, int M, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M * N)
        Z[i] += b[i % N];
}

__global__ void relu(const float* Z, float* A, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        A[i] = fmaxf(Z[i], 0.0f);
}

// One thread per row.
__global__ void softmax(const float* Z, float* probs, int M, int N)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        const float* z = Z + row * N;
        float* p = probs + row * N;

        float top = z[0];
        for (int j = 1; j < N; j++)
            top = fmaxf(top, z[j]);

        float sum = 0.0f;
        for (int j = 0; j < N; j++) {
            p[j] = expf(z[j] - top);  // minus the maximum: avoids overflow
            sum += p[j];
        }
        for (int j = 0; j < N; j++)
            p[j] /= sum;
    }
}

// A whole layer in one kernel: tiled matmul, bias and, if use_relu, ReLU.
// out (M x N) = X (M x K) * W (K x N) + b
__global__ void layer_fused(const float* X, const float* W, const float* b, float* out,
                            int M, int N, int K, bool use_relu)
{
    __shared__ float Xs[TILE][TILE];
    __shared__ float Ws[TILE][TILE];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * TILE + tx;
    int row = blockIdx.y * TILE + ty;
    float sum = 0.0f;

    for (int start = 0; start < K; start += TILE) {
        int kx = start + tx;
        int kw = start + ty;
        Xs[ty][tx] = (row < M && kx < K) ? X[row * K + kx] : 0.0f;
        Ws[ty][tx] = (col < N && kw < K) ? W[kw * N + col] : 0.0f;
        __syncthreads();

        for (int k = 0; k < TILE; k++)
            sum += Xs[ty][k] * Ws[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) {
        float z = sum + b[col];
        out[row * N + col] = use_relu ? fmaxf(z, 0.0f) : z;
    }
}

// Adds the mean loss of the batch to *loss. One thread per row.
__global__ void cross_entropy(const float* probs, const int* y, float* loss, int M, int N)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        float p = fmaxf(probs[row * N + y[row]], FLT_EPSILON);  // avoids log(0)
        atomicAdd(loss, -logf(p) / M);
    }
}

// D2 = (probability - correct answer) / batch
__global__ void output_error(const float* probs, const int* y, float* D2, int M, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M * N) {
        int row = i / N;
        int col = i % N;
        float correct = (col == y[row]) ? 1.0f : 0.0f;
        D2[i] = (probs[i] - correct) / M;
    }
}

// The neurons that ReLU turned off (output 0) have no error.
__global__ void relu_error(const float* A, float* D, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && A[i] <= 0.0f)
        D[i] = 0.0f;
}

// Gradient of the bias: sum of each column of D (M x N). One thread per column.
__global__ void sum_columns(const float* D, float* db, int M, int N)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < N) {
        float sum = 0.0f;
        for (int row = 0; row < M; row++)
            sum += D[row * N + col];
        db[col] = sum;
    }
}

__global__ void sgd(float* W, const float* dW, float lr, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        W[i] -= lr * dW[i];
}

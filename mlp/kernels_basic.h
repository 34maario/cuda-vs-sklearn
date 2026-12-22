#pragma once

#include <cfloat>
#include "../common/matmul.h"

// Sizes and GPU pointers of the network.
struct Net {
    int n_in, n_hidden, n_out;
    float *W1, *b1, *W2, *b2;             // weights
    float *z1, *a1, *z2, *probs, *loss;   // results of the forward
};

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

// Adds the mean loss of the batch to *loss. One thread per row.
__global__ void cross_entropy(const float* probs, const int* y, float* loss, int M, int N)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        float p = fmaxf(probs[row * N + y[row]], FLT_EPSILON);  // avoids log(0)
        atomicAdd(loss, -logf(p) / M);
    }
}

// Blocks of 256 threads needed for n threads, rounded up.
inline int blocks(int n) { return (n + 255) / 256; }

// Forward of a batch of m samples.
inline void forward_basic(const Net& net, const float* X, const int* y, int m)
{
    int hidden = m * net.n_hidden;

    launch_matmul_basic(X, net.W1, net.z1, m, net.n_hidden, net.n_in);
    add_bias<<<blocks(hidden), 256>>>(net.z1, net.b1, m, net.n_hidden);
    CUDA_CHECK(cudaGetLastError());
    relu<<<blocks(hidden), 256>>>(net.z1, net.a1, hidden);
    CUDA_CHECK(cudaGetLastError());

    launch_matmul_basic(net.a1, net.W2, net.z2, m, net.n_out, net.n_hidden);
    add_bias<<<blocks(m * net.n_out), 256>>>(net.z2, net.b2, m, net.n_out);
    CUDA_CHECK(cudaGetLastError());
    softmax<<<blocks(m), 256>>>(net.z2, net.probs, m, net.n_out);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemset(net.loss, 0, sizeof(float)));
    cross_entropy<<<blocks(m), 256>>>(net.probs, y, net.loss, m, net.n_out);
    CUDA_CHECK(cudaGetLastError());
}

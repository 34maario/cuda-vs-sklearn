#pragma once

#include <string>
#include "kernels.h"
#include "net.h"

// BASIC: matmul from global memory.
// TILED: matmul with shared memory.
// FUSED: like TILED, and each layer of the forward is one kernel.
enum Version { BASIC, TILED, FUSED };

inline Version read_version(const std::string& name)
{
    if (name == "basic") return BASIC;
    if (name == "tiled") return TILED;
    if (name == "fused") return FUSED;
    fprintf(stderr, "Unknown version: %s (use basic, tiled or fused)\n", name.c_str());
    exit(EXIT_FAILURE);
}

// Blocks of 256 threads needed for n threads, rounded up.
inline int blocks(int n) { return (n + 255) / 256; }

// Matmul, bias and ReLU of the hidden layer, and matmul and bias of the output layer.
inline void layers_separate(const Net& net, const float* X, int m, Version version)
{
    int hidden = m * net.n_hidden;

    if (version == BASIC)
        launch_matmul_basic(X, net.W1, net.z1, m, net.n_hidden, net.n_in);
    else
        launch_matmul_tiled(X, net.W1, net.z1, m, net.n_hidden, net.n_in, false, false);
    add_bias<<<blocks(hidden), 256>>>(net.z1, net.b1, m, net.n_hidden);
    CUDA_CHECK(cudaGetLastError());
    relu<<<blocks(hidden), 256>>>(net.z1, net.a1, hidden);
    CUDA_CHECK(cudaGetLastError());

    if (version == BASIC)
        launch_matmul_basic(net.a1, net.W2, net.z2, m, net.n_out, net.n_hidden);
    else
        launch_matmul_tiled(net.a1, net.W2, net.z2, m, net.n_out, net.n_hidden, false, false);
    add_bias<<<blocks(m * net.n_out), 256>>>(net.z2, net.b2, m, net.n_out);
    CUDA_CHECK(cudaGetLastError());
}

// The same in two kernels. It does not save z1, because a1 is enough for the backward.
inline void layers_fused(const Net& net, const float* X, int m)
{
    dim3 block(TILE, TILE);
    layer_fused<<<tiled_grid(m, net.n_hidden), block>>>(X, net.W1, net.b1, net.a1,
                                                        m, net.n_hidden, net.n_in, true);
    CUDA_CHECK(cudaGetLastError());
    layer_fused<<<tiled_grid(m, net.n_out), block>>>(net.a1, net.W2, net.b2, net.z2,
                                                     m, net.n_out, net.n_hidden, false);
    CUDA_CHECK(cudaGetLastError());
}

// Forward of a batch of m samples. Writes its mean loss in *loss.
inline void forward(const Net& net, const float* X, const int* y, int m, float* loss,
                    Version version)
{
    if (version == FUSED)
        layers_fused(net, X, m);
    else
        layers_separate(net, X, m, version);

    softmax<<<blocks(m), 256>>>(net.z2, net.probs, m, net.n_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemset(loss, 0, sizeof(float)));
    cross_entropy<<<blocks(m), 256>>>(net.probs, y, loss, m, net.n_out);
    CUDA_CHECK(cudaGetLastError());
}

// Gradients of a batch of m samples. Call it after forward.
inline void backward(const Net& net, const float* X, const int* y, int m, Version version)
{
    int hidden = m * net.n_hidden;

    output_error<<<blocks(m * net.n_out), 256>>>(net.probs, y, net.d2, m, net.n_out);
    CUDA_CHECK(cudaGetLastError());

    // d1 = d2 * W2^T
    if (version == BASIC)
        launch_matmul_basic_Bt(net.d2, net.W2, net.d1, m, net.n_hidden, net.n_out);
    else
        launch_matmul_tiled(net.d2, net.W2, net.d1, m, net.n_hidden, net.n_out, false, true);
    relu_error<<<blocks(hidden), 256>>>(net.a1, net.d1, hidden);
    CUDA_CHECK(cudaGetLastError());

    // dW1 = X^T * d1,  dW2 = a1^T * d2
    if (version == BASIC) {
        launch_matmul_basic_At(X, net.d1, net.dW1, net.n_in, net.n_hidden, m);
        launch_matmul_basic_At(net.a1, net.d2, net.dW2, net.n_hidden, net.n_out, m);
    } else {
        launch_matmul_tiled(X, net.d1, net.dW1, net.n_in, net.n_hidden, m, true, false);
        launch_matmul_tiled(net.a1, net.d2, net.dW2, net.n_hidden, net.n_out, m, true, false);
    }

    sum_columns<<<blocks(net.n_hidden), 256>>>(net.d1, net.db1, m, net.n_hidden);
    CUDA_CHECK(cudaGetLastError());
    sum_columns<<<blocks(net.n_out), 256>>>(net.d2, net.db2, m, net.n_out);
    CUDA_CHECK(cudaGetLastError());
}

inline void launch_sgd(float* W, const float* dW, float lr, int n)
{
    sgd<<<blocks(n), 256>>>(W, dW, lr, n);
    CUDA_CHECK(cudaGetLastError());
}

// Corrects all the weights. Call it after backward.
inline void update_weights(const Net& net, float lr)
{
    launch_sgd(net.W1, net.dW1, lr, net.n_in * net.n_hidden);
    launch_sgd(net.b1, net.db1, lr, net.n_hidden);
    launch_sgd(net.W2, net.dW2, lr, net.n_hidden * net.n_out);
    launch_sgd(net.b2, net.db2, lr, net.n_out);
}

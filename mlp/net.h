#pragma once

#include <initializer_list>
#include "../common/cuda_utils.h"

// Sizes and GPU pointers of the network.
struct Net {
    int n_in, n_hidden, n_out;
    float *W1, *b1, *W2, *b2;       // weights
    float *z1, *a1, *z2, *probs;    // results of the forward
    float *d1, *d2;                 // error of the hidden and output layers
    float *dW1, *db1, *dW2, *db2;   // gradients
};

inline float* new_gpu_array(size_t n)
{
    float* p;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(float)));
    return p;
}

// Allocates everything for batches of up to m samples. The sizes must be set before.
inline void alloc_net(Net& net, int m)
{
    net.W1 = new_gpu_array(net.n_in * net.n_hidden);
    net.b1 = new_gpu_array(net.n_hidden);
    net.W2 = new_gpu_array(net.n_hidden * net.n_out);
    net.b2 = new_gpu_array(net.n_out);

    net.z1 = new_gpu_array(m * net.n_hidden);
    net.a1 = new_gpu_array(m * net.n_hidden);
    net.z2 = new_gpu_array(m * net.n_out);
    net.probs = new_gpu_array(m * net.n_out);

    net.d1 = new_gpu_array(m * net.n_hidden);
    net.d2 = new_gpu_array(m * net.n_out);
    net.dW1 = new_gpu_array(net.n_in * net.n_hidden);
    net.db1 = new_gpu_array(net.n_hidden);
    net.dW2 = new_gpu_array(net.n_hidden * net.n_out);
    net.db2 = new_gpu_array(net.n_out);
}

inline void free_net(Net& n)
{
    for (float* p : {n.W1, n.b1, n.W2, n.b2, n.z1, n.a1, n.z2, n.probs,
                     n.d1, n.d2, n.dW1, n.db1, n.dW2, n.db2})
        CUDA_CHECK(cudaFree(p));
}

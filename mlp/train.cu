// Trains the network in CUDA with the data saved by export_mnist.py.
// Usage: ./train data/mnist
#include <algorithm>
#include <chrono>
#include "../common/binary_io.h"
#include "kernels_basic.h"

// Fraction of correct answers. The class with the highest probability is chosen on the CPU.
float accuracy(const Net& net, const float* X, const int* y, const std::vector<int>& labels,
               int batch, float* loss)
{
    int n = labels.size();
    int correct = 0;
    std::vector<float> probs(batch * net.n_out);
    for (int start = 0; start < n; start += batch) {
        int m = std::min(batch, n - start);
        forward_basic(net, X + (size_t)start * net.n_in, y + start, m, loss);
        CUDA_CHECK(cudaMemcpy(probs.data(), net.probs, m * net.n_out * sizeof(float),
                              cudaMemcpyDeviceToHost));
        for (int i = 0; i < m; i++) {
            const float* p = &probs[i * net.n_out];
            int best = std::max_element(p, p + net.n_out) - p;
            if (best == labels[start + i]) correct++;
        }
    }
    return (float)correct / n;
}

int main(int argc, char** argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s folder\n", argv[0]);
        return 1;
    }
    std::string folder = argv[1];

    int n_train, n_test, batch, epochs;
    float lr;
    Net net;
    FILE* f = fopen((folder + "/config.txt").c_str(), "r");
    if (f == nullptr ||
        fscanf(f, "%d %d %d %d %d %d %d %f", &n_train, &n_test, &net.n_in, &net.n_hidden,
               &net.n_out, &batch, &epochs, &lr) != 8) {
        fprintf(stderr, "Cannot read %s/config.txt\n", folder.c_str());
        return 1;
    }
    fclose(f);

    FILE* out = fopen("results/cuda_loss.csv", "w");
    FILE* summary = fopen("results/cuda_summary.csv", "w");
    if (out == nullptr || summary == nullptr) {
        fprintf(stderr, "Cannot write in results/. Run it from the root of the repo.\n");
        return 1;
    }

    int w1 = net.n_in * net.n_hidden;
    int w2 = net.n_hidden * net.n_out;
    const size_t F = sizeof(float);
    std::vector<float> X_train = read_file<float>(folder + "/X_train.bin", (size_t)n_train * net.n_in);
    std::vector<int> y_train = read_file<int>(folder + "/y_train.bin", n_train);
    std::vector<float> X_test = read_file<float>(folder + "/X_test.bin", (size_t)n_test * net.n_in);
    std::vector<int> y_test = read_file<int>(folder + "/y_test.bin", n_test);
    std::vector<float> W1 = read_file<float>(folder + "/W1.bin", w1);
    std::vector<float> b1 = read_file<float>(folder + "/b1.bin", net.n_hidden);
    std::vector<float> W2 = read_file<float>(folder + "/W2.bin", w2);
    std::vector<float> b2 = read_file<float>(folder + "/b2.bin", net.n_out);

    CudaTimer timer;
    timer.create();  // starts CUDA, which is slow, before measuring
    CUDA_CHECK(cudaDeviceSynchronize());

    // Total time: memory, copies and training. Reading the files is not included.
    auto start_total = std::chrono::steady_clock::now();

    float* d_X = copy_to_gpu(X_train);
    int* d_y = copy_to_gpu(y_train);
    alloc_net(net, batch);
    CUDA_CHECK(cudaMemcpy(net.W1, W1.data(), w1 * F, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(net.b1, b1.data(), net.n_hidden * F, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(net.W2, W2.data(), w2 * F, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(net.b2, b2.data(), net.n_out * F, cudaMemcpyHostToDevice));

    int n_batches = (n_train + batch - 1) / batch;
    float* d_losses = new_gpu_array(n_batches);  // one loss per batch, copied once per epoch
    std::vector<float> batch_losses(n_batches);
    std::vector<double> losses;
    std::vector<float> epoch_ms;  // kernels and the gaps between them

    for (int epoch = 0; epoch < epochs; epoch++) {
        timer.start();
        for (int b = 0; b < n_batches; b++) {
            int start = b * batch;
            int m = std::min(batch, n_train - start);  // the last batch is smaller
            const float* X = d_X + (size_t)start * net.n_in;
            const int* y = d_y + start;
            forward_basic(net, X, y, m, d_losses + b);
            backward_basic(net, X, y, m);
            update_weights(net, lr);
        }
        epoch_ms.push_back(timer.stop_ms());

        CUDA_CHECK(cudaMemcpy(batch_losses.data(), d_losses, n_batches * F, cudaMemcpyDeviceToHost));
        double sum = 0.0;
        for (int b = 0; b < n_batches; b++)
            sum += (double)batch_losses[b] * std::min(batch, n_train - b * batch);
        losses.push_back(sum / n_train);
    }

    CUDA_CHECK(cudaMemcpy(W1.data(), net.W1, w1 * F, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b1.data(), net.b1, net.n_hidden * F, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(W2.data(), net.W2, w2 * F, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b2.data(), net.b2, net.n_out * F, cudaMemcpyDeviceToHost));

    std::chrono::duration<double> total = std::chrono::steady_clock::now() - start_total;

    float* d_X_test = copy_to_gpu(X_test);
    int* d_y_test = copy_to_gpu(y_test);
    float acc = accuracy(net, d_X_test, d_y_test, y_test, batch, d_losses);

    double gpu_seconds = 0.0;
    for (float ms : epoch_ms) gpu_seconds += ms / 1000;
    printf("ms per epoch:");
    for (float ms : epoch_ms) printf(" %.1f", ms);
    printf("\nloss per epoch:");
    for (double l : losses) printf(" %.4f", l);
    printf("\ncuda: accuracy = %.4f, final loss = %.4f, time = %.2f s (GPU: %.2f s)\n",
           acc, losses.back(), total.count(), gpu_seconds);

    // Same format as save_results in data.py, plus the GPU time.
    fprintf(out, "epoch,loss\n");
    for (int e = 0; e < epochs; e++) fprintf(out, "%d,%.6f\n", e + 1, losses[e]);
    fprintf(summary, "accuracy,final_loss,seconds,gpu_seconds\n%.4f,%.6f,%.3f,%.3f\n",
            acc, losses.back(), total.count(), gpu_seconds);
    fclose(out);
    fclose(summary);

    timer.destroy();
    free_net(net);
    for (float* p : {d_X, d_X_test, d_losses}) CUDA_CHECK(cudaFree(p));
    for (int* p : {d_y, d_y_test}) CUDA_CHECK(cudaFree(p));
    return 0;
}

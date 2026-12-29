// Trains the network in CUDA with the data saved by export_mnist.py.
// It trains for at least 1 second to warm up, then 5 times, and gives the median times.
// Usage: ./train data/mnist basic|tiled|fused
#include <algorithm>
#include <chrono>
#include "../common/binary_io.h"
#include "steps.h"

const int REPETITIONS = 5;
const double WARM_UP_SECONDS = 1.0;

// Data and settings, in CPU memory.
struct Problem {
    int n_train, n_test, n_in, n_hidden, n_out, batch, epochs;
    float lr;
    std::vector<float> X_train, X_test, W1, b1, W2, b2;
    std::vector<int> y_train, y_test;
};

struct Result {
    std::vector<double> losses;  // one per epoch
    float accuracy;
    double seconds;      // memory, copies and training
    double gpu_seconds;  // only the epochs: kernels and the gaps between them
};

Problem read_problem(const std::string& folder)
{
    Problem p;
    FILE* f = fopen((folder + "/config.txt").c_str(), "r");
    if (f == nullptr ||
        fscanf(f, "%d %d %d %d %d %d %d %f", &p.n_train, &p.n_test, &p.n_in, &p.n_hidden,
               &p.n_out, &p.batch, &p.epochs, &p.lr) != 8) {
        fprintf(stderr, "Cannot read %s/config.txt\n", folder.c_str());
        exit(EXIT_FAILURE);
    }
    fclose(f);
    p.X_train = read_file<float>(folder + "/X_train.bin", (size_t)p.n_train * p.n_in);
    p.y_train = read_file<int>(folder + "/y_train.bin", p.n_train);
    p.X_test = read_file<float>(folder + "/X_test.bin", (size_t)p.n_test * p.n_in);
    p.y_test = read_file<int>(folder + "/y_test.bin", p.n_test);
    p.W1 = read_file<float>(folder + "/W1.bin", p.n_in * p.n_hidden);
    p.b1 = read_file<float>(folder + "/b1.bin", p.n_hidden);
    p.W2 = read_file<float>(folder + "/W2.bin", p.n_hidden * p.n_out);
    p.b2 = read_file<float>(folder + "/b2.bin", p.n_out);
    return p;
}

void to_gpu(float* device, const std::vector<float>& host)
{
    CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
}

void to_cpu(std::vector<float>& host, const float* device)
{
    CUDA_CHECK(cudaMemcpy(host.data(), device, host.size() * sizeof(float), cudaMemcpyDeviceToHost));
}

// Fraction of correct answers. The class with the highest probability is chosen on the CPU.
float test_accuracy(const Net& net, const Problem& p, Version version)
{
    float* d_X = copy_to_gpu(p.X_test);
    int* d_y = copy_to_gpu(p.y_test);
    float* d_loss = new_gpu_array(1);
    std::vector<float> probs(p.batch * p.n_out);
    int correct = 0;
    for (int start = 0; start < p.n_test; start += p.batch) {
        int m = std::min(p.batch, p.n_test - start);
        forward(net, d_X + (size_t)start * p.n_in, d_y + start, m, d_loss, version);
        to_cpu(probs, net.probs);
        for (int i = 0; i < m; i++) {
            const float* row = &probs[i * p.n_out];
            int best = std::max_element(row, row + p.n_out) - row;
            if (best == p.y_test[start + i]) correct++;
        }
    }
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_loss));
    return (float)correct / p.n_test;
}

// Trains from the initial weights of p.
Result train(const Problem& p, Version version)
{
    Result result;
    CudaTimer timer;
    timer.create();
    CUDA_CHECK(cudaDeviceSynchronize());
    auto start_total = std::chrono::steady_clock::now();

    float* d_X = copy_to_gpu(p.X_train);
    int* d_y = copy_to_gpu(p.y_train);
    Net net;
    net.n_in = p.n_in;
    net.n_hidden = p.n_hidden;
    net.n_out = p.n_out;
    alloc_net(net, p.batch);
    to_gpu(net.W1, p.W1);
    to_gpu(net.b1, p.b1);
    to_gpu(net.W2, p.W2);
    to_gpu(net.b2, p.b2);

    int n_batches = (p.n_train + p.batch - 1) / p.batch;
    float* d_losses = new_gpu_array(n_batches);  // one loss per batch, copied once per epoch
    std::vector<float> batch_losses(n_batches);
    double gpu_ms = 0.0;

    for (int epoch = 0; epoch < p.epochs; epoch++) {
        timer.start();
        for (int b = 0; b < n_batches; b++) {
            int start = b * p.batch;
            int m = std::min(p.batch, p.n_train - start);  // the last batch is smaller
            const float* X = d_X + (size_t)start * p.n_in;
            const int* y = d_y + start;
            forward(net, X, y, m, d_losses + b, version);
            backward(net, X, y, m, version);
            update_weights(net, p.lr);
        }
        gpu_ms += timer.stop_ms();

        to_cpu(batch_losses, d_losses);
        double sum = 0.0;
        for (int b = 0; b < n_batches; b++)
            sum += (double)batch_losses[b] * std::min(p.batch, p.n_train - b * p.batch);
        result.losses.push_back(sum / p.n_train);
    }

    // The trained weights go back to the CPU, as in scikit-learn.
    std::vector<float> W1(p.W1.size()), b1(p.b1.size()), W2(p.W2.size()), b2(p.b2.size());
    to_cpu(W1, net.W1);
    to_cpu(b1, net.b1);
    to_cpu(W2, net.W2);
    to_cpu(b2, net.b2);

    std::chrono::duration<double> total = std::chrono::steady_clock::now() - start_total;
    result.seconds = total.count();
    result.gpu_seconds = gpu_ms / 1000;
    result.accuracy = test_accuracy(net, p, version);

    timer.destroy();
    free_net(net);
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_losses));
    return result;
}

int main(int argc, char** argv)
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s folder basic|tiled|fused\n", argv[0]);
        return 1;
    }
    std::string name = argv[2];
    Version version = read_version(name);

    FILE* curve = fopen(("results/cuda_" + name + "_loss.csv").c_str(), "w");
    FILE* summary = fopen(("results/cuda_" + name + "_summary.csv").c_str(), "w");
    if (curve == nullptr || summary == nullptr) {
        fprintf(stderr, "Cannot write in results/. Run it from the root of the repo.\n");
        return 1;
    }
    Problem p = read_problem(argv[1]);

    // Warm-up, not measured. Small problems need many runs.
    double warm_up = 0.0;
    while (warm_up < WARM_UP_SECONDS) warm_up += train(p, version).seconds;

    Result r;
    std::vector<double> seconds, gpu_seconds;
    for (int i = 0; i < REPETITIONS; i++) {
        r = train(p, version);
        seconds.push_back(r.seconds);
        gpu_seconds.push_back(r.gpu_seconds);
    }
    printf("%s, seconds of each run:", name.c_str());
    for (double s : seconds) printf(" %.3f", s);
    printf("\nloss per epoch:");
    for (double l : r.losses) printf(" %.4f", l);

    std::sort(seconds.begin(), seconds.end());
    std::sort(gpu_seconds.begin(), gpu_seconds.end());
    double median = seconds[REPETITIONS / 2];
    double gpu_median = gpu_seconds[REPETITIONS / 2];
    printf("\ncuda %s: accuracy = %.4f, final loss = %.4f, median time = %.3f s (GPU: %.3f s)\n",
           name.c_str(), r.accuracy, r.losses.back(), median, gpu_median);

    // Same format as save_results in data.py, plus the GPU time.
    fprintf(curve, "epoch,loss\n");
    for (int e = 0; e < p.epochs; e++) fprintf(curve, "%d,%.6f\n", e + 1, r.losses[e]);
    fprintf(summary, "accuracy,final_loss,seconds,gpu_seconds\n%.4f,%.6f,%.6f,%.6f\n",
            r.accuracy, r.losses.back(), median, gpu_median);
    fclose(curve);
    fclose(summary);
    return 0;
}

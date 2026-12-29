// Runs one training step in CUDA and compares the gradients and the new weights with NumPy.
// Usage: ./test_backward data/first_batch
#include "test_utils.h"

int main(int argc, char** argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s folder\n", argv[0]);
        return 1;
    }
    TestCase t = load_case(argv[1]);
    Net& net = t.net;
    int w1 = net.n_in * net.n_hidden;
    int w2 = net.n_hidden * net.n_out;

    forward_basic(net, t.X, t.y, t.m, t.loss);

    // warm-up, not measured
    backward_basic(net, t.X, t.y, t.m);
    CUDA_CHECK(cudaDeviceSynchronize());

    CudaTimer timer;
    timer.create();
    float times[5];
    for (int r = 0; r < 5; r++) {
        timer.start();
        backward_basic(net, t.X, t.y, t.m);
        times[r] = timer.stop_ms();
    }
    timer.destroy();
    std::sort(times, times + 5);

    update_weights(net, t.lr);  // only once, because it changes the weights

    bool ok = compare(t, "dW1", net.dW1, w1);
    ok = compare(t, "db1", net.db1, net.n_hidden) && ok;
    ok = compare(t, "dW2", net.dW2, w2) && ok;
    ok = compare(t, "db2", net.db2, net.n_out) && ok;
    ok = compare(t, "W1_new", net.W1, w1) && ok;
    ok = compare(t, "b1_new", net.b1, net.n_hidden) && ok;
    ok = compare(t, "W2_new", net.W2, w2) && ok;
    ok = compare(t, "b2_new", net.b2, net.n_out) && ok;

    printf("median backward time = %.4f ms\n", times[2]);
    printf("%s\n", ok ? "PASS" : "FAIL");
    free_case(t);
    return ok ? 0 : 1;
}

// Runs the forward in CUDA and compares every result with NumPy.
// Usage: ./test_forward data/first_batch basic|tiled|fused
#include "test_utils.h"

int main(int argc, char** argv)
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s folder basic|tiled|fused\n", argv[0]);
        return 1;
    }
    Version version = read_version(argv[2]);
    printf("%s, ", argv[2]);
    TestCase t = load_case(argv[1]);
    Net& net = t.net;

    // warm-up, not measured
    for (int i = 0; i < WARM_UP; i++)
        forward(net, t.X, t.y, t.m, t.loss, version);
    CUDA_CHECK(cudaDeviceSynchronize());

    CudaTimer timer;
    timer.create();
    float times[5];
    for (int r = 0; r < 5; r++) {
        timer.start();
        forward(net, t.X, t.y, t.m, t.loss, version);
        times[r] = timer.stop_ms();
    }
    timer.destroy();
    std::sort(times, times + 5);

    bool ok = true;
    if (version != FUSED)  // the fused version does not save z1
        ok = compare(t, "z1", net.z1, t.m * net.n_hidden);
    ok = compare(t, "a1", net.a1, t.m * net.n_hidden) && ok;
    ok = compare(t, "probs", net.probs, t.m * net.n_out) && ok;
    ok = compare(t, "loss", t.loss, 1) && ok;

    printf("median forward time = %.4f ms\n", times[2]);
    printf("%s\n", ok ? "PASS" : "FAIL");
    free_case(t);
    return ok ? 0 : 1;
}

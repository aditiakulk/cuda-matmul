// checks every kernel against a plain triple loop, no gpu needed

#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

#include "fake_cuda.h"
#include "../src/kernels.h"

int main() {
    const int n = 128;
    std::mt19937 rng(7);
    // whole numbers so the answer has to match exactly, no float tolerance
    std::uniform_int_distribution<int> dist(-9, 9);
    std::vector<float> A(n * n), B(n * n), want(n * n, 0.0f);
    for (auto& v : A) v = dist(rng);
    for (auto& v : B) v = dist(rng);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++)
            for (int j = 0; j < n; j++) want[i * n + j] += A[i * n + k] * B[k * n + j];

    const float *a = A.data(), *b = B.data();
    struct Test {
        const char* name;
        std::function<void(float*)> go;
    };
    std::vector<Test> tests = {
        {"naive", [&](float* c) { run({n / 16, n / 16}, {16, 16}, [=] { matmul_naive(a, b, c, n); }); }},
        {"coalesced", [&](float* c) { run({n / 16, n / 16}, {16, 16}, [=] { matmul_coalesced(a, b, c, n); }); }},
        {"tiled", [&](float* c) { run({n / 32, n / 32}, {32, 32}, [=] { matmul_tiled<32>(a, b, c, n); }); }},
        {"blocked 2x2", [&](float* c) { run({n / 64, n / 64}, {32, 32}, [=] { matmul_blocked<64, 2>(a, b, c, n); }); }},
        {"blocked 4x4", [&](float* c) { run({n / 64, n / 64}, {16, 16}, [=] { matmul_blocked<64, 4>(a, b, c, n); }); }},
    };

    int failed = 0;
    for (auto& t : tests) {
        std::vector<float> C(n * n, NAN);  // NAN so an element nobody wrote fails
        t.go(C.data());
        int wrong = 0;
        for (int i = 0; i < n * n; i++) wrong += !(C[i] == want[i]);
        printf("%s %s", wrong ? "FAIL" : "PASS", t.name);
        printf(wrong ? " (%d wrong)\n" : "\n", wrong);
        failed += wrong > 0;
    }
    return failed ? 1 : 0;
}

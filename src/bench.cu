// runs every kernel at a few sizes, checks each one against cuBLAS, and writes
// the results to json. a kernel only gets a number if its answer is right.
//
// usage: ./bench [out.json] [trials]
//        ./bench --only NAME N      (one kernel, for profiling with ncu)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "kernels.h"

#define CHECK(call) check((call), #call, __LINE__)

void check(cudaError_t err, const char* what, int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "line %d: %s failed: %s\n", line, what, cudaGetErrorString(err));
        exit(1);
    }
}

void check(cublasStatus_t err, const char* what, int line) {
    if (err != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "line %d: %s failed: %s\n", line, what, cublasGetStatusString(err));
        exit(1);
    }
}

struct Kernel {
    std::string name;
    std::string label;
    int max_n;  // v0 takes forever on big matrices
    std::function<void(const float*, const float*, float*, int)> launch;
};

// tiles are 32 or 64 wide, so 64 has to divide n
std::vector<Kernel> all_kernels(cublasHandle_t blas) {
    auto grid = [](int n, int t) { return dim3((n + t - 1) / t, (n + t - 1) / t); };

    return {
        {"v0_naive", "Naive", 2048, [=](auto A, auto B, auto C, int n) {
            matmul_naive<<<grid(n, 16), dim3(16, 16)>>>(A, B, C, n);
        }},
        {"v1_coalesced", "Coalesced", 4096, [=](auto A, auto B, auto C, int n) {
            matmul_coalesced<<<grid(n, 16), dim3(16, 16)>>>(A, B, C, n);
        }},
        {"v2_tiled", "Tiled", 4096, [=](auto A, auto B, auto C, int n) {
            matmul_tiled<32><<<grid(n, 32), dim3(32, 32)>>>(A, B, C, n);
        }},
        {"v3_blocked_2x2", "Tiled + 2x2 registers", 4096, [=](auto A, auto B, auto C, int n) {
            matmul_blocked<64, 2><<<grid(n, 64), dim3(32, 32)>>>(A, B, C, n);
        }},
        {"v3_blocked_4x4", "Tiled + 4x4 registers", 4096, [=](auto A, auto B, auto C, int n) {
            matmul_blocked<64, 4><<<grid(n, 64), dim3(16, 16)>>>(A, B, C, n);
        }},
        // cublas is column-major. our matrices are row-major, so A*B here is B*A there
        {"cublas", "cuBLAS", 4096, [=](auto A, auto B, auto C, int n) {
            float one = 1.0f, zero = 0.0f;
            CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, B, n, A, n, &zero, C, n));
        }},
    };
}

// events get recorded on the gpu itself, so this doesn't include launch overhead
float time_ms(const Kernel& k, const float* A, const float* B, float* C, int n) {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));
    k.launch(A, B, C, n);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return ms;
}

float max_rel_error(const std::vector<float>& got, const std::vector<float>& want) {
    float worst = 0;
    for (size_t i = 0; i < got.size(); i++) {
        float err = std::fabs(got[i] - want[i]) / std::max(std::fabs(want[i]), 1e-6f);
        // written this way so a NaN counts as wrong instead of slipping through
        if (!(err <= worst)) worst = std::isnan(err) ? INFINITY : err;
    }
    return worst;
}

// everything else gets compared to cuBLAS, so make sure cuBLAS is right first.
// doing the whole matrix on the cpu takes forever, so check 64 random elements
bool spot_check(const std::vector<float>& A, const std::vector<float>& B, const std::vector<float>& C, int n) {
    std::mt19937 rng(7);
    for (int t = 0; t < 64; t++) {
        size_t i = rng() % n, j = rng() % n;
        double sum = 0;
        for (size_t k = 0; k < (size_t)n; k++) sum += (double)A[i * n + k] * B[k * n + j];
        // backwards on purpose so a NaN fails
        if (!(std::fabs(C[i * n + j] - sum) <= 1e-4 * sum)) return false;
    }
    return true;
}

int main(int argc, char** argv) {
    bool only = argc == 4 && std::strcmp(argv[1], "--only") == 0;
    std::string out_path = !only && argc > 1 ? argv[1] : "results.json";
    int trials = !only && argc > 2 ? std::max(1, std::atoi(argv[2])) : 7;

    std::vector<int> sizes = {256, 512, 1024, 2048, 4096};
    if (only) {
        sizes = {std::atoi(argv[3])};
        trials = 1;
        if (sizes[0] < 64 || sizes[0] > 8192 || sizes[0] % 64 != 0) {
            fprintf(stderr, "n has to be a multiple of 64, up to 8192\n");
            return 1;
        }
    }

    cublasHandle_t blas;
    CHECK(cublasCreate(&blas));
    std::vector<Kernel> kernels = all_kernels(blas);

    cudaDeviceProp gpu;
    CHECK(cudaGetDeviceProperties(&gpu, 0));
    printf("gpu: %s\n\n%-16s %6s %10s %10s %10s\n", gpu.name, "kernel", "n", "ms", "GFLOPS", "max err");

    std::string rows;
    bool all_ok = true;
    bool found = false;

    for (int n : sizes) {
        size_t count = (size_t)n * n;
        size_t bytes = count * sizeof(float);

        // same seed every time. all positive so nothing cancels out and relative
        // error actually means something
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(0.1f, 1.0f);
        std::vector<float> hA(count), hB(count), got(count), want(count);
        for (auto& v : hA) v = dist(rng);
        for (auto& v : hB) v = dist(rng);

        float *A, *B, *C;
        CHECK(cudaMalloc(&A, bytes));
        CHECK(cudaMalloc(&B, bytes));
        CHECK(cudaMalloc(&C, bytes));
        CHECK(cudaMemcpy(A, hA.data(), bytes, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(B, hB.data(), bytes, cudaMemcpyHostToDevice));

        if (!only) {
            kernels.back().launch(A, B, C, n);
            CHECK(cudaMemcpy(want.data(), C, bytes, cudaMemcpyDeviceToHost));
            if (!spot_check(hA, hB, want, n)) {
                fprintf(stderr, "cuBLAS doesn't match the cpu at n = %d, so there's nothing to compare to\n", n);
                return 1;
            }
        }

        for (const Kernel& k : kernels) {
            if (only && k.name != argv[2]) continue;
            if (!only && n > k.max_n) continue;
            found = true;

            // clear C so a kernel that does nothing can't pass on the last one's answer
            CHECK(cudaMemset(C, 0, bytes));
            if (!only) time_ms(k, A, B, C, n);  // warmup

            std::vector<float> times;
            for (int t = 0; t < trials; t++) times.push_back(time_ms(k, A, B, C, n));
            std::sort(times.begin(), times.end());
            float ms = times[times.size() / 2];
            double gflops = 2.0 * n * n * n / (ms * 1e6);

            if (only) {
                printf("%-16s %6d %10.3f %10.1f\n", k.name.c_str(), n, ms, gflops);
                continue;
            }

            CHECK(cudaMemcpy(got.data(), C, bytes, cudaMemcpyDeviceToHost));
            float err = max_rel_error(got, want);
            // plain float sums drift a little more as n grows
            bool ok = err < 1e-3f;
            all_ok = all_ok && ok;
            printf("%-16s %6d %10.3f %10.1f %10.1e%s\n", k.name.c_str(), n, ms, gflops, err, ok ? "" : "  WRONG");
            if (!ok) continue;

            char row[256];
            snprintf(row, sizeof(row),
                     "%s\n    {\"kernel\": \"%s\", \"label\": \"%s\", \"n\": %d, \"ms\": %.4f, "
                     "\"gflops\": %.2f, \"max_rel_error\": %.3e}",
                     rows.empty() ? "" : ",", k.name.c_str(), k.label.c_str(), n, ms, gflops, err);
            rows += row;
        }

        CHECK(cudaFree(A));
        CHECK(cudaFree(B));
        CHECK(cudaFree(C));
    }
    CHECK(cublasDestroy(blas));

    if (only) {
        if (!found) fprintf(stderr, "no kernel called %s\n", argv[2]);
        return found ? 0 : 1;
    }

    int driver = 0;
    CHECK(cudaDriverGetVersion(&driver));
    char date[16];
    std::time_t now = std::time(nullptr);
    std::strftime(date, sizeof(date), "%Y-%m-%d", std::gmtime(&now));

    FILE* f = fopen(out_path.c_str(), "w");
    if (!f) {
        fprintf(stderr, "couldn't write %s\n", out_path.c_str());
        return 1;
    }
    fprintf(f, "{\n  \"gpu\": \"%s\",\n  \"cuda\": \"%d.%d\",\n  \"date\": \"%s\",\n  \"trials\": %d,\n  \"runs\": [%s\n  ]\n}\n",
            gpu.name, driver / 1000, driver % 1000 / 10, date, trials, rows.c_str());
    fclose(f);
    printf("\nwrote %s\n", out_path.c_str());
    return all_ok ? 0 : 1;
}

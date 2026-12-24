#pragma once

// just enough fake cuda to run the kernels on a cpu, so github actions can check
// they give the right answer without a gpu. every cuda thread is a real thread and
// __syncthreads() is a barrier. blocks run one at a time, so a plain static works
// as shared memory. only checks correctness, timing here means nothing.

#include <barrier>
#include <thread>
#include <vector>

#define __global__
#define __shared__ static

struct dim3 {
    int x, y;
};

inline thread_local dim3 threadIdx, blockIdx, blockDim;
inline std::barrier<>* block_barrier = nullptr;

inline void __syncthreads() { block_barrier->arrive_and_wait(); }

template <typename Kernel>
void run(dim3 grid, dim3 block, Kernel kernel) {
    std::barrier<> barrier(block.x * block.y);
    block_barrier = &barrier;

    for (int by = 0; by < grid.y; by++) {
        for (int bx = 0; bx < grid.x; bx++) {
            std::vector<std::thread> threads;
            for (int t = 0; t < block.x * block.y; t++) {
                threads.emplace_back([=] {
                    threadIdx = {t % block.x, t / block.x};
                    blockIdx = {bx, by};
                    blockDim = block;
                    kernel();
                });
            }
            for (auto& th : threads) th.join();
        }
    }
}

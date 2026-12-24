#pragma once

// matmul kernels for C = A * B. all matrices are n x n floats, row-major.
// each version fixes the bottleneck of the one before it:
//
//   v0 naive      one thread per output element, threads laid out the wrong way
//   v1 coalesced  same math, but neighboring threads read neighboring memory
//   v2 tiled      blocks load tiles into shared memory and reuse them
//   v3 blocked    each thread does an R x R patch of C to reuse its registers

// v0: x walks down the rows of C. threads in a warp all have a different row i,
// so A[i][k] is n floats apart for each of them. that's 32 separate cache lines
// for one load, about as bad as global memory access gets.
__global__ void matmul_naive(const float* A, const float* B, float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= n) return;

    float sum = 0.0f;
    for (int k = 0; k < n; k++) {
        sum += A[i * n + k] * B[k * n + j];
    }
    C[i * n + j] = sum;
}

// v1: only change is x and y swapped. now a warp shares the same row i, so
// A[i][k] is one address for all 32 threads, and B[k][j] is 32 floats in a row
// (128 bytes). same math, way fewer memory transactions.
__global__ void matmul_coalesced(const float* A, const float* B, float* C, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;

    float sum = 0.0f;
    for (int k = 0; k < n; k++) {
        sum += A[i * n + k] * B[k * n + j];
    }
    C[i * n + j] = sum;
}

// v2: a T x T block computes a T x T tile of C. every element it needs from A is
// used by a whole row of threads and every element of B by a whole column, so
// load each tile once into shared memory and let everyone read it from there.
// global reads go from 2n^3 to 2n^3 / T. needs n to be a multiple of T.
template <int T>
__global__ void matmul_tiled(const float* A, const float* B, float* C, int n) {
    __shared__ float As[T][T];
    __shared__ float Bs[T][T];

    int x = threadIdx.x;
    int y = threadIdx.y;
    int i = blockIdx.y * T + y;
    int j = blockIdx.x * T + x;

    float sum = 0.0f;
    for (int tile = 0; tile < n / T; tile++) {
        // each thread loads one element of each tile
        As[y][x] = A[i * n + tile * T + x];
        Bs[y][x] = B[(tile * T + y) * n + j];
        __syncthreads();  // wait until the whole tile is loaded

        for (int k = 0; k < T; k++) {
            sum += As[y][k] * Bs[k][x];
        }
        __syncthreads();  // don't overwrite the tile while someone's still using it
    }
    C[i * n + j] = sum;
}

// v3: in v2 every multiply-add needs 2 shared memory loads. here each thread
// computes an R x R patch of C, so 2R loads feed R*R multiply-adds. with R = 2
// that's half the loads per flop, with R = 4 a quarter. the catch is fewer
// threads per tile, so there's less parallelism to hide latency.
//
// shared memory layout matters too. it has 32 banks and two threads hitting the
// same bank at different addresses have to take turns. storing the tile normally
// would make neighboring threads read R floats apart, so instead the tile is
// split into R pieces and each thread's neighbors are right next to it.
template <int T, int R>
__global__ void matmul_blocked(const float* A, const float* B, float* C, int n) {
    const int W = T / R;  // threads per side
    __shared__ float As[R][T][W];
    __shared__ float Bs[R][T][W];

    int x = threadIdx.x;
    int y = threadIdx.y;
    int i = blockIdx.y * T + y * R;
    int j = blockIdx.x * T + x * R;

    float sum[R][R];
    #pragma unroll
    for (int r = 0; r < R; r++) {
        #pragma unroll
        for (int c = 0; c < R; c++) sum[r][c] = 0.0f;
    }

    for (int tile = 0; tile < n / T; tile++) {
        int base = tile * T;

        // each thread loads an R x R patch of each tile
        #pragma unroll
        for (int r = 0; r < R; r++) {
            #pragma unroll
            for (int c = 0; c < R; c++) {
                As[r][x * R + c][y] = A[(i + r) * n + base + x * R + c];
                Bs[c][y * R + r][x] = B[(base + y * R + r) * n + j + c];
            }
        }
        __syncthreads();

        for (int k = 0; k < T; k++) {
            float a[R], b[R];
            #pragma unroll
            for (int r = 0; r < R; r++) {
                a[r] = As[r][k][y];
                b[r] = Bs[r][k][x];
            }
            #pragma unroll
            for (int r = 0; r < R; r++) {
                #pragma unroll
                for (int c = 0; c < R; c++) sum[r][c] += a[r] * b[c];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < R; r++) {
        #pragma unroll
        for (int c = 0; c < R; c++) C[(i + r) * n + j + c] = sum[r][c];
    }
}

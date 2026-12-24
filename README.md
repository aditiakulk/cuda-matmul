# cuda-matmul

The same matrix multiply written a few ways in CUDA, where each version fixes
the bottleneck of the one before it. Benchmarked on an NVIDIA T4 and checked
against cuBLAS.

**[Demo](https://aditiakulk.github.io/cuda-matmul/)** (shows what each kernel
reads, plus the benchmark results) ·
**[Run it on a free GPU](https://colab.research.google.com/github/aditiakulk/cuda-matmul/blob/main/matmul.ipynb)**

## why

Matrix multiply is simple math, so almost all of the speed comes from how you
use memory. Same reason I liked the cache line stuff in my
[KV store](https://github.com/aditiakulk/KVStore-), just on a GPU.

Set up the Colab GPU in July 2026, wrote the kernels and benchmark in December 2026.

## the versions

| version | what changed | global reads | shared reads per multiply-add |
|---|---|---|---|
| naive | one thread per output element, neighbors on different rows | 2n³ | 0 |
| coalesced | swapped x and y so neighboring threads read neighboring memory | 2n³ | 0 |
| tiled | loads 32x32 tiles into shared memory and reuses them | 2n³ / 32 | 2 |
| tiled + registers | each thread computes a 2x2 or 4x4 patch of C (64x64 tiles) | 2n³ / 64 | 1 or 0.5 |

Naive and coalesced read the exact same number of values. The difference is how
many separate trips to memory that takes.

The 4x4 version does the fewest loads, but it also has 4x fewer threads per
block than 2x2, so there's less other work to do while waiting. It
still won at every size.

## results

n = 2048 on a T4, median of 7 runs:

| version | GFLOPS | vs naive |
|---|---|---|
| naive | 121 | 1x |
| coalesced | 455 | 3.8x |
| tiled | 935 | 7.8x |
| tiled + 2x2 registers | 1,158 | 9.6x |
| tiled + 4x4 registers | 1,954 | 16.2x |
| cuBLAS | 6,938 | 57.5x |

Just swapping x and y (coalesced) was 3.8x, and it doesn't change the math at all.

The best one gets 28% of cuBLAS here. At n = 4096 it's 41%, but that's mostly
because cuBLAS slowed down (6,938 to 4,509 GFLOPS) while mine stayed about the
same, so 28% is the more honest number. All the sizes are in `docs/results.json`.

## running it

Easiest is the Colab link above. With your own NVIDIA GPU:

```
make bench
./bench docs/results.json
```

No GPU? This runs the actual kernels on the CPU with a tiny fake CUDA header and
checks them against a plain triple loop:

```
make test
```

## how it's measured

- timed with CUDA events on the GPU, so no launch or copy overhead
- 1 warmup, then the median of 7 runs
- GFLOPS = 2n³ / time
- every result is compared to cuBLAS, and a kernel that's wrong doesn't get a number
- cuBLAS itself gets spot checked against a plain double precision sum on the cpu

## limits

- square matrices only, and the tiled versions need n to be a multiple of 64
- single precision only

## layout

```
src/kernels.h        the kernels
src/bench.cu         timing + checking
tests/               cpu tests, these run in github actions
matmul.ipynb         colab notebook
docs/                demo page
notes/               original colab setup notebook from july
```

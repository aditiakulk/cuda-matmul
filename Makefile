NVCC ?= nvcc

bench: src/bench.cu src/kernels.h
	$(NVCC) -O3 -std=c++17 src/bench.cu -o bench -lcublas

# runs on the cpu, no gpu or nvcc needed
test: tests/test_kernels.cpp tests/fake_cuda.h src/kernels.h
	$(CXX) -O2 -std=c++20 -pthread -Wno-unknown-pragmas tests/test_kernels.cpp -o test_kernels
	./test_kernels

clean:
	rm -f bench test_kernels

.PHONY: test clean

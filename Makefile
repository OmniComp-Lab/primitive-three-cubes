CXX      := clang++
CXXFLAGS := -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror
NVCC     := nvcc
GPU_ARCH ?= sm_86

TARGETS  := three_cubes_cpu singular_series
ifeq ($(shell uname -s),Darwin)
TARGETS  += three_cubes_metal
endif

all: $(TARGETS)

cuda: three_cubes_cuda

three_cubes_cuda: src/cuda_sieve.cu src/u256_math.hpp src/cubic_modular.hpp src/bp_qrs_sieve.hpp src/divisor_tree.hpp
	$(NVCC) -O3 -std=c++17 -arch=$(GPU_ARCH) -Xcompiler "-O3 -march=native -pthread" src/cuda_sieve.cu -o $@

three_cubes_cpu: src/main.cpp src/u256_math.hpp src/cubic_modular.hpp src/bp_qrs_sieve.hpp src/divisor_tree.hpp
	$(CXX) $(CXXFLAGS) src/main.cpp -o $@

singular_series: src/singular_series.cpp src/cubic_modular.hpp
	$(CXX) $(CXXFLAGS) src/singular_series.cpp -o $@

three_cubes_metal: src/metal_sieve.mm src/u256_math.hpp src/cubic_modular.hpp src/bp_qrs_sieve.hpp src/divisor_tree.hpp
	$(CXX) $(CXXFLAGS) -ObjC++ src/metal_sieve.mm -framework Foundation -framework Metal -o $@

test: $(TARGETS)
	./three_cubes_cpu --test
	./singular_series
ifeq ($(shell uname -s),Darwin)
	./three_cubes_metal --test
endif

clean:
	rm -rf three_cubes_cpu singular_series three_cubes_metal three_cubes_cuda scripts/__pycache__

.PHONY: all cuda test clean

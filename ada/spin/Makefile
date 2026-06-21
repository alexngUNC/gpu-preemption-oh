.PHONY: all clean

FLAGS = -gencode arch=compute_89,code=sm_89 -res-usage -lineinfo -O0
NVCC = /sabrenet-1tb/usr/local/cuda-12.6/bin/nvcc
PTXAS = /sabrenet-1tb/usr/local/cuda-12.6/bin/ptxas

all: spin

spin: spin.cu testbench.h
	$(NVCC) $(FLAGS) spin.cu -o bin/spin

loop: loop.ptx
	$(NVCC) -O0 -arch=sm_89 -Xptxas -v -cubin loop.ptx -o loop.cubin

clean:
	rm -rf bin/*

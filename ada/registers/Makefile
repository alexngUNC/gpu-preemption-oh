.PHONY: all clean
FLAGS = -gencode arch=compute_89,code=sm_89 -res-usage -lineinfo
#FLAGS = -arch=native -res-usage -lineinfo -maxrregcount 255
NVCC = /sabrenet-1tb/usr/local/cuda-12.6/bin/nvcc

all: reg

reg: reg.cu testbench.h
	$(NVCC) $(FLAGS) reg.cu -o bin/reg

regBreak: regBreak.cu testbench.h
	$(NVCC) $(FLAGS) regBreak.cu -o bin/regBreak

regOld: regOld.cu testbench.h
	$(NVCC) $(FLAGS) regOld.cu -o bin/regOld

clean:
	rm -f bin/*

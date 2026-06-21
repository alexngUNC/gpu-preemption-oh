#include "testbench.h"
#include <stdio.h>

__global__ void spin(int *a, int *b) {
	while (1) {}
}

int main() {
	spin<<<142, 1024>>>(a, b);
	SAFE(cudaDeviceSynchronize());
	return 0;
}

#include <stdio.h>

#include "task_host_utilities.cu"
#include "testbench.h"

#define BLOCKS_PER_SM 3
#define LENGTH 232
#define TB_SIZE 512
#define MIN_PREEMPT_TICKS 20*1000 // 20 us

#define DEBUG 1


__global__ void regFiller(int *data, bool print, int num_preemptions) {
	int sdata[LENGTH];
	int preempt_count = 0;
#ifndef DEBUG
	while (preempt_count < num_preemptions) {
#endif
		for (int i=0; i<LENGTH; i++) {
			sdata[i] = data[i];
		}
		for (int i=0; i<LENGTH; i++) {
			if (print) printf("sdata[%d] = %d\n", i, sdata[i]);
		}
#ifndef DEBUG
		// spin until preempted
		uint64_t last_time = GlobalTimer64();
		while (1) {
			uint64_t now = GlobalTimer64();
			if (now > last_time + MIN_PREEMPT_TICKS) {
				preempt_count += 1;
				break;
			}
			last_time = now;
		}
	}
#endif
}

static const char* usage_msg = "\
Usage: %s NUM_PREEMPTIONS\n\
Saturate registers -> spin until preempted -> repeat.\n\
  NUM_PREEMPTIONS GPU kernel repeats until this many preemptions have occurred.\n";

int main(int argc, char **argv) {
	// parse args
	if (argc != 2) {
		fprintf(stderr, usage_msg, argv[0]);
		return 1;
	}
	int num_preemptions = atoi(argv[1]);
	if (!num_preemptions) {
		fprintf(stderr, usage_msg, argv[0]);
		return 1;
	}

	// check which GPU is being used
	cudaDeviceProp deviceProp;
	SAFE(cudaGetDeviceProperties(&deviceProp, 0));
	printf("----- Device: %s -----\n", deviceProp.name);
	int sm_count = deviceProp.multiProcessorCount;
	printf(" SM Count: %d\n", sm_count);

	// allocate unused data
	int *data;
	//SAFE(cudaHostAlloc(&data, sizeof(float), cudaHostAllocMapped));
	SAFE(cudaMalloc(&data, LENGTH*sizeof(float)));
	SAFE(cudaMemset(data, 0, LENGTH*sizeof(float)));

	// set persistent L2 size to 0
	SAFE(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));

	// verify persistent portion
	size_t persistingL2CacheSize;
	SAFE(cudaDeviceGetLimit(&persistingL2CacheSize, cudaLimitPersistingL2CacheSize));
	printf(" New persisting L2 cache size: %zu bytes\n", persistingL2CacheSize);
	printf("--------------------------------------------------\n");

	// print launch parameters
	int blocks = sm_count * BLOCKS_PER_SM;
	int threads = TB_SIZE;
	printf("Launching %d blocks with %d threads\n", blocks, threads);

	// Create CUDA events for timing
	cudaEvent_t start, stop;
	cudaEventCreate(&start);
	cudaEventCreate(&stop);

	// launch kernel
	printf("Warmup kernel...");
	fgetc(stdin);
	regFiller<<<1, 1>>>(data, false, 0);
	SAFE(cudaDeviceSynchronize());
	printf("finished!\n");

	// wait for keyboard input to start
	printf("Press any key to continue.\n");
	fgetc(stdin);
	printf("Launching benchmark kernel...");
	// Record the start event
	cudaEventRecord(start);
	// launch kernel
	regFiller<<<blocks, threads>>>(data, false, num_preemptions);
	printf("launched!\n");
	printf("Kernel executing...");
	SAFE(cudaDeviceSynchronize());

	// Record the stop event
	cudaEventRecord(stop);
	SAFE(cudaDeviceSynchronize());
	printf("finished!\n");

	// Calculate the elapsed time
	float milliseconds = 0;
	cudaEventElapsedTime(&milliseconds, start, stop);

	// Output the elapsed time
	printf("----- Elapsed time: %f ms -----\n", milliseconds);
	return 0;
}

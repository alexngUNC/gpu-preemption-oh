#include <stdio.h>

#include "task_host_utilities.cu"
#include "testbench.h"

#define BLOCKS_PER_SM 3
#define LENGTH 55
#define TB_SIZE 512
#define MIN_PREEMPT_TICKS 20*1000 // 20 us

#define DEBUG 1


__global__ void regFiller(int *data, bool print, int num_preemptions, int *result) {
	int sdata[LENGTH];
	int preempt_count = 0;
	int temp = 0;
	int idx = threadIdx.x + blockDim.x * blockIdx.x;
#ifndef DEBUG
	while (preempt_count < num_preemptions) {
#endif
		for (int i=0; i<LENGTH; i++) {
			sdata[i] = data[i];
			temp += sdata[i];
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
	while (1) {}
	result[idx] = temp;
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
	int *h_data = (int *) malloc(LENGTH * sizeof(int));
	if (h_data == NULL) {
		printf("Could not allocate host data\n");
		return 1;
	}
	for (int i=0; i<LENGTH; i++)
		h_data[i] = 1;
	int *data;
	//SAFE(cudaHostAlloc(&data, sizeof(float), cudaHostAllocMapped));
	SAFE(cudaMalloc(&data, LENGTH*sizeof(int)));
	SAFE(cudaMemcpy(data, h_data, LENGTH*sizeof(int), cudaMemcpyHostToDevice));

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

	// accumulation array for ensuring array is used
	int *result;
	int total_threads = blocks * threads;
	SAFE(cudaHostAlloc(&result, total_threads*sizeof(int), cudaHostAllocMapped));
	for (int i=0; i<total_threads; i++)
		result[i] = 0;

	// Create CUDA events for timing
	cudaEvent_t start, stop;
	cudaEventCreate(&start);
	cudaEventCreate(&stop);

	// launch kernel
	//printf("Warmup kernel...");
	//fgetc(stdin);
	//regFiller<<<1, 1>>>(data, false, 0, result);
	//SAFE(cudaDeviceSynchronize());
	//printf("finished!\n");

	// wait for keyboard input to start
	printf("Press any key to continue.\n");
	fgetc(stdin);
	printf("Launching benchmark kernel...");
	// Record the start event
	cudaEventRecord(start);
	// launch kernel
	regFiller<<<blocks, threads>>>(data, false, num_preemptions, result);
	// Check for kernel launch error
	SAFE(cudaGetLastError());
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
	printf("First ten: ");
	for (int i=0; i<10; i++) {
		printf("%d\t", result[i]);
	}
	printf("\nLast ten: ");
	for (int i=total_threads-1; i>total_threads-10; i--) {
		printf("%d\t", result[i]);
	}
	printf("\n");
	return 0;
}

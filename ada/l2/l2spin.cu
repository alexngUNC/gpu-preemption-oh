#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>

#include "testbench.h"
#include "/playpen/jbakita/gpu_subdiv/libsmctrl/libsmctrl.h"

#define BLOCKS_PER_SM 1
#define L1_SIZE 131072
#define STRIDE 32
#define TB_SIZE 512
#define TOTAL_BLOCKS 71
#define TOTAL_BUFFER_LENGTH 8388608

#define MIN_PREEMPT_TICKS 20*1000 // 20us

//#define DEBUG 1

//#include "task_host_utilities.cu"
// from ^
static __device__ inline uint64_t GlobalTimer64(void) {
  uint32_t lo_bits, hi_bits, hi_bits_2;
  uint64_t ret;
  // The clock can roll over while we read the lo_bits in two cases:
  // 1. We read the hi_bits right as they changed, and lo_bits should be 0.
  // 2. We were preempted between reading hi_bits and hi_bits_2. In this case
  //    we need to re-read lo_bits, as they could be anything. Note that we
  //    assume that we'll never be suspended in an instruction-level preemption
  //    for more than ~4.29 seconds (which is how long it would take for the
  //    high bits to roll over again)---this allows us to just reread lo_bits.
  //    We also assume that this function will be preempted at at most one
  //    point during each invocation (the default timeslice length is 1-2 ms,
  //    so this assumption should always hold with the default scheduler).
  asm volatile("mov.u32 %0, %%globaltimer_hi;" : "=r"(hi_bits));
  asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(lo_bits));
  asm volatile("mov.u32 %0, %%globaltimer_hi;" : "=r"(hi_bits_2));
  if (hi_bits != hi_bits_2)
    asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(lo_bits));
  // SASS on older architectures (such as sm_52) is natively 32-bit, so the
  // following three lines get optimized out.
  ret = hi_bits_2;
  ret <<= 32;
  ret |= lo_bits;
  return ret;
}


__global__ void vecInc(int *a, size_t total_buffer_length, int num_preemptions) {
	size_t portion_each_thread_covers = total_buffer_length / blockDim.x;
	size_t start_index = portion_each_thread_covers * threadIdx.x;
	int tid = threadIdx.x + blockIdx.x * blockDim.x;
	size_t end_index = start_index + portion_each_thread_covers;
	int preempt_count = 0;
#ifndef DEBUG
	while (preempt_count < num_preemptions) {
#endif
		// dont saturate cache
		//for (size_t i = start_index; i < end_index; i += STRIDE) {
		//	a[i] += i;
		//}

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
Saturate L1 caches -> spin until preempted -> repeat.\n\
  NUM_PREEMPTIONS GPU kernel repeats until this many preemptions have occurred.\n";

int main(int argc, char **argv) {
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

	// calculate total threads being launched
	int total_threads = TB_SIZE * BLOCKS_PER_SM * sm_count;

	// check L2 cache size
	int l2Size = deviceProp.l2CacheSize;
	printf(" L2 cache size: %d bytes\n", l2Size);
	int cache_total = l2Size + L1_SIZE * sm_count;
	printf(" Total amount of memory stored in L1 and L2 caches: %d bytes\n", cache_total);

	// check persistent L2 portion
	size_t persistingL2CacheSize;
	SAFE(cudaDeviceGetLimit(&persistingL2CacheSize, cudaLimitPersistingL2CacheSize));
	printf(" Previous persisting L2 cache size: %zu bytes\n", persistingL2CacheSize);

	// set persistent L2 size to 0
	SAFE(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));

	// verify persistent portion
	SAFE(cudaDeviceGetLimit(&persistingL2CacheSize, cudaLimitPersistingL2CacheSize));
	printf(" New persisting L2 cache size: %zu bytes\n", persistingL2CacheSize);

	// Set shared carveout to 0
	printf(" Setting shared memory carveout to 0\n");
	SAFE(cudaFuncSetAttribute(vecInc, cudaFuncAttributePreferredSharedMemoryCarveout, 0));

	// array size
	size_t n = TOTAL_BUFFER_LENGTH;
	int bytes = n * sizeof(int);
	float l1_ratio = ((float)(bytes)) / ((float)(L1_SIZE));
	float l2_ratio = ((float)(bytes)) / ((float)(l2Size));
	float cache_total_ratio = ((float)(bytes)) / ((float)(cache_total));
	int blocks = TOTAL_BLOCKS;
	int threads = TB_SIZE;
	printf("----- Allocating int array of length %zu -----\n", n);
	printf(" Array is %d bytes\n", bytes);
	printf(" Launching %d blocks with %d threads in each\n", blocks, threads);
	printf(" Launching %d total threads\n", total_threads);
	printf(" Array is %f times the total amount of memory stored in the L1 cache\n", l1_ratio);
	printf(" Array is %f times the total amount of memory stored in the L2 cache\n", l2_ratio);
	printf(" Array is %f times the total amount of memory stored in the L1 and L2 caches\n", cache_total_ratio);

	// host memory
	int *h_a;
	printf(" Allocating %d bytes on GPU\n", bytes);
	h_a = (int *) malloc(bytes);
	if (h_a == NULL) {
		fprintf(stderr, "Could not allocate host memory\n");
		return 1;
	}
	if (bytes < cache_total) {
		//printf("Not allocating enough memory to saturate all caches. Exiting...\n");
		//free(h_a);
		//return 1;
		printf("Warning: not allocating enough memory to saturate L2 & all L1 caches\n");
	}
	// seed the random number generator
	srand(time(NULL));
	for (int i=0; i<n; i++) {
		h_a[i] = rand();
	}
	// device memory
	int *d_a;
	SAFE(cudaMalloc(&d_a, bytes));
	SAFE(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));

	// create a cuda stream so we can use TPC partitioning
	cudaStream_t stream;
	SAFE(cudaStreamCreate(&stream));
	// set the TPC stream mask
	libsmctrl_set_stream_mask_ext(stream, ~0xfffffffffull);

	// Create CUDA events for timing
	cudaEvent_t start, stop;
	SAFE(cudaEventCreate(&start));
	SAFE(cudaEventCreate(&stop));

	// Kernel launch config
	int maxBlocksPerSm = 0;
	int numThreads = TB_SIZE;
	SAFE(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxBlocksPerSm, vecInc, numThreads, 0));
	printf("Max blocks per SM: %d\n", maxBlocksPerSm);
	if (sm_count * BLOCKS_PER_SM > maxBlocksPerSm * sm_count) {
		fprintf(stderr, "Attempting to launch more blocks than can be resident on the SMs. Terminating.\n");
		return 1;
	}

	// wait for keyboard input to start
	printf("Press any key to continue.\n");
	fgetc(stdin);
	printf("Launching kernel...\n");
	// Record the start event
	SAFE(cudaEventRecord(start));
	// launch kernel
	//vecInc<<<sm_count * BLOCKS_PER_SM, TB_SIZE>>>(d_a, n, num_preemptions);
	vecInc<<<blocks, threads, 0, stream>>>(d_a, n, num_preemptions);
	printf("Kernel launched!\n");
	SAFE(cudaStreamSynchronize(stream));
	// Record the stop event
	SAFE(cudaEventRecord(stop));
	
	// Wait for the stop event to complete
	SAFE(cudaEventSynchronize(stop));
	
	// Calculate the elapsed time
	float milliseconds = 0;
	SAFE(cudaEventElapsedTime(&milliseconds, start, stop));
	
	// Cleanup
	SAFE(cudaEventDestroy(start));
	SAFE(cudaEventDestroy(stop));
	
	// Output the elapsed time
	printf("----- Elapsed time: %f ms -----\n", milliseconds);

	// print result
	printf("First ten: ");
	for (int i=0; i<10; i++) {
		printf("%d\t", h_a[i]);
	}
	printf("\nLast ten: ");
	for (int i=n-1; i>n-10; i--) {
		printf("%d\t", h_a[i]);
	}
	printf("\n");

	// free memory
	SAFE(cudaFree(d_a));
	return 0;
}

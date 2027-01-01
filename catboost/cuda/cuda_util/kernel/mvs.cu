#include "mvs.cuh"
#include "kernel_helpers.cuh"
#include "random_gen.cuh"
#include "reduce.cuh"

#include <library/cpp/cuda/wrappers/arch.h>

#include <cub/cub.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>


namespace NKernel {

__forceinline__ __device__ float GetSingleProbability(
    float derivativeAbsoluteValue,
    float threshold
) {
    return (derivativeAbsoluteValue > threshold) ? 1.0f : __fdividef(derivativeAbsoluteValue, threshold);
}

template <int BLOCK_THREADS, int ITEMS_PER_THREAD>
__device__ __forceinline__ void GetThreshold(
    float takenFraction,
    float (&candidates)[ITEMS_PER_THREAD],
    float (&prefixSum)[ITEMS_PER_THREAD],
    ui32 size,
    float* threshold
) {
    const ui32 thisBlockSize = min(BLOCK_THREADS * ITEMS_PER_THREAD, size);
    const float sampleSize = thisBlockSize * takenFraction;
    __shared__ ui32 bestBorder[BLOCK_THREADS];
    bestBorder[threadIdx.x] = 0;
    __shared__ bool exit;
    if (ITEMS_PER_THREAD * threadIdx.x <= thisBlockSize - 1 &&
    ITEMS_PER_THREAD * (threadIdx.x + 1) > thisBlockSize - 1) {
        const ui32 localId = thisBlockSize - 1 - threadIdx.x * ITEMS_PER_THREAD;
        #pragma unroll
        for (int idx = 0; idx < ITEMS_PER_THREAD; ++idx) {
            if (idx == localId) {
                if (candidates[idx] <= prefixSum[idx] / sampleSize) {
                    *threshold = prefixSum[idx] / sampleSize;
                    exit = true;
                } else {
                    exit = false;
                }
            }
        }
    }
    __syncthreads();
    if (exit) {
        return;
    }

    #pragma unroll
    for (int k = 0; k < ITEMS_PER_THREAD; k++) {
        // Here cub::BlockRadixsort and cub::BlockScan numeration is used
        const ui32 i = k + ITEMS_PER_THREAD * threadIdx.x;

        if (i < thisBlockSize) {
            const float takenSize = prefixSum[k] / candidates[k] + thisBlockSize - i - 1;
            if (takenSize >= sampleSize) { // takenSize is non-growing function
                bestBorder[threadIdx.x] = i;
            }
        }
    }
    __syncthreads();

    #pragma  unroll
    for (int s = BLOCK_THREADS >> 1; s >= 32; s >>= 1) {
        if (threadIdx.x < s)
        {
            bestBorder[threadIdx.x] = max(bestBorder[threadIdx.x], bestBorder[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x < 32) {
        __syncwarp();
        #pragma unroll
        for (int s = 32 >> 1; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                bestBorder[threadIdx.x] = max(bestBorder[threadIdx.x], bestBorder[threadIdx.x + s]);
            }
            __syncwarp();
        }
    }
    __syncthreads();

    if (
        ITEMS_PER_THREAD * threadIdx.x <= bestBorder[0] &&
        ITEMS_PER_THREAD * (threadIdx.x + 1) > bestBorder[0]
    ) {
        // Choose the last admissible border, including ties between equal candidates.
        const int localId = bestBorder[0] - threadIdx.x * ITEMS_PER_THREAD;
        const float denom = sampleSize - (thisBlockSize - bestBorder[0] - 1);
        *threshold = prefixSum[localId] / denom;
    }
}


template <int ITEMS_PER_THREAD, int BLOCK_THREADS>
__device__ __forceinline__ void CalculateThreshold(
    float takenFraction,
    const float* candidates,
    ui32 size,
    float* threshold
) {
    const int TILE_SIZE = BLOCK_THREADS * ITEMS_PER_THREAD;

    using BlockRadixSort = cub::BlockRadixSort<float, BLOCK_THREADS, ITEMS_PER_THREAD>;
    using BlockScan =      cub::BlockScan<float, BLOCK_THREADS>;

    __shared__ union {
        typename BlockRadixSort::TempStorage Sort;
        typename BlockScan::TempStorage      Scan;
    } tempStorage;

    // Our current block's offset
    int blockOffset = blockIdx.x * TILE_SIZE;

    // Per-thread tile items
    float items[ITEMS_PER_THREAD];
    float scanItems[ITEMS_PER_THREAD];

    // Load items into a blocked arrangement

    int idx = blockOffset + threadIdx.x;
    const float inf = std::numeric_limits<float>::max();
    #pragma unroll
    for (int k = 0; k < ITEMS_PER_THREAD; k++) {
        if (idx < size) {
            items[k] = StreamLoad(candidates + idx);
        } else {
            items[k] = inf;
        }
        idx += BLOCK_THREADS;
    }
    __syncthreads();

    BlockRadixSort(tempStorage.Sort).Sort(items, 8);
    __syncthreads();

    BlockScan(tempStorage.Scan).InclusiveSum(items, scanItems);
    __syncthreads();

    GetThreshold<BLOCK_THREADS, ITEMS_PER_THREAD>(
        takenFraction,
        items,
        scanItems,
        size - blockOffset,
        threshold
    );
}

template <int ITEMS_PER_THREAD, int BLOCK_THREADS>
__launch_bounds__(BLOCK_THREADS, 1)
__global__ void CalculateThresholdImpl(
    float takenFraction,
    float* candidates,
    ui32 size,
    float* threshold
) {
    CalculateThreshold<ITEMS_PER_THREAD, BLOCK_THREADS>(
        takenFraction, candidates, size, threshold + blockIdx.x
    );
}

template <int ITEMS_PER_THREAD, int BLOCK_THREADS>
__global__ void MvsBootstrapRadixSortImpl(
    float takenFraction,
    float lambda,
    float* weights,
    const float* ders,
    ui32 size,
    const ui64* seeds,
    ui32 seedSize
) {
    const int blockOffset = blockIdx.x * BLOCK_THREADS * ITEMS_PER_THREAD;

    using BlockRadixSort = cub::BlockRadixSort<float, BLOCK_THREADS, ITEMS_PER_THREAD>;
    using BlockScan =      cub::BlockScan<float, BLOCK_THREADS>;

    __shared__ union {
        typename BlockRadixSort::TempStorage Sort;
        typename BlockScan::TempStorage      Scan;
    } tempStorage;

    // Per-thread tile items
    float weightsPerThread[ITEMS_PER_THREAD];
    float items[ITEMS_PER_THREAD];
    float scanItems[ITEMS_PER_THREAD];

    const float inf = sqrtf(std::numeric_limits<float>::max()) - 2 * lambda;
    cub::CacheModifiedInputIterator<cub::LOAD_CS, float> inputIterator(ders + blockOffset);
    cub::LoadDirectWarpStriped(
        threadIdx.x,
        inputIterator,
        weightsPerThread,
        size - blockOffset,
        inf
    );

    #pragma unroll
    for (int k = 0; k < ITEMS_PER_THREAD; k++) {
        weightsPerThread[k] = sqrtf(
            fmaf(weightsPerThread[k], weightsPerThread[k], lambda)
        );
        items[k] = weightsPerThread[k];
    }
    __syncthreads();

    BlockRadixSort(tempStorage.Sort).Sort(items, 8);
    __syncthreads();

    BlockScan(tempStorage.Scan).InclusiveSum(items, scanItems);
    __syncthreads();

    __shared__ float threshold;
    GetThreshold<BLOCK_THREADS, ITEMS_PER_THREAD>(
        takenFraction,
        items,
        scanItems,
        size - blockOffset,
        &threshold
    );
    __syncthreads();

    // Set Mvs weights
    ui32 i = blockIdx.x * blockDim.x + threadIdx.x;
    ui64 s = __ldg(seeds + i % seedSize) + blockIdx.x;
    const float eps = std::numeric_limits<float>::epsilon();

    #pragma unroll
    for (int k = 0; k < ITEMS_PER_THREAD; k++) {
        const float probability = GetSingleProbability(weightsPerThread[k], threshold);
        weightsPerThread[k] = (probability > eps && NextUniformF(&s) < probability)
            ? __fdividef(1.0f, probability)
            : 0.0f;
    }

    cub::CacheModifiedOutputIterator<cub::STORE_CS, float> outputIterator(weights + blockOffset);
    cub::StoreDirectWarpStriped(
        threadIdx.x,
        outputIterator,
        weightsPerThread,
        size - blockOffset
    );
}

// More than one block can read a given seed. Update each seed once, after
// all blocks have finished reading the previous state on this stream.
template <int ITEMS_PER_THREAD>
__global__ void AdvanceMvsSeeds(ui64* seeds, ui32 count) {
    const ui32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        ui64 seed = seeds[i];
        seeds[i] = AdvanceSeed(&seed, ITEMS_PER_THREAD);
    }
}

void MvsBootstrapRadixSort(
    const float takenFraction,
    const float lambda,
    float* weights,
    const float* ders,
    ui32 size,
    ui64* seeds,
    ui32 seedSize,
    TCudaStream stream
) {
    const ui32 blockThreads = 512;
    const ui32 SCAN_ITEMS_PER_THREAD = 8192 / blockThreads;
    const ui32 numBlocks = CeilDivide(size, blockThreads * SCAN_ITEMS_PER_THREAD);

    {
        MvsBootstrapRadixSortImpl<SCAN_ITEMS_PER_THREAD, blockThreads> <<< numBlocks, blockThreads, 0, stream >>> (
            takenFraction, lambda, weights, ders, size, seeds, seedSize
        );
    }
    const ui32 usedSeedCount = min(seedSize, numBlocks * blockThreads);
    AdvanceMvsSeeds<SCAN_ITEMS_PER_THREAD><<<CeilDivide(usedSeedCount, blockThreads), blockThreads, 0, stream>>>(
        seeds, usedSeedCount
    );
}

void CalculateMvsThreshold(
    const float takenFraction,
    float* candidates,
    ui32 size,
    float* threshold,
    TCudaStream stream
) {
    const ui32 blockThreads = 512;
    const ui32 SCAN_ITEMS_PER_THREAD = 8192 / blockThreads;
    const ui32 numBlocks = CeilDivide(size, blockThreads * SCAN_ITEMS_PER_THREAD);
    {
        CalculateThresholdImpl<SCAN_ITEMS_PER_THREAD, blockThreads> <<< numBlocks, blockThreads, 0, stream >>> (
            takenFraction, candidates, size, threshold
        );
    }
}

}

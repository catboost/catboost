#include <catboost/cuda/methods/kernel/exact_estimation.cuh>
#include <catboost/cuda/cuda_util/kernel/kernel_helpers.cuh>
#include <library/cpp/cuda/wrappers/kernel_helpers.cuh>

namespace NKernel {

    template <int BLOCK_SIZE>
    __global__ void ComputeWeightedQuantileWithBinarySearchImpl(const float* targets,
                                                                const float* weightsPrefixSum,
                                                                const float* needWeights,
                                                                const ui32* beginOffsets,
                                                                const ui32* endOffsets,
                                                                ui32 binCount,
                                                                float* point,
                                                                float alpha) {
        // one thread per leaf
        const ui32 i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
        if (i >= binCount) {
            return;
        }

        const ui32 begin = beginOffsets[i];
        const ui32 end = endOffsets[i];
        if (begin >= end) {
            point[i] = 0;
            return;
        }

        // the first object of the leaf whose weight prefix reaches the quantile, objects sorted by target
        ui32 left = begin;
        ui32 right = end - 1;
        while (left < right) {
            const ui32 middle = left + (right - left) / 2;

            if (weightsPrefixSum[middle] < needWeights[i]) {
                left = middle + 1;
            } else {
                right = middle;
            }
        }

        point[i] = targets[left];
    }

    template <int BLOCK_SIZE>
    __global__ void ComputeNeedWeightsImpl(const float* targets,
                                           const float* weights,
                                           const ui32* beginOffsets,
                                           const ui32* endOffsets,
                                           float* needWeights,
                                           float alpha,
                                           ui32 elementsPerThreads) {
        const ui32 begin = beginOffsets[blockIdx.x] + threadIdx.x;
        const ui32 end = endOffsets[blockIdx.x];

        __shared__ float localBuffer[BLOCK_SIZE];

        // every thread of the block reaches the reduction: it reads the values of the whole warp
        float totalSum = 0;
        for (ui32 idx = begin; idx < end; idx += BLOCK_SIZE) {
            totalSum += weights[idx];
        }

        localBuffer[threadIdx.x] = totalSum;
        __syncthreads();

        float blocksSum = FastInBlockReduce<float>(threadIdx.x, localBuffer, BLOCK_SIZE);
        if (threadIdx.x == 0) {
            needWeights[blockIdx.x] = blocksSum * alpha;
        }
    }

    __global__ void ComputeWeightsWithTargetsImpl(const float* targets,
                                                  const float* weights,
                                                  float* weightsWithTargets,
                                                  ui32 objectsCount) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;

        if (i >= objectsCount) {
            return;
        }

        const float delta = max(1.0f, abs(targets[i]));;
        weightsWithTargets[i] = weights[i] / delta;
    }

    __global__ void MakeEndOfBinsFlagsImpl(const ui32* beginOffsets,
                                           const ui32* endOffsets,
                                           ui32* flags) {
        const ui32 begin = beginOffsets[blockIdx.x];
        const ui32 end = endOffsets[blockIdx.x];

        if (begin == end) {
            return;
        }

        flags[begin] = 1;
    }

    void ComputeNeedWeights(const float* targets,
                            const float* weights,
                            ui32 objectsCount,
                            ui32 binCount,
                            const ui32* beginOffsets,
                            const ui32* endOffsets,
                            float* needWeights,
                            float alpha,
                            TCudaStream stream) {
        const ui32 blockSize = 1024;
        const ui32 blocksNum = binCount;
        const ui32 elementsPerThreads = CeilDivide(objectsCount, blockSize * blocksNum);

        ComputeNeedWeightsImpl<blockSize> << < blocksNum, blockSize, 0, stream >> > (targets,
                                                                                     weights,
                                                                                     beginOffsets,
                                                                                     endOffsets,
                                                                                     needWeights,
                                                                                     alpha,
                                                                                     elementsPerThreads);
    }

    void ComputeWeightsWithTargets(const float* targets,
                                   const float* weights,
                                   float* weightsWithTargets,
                                   ui32 objectsCount,
                                   TCudaStream stream) {
        const ui32 blockSize = 512;
        const ui32 blocksNum = CeilDivide(objectsCount, blockSize);

        ComputeWeightsWithTargetsImpl << < blocksNum, blockSize, 0, stream >> > (targets,
                                                                                 weights,
                                                                                 weightsWithTargets,
                                                                                 objectsCount);
    }

    void ComputeWeightedQuantileWithBinarySearch(const float* targets,
                                                 const float* weightsPrefixSum,
                                                 const float* needWeights,
                                                 const ui32* beginOffsets,
                                                 const ui32* endOffsets,
                                                 ui32 binCount,
                                                 float* point,
                                                 float alpha,
                                                 TCudaStream stream) {
        const ui32 blockSize = 256;
        const ui32 blocksNum = CeilDivide(binCount, blockSize);

        ComputeWeightedQuantileWithBinarySearchImpl<blockSize> << < blocksNum, blockSize, 0, stream >> > (targets,
                                                                                                          weightsPrefixSum,
                                                                                                          needWeights,
                                                                                                          beginOffsets,
                                                                                                          endOffsets,
                                                                                                          binCount,
                                                                                                          point,
                                                                                                          alpha);
    }

    void MakeEndOfBinsFlags(const ui32* beginOffsets,
                            const ui32* endOffsets,
                            ui32 binCount,
                            ui32* flags,
                            TCudaStream stream) {
        const ui32 blockSize = 128;
        const ui32 blocksNum = binCount;

        MakeEndOfBinsFlagsImpl << < blocksNum, blockSize, 0, stream >> > (beginOffsets,
                                                                          endOffsets,
                                                                          flags);
    }
}

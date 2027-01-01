#pragma once

#include <catboost/cuda/cuda_lib/kernel/kernel.cuh>
#include <catboost/private/libs/options/enums.h>


namespace NKernel {

    void CrossEntropyTargetKernel(const float* targetClasses, const float* targetWeights, ui32 size,
                                  const float* predictions,
                                  float* functionValue, float* der, float* der2,
                                  float border, bool useBorder,
                                  TCudaStream stream);


    void MseTargetKernel(const float* relevs, const float* weights, ui32 size,
                         const float* predictions,
                         float* functionValue, float* der, float* der2,
                         TCudaStream stream);

    void MultiQuantileValueAndDer(const float* targets, const float* weights, ui32 size,
                                  const float* predictions, ui64 predictionStride, const ui32* indices,
                                  const float* alpha, ui32 quantiles, float* value, float* der, ui64 derStride,
                                  TCudaStream stream);

    void PointwiseTargetKernel(const float* relevs, const float* weights, ui32 size,
                               ELossFunction loss, float alpha,
                               const float* predictions,
                               float* functionValue, float* der, float* der2,
                               TCudaStream stream);
}

#pragma once

#include <catboost/cuda/cuda_lib/cuda_buffer_helpers/all_reduce.h>
#include <catboost/cuda/cuda_lib/cuda_profiler.h>
#include <catboost/cuda/cuda_util/reduce.h>
#include <catboost/cuda/cuda_util/partitions_reduce.h>
#include <catboost/cuda/cuda_util/segmented_scan.h>
#include <catboost/cuda/cuda_util/segmented_sort.h>
#include <catboost/cuda/methods/exact_estimation.h>
#include <catboost/cuda/targets/target_func.h>

namespace NCatboostCuda {
    void ReorderPairs(TStripeBuffer<ui32>* pairBins,
                      ui32 binCount,
                      TStripeBuffer<uint2>* pairs,
                      TStripeBuffer<float>* pairWeights);

    template <typename TMapping>
    TCudaBuffer<ui32, TMapping> ComputeBinOffsets(const TCudaBuffer<ui32, TMapping>& sortedBins, ui32 binCount) {
        TCudaBuffer<ui32, TMapping> offsets;
        auto offsetsMapping = sortedBins.GetMapping().RepeatOnAllDevices(binCount + 1);
        offsets.Reset(offsetsMapping);
        UpdatePartitionOffsets(sortedBins, offsets);

        return offsets;
    }

    void FilterZeroLeafBins(const TStripeBuffer<const ui32>& bins,
                            TStripeBuffer<uint2>* pairs,
                            TStripeBuffer<float>* pairWeights);

    TVector<double> ComputeBinStatisticsForParts(const TStripeBuffer<float>& stat,
                                                 const TStripeBuffer<ui32>& partOffsets,
                                                 ui32 partCount);

    template <typename TMapping>
    void ComputeByLeafOrder(const TCudaBuffer<const ui32, TMapping>& bins, ui32 binCount,
                            TCudaBuffer<ui32, TMapping>* binOffsets,
                            TCudaBuffer<ui32, TMapping>* indices) {
        auto orderedBins = TCudaBuffer<ui32, TMapping>::CopyMapping(bins);
        indices->Reset(bins.GetMapping());

        orderedBins.Copy(bins);
        MakeSequence(*indices);

        const ui32 depth = NCB::IntLog2(binCount);
        RadixSort(orderedBins, *indices, false, 0, depth);
        (*binOffsets) = ComputeBinOffsets(orderedBins, binCount);
    }

    void MakeSupportPairsMatrix(const TStripeBuffer<const ui32>& bins, ui32 binCount,
                                TStripeBuffer<uint2>* pairs,
                                TStripeBuffer<float>* pairWeights,
                                TStripeBuffer<ui32>* pairPartOffsets,
                                TVector<double>* partLeafWeights);

    void MakePointwiseComputeOrder(const TStripeBuffer<const ui32>& bins, ui32 binCount,
                                   const TStripeBuffer<const float>& weights,
                                   TStripeBuffer<ui32>* orderByPart,
                                   TStripeBuffer<ui32>* partOffsets,
                                   TVector<double>* pointLeafWeights);

    struct TQuantileLeafOrder {
        TSingleBuffer<ui32> Indices;
        TSingleBuffer<ui32> Offsets;
        TSingleBuffer<ui32> EndOfBinsFlags;
    };

    template <typename TMapping>
    TQuantileLeafOrder PrepareQuantileLeafOrder(const TCudaBuffer<ui32, TMapping>& bins, ui32 binCount) {
        const auto mapping = NCudaLib::TSingleMapping(0, bins.GetObjectsSlice().Size());
        auto singleDevBins = TSingleBuffer<const ui32>::Create(mapping);
        Reshard(bins, singleDevBins, 0u, false);

        TQuantileLeafOrder order;
        ComputeByLeafOrder(singleDevBins, binCount, &order.Offsets, &order.Indices);
        order.EndOfBinsFlags.Reset(mapping);
        FillBuffer(order.EndOfBinsFlags, ui32(0));
        MakeEndOfBinsFlags(order.Offsets, &order.EndOfBinsFlags, binCount);
        return order;
    }

    // This method works with the assumption that the weights are positive
    template <typename TMapping>
    void ComputeWeightedQuantile(const TQuantileLeafOrder& order,
                                 const TCudaBuffer<float, TMapping>& targets,
                                 const TCudaBuffer<float, TMapping>& weights,
                                 float alpha,
                                 TSingleBuffer<float>& result) {
        const auto& singleDevMapping = order.Indices.GetMapping();
        const ui32 binCount = SafeIntegerCast<ui32>(order.Offsets.GetObjectsSlice().Size() - 1);

        auto singleDevTargets = TSingleBuffer<float>::Create(singleDevMapping);
        Reshard(targets, singleDevTargets, 0u, false);

        auto singleDevWeights = TSingleBuffer<float>::Create(singleDevMapping);
        Reshard(weights, singleDevWeights, 0u, false);

        auto orderedTargets = TSingleBuffer<float>::Create(singleDevMapping);
        Gather(orderedTargets, singleDevTargets, order.Indices);

        auto orderedWeights = TSingleBuffer<float>::Create(singleDevMapping);
        Gather(orderedWeights, singleDevWeights, order.Indices);
        //

        //
        auto tmpTargets = TSingleBuffer<float>::CopyMapping(orderedTargets);
        auto tmpWeights = TSingleBuffer<float>::CopyMapping(orderedWeights);
        FillBuffer(tmpTargets, 0.0f);
        FillBuffer(tmpWeights, 0.0f);
        // the whole key is compared: targets differing only in low bits must not keep their original order,
        // the weight prefix sum below is read along this order
        SegmentedRadixSort(orderedTargets, orderedWeights, tmpTargets,
                           tmpWeights, order.Offsets, binCount, 0, 32);
        //

        //
        auto weightsPrefixSum = TSingleBuffer<float>::Create(singleDevMapping);
        SegmentedScanVector(orderedWeights, order.EndOfBinsFlags, weightsPrefixSum, true, 1);
        //

        //
        auto pointMapping = NCudaLib::TSingleMapping(0, binCount);
        auto needWeights = TSingleBuffer<float>::Create(pointMapping);
        FillBuffer(needWeights, 0.0f);

        ComputeNeedWeights(orderedTargets,
                           orderedWeights,
                           order.Offsets,
                           &needWeights,
                           alpha);
        //

        CalculateQuantileWithBinarySearch(orderedTargets,
                                          weightsPrefixSum,
                                          needWeights,
                                          order.Offsets,
                                          binCount,
                                          &result,
                                          alpha);
    }

    template <typename TMapping>
    void ComputeExactApprox(const TCudaBuffer<ui32, TMapping>& bins,
                            const TCudaBuffer<float, TMapping>& targets,
                            const TCudaBuffer<float, TMapping>& weights,
                            ui32 binCount,
                            TVector<float>& point,
                            const NCatboostOptions::TLossDescription& lossDescription) {
        auto result = TSingleBuffer<float>::Create(NCudaLib::TSingleMapping(0, binCount));
        const auto alpha = NCatboostOptions::GetParamOrDefault(lossDescription, "alpha", 0.5f);
        const auto order = PrepareQuantileLeafOrder(bins, binCount);
        switch (lossDescription.GetLossFunction()) {
            case ELossFunction::Quantile:
            case ELossFunction::MAE: {
                ComputeWeightedQuantile(order,
                                        targets,
                                        weights,
                                        alpha,
                                        result);
                break;
            }
            case ELossFunction::MAPE: {
                auto weightsWithTargets = TCudaBuffer<float, TMapping>::CopyMapping(weights);
                ComputeWeightsWithTargets(targets, weights, &weightsWithTargets);

                ComputeWeightedQuantile(order,
                                        targets,
                                        weightsWithTargets,
                                        alpha,
                                        result);
                break;
            }
            default: {
                CB_ENSURE(false, "Only MAPE, MAE and Quantile are supported for Exact leaves estimation on GPU");
            }
        }
        result.Read(point);
    }

}

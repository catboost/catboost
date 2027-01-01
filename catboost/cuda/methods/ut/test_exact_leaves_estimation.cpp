#include <library/cpp/testing/unittest/registar.h>

#include <catboost/cuda/cuda_lib/cuda_profiler.h>
#include <catboost/cuda/methods/leaves_estimation/leaves_estimation_helper.h>
#include <catboost/libs/helpers/cpu_random.h>
#include <catboost/libs/metrics/optimal_const_for_loss.h>

#include <util/string/cast.h>
#include <util/system/info.h>

using namespace NCatboostCuda;

Y_UNIT_TEST_SUITE(TExactLeavesEstimationTest) {
    void FillFloatVector(TVector<float>& data, TRandom& random) {
        std::generate(data.begin(), data.end(), [&]() {
            return random.NextUniform();
        });
    }

    void FillBins(TVector<ui32>& data, ui32 numberOfLeaves, TRandom& random) {
        const int maxObjectsInBin = data.size() / 2;

        ui32 i = 0;
        while (i < data.size()) {
            // The minimum number of cells is 100 because binary search on the CPU
            // is only used when the number of objects is greater than 100.
            const int count = 100 + random.NextUniformL() % maxObjectsInBin;
            const int bin = random.NextUniformL() % numberOfLeaves;

            for (ui32 j = i; j < count + i && j < data.size(); ++j) {
                data[j] = bin;
            }

            i += count;
        }
    }

    template <class TKey>
    TCudaBuffer<TKey, NCudaLib::TSingleMapping> MakeCudaBuffer(const TVector<TKey>& source) {
        auto dataMapping = NCudaLib::TSingleMapping(0, source.size());
        auto buffer = TSingleBuffer<TKey>::Create(dataMapping);
        buffer.Write(source);

        return buffer;
    }

    NCatboostOptions::TLossDescription MakeLossDescription(const ELossFunction& lossFunction) {
        NCatboostOptions::TLossDescription lossDescription = NCatboostOptions::TLossDescription();
        lossDescription = lossDescription.CloneWithLossFunction(lossFunction);

        return std::move(lossDescription);
    }

    NCatboostOptions::TLossDescription MakeQuantileLossDescription(double alpha) {
        auto lossDescription = MakeLossDescription(ELossFunction::Quantile);
        lossDescription.LossParams->Put("alpha", ToString(alpha));

        return lossDescription;
    }

    void CalculatePointOnCPU(TVector<float>& point,
                             const TVector<float>& values,
                             const TVector<float>& weights,
                             const TVector<ui32>& bins,
                             const NCatboostOptions::TLossDescription& lossDescription) {
        ui32 pointSize = point.size();

        TVector<TVector<float>> leavesValues(pointSize);
        TVector<TVector<float>> leavesWeights(pointSize);
        for (size_t index = 0; index < bins.size(); ++index) {
            leavesValues[bins[index]].push_back(values[index]);
            leavesWeights[bins[index]].push_back(weights[index]);
        }

        CB_ENSURE(leavesValues.size() == leavesWeights.size());
        for (ui32 leafNum = 0; leafNum < pointSize; ++leafNum) {
            Y_UNUSED(lossDescription);
            point[leafNum] = *NCB::CalcOneDimensionalOptimumConstApprox(lossDescription,
                                                                        leavesValues[leafNum],
                                                                        leavesWeights[leafNum]);
        }
    }

    void CalculatePointOnGPU(TVector<float>& point,
                             const TVector<float>& values,
                             const TVector<float>& weights,
                             const TVector<ui32>& bins,
                             const NCatboostOptions::TLossDescription& lossDescription,
                             ui32 binCount) {
        auto binsBuffer = MakeCudaBuffer<ui32>(bins);
        auto valuesBuffer = MakeCudaBuffer<float>(values);
        auto weightsBuffer = MakeCudaBuffer<float>(weights);

        ComputeExactApprox(binsBuffer,
                           valuesBuffer,
                           weightsBuffer,
                           binCount,
                           point,
                           lossDescription);
    }

    void ComparePointOnCpuAndGpu(const TVector<float>& values,
                                 const TVector<float>& weights,
                                 const TVector<ui32>& bins,
                                 ui32 numberOfLeaves,
                                 const NCatboostOptions::TLossDescription& lossDescription) {
        auto stopCudaManagerGuard = StartCudaManager();
        {
            TVector<float> cpuPoint(numberOfLeaves);
            TVector<float> gpuPoint(numberOfLeaves);

            CalculatePointOnCPU(cpuPoint, values, weights, bins, lossDescription);
            CalculatePointOnGPU(gpuPoint, values, weights, bins, lossDescription, numberOfLeaves);

            constexpr double PRECISION = 1e-4;
            for (ui32 leaf = 0; leaf < numberOfLeaves; ++leaf) {
                UNIT_ASSERT_DOUBLES_EQUAL_C(
                    cpuPoint[leaf],
                    gpuPoint[leaf],
                    PRECISION,
                    TStringBuilder() << "leaf " << leaf);
            }
        }
    }

    void RunTests(ui32 seed,
                  ui32 numberOfObjects,
                  ui32 numberOfLeaves,
                  const NCatboostOptions::TLossDescription& lossDescription) {
        TRandom random(seed);

        auto& localExecutor = NPar::LocalExecutor();
        const int cpuCount = NSystemInfo::CachedNumberOfCpus();
        if (localExecutor.GetThreadCount() < cpuCount) {
            const int threadsToRun = cpuCount - localExecutor.GetThreadCount() - 1;
            localExecutor.RunAdditionalThreads(threadsToRun);
        }

        //
        TVector<float> values(numberOfObjects);
        FillFloatVector(values, random);

        TVector<float> weights(numberOfObjects);
        FillFloatVector(weights, random);

        TVector<ui32> bins(numberOfObjects);
        FillBins(bins, numberOfLeaves, random);
        //

        auto stopCudaManagerGuard = StartCudaManager();
        {
            TVector<float> cpuPoint(numberOfLeaves);
            TVector<float> gpuPoint(numberOfLeaves);

            NCudaLib::TCudaProfiler &profiler = NCudaLib::GetCudaManager().GetProfiler();
            SetDefaultProfileMode(NCudaLib::EProfileMode::ImplicitLabelSync);
            {
                auto guardCpu = profiler.Profile(TStringBuilder() << "Computed approx on CPU for #" <<
                                                                  numberOfObjects << " objects and #" << numberOfLeaves
                                                                  << " leaves: ");
                CalculatePointOnCPU(cpuPoint, values, weights, bins, lossDescription);

                auto guardGpu = profiler.Profile(TStringBuilder() << "Computed approx on GPU for #" <<
                                                                  numberOfObjects << " objects and #" << numberOfLeaves
                                                                  << " leaves: ");
                CalculatePointOnGPU(gpuPoint, values, weights, bins, lossDescription, numberOfLeaves);
            }
            profiler.PrintInfo();


            UNIT_ASSERT(cpuPoint.size() == gpuPoint.size());
            constexpr double PRECISION = 1e-4;
            for (ui32 i = 0; i < cpuPoint.size(); ++i) {
                if (std::fabs(cpuPoint[i] - gpuPoint[i]) > PRECISION)
                    Cout << "Assertion has failed: cpuPoint[" << i << "] = " << cpuPoint[i] << ", but gpuPoint[" << i << "] = " << gpuPoint[i] << Endl;

                UNIT_ASSERT_DOUBLES_EQUAL(cpuPoint[i], gpuPoint[i], PRECISION);
            }
        }
    }

    // MAE
    Y_UNIT_TEST(TExactLeavesEstimationWithMAELossTest1) {
        RunTests(42, 100, 6, MakeLossDescription(ELossFunction::MAE));
    }

    Y_UNIT_TEST(TExactLeavesEstimationWithMAELossTest2) {
        RunTests(42, 512, 4, MakeLossDescription(ELossFunction::MAE));
    }

    Y_UNIT_TEST(TExactLeavesEstimationWithMAELossTest3) {
        RunTests(10, 1000, 1024, MakeLossDescription(ELossFunction::MAE));
    }

    Y_UNIT_TEST(TExactLeavesEstimationWithMAELossTest4) {
        RunTests(42, 8000, 32, MakeLossDescription(ELossFunction::MAE));
    }

    // Quantile
    Y_UNIT_TEST(TExactLeavesEstimationWithQuantileLossTest1) {
        RunTests(42, 1420, 8, MakeLossDescription(ELossFunction::Quantile));
    }

    Y_UNIT_TEST(TExactLeavesEstimationWithQuantileLossTest2) {
        RunTests(42, 1420, 128, MakeLossDescription(ELossFunction::Quantile));
    }

    Y_UNIT_TEST(TExactLeavesEstimationWithQuantileLossTest3) {
        RunTests(10, 20000, 6400, MakeLossDescription(ELossFunction::Quantile));
    }

    // MAPE
    Y_UNIT_TEST(TExactLeavesEstimationWithMAPELossTest1) {
        RunTests(77, 100, 2, MakeLossDescription(ELossFunction::MAPE));
    }

    Y_UNIT_TEST(TExactLeavesEstimationWithMAPELossTest2) {
        RunTests(77, 512, 4, MakeLossDescription(ELossFunction::MAPE));
    }

    Y_UNIT_TEST(TExactLeavesEstimationWithMAPELossTest3) {
        RunTests(77, 2000, 1024, MakeLossDescription(ELossFunction::MAPE));
    }

    Y_UNIT_TEST(TExactLeavesEstimationWithMAPELossTest4) {
        RunTests(77, 4096, 32, MakeLossDescription(ELossFunction::MAPE));
    }

    Y_UNIT_TEST(TExactLeavesEstimationWithMAPELossTest5) {
        RunTests(77, 1024, 8, MakeLossDescription(ELossFunction::MAPE));
    }

    Y_UNIT_TEST(TExactLeavesEstimationWithMAPELossTest6) {
        RunTests(77, 1330, 31, MakeLossDescription(ELossFunction::MAPE));
    }

    Y_UNIT_TEST(TExactLeavesEstimationWithMAPELossTest7) {
        RunTests(77, 1330, 4200, MakeLossDescription(ELossFunction::MAPE));
    }

    Y_UNIT_TEST(TExactLeavesEstimationWithMAPELossTest8) {
        RunTests(78, 30450, 7001, MakeLossDescription(ELossFunction::MAPE));
    }

    // leaves smaller than a warp: the weight of a leaf is summed by the whole block
    Y_UNIT_TEST(TExactLeavesEstimationOnSmallLeaves) {
        const TVector<ui32> leafSizes = {1, 17, 31, 32, 0, 33};

        TVector<float> values;
        TVector<float> weights;
        TVector<ui32> bins;
        for (ui32 leaf = 0; leaf < leafSizes.size(); ++leaf) {
            for (ui32 object = 0; object < leafSizes[leaf]; ++object) {
                // decreasing values with the heaviest object in the middle of the leaf
                values.push_back(1.0f - 0.125f * object);
                weights.push_back(object == leafSizes[leaf] / 2 ? 8.0f : 0.5f);
                bins.push_back(leaf);
            }
        }

        for (double alpha : {0.1, 0.3, 0.5, 0.9}) {
            ComparePointOnCpuAndGpu(values, weights, bins, leafSizes.size(), MakeQuantileLossDescription(alpha));
        }
    }

    // more objects than leaves: the kernel runs one thread per leaf, and an empty leaf has no value of its own
    Y_UNIT_TEST(TExactLeavesEstimationOnFewLeaves) {
        const ui32 numberOfLeaves = 4;
        const ui32 numberOfObjects = 4096;

        TVector<float> values(numberOfObjects);
        TVector<float> weights(numberOfObjects, 1.0f);
        TVector<ui32> bins(numberOfObjects);
        for (ui32 object = 0; object < numberOfObjects; ++object) {
            values[object] = 1.0f + 0.001f * object;
            // leaf 0 stays empty, so its offsets are both zero
            bins[object] = 1 + object % (numberOfLeaves - 1);
        }

        ComparePointOnCpuAndGpu(values, weights, bins, numberOfLeaves, MakeQuantileLossDescription(0.3));
    }

    Y_UNIT_TEST(TExactLeavesEstimationReusesLeafOrderWithDifferentResiduals) {
        auto guard = StartCudaManager();
        const auto bins = MakeCudaBuffer<ui32>({0, 1, 0, 1, 0, 1});
        const auto weights = MakeCudaBuffer<float>({1, 3, 6, 1, 3, 6});
        const auto order = PrepareQuantileLeafOrder(bins, 2);
        auto result = TSingleBuffer<float>::Create(NCudaLib::TSingleMapping(0, 2));
        TVector<float> leaves;

        ComputeWeightedQuantile(order, MakeCudaBuffer<float>({10, 1, 20, 2, 30, 3}), weights, 0.25f, result);
        result.Read(leaves);
        UNIT_ASSERT_VALUES_EQUAL(leaves, TVector<float>({20, 1}));

        ComputeWeightedQuantile(order, MakeCudaBuffer<float>({50, 8, 7, 9, 3, 5}), weights, 0.8f, result);
        result.Read(leaves);
        UNIT_ASSERT_VALUES_EQUAL(leaves, TVector<float>({7, 8}));
    }

    Y_UNIT_TEST(TExactLeavesEstimationWithScaledWeights) {
        const TVector<float> values = {0.0f, 1.0f, 0.0f, 1.0f};
        const TVector<float> weights = {1.0f, 2.0f, 1e-8f, 2e-8f};
        const TVector<ui32> bins = {0, 0, 1, 1};

        ComparePointOnCpuAndGpu(values, weights, bins, 2, MakeQuantileLossDescription(0.5));
    }

    // a leaf too large for a bounded number of binary search steps
    Y_UNIT_TEST(TExactLeavesEstimationOnLargeLeaf) {
        const ui32 numberOfObjects = 131072;

        TVector<float> values(numberOfObjects);
        TVector<float> weights(numberOfObjects, 1.0f);
        // the first object makes a leaf of its own, the large leaf holds the rest
        TVector<ui32> bins(numberOfObjects, 1);
        bins[0] = 0;
        for (ui32 object = 0; object < numberOfObjects; ++object) {
            values[object] = 0.01f * (numberOfObjects - object);
        }

        for (double alpha : {0.2, 0.5}) {
            ComparePointOnCpuAndGpu(values, weights, bins, 2, MakeQuantileLossDescription(alpha));
        }
    }

    // values of one leaf differing in the low bits only, given in decreasing order
    Y_UNIT_TEST(TExactLeavesEstimationOnCloseValues) {
        const ui32 numberOfObjects = 1025;
        // a step of one ulp at 2^20 keeps every value within the same exponent, differing in the low 10 bits
        const float base = 1048576.0f;
        const float step = 0.125f;

        TVector<float> values(numberOfObjects);
        TVector<float> weights(numberOfObjects, 1.0f);
        TVector<ui32> bins(numberOfObjects, 1);
        bins[0] = 0;
        values[0] = 0;
        for (ui32 object = 1; object < numberOfObjects; ++object) {
            values[object] = base + step * (numberOfObjects - 1 - object);
        }

        ComparePointOnCpuAndGpu(values, weights, bins, 2, MakeQuantileLossDescription(0.3));
    }
}

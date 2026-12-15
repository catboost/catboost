#include <catboost/cuda/cuda_lib/cuda_buffer.h>
#include <catboost/cuda/targets/kernel.h>
#include <catboost/cuda/ut_helpers/test_utils.h>
#include <catboost/libs/helpers/cpu_random.h>

#include <library/cpp/testing/unittest/registar.h>

#include <util/generic/vector.h>

#include <cmath>

using namespace NCudaLib;

Y_UNIT_TEST_SUITE(TMultiQuantileTests) {
    constexpr double DELTA = 1e-6;

    struct TTargetValues {
        double FuncValue = 0;
        TVector<float> Der;
    };

    // repeats TMultiQuantileError::CalcDersMulti and TMultiQuantileMetric::EvalSingleThread: a residual
    // inside delta is a tie with a zero gradient, a larger one is shrunk towards zero
    TTargetValues ComputeTargetOnCpu(const TVector<float>& targets,
                                     const TVector<float>& weights,
                                     const TVector<float>& approx,
                                     const TVector<float>& alpha) {
        const ui32 docCount = targets.size();
        TTargetValues result;
        result.Der.resize(approx.size());

        for (ui32 quantile = 0; quantile < alpha.size(); ++quantile) {
            for (ui32 doc = 0; doc < docCount; ++doc) {
                const ui32 idx = doc + docCount * quantile;
                const double val = double(targets[doc]) - double(approx[idx]);
                const double multiplier = (std::abs(val) < DELTA)
                    ? 0.0
                    : ((val > 0) ? alpha[quantile] : -(1.0 - alpha[quantile]));
                double shrunkVal = val;
                if (val < -DELTA) {
                    shrunkVal += DELTA;
                } else if (val > DELTA) {
                    shrunkVal -= DELTA;
                }

                result.Der[idx] = weights[doc] * multiplier;
                result.FuncValue -= weights[doc] * multiplier * shrunkVal;
            }
        }

        return result;
    }

    void CompareWithCpu(const TVector<float>& targets,
                        const TVector<float>& weights,
                        const TVector<float>& approx,
                        const TVector<float>& alpha) {
        const ui32 docCount = targets.size();
        UNIT_ASSERT_VALUES_EQUAL(approx.size(), docCount * alpha.size());

        double totalWeight = 0;
        for (auto weight : weights) {
            totalWeight += weight;
        }

        const auto reference = ComputeTargetOnCpu(targets, weights, approx, alpha);

        auto docsMapping = TStripeMapping::SplitBetweenDevices(docCount);
        auto targetsGpu = TStripeBuffer<float>::Create(docsMapping);
        auto weightsGpu = TStripeBuffer<float>::Create(docsMapping);
        auto approxGpu = TStripeBuffer<float>::Create(docsMapping, alpha.size());
        targetsGpu.Write(targets);
        weightsGpu.Write(weights);
        approxGpu.Write(approx);

        auto funcValue = TStripeBuffer<float>::Create(TStripeMapping::RepeatOnAllDevices(1));
        auto der = TStripeBuffer<float>::CopyMappingAndColumnCount(approxGpu);

        auto gpuAlpha = TMirrorBuffer<float>::Create(NCudaLib::TMirrorMapping(alpha.size()));
        gpuAlpha.Write(alpha);
        ApproximateMultiQuantile(
            targetsGpu.AsConstBuf(),
            weightsGpu.AsConstBuf(),
            approxGpu.AsConstBuf(),
            gpuAlpha.AsConstBuf(),
            &funcValue,
            &der);

        double value = 0;
        {
            TVector<float> funcValueCpu;
            funcValue.Read(funcValueCpu);
            for (auto val : funcValueCpu) {
                value += val;
            }
        }
        UNIT_ASSERT_DOUBLES_EQUAL_C(
            value / totalWeight,
            reference.FuncValue / totalWeight,
            1e-4,
            TStringBuilder() << value << " " << reference.FuncValue);

        TVector<float> derGpu;
        der.Read(derGpu);
        UNIT_ASSERT_VALUES_EQUAL(reference.Der.size(), derGpu.size());
        for (ui32 i = 0; i < reference.Der.size(); ++i) {
            UNIT_ASSERT_DOUBLES_EQUAL_C(reference.Der[i], derGpu[i], 1e-6, TStringBuilder() << "der " << i);
        }
    }

    void TestMultiQuantileImpl(ui64 seed, ui32 docCount, const TVector<float>& alpha) {
        TRandom random(seed);

        auto stopCudaManagerGuard = StartCudaManager();
        {
            TVector<float> targets(docCount);
            TVector<float> weights(docCount);
            // column per quantile: approx[doc + docCount * quantile]
            TVector<float> approx(docCount * alpha.size());

            for (ui32 doc = 0; doc < docCount; ++doc) {
                targets[doc] = random.NextUniform();
                weights[doc] = 1.0f / (1 << (random.NextUniformL() % 3));
            }
            for (auto& value : approx) {
                value = 4 * random.NextUniform() - 2;
            }

            CompareWithCpu(targets, weights, approx, alpha);
        }
    }

    Y_UNIT_TEST(TestMultiQuantileIndexedGradient) {
        auto guard = StartCudaManager();
        const TVector<float> alphas = {0.25f, 0.75f};
        const TVector<ui32> indices = {1024, 0, 512};
        const TVector<float> targets = {2, 0, 1};
        const TVector<float> weights = {1, 0.5f, 2};
        const ui32 sourceSize = 1025;
        TVector<float> predictions(sourceSize * alphas.size());
        for (ui32 i = 0; i < sourceSize; ++i) {
            predictions[i] = i / 512.0f;
            predictions[sourceSize + i] = 2 - predictions[i];
        }
        auto point = TMirrorBuffer<float>::Create(TMirrorMapping(sourceSize), alphas.size());
        point.Write(predictions);
        const TMirrorMapping samples(indices.size());
        auto sampleIds = TMirrorBuffer<ui32>::Create(samples);
        auto target = TMirrorBuffer<float>::Create(samples);
        auto weight = TMirrorBuffer<float>::Create(samples);
        auto alpha = TMirrorBuffer<float>::Create(TMirrorMapping(alphas.size()));
        sampleIds.Write(indices);
        target.Write(targets);
        weight.Write(weights);
        alpha.Write(alphas);
        auto der = TMirrorBuffer<float>::Create(samples, alphas.size());
        ApproximateMultiQuantile(target.AsConstBuf(), weight.AsConstBuf(), point.AsConstBuf(), alpha.AsConstBuf(),
                                 (TMirrorBuffer<float>*)nullptr, &der, 0, &sampleIds);
        TVector<float> actual;
        der.Read(actual);
        const TVector<float> expected = {0, 0, 0, 0.75f, -0.125f, 0};
        UNIT_ASSERT_VALUES_EQUAL(actual, expected);
    }

    Y_UNIT_TEST(TestMultiQuantile) {
        const TVector<TVector<float>> alphas = {{0.5f}, {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f}, {0.5f, 0.5f}, {0.1f, 0.5f, 0.9f}, {0.8f, 0.6f, 0.4f, 0.2f}};
        for (const auto& alpha : alphas) {
            for (ui32 docCount : {100, 1000, 134532}) {
                TestMultiQuantileImpl(10 * alpha.size() + docCount, docCount, alpha);
            }
        }
    }

    // a target hit exactly, and residuals just inside and just outside the delta band
    Y_UNIT_TEST(TestMultiQuantileTies) {
        const TVector<float> residuals = {
            0.0f,
            1e-7f, -1e-7f,
            5e-7f, -5e-7f,
            1e-6f, -1e-6f,
            std::nextafter(1e-6f, 1.0f), -std::nextafter(1e-6f, 1.0f),
            5e-6f, -5e-6f,
            0.25f, -0.25f,
        };
        const TVector<float> alpha = {0.2f, 0.5f, 0.8f};

        TVector<float> targets(residuals.size(), 0.0f);
        TVector<float> weights(residuals.size(), 1.0f);
        weights.back() = 0.25f;

        TVector<float> approx;
        approx.reserve(targets.size() * alpha.size());
        for (ui32 quantile = 0; quantile < alpha.size(); ++quantile) {
            for (ui32 doc = 0; doc < targets.size(); ++doc) {
                approx.push_back(targets[doc] - residuals[doc]);
            }
        }

        auto stopCudaManagerGuard = StartCudaManager();
        {
            CompareWithCpu(targets, weights, approx, alpha);
        }
    }
}

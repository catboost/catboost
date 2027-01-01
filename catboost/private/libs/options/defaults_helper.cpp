#include "defaults_helper.h"

#include "enums.h"
#include "enum_helpers.h"
#include "loss_description.h"

#include <catboost/libs/logging/logging.h>

#include <util/generic/set.h>


// MultiQuantile is implemented on GPU for several quantiles only, a single one is computed on CPU
static bool IsComputedOnGpu(const NCatboostOptions::TLossDescription& metric) {
    const ELossFunction lossFunction = metric.GetLossFunction();
    if (lossFunction == ELossFunction::MultiQuantile) {
        return NCatboostOptions::GetAlphaMultiQuantile(metric.GetLossParamsMap()).size() > 1;
    }
    return HasGpuImplementation(lossFunction);
}

void UpdateMetricPeriodOption(
    const NCatboostOptions::TCatBoostOptions& trainOptions,
    NCatboostOptions::TOutputFilesOptions* outputOptions
) {
    if (outputOptions->IsMetricPeriodSet()) {
        return;
    }
    if (trainOptions.GetTaskType() == ETaskType::CPU) {
        return;
    }

    const auto& metricOptions = trainOptions.MetricOptions;
    TSet<ELossFunction> cpuOnlyMetrics;
    if (!IsComputedOnGpu(metricOptions->EvalMetric.Get())) {
        cpuOnlyMetrics.insert(metricOptions->EvalMetric->GetLossFunction());
    }
    if (!IsComputedOnGpu(metricOptions->ObjectiveMetric.Get())) {
        cpuOnlyMetrics.insert(metricOptions->ObjectiveMetric->GetLossFunction());
    }
    for (const auto& metric : metricOptions->CustomMetrics.Get()) {
        if (!IsComputedOnGpu(metric)) {
            cpuOnlyMetrics.insert(metric.GetLossFunction());
        }
    }
    if (cpuOnlyMetrics.size() > 0) {
        constexpr ui32 HeavyMetricPeriod = 5;
        const auto someMetric = *cpuOnlyMetrics.begin();
        cpuOnlyMetrics.erase(someMetric);
        CATBOOST_WARNING_LOG << "Default metric period is " << HeavyMetricPeriod << " because " << ToString(someMetric);
        for (auto metric : cpuOnlyMetrics) {
            CATBOOST_WARNING_LOG << ", " << ToString(metric);
        }
        CATBOOST_WARNING_LOG << " is/are not implemented for GPU" << Endl;
        outputOptions->SetMetricPeriod(HeavyMetricPeriod);
    }
}

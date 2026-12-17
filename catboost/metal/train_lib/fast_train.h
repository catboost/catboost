#pragma once

#include <catboost/libs/data/data_provider.h>
#include <catboost/libs/eval_result/eval_result.h>
#include <catboost/libs/model/model.h>
#include <catboost/libs/train_lib/train_model.h>
#include <catboost/private/libs/algo_helpers/custom_objective_descriptor.h>
#include <catboost/private/libs/labels/label_converter.h>
#include <catboost/private/libs/options/catboost_options.h>
#include <catboost/private/libs/options/output_file_options.h>

namespace NCB {
    // Fast Plain symmetric-tree trainer for one-dimensional per-object losses.
    // The GPU builds histograms and scores splits on packed row-major features;
    // the host computes ordered CTR statistics, derivatives, partitions and leaf
    // values on the same unified-memory buffers. Returns false, leaving every
    // output untouched, when the configuration needs the general Metal trainer;
    // *reason then names the first unsupported setting.
    bool TryTrainMetalFast(
        const TTrainModelInternalOptions& internalOptions,
        const NCatboostOptions::TCatBoostOptions& catboostOptions,
        const NCatboostOptions::TOutputFilesOptions& outputOptions,
        const TMaybe<TCustomObjectiveDescriptor>& objectiveDescriptor,
        const TMaybe<TCustomMetricDescriptor>& evalMetricDescriptor,
        const TTrainingDataProviders& trainingData,
        const TLabelConverter& labelConverter,
        ITrainingCallbacks* trainingCallbacks,
        ICustomCallbacks* customCallbacks,
        bool hasInitModel,
        NPar::ILocalExecutor* executor,
        TFullModel* dstModel,
        const TVector<TEvalResult*>& evalResultPtrs,
        TMetricsAndTimeLeftHistory* metricsAndTimeHistory,
        TString* reason);
}

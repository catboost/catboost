#include <library/cpp/testing/unittest/registar.h>
#include <library/cpp/json/json_reader.h>
#include <catboost/private/libs/options/option.h>
#include <catboost/private/libs/options/json_helper.h>
#include <catboost/private/libs/options/enums.h>
#include <catboost/private/libs/options/system_options.h>
#include <catboost/private/libs/options/catboost_options.h>
#include <catboost/private/libs/options/defaults_helper.h>
#include <catboost/private/libs/options/output_file_options.h>

Y_UNIT_TEST_SUITE(TOptionsTest) {
    using namespace NCatboostOptions;

    template <class TOptions>
    inline void TestSaveLoad(const TOptions& options, ETaskType taskType) {
        NJson::TJsonValue tree;
        options.Save(&tree);
        TOptions loaded(taskType);
        loaded.Load(tree);
        UNIT_ASSERT_VALUES_EQUAL(loaded == options, true);
    }

    Y_UNIT_TEST(TestApplicationOptions) {
        TSystemOptions options(ETaskType::GPU);
        options.NumThreads = 100;
        TestSaveLoad(options, ETaskType::GPU);
    }

    Y_UNIT_TEST(TestEnumSerialization) {
        TOption<ECtrType> type("type", ECtrType::Borders);
        TString jsonStr = "{ \"type\":\"Counter\"}";
        NJson::TJsonValue json = ReadTJsonValue(jsonStr);
        CheckedLoad(json, &type);
        UNIT_ASSERT_VALUES_EQUAL(type.Get(), ECtrType::Counter);
    }

    Y_UNIT_TEST(TestBoostingOptions) {
        {
            TBoostingOptions options(ETaskType::GPU);
            TestSaveLoad(options, ETaskType::GPU);
        }
        {
            TBoostingOptions options(ETaskType::CPU);
            TestSaveLoad(options, ETaskType::CPU);
        }
    }

    Y_UNIT_TEST(TestParseCtrParams) {
        TString ctr1 = "Buckets:TargetBorderType=GreedyLogSum:TargetBorderCount=2:Prior=1/2:Prior=2/4";
        TString ctr2 = "Borders:CtrBorderCount=33:CtrBorderType=GreedyLogSum";
        TString perFeatureCtrs = "1:Buckets:CtrBorderCount=33:CtrBorderType=GreedyLogSum;2:Counter:CtrBorderCount=13:CtrBorderType=GreedyLogSum";
        NJson::TJsonValue ctr1Json = ParseCtrDescription(ctr1);
        NJson::TJsonValue ctr2Json = ParseCtrDescription(ctr2);
        NJson::TJsonValue perFeatureCtrJson = ParsePerFeatureCtrs(perFeatureCtrs);
        TCtrDescription description1;
        description1.Load(ctr1Json);

        TCtrDescription description2;
        description2.Load(ctr2Json);

        TMap<ui32, TVector<TCtrDescription>> perFeatureCtr;
        TJsonFieldHelper<decltype(perFeatureCtr)>::Read(perFeatureCtrJson, &perFeatureCtr);

        UNIT_ASSERT_VALUES_EQUAL(description1.GetPriors()[0], TVector<float>({1, 2}));
        UNIT_ASSERT_VALUES_EQUAL(description1.GetPriors()[1], TVector<float>({2, 4}));
        UNIT_ASSERT_VALUES_EQUAL(description1.TargetBinarization->BorderCount.Get(), 2);
        UNIT_ASSERT_VALUES_EQUAL(description1.TargetBinarization->BorderSelectionType.Get(), EBorderSelectionType::GreedyLogSum);

        UNIT_ASSERT_VALUES_EQUAL(description2.TargetBinarization->BorderCount.Get(), 1);
        UNIT_ASSERT_VALUES_EQUAL(description2.CtrBinarization->BorderSelectionType.Get(), EBorderSelectionType::GreedyLogSum);
        UNIT_ASSERT_VALUES_EQUAL(description2.CtrBinarization->BorderCount.Get(), 33);

        UNIT_ASSERT_VALUES_EQUAL(perFeatureCtr.size(), 2);
        UNIT_ASSERT_VALUES_EQUAL(perFeatureCtr.at(1)[0].Type.Get(), ECtrType::Buckets);
        UNIT_ASSERT_VALUES_EQUAL(perFeatureCtr.at(2)[0].Type.Get(), ECtrType::Counter);
        UNIT_ASSERT_VALUES_EQUAL(perFeatureCtr.at(1)[0].CtrBinarization->BorderCount.Get(), 33);
        UNIT_ASSERT_VALUES_EQUAL(perFeatureCtr.at(2)[0].CtrBinarization->BorderCount.Get(), 13);
    }

    template <class TOptions>
    inline void TestLoadForOtherTaskType() {
        {
            TOptions options(ETaskType::GPU);
            NJson::TJsonValue tree;
            options.Save(&tree);
            TOptions options2(ETaskType::CPU);
            options2.Load(tree);
        }

        {
            TOptions options(ETaskType::CPU);
            NJson::TJsonValue tree;
            options.Save(&tree);
            TOptions options2(ETaskType::GPU);
            options2.Load(tree);
        }
    }

    Y_UNIT_TEST(TestLoadOtherTaskType) {
        TestLoadForOtherTaskType<TBoostingOptions>();
        TestLoadForOtherTaskType<TObliviousTreeLearnerOptions>();
        TestLoadForOtherTaskType<TSystemOptions>();

        {
            TCatBoostOptions options(ETaskType::GPU);
            NJson::TJsonValue tree;
            options.Save(&tree);
            tree["task_type"] = ToString<ETaskType>(ETaskType::CPU);
            TCatBoostOptions options2(ETaskType::CPU);
            options2.Load(tree);
        }

        {
            TCatBoostOptions options(ETaskType::CPU);
            NJson::TJsonValue tree;
            options.Save(&tree);
            tree["task_type"] = ToString<ETaskType>(ETaskType::GPU);
            TCatBoostOptions options2(ETaskType::GPU);
            options2.Load(tree);
        }
    }

    Y_UNIT_TEST(TestCpuOptions) {
        TCatBoostOptions options(ETaskType::CPU);
        options.SetNotSpecifiedOptionsToDefaults();
        TestSaveLoad(options, ETaskType::CPU);
    }

    Y_UNIT_TEST(TestGpuOptions) {
        TCatBoostOptions options(ETaskType::GPU);
        options.SetNotSpecifiedOptionsToDefaults();
        TestSaveLoad(options, ETaskType::GPU);
    }

    Y_UNIT_TEST(TestGpuMultiQuantileDefaults) {
        NJson::TJsonValue tree;
        tree["task_type"] = ToString<ETaskType>(ETaskType::GPU);
        tree["loss_function"]["type"] = ToString(ELossFunction::MultiQuantile);
        tree["loss_function"]["params"]["alpha"] = "0.2,0.8";

        TCatBoostOptions options(ETaskType::GPU);
        options.Load(tree);

        // MultiQuantile is trained on GPU with plain boosting only, and that makes exact leaf estimation the default
        UNIT_ASSERT_VALUES_EQUAL(options.BoostingOptions->BoostingType.Get(), EBoostingType::Plain);
        UNIT_ASSERT_VALUES_EQUAL(
            options.ObliviousTreeOptions->LeavesEstimationMethod.Get(),
            ELeavesEstimation::Exact);
    }

    static NJson::TJsonValue MakeGpuMultiQuantileOptions() {
        NJson::TJsonValue tree;
        tree["task_type"] = ToString<ETaskType>(ETaskType::GPU);
        tree["loss_function"]["type"] = ToString(ELossFunction::MultiQuantile);
        tree["loss_function"]["params"]["alpha"] = "0.2,0.8";
        return tree;
    }

    Y_UNIT_TEST(TestGpuMultiQuantileRejectsMvs) {
        auto tree = MakeGpuMultiQuantileOptions();
        tree["tree_learner_options"]["bootstrap"]["type"] = ToString(EBootstrapType::MVS);

        TCatBoostOptions options(ETaskType::GPU);
        UNIT_ASSERT_EXCEPTION_CONTAINS(options.Load(tree), TCatBoostException, "MVS is not supported for MultiQuantile on GPU");
    }

    Y_UNIT_TEST(TestGpuMultiQuantileRejectsNonDefaultDelta) {
        auto tree = MakeGpuMultiQuantileOptions();
        tree["loss_function"]["params"]["delta"] = "0.001";

        TCatBoostOptions options(ETaskType::GPU);
        UNIT_ASSERT_EXCEPTION_CONTAINS(
            options.Load(tree),
            TCatBoostException,
            "MultiQuantile on GPU supports only delta=1e-6");
    }

    Y_UNIT_TEST(TestMultiQuantileOptionsAcceptSingleQuantile) {
        for (auto taskType : {ETaskType::CPU, ETaskType::GPU}) {
            NJson::TJsonValue tree;
            tree["task_type"] = ToString(taskType);
            tree["loss_function"]["type"] = ToString(ELossFunction::MultiQuantile);
            TCatBoostOptions options(taskType);
            UNIT_ASSERT_NO_EXCEPTION(options.Load(tree));
            tree["loss_function"]["params"]["alpha"] = "0.2";
            UNIT_ASSERT_NO_EXCEPTION(options.Load(tree));
        }
    }

    Y_UNIT_TEST(TestCpuMultiQuantileAcceptsMvsAndDelta) {
        NJson::TJsonValue tree;
        tree["task_type"] = ToString<ETaskType>(ETaskType::CPU);
        tree["loss_function"]["type"] = ToString(ELossFunction::MultiQuantile);
        tree["loss_function"]["params"]["alpha"] = "0.2,0.8";
        tree["loss_function"]["params"]["delta"] = "0.001";
        tree["tree_learner_options"]["bootstrap"]["type"] = ToString(EBootstrapType::MVS);

        TCatBoostOptions options(ETaskType::CPU);
        UNIT_ASSERT_NO_EXCEPTION(options.Load(tree));
    }

    Y_UNIT_TEST(TestGpuMultiQuantileKeepsDefaultMetricPeriod) {
        TCatBoostOptions options(ETaskType::GPU);
        options.Load(MakeGpuMultiQuantileOptions());

        TOutputFilesOptions outputOptions;
        UpdateMetricPeriodOption(options, &outputOptions);
        UNIT_ASSERT(!outputOptions.IsMetricPeriodSet());
    }

    Y_UNIT_TEST(TestGpuSingleQuantileMetricIsHeavy) {
        NJson::TJsonValue tree;
        tree["task_type"] = ToString<ETaskType>(ETaskType::GPU);
        tree["loss_function"]["type"] = ToString(ELossFunction::RMSE);
        tree["metrics"]["custom_metrics"][0]["type"] = ToString(ELossFunction::MultiQuantile);
        tree["metrics"]["custom_metrics"][0]["params"]["alpha"] = "0.5";

        TCatBoostOptions options(ETaskType::GPU);
        options.Load(tree);

        // a single quantile is computed on CPU, so the metric is not evaluated on every iteration by default
        TOutputFilesOptions outputOptions;
        UpdateMetricPeriodOption(options, &outputOptions);
        UNIT_ASSERT_VALUES_EQUAL(outputOptions.GetMetricPeriod(), 5);
    }
}

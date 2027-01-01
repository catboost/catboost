#include <catboost/libs/fstr/shap_prepared_trees.h>
#include <catboost/libs/model/ut/lib/model_test_helpers.h>
#include <catboost/libs/data/data_provider_builders.h>
#include <catboost/libs/helpers/vector_helpers.h>
#include <catboost/libs/train_lib/train_model.h>
#include <catboost/private/libs/algo/approx_dimension.h>
#include <catboost/private/libs/algo/tensor_search_helpers.h>
#include <catboost/private/libs/labels/label_converter.h>
#include <catboost/private/libs/options/catboost_options.h>
#include <library/cpp/testing/unittest/registar.h>
#include <library/cpp/json/json_reader.h>
#include <library/cpp/threading/local_executor/local_executor.h>

#include <util/random/fast.h>
#include <util/generic/vector.h>
#include <util/generic/xrange.h>

#include <limits>


using namespace NCB;


Y_UNIT_TEST_SUITE(TTrainTest) {
    Y_UNIT_TEST(TestMultiQuantileDeltaBoundary) {
        NJson::TJsonValue tree;
        tree["loss_function"]["type"] = "MultiQuantile";
        tree["loss_function"]["params"]["alpha"] = "0.2,0.8";
        for (bool explicitDelta : {false, true}) {
            if (explicitDelta) {
                tree["loss_function"]["params"]["delta"] = "1e-6";
            }
            NCatboostOptions::TCatBoostOptions options(ETaskType::CPU);
            options.Load(tree);
            const auto error = BuildError(options, Nothing());
            TVector<double> der(2);
            error->CalcDersMulti({-1e-6f, 1e-6f}, 0, 1, &der, nullptr);
            UNIT_ASSERT_VALUES_EQUAL(der, TVector<double>({0, 0}));
            error->CalcDersMulti({-1e-6, 1e-6}, 0, 1, &der, nullptr);
            UNIT_ASSERT_DOUBLES_EQUAL(der[0], 0.2, 1e-7);
            UNIT_ASSERT_DOUBLES_EQUAL(der[1], -0.2, 1e-7);
        }
    }

    Y_UNIT_TEST(TestMultiQuantileTrainingDimension) {
        for (auto taskType : {ETaskType::CPU, ETaskType::GPU}) {
            NJson::TJsonValue tree;
            tree["task_type"] = ToString(taskType);
            tree["loss_function"]["type"] = "MultiQuantile";
            const TLabelConverter labelConverter;
            NCatboostOptions::TCatBoostOptions options(taskType);
            for (const TString& alpha : TVector<TString>{"", ",", "0.2", "0.2,0.8"}) {
                if (!alpha.empty()) {
                    tree["loss_function"]["params"]["alpha"] = alpha;
                }
                options.Load(tree);
                if (alpha == "0.2,0.8") {
                    UNIT_ASSERT_VALUES_EQUAL(GetApproxDimension(options, labelConverter, 1), 2);
                } else {
                    UNIT_ASSERT_EXCEPTION_CONTAINS(GetApproxDimension(options, labelConverter, 1), TCatBoostException, "at least two quantiles");
                }
            }
        }
    }

    Y_UNIT_TEST(TestRepeatableTrain) {
        const size_t TestDocCount = 1000;
        const ui32 FactorCount = 10;

        TReallyFastRng32 rng(123);

        TVector<float> target(TestDocCount);
        TVector<TVector<float>> features(FactorCount); // [featureIdx][objectIdx]

        for (size_t j = 0; j < FactorCount; ++j) {
            features[j].yresize(TestDocCount);
        }

        for (size_t i = 0; i < TestDocCount; ++i) {
            target[i] = rng.GenRandReal2();
            for (size_t j = 0; j < FactorCount; ++j) {
                features[j][i] = rng.GenRandReal2();
            }
        }

        TDataProviders dataProviders;
        dataProviders.Learn = CreateDataProvider(
            [&] (IRawFeaturesOrderDataVisitor* visitor) {
                TDataMetaInfo metaInfo;
                metaInfo.TargetType = ERawTargetType::Float;
                metaInfo.TargetCount = 1;
                metaInfo.FeaturesLayout = MakeIntrusive<TFeaturesLayout>(
                    FactorCount,
                    TVector<ui32>{},
                    TVector<ui32>{},
                    TVector<ui32>{},
                    TVector<TString>{});

                visitor->Start(metaInfo, TestDocCount, EObjectsOrder::Undefined, {});

                for (auto factorId : xrange(FactorCount)) {
                    visitor->AddFloatFeature(
                        factorId,
                        MakeIntrusive<TTypeCastArrayHolder<float, float>>(TVector<float>(features[factorId]))
                    );
                }
                visitor->AddTarget(
                    MakeIntrusive<TTypeCastArrayHolder<float, float>>(std::move(target))
                );

                visitor->Finish();
            }
        );
        dataProviders.Test.push_back(
            CreateDataProvider(
                [&] (IRawFeaturesOrderDataVisitor* visitor) {
                    TDataMetaInfo metaInfo = dataProviders.Learn->MetaInfo;
                    visitor->Start(metaInfo, 0, EObjectsOrder::Undefined, {});

                    for (auto factorId : xrange(FactorCount)) {
                        visitor->AddFloatFeature(
                            factorId,
                            MakeIntrusive<TTypeCastArrayHolder<float, float>>(TVector<float>())
                        );
                    }

                    visitor->AddTarget(
                        MakeIntrusive<TTypeCastArrayHolder<float, float>>(TVector<float>())
                    );

                    visitor->Finish();
                }
            )
        );

        NJson::TJsonValue plainFitParams;
        plainFitParams.InsertValue("random_seed", 5);
        plainFitParams.InsertValue("iterations", 1);
        plainFitParams.InsertValue("train_dir", ".");
        plainFitParams.InsertValue("thread_count", 1);
        NJson::TJsonValue metadata;
        metadata["a"] = "b";
        plainFitParams.InsertValue("metadata", metadata);
        TEvalResult testApprox;
        TFullModel model;
        TrainModel(
            plainFitParams,
            nullptr,
            Nothing(),
            Nothing(),
            Nothing(),
            dataProviders,
            /*initModel*/ Nothing(),
            /*initLearnProgress*/ nullptr,
            "",
            &model,
            {&testApprox}
        );
        {
            TrainModel(
                plainFitParams,
                nullptr,
                Nothing(),
                Nothing(),
                Nothing(),
                dataProviders,
                /*initModel*/ Nothing(),
                /*initLearnProgress*/ nullptr,
                "model_for_test.cbm",
                nullptr,
                {&testApprox}
            );
            TFullModel otherCallVariant = ReadModel("model_for_test.cbm");
            UNIT_ASSERT(model.ModelInfo.contains("a"));
            UNIT_ASSERT_VALUES_EQUAL(model.ModelInfo["a"], "b");
            UNIT_ASSERT_EQUAL(model, otherCallVariant);
        }

        UNIT_ASSERT_EQUAL((size_t)dataProviders.Learn->ObjectsData->GetObjectCount(), TestDocCount);
        UNIT_ASSERT_EQUAL((size_t)dataProviders.Learn->MetaInfo.GetFeatureCount(), FactorCount);

        const auto& rawObjectsData = dynamic_cast<TRawObjectsDataProvider&>(
            *(dataProviders.Learn->ObjectsData)
        );
        for (size_t j = 0; j < FactorCount; ++j) {
            UNIT_ASSERT(
                Equal<float>(
                    *((**rawObjectsData.GetFloatFeature(j)).ExtractValues(&NPar::LocalExecutor())),
                    features[j]
                )
            );
        }
    }
}


Y_UNIT_TEST_SUITE(TSplitSelectionRegressionTest) {
    Y_UNIT_TEST(SelectNewCandidateForEachLeaf) {
        TVector<TCandidatesContext> contexts(1);
        auto& context = contexts.front();
        context.CandidateList.resize(1);
        auto& candidates = context.CandidateList.front().Candidates;
        candidates.resize(1);
        candidates.front().SplitEnsemble.Type = ESplitEnsembleType::OneFeature;
        const auto select = [&](double score) {
            SetBestScore(0, {{score}}, ERandomScoreDistribution::Normal, 0, context, &candidates);
            return SelectBestSplitCandidate(contexts, [](const TCandidateInfo& candidate) {
                UNIT_ASSERT(candidate.HasBestSplit());
                return std::make_pair(candidate.BestScore.Val, candidate.BestScore.Val);
            });
        };

        auto best = select(2.0);
        UNIT_ASSERT(best.Candidate == &candidates.front());
        UNIT_ASSERT_VALUES_EQUAL(best.Score, 2.0);
        best = select(-std::numeric_limits<double>::infinity());
        UNIT_ASSERT(!best.Candidate);
        UNIT_ASSERT_VALUES_EQUAL(best.Score, MINIMAL_SCORE);
        UNIT_ASSERT(select(1.0).Candidate == &candidates.front());
        UNIT_ASSERT(!select(std::numeric_limits<double>::quiet_NaN()).Candidate);
    }

    Y_UNIT_TEST(ResetBestSplitForUnusableScores) {
        TCandidatesContext context;
        context.OneHotMaxSize = 2;
        context.PerBinaryPackMasks = {3};
        TVector<TExclusiveFeaturesBundle> bundles(1);
        bundles[0].Add(TExclusiveBundlePart(EFeatureType::Float, 0, TBoundsInBundle(0, 2)));
        context.BundlesMetaData = bundles;
        context.SelectedFeaturesInBundles = {{0}};
        TVector<TFeaturesGroup> groups(1);
        groups[0].Add(TFeaturesGroupPart(EFeatureType::Float, 0, 3));
        context.FeaturesGroupsMetaData = groups;
        context.SelectedFeaturesInGroups = {{0}};

        for (const auto type : {ESplitEnsembleType::OneFeature, ESplitEnsembleType::BinarySplits,
                               ESplitEnsembleType::ExclusiveBundle, ESplitEnsembleType::FeaturesGroup}) {
            for (const auto distribution : {ERandomScoreDistribution::Normal, ERandomScoreDistribution::Gumbel}) {
                TVector<TCandidateInfo> candidates(1);
                candidates[0].SplitEnsemble.Type = type;
                candidates[0].SplitEnsemble.BinarySplitsPackRef.PackIdx = 0;
                candidates[0].SplitEnsemble.ExclusiveFeaturesBundleRef.BundleIdx = 0;
                candidates[0].SplitEnsemble.FeaturesGroupRef.GroupIdx = 0;
                for (const auto unusable : {std::numeric_limits<double>::quiet_NaN(),
                                           -std::numeric_limits<double>::infinity(), MINIMAL_SCORE}) {
                    SetBestScore(0, {{1.0, 2.0}}, distribution, 0, context, &candidates);
                    UNIT_ASSERT(candidates[0].HasBestSplit());
                    UNIT_ASSERT_VALUES_EQUAL(candidates[0].BestBinId, 1);

                    // The same candidates are scored again for another leaf.
                    SetBestScore(0, {{unusable, unusable}}, distribution, 0, context, &candidates);
                    UNIT_ASSERT(!candidates[0].HasBestSplit());
                    UNIT_ASSERT_VALUES_EQUAL(candidates[0].BestScore.Val, MINIMAL_SCORE);

                    SetBestScore(0, {{unusable, 3.0}}, distribution, 0, context, &candidates);
                    UNIT_ASSERT_VALUES_EQUAL(candidates[0].BestBinId, 1);
                    UNIT_ASSERT_VALUES_EQUAL(candidates[0].BestScore.Val, 3.0);
                }
            }
        }
    }

    Y_UNIT_TEST(ResetBestSplitForMaskedCandidates) {
        TCandidatesContext context;
        context.PerBinaryPackMasks = {1};
        TVector<TCandidateInfo> candidates(1);
        candidates[0].SplitEnsemble.Type = ESplitEnsembleType::BinarySplits;
        candidates[0].SplitEnsemble.BinarySplitsPackRef.PackIdx = 0;
        SetBestScore(0, {{1.0, 2.0}}, ERandomScoreDistribution::Normal, 0, context, &candidates);
        UNIT_ASSERT_VALUES_EQUAL(candidates[0].BestBinId, 0);
        context.PerBinaryPackMasks = {0};
        SetBestScore(0, {{1.0, 2.0}}, ERandomScoreDistribution::Normal, 0, context, &candidates);
        UNIT_ASSERT(!candidates[0].HasBestSplit());
        UNIT_ASSERT_VALUES_EQUAL(candidates[0].BestScore.Val, MINIMAL_SCORE);
    }
}

Y_UNIT_TEST_SUITE(TShapPreparationRegressionTest) {
    Y_UNIT_TEST(RejectIndependentShapWithoutDatasets) {
        const auto model = SimpleFloatModel();
        NPar::TLocalExecutor localExecutor;
        UNIT_ASSERT_EXCEPTION_CONTAINS(
            PrepareTrees(model, nullptr, nullptr, EPreCalcShapValues::Auto, &localExecutor,
                         false, ECalcTypeShapValues::Independent),
            TCatBoostException,
            "require both an explained dataset and a reference dataset"
        );

        const TVector<double> leafWeights(model.ModelTrees->GetModelTreeData()->GetLeafValues().size(), 1.0);
        UNIT_ASSERT_EXCEPTION_CONTAINS(
            PrepareTreesWithoutIndependent(model, 10, false, leafWeights,
                                           EPreCalcShapValues::Auto, false, ECalcTypeShapValues::Independent),
            TCatBoostException,
            "require both an explained dataset and a reference dataset"
        );
    }

    Y_UNIT_TEST(RejectUnsupportedShapTypeWithoutDataset) {
        const auto model = SimpleAsymmetricModel();
        const TVector<double> leafWeights(model.ModelTrees->GetModelTreeData()->GetLeafValues().size(), 1.0);
        for (const auto calcType : {ECalcTypeShapValues::Exact, ECalcTypeShapValues::Independent}) {
            UNIT_ASSERT_EXCEPTION_CONTAINS(
                PrepareTreesWithoutIndependent(model, 10, false, leafWeights,
                                               EPreCalcShapValues::Auto, false, calcType),
                TCatBoostException,
                "supported only for symmetric trees"
            );
        }
    }
}

#include <catboost/cuda/gpu_data/compressed_index_builder.h>
#include <catboost/cuda/gpu_data/feature_layout_doc_parallel.h>

#include <catboost/libs/data/lazy_columns.h>
#include <catboost/private/libs/quantized_pool/loader.h>

#include <library/cpp/testing/unittest/registar.h>

using namespace NCatboostCuda;
using namespace NCB;

namespace {
    constexpr ui32 DocumentCount = 6;

    class TWideFeatureTestLoader : public IQuantizedPoolLoader, public IQuantizedPoolChunkLoader {
    public:
        explicit TWideFeatureTestLoader(const TPathWithScheme& pathWithScheme)
            : PathWithScheme(pathWithScheme)
        {
        }

        void LoadQuantizedPool(TLoadQuantizedPoolParameters params) override {
            CB_ENSURE(!CanLoadInChunks(params));
            Bins.clear();
            for (const auto& chunk : Chunks) {
                Bins.insert(Bins.end(), chunk.begin(), chunk.end());
            }
        }

        TQuantizedPool ExtractQuantizedPool() override {
            return GetPoolMetaInfo();
        }

        TVector<ui8> LoadQuantizedColumn(ui32 columnIdx) override {
            return LoadQuantizedColumn(columnIdx, 0, DocumentCount);
        }

        TVector<ui8> LoadQuantizedColumn(ui32 columnIdx, ui64 offset, ui64 count) override {
            CB_ENSURE(columnIdx == 0);
            CB_ENSURE(Bins.size() == DocumentCount, "Pool must be loaded before reading a column");
            CB_ENSURE(offset + count <= Bins.size());
            const auto* begin = reinterpret_cast<const ui8*>(Bins.data() + offset);
            return TVector<ui8>(begin, begin + count * sizeof(ui16));
        }

        TPathWithScheme GetPoolPathWithScheme() const override {
            return PathWithScheme;
        }

        bool CanLoadInChunks(const TLoadQuantizedPoolParameters&) const override {
            return PathWithScheme.Path == "streaming";
        }

        TQuantizedPool GetPoolMetaInfo() const override {
            TQuantizedPool pool;
            pool.DocumentCount = DocumentCount;
            pool.ColumnIndexToLocalIndex = {{0, 0}};
            pool.ColumnTypes = {EColumn::Num};
            return pool;
        }

        void LoadInChunks(
            TLoadQuantizedPoolParameters params,
            const TQuantizedPoolChunkCallback& callback
        ) override {
            CB_ENSURE(CanLoadInChunks(params));
            CB_ENSURE(Bins.empty(), "Streaming must not materialize the pool");
            ui64 offset = 0;
            for (const auto& chunk : Chunks) {
                callback({
                    /*ColumnIndex=*/0,
                    /*LocalIndex=*/0,
                    offset,
                    chunk.size(),
                    /*BitsPerDocument=*/16,
                    MakeArrayRef(reinterpret_cast<const ui8*>(chunk.data()), chunk.size() * sizeof(ui16))});
                offset += chunk.size();
            }
        }

    private:
        const TPathWithScheme PathWithScheme;
        const TVector<TVector<ui16>> Chunks = {{0, 254, 255}, {256, 300, 510}};
        TVector<ui16> Bins;
    };

    TQuantizedPoolLoaderFactory::TRegistrator<TWideFeatureTestLoader> WideFeatureTestLoaderReg(
        "quantized-wide-feature-test");

    void CheckWideFeature(const TString& mode) {
        auto deviceConfig = NCudaLib::GetDefaultDeviceRequestConfig();
        deviceConfig.DeviceConfig = "0"; // Both chunks must be written to the same device.
        auto stopCudaManagerGuard = StartCudaManager(deviceConfig);

        const TFeaturesLayout featuresLayout(1);
        const NCatboostOptions::TBinarizationOptions binarizationOptions(EBorderSelectionType::Uniform, 510);
        auto quantizedFeaturesInfo = MakeIntrusive<TQuantizedFeaturesInfo>(
            featuresLayout, TConstArrayRef<ui32>(), binarizationOptions);
        TVector<float> borders(510);
        for (ui32 i : xrange(borders.size())) {
            borders[i] = i + 0.5f;
        }
        quantizedFeaturesInfo->SetBorders(TFloatFeatureIdx(0), std::move(borders));

        const NCatboostOptions::TCatFeatureParams catFeatureOptions(ETaskType::GPU);
        const TVector<TExclusiveFeaturesBundle> bundles;
        const TBinarizedFeaturesManager featuresManager(
            catFeatureOptions, nullptr, featuresLayout, bundles, quantizedFeaturesInfo, DocumentCount);
        const auto& featureIds = featuresManager.GetFeatureManagerIdForFloatFeature(0);
        UNIT_ASSERT_VALUES_EQUAL(featureIds.size(), 2);

        TSharedCompressedIndex<TDocParallelLayout> compressedIndex;
        TSharedCompressedIndexBuilder<TDocParallelLayout> builder(compressedIndex, &NPar::LocalExecutor());
        const auto dataSetId = builder.AddDataSet(
            TBinarizationInfoProvider(featuresManager),
            TDataSetDescription("Wide lazy feature"),
            NCudaLib::TStripeMapping::SplitBetweenDevices(DocumentCount),
            featureIds);
        TLazyQuantizedFloatValuesHolder column(
            0, TPathWithScheme("quantized-wide-feature-test://" + mode), DocumentCount);
        builder.PrepareToWrite();
        builder.Write<IQuantizedFloatValuesHolder>(dataSetId, featureIds[0], 256, &column, ui16(0));
        builder.Write<IQuantizedFloatValuesHolder>(dataSetId, featureIds[1], 256, &column, ui16(255));
        builder.Finish();

        const auto& dataSet = compressedIndex.GetDataSet(dataSetId);
        TVector<ui32> index;
        dataSet.GetCompressedIndex().DeviceView(0).Read(index);
        const TVector<TVector<ui32>> expected = {
            {0, 254, 255, 255, 255, 255},
            {0, 0, 0, 1, 45, 255}};
        for (ui32 part : xrange(featureIds.size())) {
            const auto& feature = dataSet.GetTCFeature(featureIds[part]).At(0);
            TVector<ui32> bins;
            for (ui32 doc : xrange(DocumentCount)) {
                bins.push_back((index.at(feature.Offset + doc) >> feature.Shift) & feature.Mask);
            }
            UNIT_ASSERT_VALUES_EQUAL(bins, expected[part]);
        }
    }
}

Y_UNIT_TEST_SUITE(LazyCompressedIndex) {
    Y_UNIT_TEST(WideFeatureStreaming) {
        CheckWideFeature("streaming");
    }

    Y_UNIT_TEST(WideFeatureColumnLoading) {
        CheckWideFeature("column");
    }
}

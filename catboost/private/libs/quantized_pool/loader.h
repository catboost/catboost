#pragma once

#include "pool.h"
#include "serialization.h"

#include <catboost/libs/data/loader.h>
#include <catboost/private/libs/index_range/index_range.h>

#include <library/cpp/object_factory/object_factory.h>

#include <util/generic/array_ref.h>
#include <util/generic/ptr.h>
#include <util/generic/singleton.h>
#include <util/generic/ylimits.h>

#include <functional>

namespace NCB {
    struct IQuantizedPoolLoader {
        virtual ~IQuantizedPoolLoader() = default;
        virtual void LoadQuantizedPool(TLoadQuantizedPoolParameters params) = 0;
        virtual TQuantizedPool ExtractQuantizedPool() = 0;
        virtual TVector<ui8> LoadQuantizedColumn(ui32 columnIdx) = 0;
        virtual TVector<ui8> LoadQuantizedColumn(ui32 columnIdx, ui64 offset, ui64 count) = 0;
        virtual TPathWithScheme GetPoolPathWithScheme() const = 0;
    };

    struct TQuantizedPoolChunkRef {
        ui32 ColumnIndex = 0;
        ui32 LocalIndex = 0;
        ui64 DocumentOffset = 0;
        ui64 DocumentCount = 0;
        ui8 BitsPerDocument = 0;
        TConstArrayRef<ui8> Quants;
    };

    using TQuantizedPoolChunkCallback = std::function<void(const TQuantizedPoolChunkRef&)>;

    struct IQuantizedPoolChunkLoader {
        virtual ~IQuantizedPoolChunkLoader() = default;

        virtual bool CanLoadInChunks(const TLoadQuantizedPoolParameters& params) const = 0;
        virtual TQuantizedPool GetPoolMetaInfo() const = 0;

        // Данные чанка доступны только до возврата из callback.
        virtual void LoadInChunks(
            TLoadQuantizedPoolParameters params,
            const TQuantizedPoolChunkCallback& callback
        ) = 0;
    };

    class TCBQuantizedDataLoader : public IQuantizedFeaturesDatasetLoader {
    public:
        explicit TCBQuantizedDataLoader(TDatasetLoaderPullArgs&& args);

        void Do(IQuantizedFeaturesDataVisitor* visitor) override;

    private:
        struct TColumnIndexMaps {
            THashMap<size_t, size_t> ColumnIdxToFlatIdx;
            THashMap<size_t, size_t> ColumnIdxToTargetIdx;
            THashMap<size_t, size_t> ColumnIdxToBaselineIdx;
        };

        void ProcessChunk(
            const TQuantizedPoolChunkRef& chunk,
            const TColumnIndexMaps& maps,
            IQuantizedFeaturesDataVisitor* visitor) const;

        void AddChunk(
            const TQuantizedPoolChunkRef& chunk,
            EColumn columnType,
            const size_t* const multiTargetIdx,
            const size_t* flatFeatureIdx,
            const size_t* baselineIdx,
            IQuantizedFeaturesDataVisitor* visitor) const;

        void AddQuantizedFeatureChunk(
            const TQuantizedPoolChunkRef& chunk,
            const size_t flatFeatureIdx,
            IQuantizedFeaturesDataVisitor* visitor) const;

        void AddQuantizedCatFeatureChunk(
            const TQuantizedPoolChunkRef& chunk,
            const size_t flatFeatureIdx,
            IQuantizedFeaturesDataVisitor* visitor) const;

        TConstArrayRef<ui8> ClipByDatasetSubset(const TQuantizedPoolChunkRef& chunk) const;
        ui32 GetDatasetOffset(const TQuantizedPoolChunkRef& chunk) const;

        static TLoadQuantizedPoolParameters GetLoadParameters(NCB::TDatasetSubset loadSubset) {
            return {/*LockMemory*/ false, /*Precharge*/ false, loadSubset};
        }

    private:
        ui32 ObjectCount;
        TVector<bool> IsFeatureIgnored;
        THolder<IQuantizedPoolLoader> QuantizedPoolLoader;
        IQuantizedPoolChunkLoader* QuantizedPoolChunkLoader = nullptr;
        TQuantizedPool QuantizedPool;
        TPathWithScheme PairsPath;
        TPathWithScheme GraphPath;
        TPathWithScheme GroupWeightsPath;
        TPathWithScheme BaselinePath;
        TPathWithScheme TimestampsPath;
        TPathWithScheme FeatureNamesPath;
        TPathWithScheme PoolMetaInfoPath;
        TDataMetaInfo DataMetaInfo;
        EObjectsOrder ObjectsOrder;
        TDatasetSubset DatasetSubset;
    };

    using TQuantizedPoolLoaderFactory =
        NObjectFactory::TParametrizedObjectFactory<IQuantizedPoolLoader, TString, const TPathWithScheme&>;

    class TQuantizedPoolLoadersCache {
    public:
        static TAtomicSharedPtr<IQuantizedPoolLoader> GetLoader(
            const TPathWithScheme& pathWithScheme,
            TDatasetSubset loadSubset);
        static bool HaveLoader(const TPathWithScheme& pathWithScheme, TDatasetSubset loadSubset);
        static void DropAllLoaders();

    private:
        THashMap<std::pair<TPathWithScheme, TDatasetSubset>, TAtomicSharedPtr<IQuantizedPoolLoader>> Cache;
        TAdaptiveLock Lock;
        inline static TQuantizedPoolLoadersCache& GetRef() {
            return *Singleton<TQuantizedPoolLoadersCache>();
        }
        Y_DECLARE_SINGLETON_FRIEND();
    };
}

#include "fast_train.h"

#include "initialization.h"
#include "progress.h"
#include "tree_ctr_tensors.h"

#include <catboost/libs/metrics/metric.h>
#include <catboost/libs/metrics/optimal_const_for_loss.h>
#include <catboost/private/libs/algo_helpers/approx_calcer_helpers.h>
#include <catboost/private/libs/algo/helpers.h>
#include <catboost/metal/native/metal_fast.h>

#include <catboost/libs/data/objects.h>
#include <catboost/libs/data/target.h>
#include <catboost/libs/helpers/exception.h>
#include <catboost/libs/helpers/interrupt.h>
#include <catboost/libs/logging/logging.h>
#include <catboost/libs/model/model_build_helper.h>
#include <catboost/libs/model/target_classifier.h>
#include <catboost/private/libs/algo/full_model_saver.h>
#include <catboost/private/libs/algo/projection.h>
#include <catboost/private/libs/algo/tensor_search_helpers.h>
#include <catboost/private/libs/algo_helpers/error_functions.h>
#include <catboost/private/libs/options/enum_helpers.h>
#include <catboost/private/libs/quantization/grid_creator.h>
#include <catboost/private/libs/quantization/utils.h>
#include <catboost/private/libs/feature_estimator/feature_estimator.h>
#include <catboost/private/libs/target/classification_target_helper.h>

#include <library/cpp/threading/local_executor/local_executor.h>

#include <util/generic/algorithm.h>
#include <util/generic/cast.h>
#include <util/generic/hash.h>
#include <util/generic/map.h>
#include <util/generic/set.h>
#include <util/random/fast.h>
#include <util/random/shuffle.h>
#include <util/system/env.h>
#include <util/stream/format.h>
#include <util/string/builder.h>
#include <util/system/hp_timer.h>

#include <atomic>
#include <functional>
#include <mutex>
#include <queue>
#include <util/system/info.h>
#include <cmath>
#include <cstring>
#include <limits>

namespace NCB {
namespace {
    using NCBMetalFast::TBlockDesc;
    using NCBMetalFast::TGpu;
    using NCBMetalFast::TJob;
    using NCBMetalFast::TLevelParams;
    using NCBMetalFast::TReduce;
    using NCBMetalFast::TileRows;

    constexpr ui32 ChunkRows = 4096;
    constexpr double HistogramQuanta = 131072.0;  // 2^17 per row, at most 8192 rows per tile
    constexpr ui64 EmptyKey = ~ui64(0);

    inline ui64 Mix64(ui64 x) {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }

    // Thrown while preparing when this engine cannot take the job after all (size,
    // device); the caller then leaves the training to the general engine.
    struct TFastUnavailable {
        TString Reason;
    };

    // Uniform in (0, 1].
    inline double UniformFromHash(ui64 hash) {
        return (double(hash >> 11) + 1.0) * (1.0 / 9007199254740993.0);
    }

    // Each index is claimed on demand, so fast and slow cores share work unevenly.
    template <class F>
    void DynamicFor(NPar::ILocalExecutor* executor, ui32 count, F&& body) {
        if (count == 1) {
            body(0);
        } else if (count) {
            // An exception must not escape on a worker thread (that terminates the
            // process) nor unwind this frame while workers still use it: keep the
            // first one and rethrow it after every index has finished.
            std::exception_ptr failure;
            std::atomic<bool> failed{false};
            executor->ExecRange([&](int index) {
                if (failed.load(std::memory_order_relaxed)) return;
                try {
                    body(index);
                } catch (...) {
                    if (!failed.exchange(true)) failure = std::current_exception();
                }
            }, 0, static_cast<int>(count), NPar::TLocalExecutor::WAIT_COMPLETE);
            if (failed) std::rethrow_exception(failure);
        }
    }

    template <class F>
    void ParallelRanges(NPar::ILocalExecutor* executor, ui64 count, ui64 block, F&& body) {
        if (!count) return;
        const ui32 blocks = static_cast<ui32>((count + block - 1) / block);
        if (blocks == 1) {
            body(ui64(0), count, ui32(0));
            return;
        }
        DynamicFor(executor, blocks, [&](int index) {
            const ui64 begin = ui64(index) * block;
            body(begin, Min(count, begin + block), ui32(index));
        });
    }

    struct TCtrSpec {
        ECtrType Type = ECtrType::Borders;
        ui32 TargetBorderIdx = 0;
        float PriorNum = 0;
        float PriorDenom = 1;
        ui32 BorderCount = 15;
    };

    struct TColumn {
        enum EKind : ui8 { Float, OneHot, Ctr, Estimated };
        EKind Kind = Float;
        ui32 Bins = 0;
        int Feature = -1;          // float or categorical model index, or estimated feature slot
        ui32 Task = 0;             // CTR: projection inside the owning pack
        TCtrSpec Spec;             // CTR configuration
        TVector<float> Borders;    // CTR value borders
        ui32 Base = 0;             // float: index of this column's first border (see WideFloatPart)
        // Position among the features before packing (1-based; 0 for generated CTR
        // columns, which are ranked in generation order after all of these). Equal
        // scores and the per-feature score noise go by it, so the bit width a
        // column happens to be stored at does not change the model.
        ui32 Order = 0;
        ui32 NoiseOrder = 0;  // static columns only, shared by slices of the same feature
    };

    struct TCtrTask {
        TFeatureCombination Combination;
        ui32 Cat = 0;                              // slot in the CTR category list
        const TVector<TCtrSpec>* Specs = nullptr;
    };

    struct TBlock {
        ui32 Bits = 8;
        ui32 Words = 0;
        bool Remapped = false;
        ui32 BufferId = 0;
        ui32* Data = nullptr;
        i32 GpuId = -1;
        ui64 Serial = 0;           // identity that survives the block's memory being reused
        bool HasParent = false;
        bool Launched = false;     // the coming level's GPU work is already submitted
        TVector<TColumn> Columns;
        const TVector<TCtrTask>* Tasks = nullptr;

        inline ui32 Read(ui64 row, ui32 column) const {
            const ui32 perWord = 32 / Bits;
            return (Data[row * Words + column / perWord] >> ((column % perWord) * Bits)) & ((1u << Bits) - 1u);
        }
        inline void Write(ui64 row, ui32 column, ui32 value) {
            const ui32 perWord = 32 / Bits;
            Data[row * Words + column / perWord] |= value << ((column % perWord) * Bits);
        }
    };

    struct TPack {
        TVector<TCtrTask> Tasks;
        TVector<TBlock> Blocks;
    };

    struct TCtrCat {
        int CatIndex = -1;
        ui32 Card = 0;
        ui32 Width = 4;
        TVector<ui8> V8;
        TVector<ui16> V16;
        TVector<ui32> V32;

        void Set(TVector<ui32>&& values, ui32 card) {
            Card = card;
            if (card <= 256) {
                Width = 1;
                V8.assign(values.begin(), values.end());
            } else if (card <= 65536) {
                Width = 2;
                V16.assign(values.begin(), values.end());
            } else {
                Width = 4;
                V32 = std::move(values);
            }
        }
        inline ui32 Get(ui64 row) const {
            return Width == 1 ? V8[row] : Width == 2 ? V16[row] : V32[row];
        }
    };

    // Per-projection statistics: [count, #(class > 0), #(class > 1), ...].
    struct TCtrTable {
        bool Hash = false;
        ui64 Mask = 0;
        ui32 Stride = 2;
        TVector<ui64> Keys;
        TVector<ui32> Stats;
        TVector<ui32> EvalCounts;   // only for counter_calc_method=Full

        void Init(ui64 directSize, ui64 allRows, ui32 stride) {
            Stride = stride;
            const ui64 directLimit = Max<ui64>(2 * allRows, 1u << 16);
            if (directSize <= directLimit) {
                Hash = false;
                Stats.assign(directSize * stride, 0);
            } else {
                Hash = true;
                ui64 capacity = 1024;
                while (capacity < 2 * allRows) capacity <<= 1;
                Mask = capacity - 1;
                Keys.assign(capacity, EmptyKey);
                Stats.assign(capacity * stride, 0);
            }
        }
        inline ui64 Find(ui64 key) {
            if (!Hash) return key;
            ui64 slot = Mix64(key) & Mask;
            while (Keys[slot] != key) {
                if (Keys[slot] == EmptyKey) {
                    Keys[slot] = key;
                    break;
                }
                slot = (slot + 1) & Mask;
            }
            return slot;
        }
        ui64 Entries() const { return Stats.size() / Stride; }
    };

    struct TSelectedSplit {
        TBlock* Block = nullptr;
        ui32 Column = 0;
        ui32 Bin = 0;
        ui64 Serial = 0;
    };

    class TFastTrainer {
    public:
        TFastTrainer(const NCatboostOptions::TCatBoostOptions& options,
                     const TTrainingDataProviders& data,
                     const TMaybe<TCustomObjectiveDescriptor>& objectiveDescriptor,
                     NPar::ILocalExecutor* executor)
            : Options(options)
            , Data(data)
            , Executor(executor)
            , Calcer(BuildError(options, objectiveDescriptor))
        {
            ThreadCount = Max<ui32>(1, executor->GetThreadCount() + 1);
            Profile = !GetEnv("CATBOOST_METAL_FAST_PROFILE").empty();
            if (const TString words = GetEnv("CATBOOST_METAL_FAST_BLOCK_WORDS")) CtrBlockWords = Max<ui32>(1, FromString<ui32>(words));
        }

        ~TFastTrainer() {
            // Buffers are owned by the GPU object.
        }

        // --- setup -------------------------------------------------------------------------

        void Prepare() {
            const auto& learn = *Data.Learn;
            const auto& objects = *learn.ObjectsData;
            const auto& layout = *objects.GetFeaturesLayout();
            const auto& quantized = *objects.GetQuantizedFeaturesInfo();
            LearnRows = learn.GetObjectCount();
            AllRows = LearnRows;
            for (const auto& test : Data.Test) {
                EvalOffsets.push_back(AllRows);
                AllRows += test->GetObjectCount();
            }
            if (!LearnRows || AllRows >= (ui64(1) << 31)) throw TFastUnavailable{"row count is out of range"};
            const auto& tree = Options.ObliviousTreeOptions.Get();
            const auto& cat = Options.CatFeatureParams.Get();
            Depth = tree.MaxDepth;
            Greedy = tree.GrowPolicy.Get() == EGrowPolicy::Lossguide;
            MaxLeaves = Greedy ? Max<ui32>(1, tree.MaxLeaves.Get()) : 0;
            MinDataInLeaf = tree.MinDataInLeaf.Get();
            const EScoreFunction scoreFunction = tree.ScoreFunction.Get();
            NewtonScore = scoreFunction == EScoreFunction::NewtonL2 || scoreFunction == EScoreFunction::NewtonCosine;
            CosineScore = scoreFunction == EScoreFunction::Cosine || scoreFunction == EScoreFunction::NewtonCosine;
            {
                // Losses without curvature have nothing to weigh rows by: their Newton
                // scores are the plain ones.
                const ELossFunction loss = Options.LossFunctionDescription->GetLossFunction();
                if (loss == ELossFunction::MAE || loss == ELossFunction::Quantile || loss == ELossFunction::MAPE ||
                    loss == ELossFunction::LogLinQuantile) NewtonScore = false;
            }
            if (const TString work = GetEnv("CATBOOST_METAL_FAST_GREEDY_GPU_WORK")) GreedyGpuWork = FromString<ui64>(work);
            // Like the CUDA trainer, trees grown leaf by leaf use no CTR combinations.
            const ui32 tensorComplexity = Greedy ? 1 : cat.MaxTensorComplexity.Get();
            DocParallelCtrRules = tensorComplexity <= 1 ||
                Options.BoostingOptions->DataPartitionType.Get() == EDataPartitionType::DocParallel;
            // A leaf-wise tree keeps its histograms on the host; the GPU needs one slot.
            HistSlots = Greedy ? 1 : ui32(1) << (Depth - 1);
            {
                // Histogram memory grows with the slot count, so deep trees keep a
                // bounded number of slots and run their last levels as leaf tiles.
                ui64 cells = 0;
                for (const auto& feature : CreateFloatFeatures(layout, quantized)) cells += feature.Borders.size() + 1;
                cells += ui64(layout.GetCatFeatureCount()) * 16 * 4 * 4;
                const ui64 memory = NSystemInfo::TotalMemorySize();
                const ui64 budget = memory / 8;
                // Leaves of more than one tile of rows also use a scratch slot per tile.
                const ui64 scratch = 2 * (LearnRows / NCBMetalFast::TileRows) + 4;
                ui32 cap = 4096;
                while (cap > 64 && (ui64(cap) + scratch) * cells * 8 > budget) cap >>= 1;
                const ui64 features = layout.GetExternalFeatureCount();
                const ui64 needed = (Min<ui64>(cap, HistSlots) + scratch) * cells * 8 + AllRows * (features + 16);
                if (needed > memory / 4 * 3) {
                    throw TFastUnavailable{TStringBuilder() << "the data needs about " << (needed >> 20)
                        << " MiB of histogram and feature buffers, more than this machine can share with the GPU"};
                }
                if (const TString slots = GetEnv("CATBOOST_METAL_FAST_MAX_SLOTS")) {
                    cap = Max<ui32>(2, FastClp2(FromString<ui32>(slots)));
                }
                HistSlots = Min(HistSlots, cap);
            }
            std::string error;
            Gpu = TGpu::Create(LearnRows, HistSlots, &error);
            if (!Gpu) throw TFastUnavailable{TString("GPU initialization failed: ") + error};
            Gpu->SetProfilePhases(!GetEnv("CATBOOST_METAL_FAST_GPU_PROFILE").empty());

            AllFloatFeatures = CreateFloatFeatures(layout, quantized);
            AllCatFeatures = CreateCatFeatures(layout);
            PerfectToHashed = objects.GetQuantizedFeaturesInfo()->CalcPerfectHashedToHashedCatValuesMap(Executor);

            const auto targets = learn.TargetData->GetTarget();
            CB_ENSURE(targets && targets->size() == 1, "Metal fast training requires one target column");
            Targets = (*targets)[0];
            Weights = GetWeights(*learn.TargetData);
            SumWeights = 0;
            if (Weights.empty()) {
                SumWeights = LearnRows;
            } else {
                for (float weight : Weights) SumWeights += weight;
                // Weights are accumulated as integers of 17 bits. When a few rows
                // outweigh the bulk of the sample by more than that, the bulk would
                // be left with a fraction of a quantum per row: such data trains on
                // the general engine, which sums weights in floating point.
                float largest = 0;
                for (float weight : Weights) largest = Max(largest, weight);
                if (largest > 0) {
                    const double factor = HistogramQuanta / largest;
                    ui64 coarse = 0, positive = 0, belowOne = 0;
                    double coarseQuanta = 0;
                    for (float weight : Weights) {
                        if (!(weight > 0)) continue;
                        ++positive;
                        const double quanta = weight * factor;
                        // Intermediate weights can hide an entire low-weight
                        // population in the average. Count rows that can vanish.
                        belowOne += quanta < 1.0;
                        if (quanta < 128.0) {
                            ++coarse;
                            coarseQuanta += quanta;
                        }
                    }
                    if (belowOne * 100 > positive || (coarse * 100 > positive && coarseQuanta < 8.0 * coarse)) {
                        throw TFastUnavailable{"the sample weights span more than the fast engine's 17-bit weight range"};
                    }
                }
            }

            // Static row-space columns.
            struct TSource {
                TColumn Column;
                TVector<ui8> Values;
            };
            TVector<TSource> sources;
            for (ui32 i = 0; i < AllFloatFeatures.size(); ++i) {
                const auto& feature = AllFloatFeatures[i];
                if (!layout.GetExternalFeatureMetaInfo(feature.Position.FlatIndex).IsAvailable || feature.Borders.empty()) continue;
                // Like the CUDA trainer, a feature with more than 255 borders becomes
                // several byte columns of up to 255 borders each: part p holds
                // clamp(bin - 255 p, 0, borders in the part), so "value > b" in part p
                // is the split at border 255 p + b.
                const ui32 borderCount = feature.Borders.size();
                const ui32 parts = (borderCount + WideFloatPart - 1) / WideFloatPart;
                const ui32 first = sources.size();
                for (ui32 part = 0; part < parts; ++part) {
                    TSource source;
                    source.Column.Kind = TColumn::Float;
                    source.Column.Feature = i;
                    source.Column.Base = part * WideFloatPart;
                    source.Column.Bins = Min(WideFloatPart, borderCount - part * WideFloatPart) + 1;
                    source.Values.yresize(AllRows);
                    sources.push_back(std::move(source));
                }
                ForEachProvider([&](const TQuantizedObjectsDataProvider& provider, ui64 offset) {
                    const auto holder = provider.GetFloatFeature(feature.Position.Index);
                    CB_ENSURE(holder, "An available numeric feature has no quantized values");
                    const auto values = (*holder)->ExtractValues<ui16>(Executor);
                    TConstArrayRef<ui16> ref = values;
                    for (ui32 part = 0; part < parts; ++part) {
                        auto& source = sources[first + part];
                        const ui32 base = source.Column.Base, top = source.Column.Bins - 1;
                        ParallelRanges(Executor, ref.size(), 65536, [&](ui64 begin, ui64 end, ui32) {
                            for (ui64 row = begin; row < end; ++row) {
                                const ui32 bin = Min<ui32>(ref[row], borderCount);
                                source.Values[offset + row] = static_cast<ui8>(bin > base ? Min(bin - base, top) : 0);
                            }
                        });
                    }
                });
            }
            // Text and embedding features enter as estimated numeric columns. Offline
            // estimators (bag of words, ...) are static; online ones (naive Bayes,
            // BM25, ...) depend on the permutation and are prepared below.
            AllTextFeatures = CreateTextFeatures(layout);
            AllEmbeddingFeatures = CreateEmbeddingFeatures(layout);
            const bool hasEstimators = Data.FeatureEstimators && !Data.FeatureEstimators->Empty();
            if (hasEstimators) {
                TVector<TEstimatedSource> estimated;
                ComputeEstimatedFeatures(false, nullptr, &estimated);
                for (auto& item : estimated) {
                    TSource source;
                    source.Column.Kind = TColumn::Estimated;
                    source.Column.Feature = item.Slot;
                    source.Column.Bins = EstimatedFeatures[item.Slot].Borders.size() + 1;
                    source.Column.Borders = EstimatedFeatures[item.Slot].Borders;
                    source.Values = std::move(item.Values);
                    sources.push_back(std::move(source));
                }
            }
            TVector<int> eligibleCats;
            for (ui32 i = 0; i < AllCatFeatures.size(); ++i) {
                const auto& feature = AllCatFeatures[i];
                if (!layout.GetExternalFeatureMetaInfo(feature.Position.FlatIndex).IsAvailable) continue;
                const ui32 catIndex = feature.Position.Index;
                const auto counts = quantized.GetUniqueValuesCounts(TCatFeatureIdx(catIndex));
                CatUniqueValues[catIndex] = counts.OnAll;
                if (counts.OnAll <= 1) continue;
                TVector<ui32> values(AllRows);
                ui32 maxValue = 0;
                ForEachProvider([&](const TQuantizedObjectsDataProvider& provider, ui64 offset) {
                    const auto holder = provider.GetCatFeature(catIndex);
                    CB_ENSURE(holder, "An available categorical feature has no quantized values");
                    const auto extracted = (*holder)->ExtractValues<ui32>(Executor);
                    TConstArrayRef<ui32> ref = extracted;
                    for (ui64 row = 0; row < ref.size(); ++row) {
                        values[offset + row] = ref[row];
                        maxValue = Max(maxValue, ref[row]);
                    }
                });
                const ui32 card = Max<ui32>(counts.OnAll, maxValue + 1);
                if (card <= cat.OneHotMaxSize && card <= 256) {
                    TSource source;
                    source.Column.Kind = TColumn::OneHot;
                    source.Column.Feature = catIndex;
                    source.Column.Bins = card;
                    source.Values.assign(values.begin(), values.end());
                    sources.push_back(std::move(source));
                } else {
                    CatSlot[catIndex] = CtrCats.size();
                    CtrCats.emplace_back();
                    CtrCats.back().CatIndex = catIndex;
                    CtrCats.back().Set(std::move(values), card);
                    eligibleCats.push_back(catIndex);
                }
            }
            {
                TVector<std::pair<TColumn, const TVector<ui8>*>> columns;
                ui32 noiseOrder = 0;
                for (auto& source : sources) {
                    // A wide float has several consecutive columns. Keep their
                    // tie order, but consume just one random draw for the feature.
                    if (source.Column.Kind != TColumn::Float || source.Column.Base == 0) ++noiseOrder;
                    source.Column.NoiseOrder = noiseOrder;
                    columns.emplace_back(source.Column, &source.Values);
                }
                ExtraFloatSlices = columns.size() - noiseOrder;
                PackColumns(columns, &StaticBlocks, 0);
                StaticColumnCount = columns.size();
            }
            for (auto& block : StaticBlocks) {
                for (ui32 column = 0; column < block.Columns.size(); ++column) {
                    const auto& info = block.Columns[column];
                    if (info.Kind == TColumn::Float) {
                        FloatColumn[FloatKey(info.Feature, info.Base / WideFloatPart)] = {&block, column};
                    } else if (info.Kind == TColumn::OneHot) {
                        OneHotColumn[info.Feature] = {&block, column};
                    }
                }
                RegisterBlock(&block);
            }

            // Categorical statistics.
            if (!CtrCats.empty()) {
                const auto borders = BuildBorders(Targets, static_cast<ui32>(Options.RandomSeed.Get()), cat.TargetBinarization.Get());
                TargetClassifier = TTargetClassifier(borders, 0);
                TargetBorders = borders.size();
                TargetClass.yresize(LearnRows);
                ParallelRanges(Executor, LearnRows, 65536, [&](ui64 begin, ui64 end, ui32) {
                    for (ui64 row = begin; row < end; ++row) {
                        TargetClass[row] = static_cast<ui8>(TargetClassifier.GetTargetClass(Targets[row]));
                    }
                });
                FullCounters = cat.CounterCalcMethod == ECounterCalc::Full && AllRows > LearnRows;
                TreeSpecs = MakeSpecs(cat.CombinationCtrs.Get());
                const auto defaultSpecs = MakeSpecs(cat.SimpleCtrs.Get());
                SimpleSpecs.resize(CtrCats.size());
                for (ui32 slot = 0; slot < CtrCats.size(); ++slot) {
                    const ui32 flat = layout.GetExternalFeatureIdx(CtrCats[slot].CatIndex, EFeatureType::Categorical);
                    const auto perFeature = cat.PerFeatureCtrs->find(flat);
                    SimpleSpecs[slot] = perFeature == cat.PerFeatureCtrs->end() ? defaultSpecs : MakeSpecs(perFeature->second);
                }
                BuildFastSpecs(&TreeSpecs);
                for (const auto& specs : SimpleSpecs) BuildFastSpecs(&specs);
                const bool ordered = objects.GetOrder() == EObjectsOrder::Ordered;
                const ui32 permutations = ordered ? 1 : Max<ui32>(1, Options.BoostingOptions->PermutationCount.Get());
                Orders.resize(permutations);
                PositionOfRow.resize(permutations);
                PositionBuffers.resize(permutations);
                SimplePacks.resize(permutations);
                CatIndexes.resize(permutations);
                PosValues.resize(permutations);
                CountShift = 0;
                while (32768 + (ui64(32767) << CountShift) < AllRows) ++CountShift;
                CatIndexBudget = NSystemInfo::TotalMemorySize() / 5;
                for (ui32 p = 0; p < permutations; ++p) {
                    auto& order = Orders[p];
                    order.yresize(LearnRows);
                    Iota(order.begin(), order.end(), ui32(0));
                    if (!ordered) {
                        TFastRng64 rng(Options.RandomSeed.Get() + 0x51ED270Bull * (p + 1));
                        Shuffle(order.begin(), order.end(), rng);
                    }
                    PositionOfRow[p] = static_cast<ui32*>(Gpu->NewBuffer(AllRows * sizeof(ui32), &PositionBuffers[p]));
                    for (ui32 position = 0; position < LearnRows; ++position) PositionOfRow[p][order[position]] = position;
                    for (ui64 row = LearnRows; row < AllRows; ++row) PositionOfRow[p][row] = row;
                    TVector<TCtrTask> tasks;
                    for (ui32 slot = 0; slot < CtrCats.size(); ++slot) {
                        if (SimpleSpecs[slot].empty()) continue;
                        TCtrTask task;
                        task.Combination.CatFeatures.push_back(CtrCats[slot].CatIndex);
                        task.Cat = slot;
                        task.Specs = &SimpleSpecs[slot];
                        tasks.push_back(std::move(task));
                    }
                    SimplePacks[p] = MakeHolder<TPack>();
                    GeneratePack(std::move(tasks), nullptr, 1, p, SimplePacks[p].Get());
                }
                if (tensorComplexity > 1 && !TreeSpecs.empty()) {
                    Scheduler = MakeHolder<TMetalTreeCtrTensorScheduler>(eligibleCats, tensorComplexity);
                } else {
                    // Only combinations rebuild CTR packs during training; without
                    // them the per-permutation category indexes are no longer needed.
                    for (auto& indexes : CatIndexes) TVector<TCatIndex>().swap(indexes);
                    for (auto& values : PosValues) TVector<TVector<ui8>>().swap(values);
                }
            } else {
                // Without CTRs the permutations only matter to online estimators.
                bool online = false;
                if (hasEstimators) {
                    Data.FeatureEstimators->ForEach([&](TEstimatorId id, const TFeatureEstimatorPtr& estimator) {
                        online |= id.IsOnline && estimator->FeaturesMeta().FeaturesCount > 0;
                    });
                }
                const bool ordered = objects.GetOrder() == EObjectsOrder::Ordered;
                const ui32 permutations = online && !ordered ? Max<ui32>(1, Options.BoostingOptions->PermutationCount.Get()) : 1;
                Orders.resize(permutations);
                for (ui32 p = 0; p < permutations; ++p) {
                    Orders[p].yresize(LearnRows);
                    Iota(Orders[p].begin(), Orders[p].end(), ui32(0));
                    if (online && !ordered) {
                        TFastRng64 rng(Options.RandomSeed.Get() + 0x51ED270Bull * (p + 1));
                        Shuffle(Orders[p].begin(), Orders[p].end(), rng);
                    }
                }
                PositionOfRow.resize(permutations, nullptr);
                PositionBuffers.resize(permutations, 0);
                SimplePacks.resize(permutations);
            }
            if (hasEstimators) {
                EstimatedBlocks.resize(Orders.size());
                for (ui32 p = 0; p < Orders.size(); ++p) {
                    TVector<TEstimatedSource> estimated;
                    ComputeEstimatedFeatures(true, &Orders[p], &estimated);
                    TVector<std::pair<TColumn, const TVector<ui8>*>> columns;
                    for (auto& item : estimated) {
                        const auto& feature = EstimatedFeatures[item.Slot];
                        TColumn column;
                        column.Kind = TColumn::Estimated;
                        column.Feature = item.Slot;
                        column.Bins = feature.Borders.size() + 1;
                        column.Borders = feature.Borders;
                        columns.emplace_back(std::move(column), &item.Values);
                    }
                    PackColumns(columns, &EstimatedBlocks[p], StaticColumnCount);
                }
            }

            if (Greedy) {
                // Every leaf that can still be split keeps a histogram on the host.
                ui64 cells = 0;
                auto count = [&](const TVector<TBlock>& blocks) {
                    for (const auto& block : blocks) {
                        for (const auto& column : block.Columns) cells += Max<ui32>(column.Bins, 1);
                    }
                };
                count(StaticBlocks);
                if (!EstimatedBlocks.empty()) count(EstimatedBlocks[0]);
                if (!SimplePacks.empty() && SimplePacks[0]) count(SimplePacks[0]->Blocks);
                const ui64 live = Min<ui64>(MaxLeaves, LearnRows / Max<ui64>(2, ui64(MinDataInLeaf) + 1) + 1);
                if (live * cells * 16 > NSystemInfo::TotalMemorySize() / 4) {
                    throw TFastUnavailable{TStringBuilder() << "leaf-wise histograms would need about "
                        << ((live * cells * 16) >> 20) << " MiB"};
                }
            }
            LeafOf.assign(AllRows, 0);
            PureGroup.assign(AllRows, 0);
            SplitBit.yresize(AllRows);
            Approx.yresize(AllRows);
            Der1.yresize(LearnRows);
            Der2.yresize(LearnRows);
            SegBegin.yresize(ui64(2) << Depth);
            SegEnd.yresize(ui64(2) << Depth);
        }

        ui32 PermutationCount() const { return Orders.size(); }
        bool IsGreedy() const { return Greedy; }
        ui64 GetLearnRows() const { return LearnRows; }
        ui64 GetAllRows() const { return AllRows; }
        const TVector<ui64>& GetEvalOffsets() const { return EvalOffsets; }
        const TVector<double>& GetApprox() const { return Approx; }
        const TVector<TFloatFeature>& GetFloatFeatures() const { return AllFloatFeatures; }
        const TVector<TCatFeature>& GetCatFeatures() const { return AllCatFeatures; }
        const TVector<TTextFeature>& GetTextFeatures() const { return AllTextFeatures; }
        const TVector<TEmbeddingFeature>& GetEmbeddingFeatures() const { return AllEmbeddingFeatures; }
        const TPerfectHashedToHashedCatValuesMap& GetPerfectToHashed() const { return PerfectToHashed; }
        THashMap<TFeatureCombination, TProjection>& GetProjections() { return Projections; }
        TVector<TTargetClassifier> GetTargetClassifiers() const { return {TargetClassifier}; }
        TString DeviceName() const { return TString(Gpu->DeviceName()); }
        ui64 KernelDispatches() const { return Gpu->KernelDispatches(); }
        double GpuSeconds() const { return Gpu->GpuSeconds(); }
        ui64 GpuBytes() const { return Gpu->AllocatedBytes(); }

        void SetBias(double bias) {
            Fill(Approx.begin(), Approx.end(), bias);
            auto add = [&](const TTrainingDataProvider& provider, ui64 offset) {
                const auto baseline = provider.TargetData->GetBaseline();
                if (!baseline) return;
                CB_ENSURE(baseline->size() == 1 && (*baseline)[0].size() == provider.GetObjectCount(),
                    "Metal fast training expects a one-dimensional baseline");
                for (ui64 row = 0; row < (*baseline)[0].size(); ++row) Approx[offset + row] += (*baseline)[0][row];
            };
            add(*Data.Learn, 0);
            for (ui32 test = 0; test < Data.Test.size(); ++test) add(*Data.Test[test], EvalOffsets[test]);
        }

        // Check before starting progress, while falling back is still possible.
        // Opposing outliers can cancel exactly in a histogram yet determine its
        // scale. If most nonzero RMSE gradients can round to zero, a split can
        // depend almost entirely on the rounding draws.
        bool NeedsHigherGradientPrecision() const {
            if (Options.LossFunctionDescription->GetLossFunction() != ELossFunction::RMSE) return false;
            auto magnitude = [&](ui64 row) {
                return std::fabs(Targets[row] - Approx[row]) * (Weights.empty() ? 1.0 : Weights[row]);
            };
            double largest = 0;
            for (ui64 row = 0; row < LearnRows; ++row) largest = Max(largest, magnitude(row));
            if (largest == 0) return false;
            const double quantum = largest / HistogramQuanta;
            ui64 small = 0, nonzero = 0;
            for (ui64 row = 0; row < LearnRows; ++row) {
                const double value = magnitude(row);
                if (value > 0) {
                    ++nonzero;
                    small += value < quantum;
                }
            }
            return small * 2 > nonzero;
        }

        // --- one boosting iteration --------------------------------------------------------

        void TrainTree(ui32 iteration, TVector<TModelSplit>* splits, TVector<double>* leafValues, TVector<double>* leafWeights) {
            const auto& tree = Options.ObliviousTreeOptions.Get();
            const double learningRate = Options.BoostingOptions->LearningRate.Get();
            const ui64 seed = Mix64(Options.RandomSeed.Get() * 0x2545F4914F6CDD1Dull + iteration);
            THPTimer timer;
            const ui32 permutation = PermutationCount() > 1 ? Mix64(seed ^ 0xA5A5) % PermutationCount() : 0;
            const auto& order = Orders[permutation];
            if (PositionBuffers[permutation]) Gpu->SetRemap(PositionBuffers[permutation]);
            CurrentPosition = PositionOfRow[permutation];
            CurrentPermutation = permutation;

            ComputeDerivatives({});
            const double l2 = tree.L2Reg.Get() * (SumWeights / LearnRows);
            PrepareGradients(seed, order);
            Times[0] += timer.PassedReset();

            ui32* index = Gpu->RowIndex();
            std::memcpy(index, order.data(), LearnRows * sizeof(ui32));
            SegBegin[0] = 0;
            SegEnd[0] = LearnRows;
            ParallelRanges(Executor, AllRows, 262144, [&](ui64 begin, ui64 end, ui32) {
                std::memset(LeafOf.data() + begin, 0, (end - begin) * sizeof(ui32));
                std::memset(PureGroup.data() + begin, 0, (end - begin) * sizeof(ui32));
            });
            PureBits = 0;
            if (Scheduler) Scheduler->BeginTree();
            TVector<TBlock*> active;
            for (auto& block : StaticBlocks) active.push_back(&block);
            if (!EstimatedBlocks.empty()) {
                for (auto& block : EstimatedBlocks[permutation]) {
                    RegisterBlock(&block);
                    active.push_back(&block);
                }
            }
            if (SimplePacks[permutation]) {
                for (auto& block : SimplePacks[permutation]->Blocks) {
                    RegisterBlock(&block);
                    active.push_back(&block);
                }
            }
            for (TBlock* block : active) block->HasParent = false;
            TVector<TSelectedSplit> selected;
            splits->clear();
            const double modelLength = double(iteration) * learningRate;
            const double modelLeft = std::exp(std::log(double(LearnRows)) - modelLength);
            const float noise = static_cast<float>(tree.RandomStrength.Get() * DerivativeStDev * modelLeft / (1.0 + modelLeft));
            const float rsm = tree.Rsm.Get();

            ui32 depth = 0;
            ui32 leafCount = 0;
            if (Greedy) leafCount = GrowGreedyTree(active, seed, l2, rsm);
            for (; !Greedy && depth < Depth; ++depth) {
                const ui32 leaves = ui32(1) << depth;
                TLevelParams params;
                params.Leaves = leaves;
                params.L2 = static_cast<float>(l2);
                params.Cosine = CosineScore;
                params.GradientScale = GradientScale;
                params.WeightScale = WeightScale;
                params.NoiseStDev = 0.0f;   // noise is per feature and applied on the host below
                params.Seed = static_cast<ui32>(Mix64(seed + depth * 7919));
                if (leaves <= HistSlots) {
                    bool needFull = false, needSmall = false;
                    for (TBlock* block : active) {
                        if (block->Launched) {
                            block->Launched = false;
                            continue;
                        }
                        if (block->HasParent && depth > 0) {
                            params.SmallBlocks.push_back(block->GpuId);
                            needSmall = true;
                        } else {
                            params.FullBlocks.push_back(block->GpuId);
                            needFull = true;
                        }
                    }
                    if (AheadReady) {
                        // The job tables of this level were built when its first
                        // blocks were submitted, and are in use.
                        params.FullJobs = Ahead.FullJobs;
                        params.FullReduces = Ahead.FullReduces;
                        params.SmallJobs = Ahead.SmallJobs;
                        params.SmallReduces = Ahead.SmallReduces;
                    } else {
                        if (needFull) BuildJobs(0, leaves, false, &params.FullJobs, &params.FullReduces);
                        if (needSmall) BuildJobs(0, leaves, true, &params.SmallJobs, &params.SmallReduces);
                    }
                    Times[1] += timer.PassedReset();
                    if (needFull || needSmall) Gpu->BeginLevel(params);
                    Gpu->FinishLevels();
                    AheadReady = false;
                    Times[2] += timer.PassedReset();
                } else {
                    for (TBlock* block : active) params.FullBlocks.push_back(block->GpuId);
                    params.Leaves = HistSlots;
                    for (ui32 first = 0; first < leaves; first += HistSlots) {
                        BuildJobs(first, HistSlots, false, &params.FullJobs, &params.FullReduces);
                        params.Accumulate = first > 0;
                        params.Finalize = first + HistSlots >= leaves;
                        Times[1] += timer.PassedReset();
                        Gpu->RunLevel(params);
                        Times[2] += timer.PassedReset();
                    }
                }
                for (TBlock* block : active) block->HasParent = true;

                const TVector<TVector<float>> ctrWeights = CtrScoreWeights(active);

                // Best candidate over all active blocks.
                double bestScore = -std::numeric_limits<double>::infinity();
                TSelectedSplit best;
                ui64 featureOrdinal = 0, bestOrdinal = 0;
                for (ui32 blockIndex = 0; blockIndex < active.size(); ++blockIndex) {
                    TBlock* block = active[blockIndex];
                    const float* scores = Gpu->Scores(block->GpuId);
                    const ui32* offsets = Gpu->CellOffsets(block->GpuId);
                    for (ui32 column = 0; column < block->Columns.size(); ++column) {
                        const auto& info = block->Columns[column];
                        ++featureOrdinal;
                        const ui64 ordinal = info.Order ? info.Order : featureOrdinal;
                        if (info.Bins < 2) continue;
                        if (rsm < 1.0f && !FeatureSampled(seed, *block, info, rsm)) continue;
                        const ui32 candidates = info.Kind == TColumn::OneHot ? (info.Bins == 2 ? 1 : info.Bins) : info.Bins - 1;
                        const float* values = scores + 4 * ui64(offsets[column]);
                        const bool cosine = params.Cosine;
                        auto scoreOf = [values, cosine](ui32 bin) {
                            const float* cell = values + 4 * bin;
                            const double numerator = double(cell[0]) + cell[1];
                            if (!cosine) return numerator;
                            return numerator / std::sqrt(double(cell[2]) + cell[3] + 1e-30);
                        };
                        // Like the CUDA trainer: one normal draw per feature and level
                        // (Cosine score only), so the noise reorders features and never
                        // the borders inside a feature.
                        double shift = 0.0;
                        if (noise > 0.0f && params.Cosine) {
                            const ui64 noiseOrder = info.NoiseOrder ? info.NoiseOrder : ordinal - ExtraFloatSlices;
                            const ui64 hash = Mix64(Mix64(seed + depth * 7919) ^ (noiseOrder * 0x9E3779B97F4A7C15ull));
                            const double u1 = (double(hash >> 40) + 1.0) / 16777217.0;
                            const double u2 = double((hash >> 8) & 0xFFFFFF) / 16777216.0;
                            shift = noise * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
                        }
                        const float weight = ctrWeights.empty() ? 1.0f : ctrWeights[blockIndex][column];
                        for (ui32 bin = 0; bin < candidates; ++bin) {
                            const double score = scoreOf(bin) * weight + shift;
                            // Equal scores: the feature that comes first wins, then its first border.
                            if (!(score > bestScore || (score == bestScore && ordinal < bestOrdinal))) continue;
                            bool used = false;
                            for (const auto& previous : selected) {
                                used |= previous.Serial == block->Serial && previous.Column == column && previous.Bin == bin;
                            }
                            if (used) continue;
                            bestScore = score;
                            bestOrdinal = ordinal;
                            best = {block, column, bin, block->Serial};
                        }
                    }
                }
                if (!best.Block || !std::isfinite(bestScore)) break;
                selected.push_back(best);
                {
                    const auto& info = best.Block->Columns[best.Column];
                    if (info.Kind == TColumn::Ctr) {
                        const auto& task = (*best.Block->Tasks)[info.Task];
                        if (DocParallelCtrRules || !IsSimpleCtr(task)) UsedCtrs.insert(CtrKey(task.Combination, info.Spec));
                    }
                }
                const TModelSplit split = MakeSplit(best);
                splits->push_back(split);
                Times[3] += timer.PassedReset();
                ApplySplit(best, depth);
                Times[4] += timer.PassedReset();
                if (Scheduler && depth + 1 < Depth) {
                    Scheduler->AddSplit(split);
                    // The next level's histograms of the blocks that already exist do
                    // not depend on the CTR columns generated now: they run on the GPU
                    // while the CPU fills the new columns, and each batch of new
                    // blocks follows as soon as it is filled.
                    if (OverlapLevels && 2 * leaves <= HistSlots) {
                        Ahead = params;
                        Ahead.Leaves = 2 * leaves;
                        Ahead.Seed = static_cast<ui32>(Mix64(seed + (depth + 1) * 7919));
                        Ahead.FullBlocks.clear();
                        Ahead.SmallBlocks.clear();
                        Ahead.Accumulate = false;
                        Ahead.Finalize = true;
                        BuildJobs(0, Ahead.Leaves, false, &Ahead.FullJobs, &Ahead.FullReduces);
                        BuildJobs(0, Ahead.Leaves, true, &Ahead.SmallJobs, &Ahead.SmallReduces);
                        AheadReady = true;
                    }
                    try {
                        UpdateTreePacks(order.data(), &active);
                    } catch (...) {
                        // Submitted GPU work still reads the job tables and the
                        // blocks: let it finish before anything is torn down.
                        try {
                            Gpu->FinishLevels();
                        } catch (...) {
                        }
                        AheadReady = false;
                        throw;
                    }
                }
                Times[5] += timer.PassedReset();
            }

            if (!Greedy) leafCount = ui32(1) << depth;
            EstimateLeaves(leafCount, leafValues, leafWeights);
            for (double& value : *leafValues) value *= learningRate;
            ParallelRanges(Executor, AllRows, 65536, [&](ui64 begin, ui64 end, ui32) {
                const double* values = leafValues->data();
                for (ui64 row = begin; row < end; ++row) Approx[row] += values[LeafOf[row]];
            });

            // Release this tree's transient blocks; buffers return to the pool.
            for (auto& [base, pack] : TreePacks) ReleasePack(pack.Get());
            TreePacks.clear();
            GeneratedTensors.clear();
            if (SimplePacks[permutation]) {
                for (auto& block : SimplePacks[permutation]->Blocks) UnregisterBlock(&block);
            }
            if (!EstimatedBlocks.empty()) {
                for (auto& block : EstimatedBlocks[permutation]) UnregisterBlock(&block);
            }
            Times[6] += timer.PassedReset();
        }

        // Per block and column: the factor applied to split scores of CTR features
        // (empty when model_size_reg is off).
        TVector<TVector<float>> CtrScoreWeights(const TVector<TBlock*>& active) const {
            // CUDA's model size regularization: scores of CTR features shrink with
            // the number of values their tables would add,
            // (1 + unique / maxUnique)^(-model_size_reg). Without combinations
            // (CUDA's doc-parallel mode) a CTR the model already uses is exempt;
            // with them (feature-parallel mode) only combination CTRs are ever
            // marked used, and that only takes them out of maxUnique.
            const double modelSizeReg = Options.ObliviousTreeOptions->ModelSizeReg.Get();
            TVector<TVector<float>> ctrWeights;
            if (modelSizeReg > 0) {
                double treeMax = 1, allMax = 1;
                TVector<TVector<double>> unique(active.size());
                for (ui32 b = 0; b < active.size(); ++b) {
                    const TBlock* block = active[b];
                    unique[b].assign(block->Columns.size(), 0.0);
                    for (ui32 column = 0; column < block->Columns.size(); ++column) {
                        const auto& info = block->Columns[column];
                        if (info.Kind != TColumn::Ctr) continue;
                        const auto& combination = (*block->Tasks)[info.Task].Combination;
                        const bool treeCtr = combination.CatFeatures.size() + combination.BinFeatures.size() +
                            combination.OneHotFeatures.size() > 1;
                        const bool used = UsedCtrs.contains(CtrKey(combination, info.Spec));
                        const double values = CtrUniqueValues(combination);
                        if (treeCtr) {
                            // Always weighted; only unused ones set the scale.
                            unique[b][column] = values;
                            if (!used) treeMax = Max(treeMax, values);
                        } else if (!used) {
                            unique[b][column] = values;
                            allMax = Max(allMax, values);
                        }
                    }
                }
                allMax = Max(allMax, treeMax);
                ctrWeights.resize(active.size());
                for (ui32 b = 0; b < active.size(); ++b) {
                    const TBlock* block = active[b];
                    ctrWeights[b].assign(block->Columns.size(), 1.0f);
                    for (ui32 column = 0; column < block->Columns.size(); ++column) {
                        if (unique[b][column] <= 0) continue;
                        const auto& combination = (*block->Tasks)[block->Columns[column].Task].Combination;
                        const bool treeCtr = combination.CatFeatures.size() + combination.BinFeatures.size() +
                            combination.OneHotFeatures.size() > 1;
                        ctrWeights[b][column] = static_cast<float>(
                            std::pow(1.0 + unique[b][column] / (treeCtr ? treeMax : allMax), -modelSizeReg));
                    }
                }
            }
                return ctrWeights;
        }

        void PrintProfile(ui32 iterations) const {
            if (!Profile || !iterations) return;
            static const char* names[] = {"derivatives", "jobs", "gpu levels", "argmax", "apply split", "tree ctr", "leaves"};
            TStringBuilder text;
            text << "Metal fast profile (ms/iter):";
            for (ui32 i = 0; i < 7; ++i) text << " " << names[i] << "=" << Prec(Times[i] * 1e3 / iterations, PREC_POINT_DIGITS, 1);
            text << " gpu=" << Prec(Gpu->GpuSeconds() * 1e3 / iterations, PREC_POINT_DIGITS, 1)
                 << " buffers=" << (Gpu->AllocatedBytes() >> 20) << "MiB";
            text << "\n  gpu ms/iter: full hist=" << Prec(Gpu->PhaseSeconds(0) * 1e3 / iterations, PREC_POINT_DIGITS, 1)
                 << " child hist=" << Prec(Gpu->PhaseSeconds(1) * 1e3 / iterations, PREC_POINT_DIGITS, 1)
                 << " scoring=" << Prec(Gpu->PhaseSeconds(2) * 1e3 / iterations, PREC_POINT_DIGITS, 1);
            text << "\n  ctr detail (per iter): group order ms=" << Prec(Detail[0] * 1e3 / iterations, PREC_POINT_DIGITS, 1)
                 << " fill ms=" << Prec(Detail[1] * 1e3 / iterations, PREC_POINT_DIGITS, 1)
                 << " base groups ms=" << Prec(Detail[2] * 1e3 / iterations, PREC_POINT_DIGITS, 1)
                 << " packs=" << Prec(Detail[3] / iterations, PREC_POINT_DIGITS, 1)
                 << " tasks=" << Prec(Detail[4] / iterations, PREC_POINT_DIGITS, 1)
                 << " buckets=" << Prec(Detail[5] / iterations, PREC_POINT_DIGITS, 0)
                 << " cat bases=" << Prec(Detail[6] / iterations, PREC_POINT_DIGITS, 1)
                 << " cpu ms: stats=" << PhaseNs[0].load() / 1000000 / iterations
                 << " thresholds=" << PhaseNs[1].load() / 1000000 / iterations
                 << " emit=" << PhaseNs[2].load() / 1000000 / iterations
                 << " direct=" << PhaseNs[3].load() / 1000000 / iterations;
            text << "\n  target borders=" << TargetBorders << " tree specs:";
            for (const auto& spec : TreeSpecs) text << " " << ToString(spec.Type) << "/" << spec.BorderCount << "/" << spec.PriorNum << ":" << spec.PriorDenom;
            text << " simple specs[0]:";
            if (!SimpleSpecs.empty()) for (const auto& spec : SimpleSpecs[0]) text << " " << ToString(spec.Type) << "/" << spec.BorderCount << "/" << spec.PriorNum << ":" << spec.PriorDenom;
            text << " threads=" << ThreadCount;
            text << "\n  stats ns/row by log2(card):";
            for (ui32 i = 0; i < 32; ++i) {
                if (CardTasks[i].load()) text << " " << i + 1 << ":" << CardNs[i].load() / CardTasks[i].load() / AllRows << "(x" << CardTasks[i].load() / iterations << ")";
            }
            Cerr << text << Endl;
        }

    private:
        struct TEstimatedFeature {
            TModelEstimatedFeature Feature;
            TVector<float> Borders;
        };
        struct TEstimatedSource {
            ui32 Slot = 0;
            TVector<ui8> Values;   // bins of learn rows, then every evaluation set
        };

        // Values of the offline (online = false) or online estimators for every row.
        // Online estimators see the learn rows in `order`; evaluation rows use the
        // statistics of the whole learn set, as in CatBoost. Borders come from the
        // learn values of the first computation.
        void ComputeEstimatedFeatures(bool online, const TVector<ui32>* order, TVector<TEstimatedSource>* result) {
            const auto& estimators = *Data.FeatureEstimators;
            const auto& quantized = *Data.Learn->ObjectsData->GetQuantizedFeaturesInfo();
            const auto& binarization = quantized.GetFloatFeatureBinarization(Max<ui32>());
            // Text and embedding features get at most 255 borders each, whatever
    // border_count says (CUDA stops with "too many borders" beyond that).
    const ui32 estimatedBorderCount = Min<ui32>(binarization.BorderCount, 255);
            TOnCpuGridBuilderFactory gridFactory;
            estimators.ForEach([&](TEstimatorId id, const TFeatureEstimatorPtr& estimator) {
                if (id.IsOnline != online) return;
                const auto meta = estimator->FeaturesMeta();
                if (!meta.FeaturesCount) return;
                const bool packed = !meta.Type.empty() && meta.Type.front() == EFeatureCalcerType::BoW;
                TVector<ui32> slots(meta.FeaturesCount);
                const ui32 firstResult = result->size();
                for (ui32 local = 0; local < meta.FeaturesCount; ++local) {
                    const std::pair<ui64, ui32> key{(ui64(id.Id) << 1) | ui64(id.IsOnline), local};
                    auto found = EstimatedSlot.find(key);
                    if (found == EstimatedSlot.end()) {
                        found = EstimatedSlot.emplace(key, EstimatedFeatures.size()).first;
                        TEstimatedFeature feature;
                        feature.Feature = TModelEstimatedFeature(estimators.GetEstimatorSourceFeatureIdx(id).TextFeatureId,
                            estimators.GetEstimatorGuid(id), local,
                            FeatureTypeToEstimatedSourceFeatureType(estimator->GetSourceType()));
                        EstimatedFeatures.push_back(std::move(feature));
                    }
                    slots[local] = found->second;
                    result->emplace_back();
                    result->back().Slot = found->second;
                    result->back().Values.assign(AllRows, 0);
                }
                auto rowsOf = [&](TMaybe<ui32> test) { return test ? Data.Test[*test]->GetObjectCount() : ui32(LearnRows); };
                auto offsetOf = [&](TMaybe<ui32> test) { return test ? EvalOffsets[*test] : ui64(0); };
                auto save = [&](ui32 local, TConstArrayRef<float> values, TMaybe<ui32> test) {
                    CB_ENSURE(local < meta.FeaturesCount && values.size() == rowsOf(test),
                        "Estimated feature dimensions do not match the pool");
                    auto& borders = EstimatedFeatures[slots[local]].Borders;
                    if (borders.empty()) {
                        CB_ENSURE(!test, "Estimated-feature borders must come from the learn set");
                        TVector<float> sorted(values.begin(), values.end());
                        Sort(sorted);
                        borders = gridFactory.Create(binarization.BorderSelectionType)->BuildBorders(sorted, estimatedBorderCount);
                        // CUDA keeps constant estimated columns in its grid.
                        if (borders.empty()) borders.push_back(0.5f);
                    }
                    const auto bins = BinarizeLine<ui8>(values, ENanMode::Forbidden, borders);
                    std::copy(bins.begin(), bins.end(), (*result)[firstResult + local].Values.begin() + offsetOf(test));
                };
                auto visitor = [&](TMaybe<ui32> test) {
                    if (packed) {
                        return TCalculatedFeatureVisitor(TCalculatedFeatureVisitor::TPackedFeatureWriter(
                            [&, test](TConstArrayRef<ui32> ids, TConstArrayRef<ui32> values) {
                                CB_ENSURE(ids.size() <= 32 && values.size() == rowsOf(test), "Unexpected estimated-feature pack");
                                for (ui32 bit = 0; bit < ids.size(); ++bit) {
                                    const ui32 local = ids[bit];
                                    CB_ENSURE(local < meta.FeaturesCount, "Invalid packed estimated feature");
                                    EstimatedFeatures[slots[local]].Borders = {0.5f};
                                    ui8* bins = (*result)[firstResult + local].Values.data() + offsetOf(test);
                                    for (ui32 row = 0; row < values.size(); ++row) bins[row] = (values[row] >> bit) & 1u;
                                }
                            }));
                    }
                    return TCalculatedFeatureVisitor(TCalculatedFeatureVisitor::TSingleFeatureWriter(
                        [&, test](ui32 local, TConstArrayRef<float> values) { save(local, values, test); }));
                };
                TVector<TCalculatedFeatureVisitor> testVisitors;
                for (ui32 test = 0; test < Data.Test.size(); ++test) testVisitors.push_back(visitor(test));
                if (id.IsOnline) {
                    const auto onlineEstimator = estimators.GetOnlineFeatureEstimator(id.Id);
                    onlineEstimator->ComputeOnlineFeatures(*order, visitor(Nothing()), {}, Executor);
                    // Evaluation rows take the finalized estimator, the one the exported
                    // model applies (the online pass may leave it unflushed). They do
                    // not depend on the permutation, so they are computed once.
                    const ui64 evalRows = AllRows - LearnRows;
                    if (evalRows) {
                        if (!EstimatedEvalBins.contains(slots[0])) {
                            TCalculatedFeatureVisitor discard(TCalculatedFeatureVisitor::TSingleFeatureWriter(
                                [](ui32, TConstArrayRef<float>) {}));
                            onlineEstimator->ComputeFeatures(discard, testVisitors, Executor);
                            for (ui32 local = 0; local < meta.FeaturesCount; ++local) {
                                const auto& values = (*result)[firstResult + local].Values;
                                EstimatedEvalBins[slots[local]].assign(values.begin() + LearnRows, values.end());
                            }
                        } else {
                            for (ui32 local = 0; local < meta.FeaturesCount; ++local) {
                                const auto& bins = EstimatedEvalBins.at(slots[local]);
                                std::copy(bins.begin(), bins.end(), (*result)[firstResult + local].Values.begin() + LearnRows);
                            }
                        }
                    }
                } else {
                    estimator->ComputeFeatures(visitor(Nothing()), testVisitors, Executor);
                }
            });
        }

        template <class F>
        void ForEachProvider(F&& body) const {
            body(*Data.Learn->ObjectsData, ui64(0));
            for (ui32 test = 0; test < Data.Test.size(); ++test) body(*Data.Test[test]->ObjectsData, EvalOffsets[test]);
        }

        // Packs row-space columns into 1-bit (two-bin columns: bag-of-words tokens,
        // binary features), 4-bit and 8-bit blocks. A block is one data
        // buffer and one histogram buffer, so wide data is split into as many blocks
        // as the device's buffer limit requires.
        void PackColumns(const TVector<std::pair<TColumn, const TVector<ui8>*>>& columns, TVector<TBlock>* out, ui32 orderBase) {
            ui64 limit = Gpu->MaxBufferLength();
            if (const TString bytes = GetEnv("CATBOOST_METAL_FAST_MAX_BLOCK_BYTES")) limit = Min(limit, FromString<ui64>(bytes));
            const ui64 slots = ui64(HistSlots) + Gpu->ScratchSlots();
            for (int width = 0; width < 3; ++width) {
                const ui32 bits = width == 0 ? 1 : width == 1 ? 4 : 8;
                const ui32 perWord = 32 / bits;
                const ui64 histPerColumn = slots * (ui64(1) << bits) * 8;
                const ui64 byData = Max<ui64>(1, limit / (AllRows * sizeof(ui32))) * perWord;
                const ui64 maxColumns = Max<ui64>(perWord, Min(byData, Max<ui64>(1, limit / histPerColumn)));
                TBlock block;
                TVector<const TVector<ui8>*> values;
                auto flush = [&]() {
                    if (block.Columns.empty()) return;
                    block.Bits = bits;
                    AllocateBlock(&block);
                    ParallelRanges(Executor, AllRows, 16384, [&](ui64 begin, ui64 end, ui32) {
                        std::memset(block.Data + begin * block.Words, 0, (end - begin) * block.Words * sizeof(ui32));
                        for (ui32 column = 0; column < values.size(); ++column) {
                            const ui8* source = values[column]->data();
                            for (ui64 row = begin; row < end; ++row) block.Write(row, column, source[row]);
                        }
                    });
                    out->push_back(std::move(block));
                    block = TBlock();
                    values.clear();
                };
                ui32 position = 0;
                for (const auto& [column, source] : columns) {
                    ++position;
                    if ((column.Bins <= 2 ? 0 : column.Bins <= 16 ? 1 : 2) != width) continue;
                    block.Columns.push_back(column);
                    block.Columns.back().Order = orderBase + position;
                    values.push_back(source);
                    if (block.Columns.size() >= maxColumns) flush();
                }
                flush();
            }
        }

        void AllocateBlock(TBlock* block) {
            block->Words = NCBMetalFast::WordsPerRow(block->Columns.size(), block->Bits);
            block->Data = static_cast<ui32*>(Gpu->NewBuffer(AllRows * block->Words * sizeof(ui32), &block->BufferId));
        }

        void RegisterBlock(TBlock* block) {
            TBlockDesc desc;
            desc.Bits = block->Bits;
            desc.Features = block->Columns.size();
            desc.Remapped = block->Remapped;
            desc.MaxLeaves = HistSlots;
            for (const auto& column : block->Columns) {
                desc.BinCounts.push_back(Max<ui32>(column.Bins, 1));
                desc.OneHot.push_back(column.Kind == TColumn::OneHot);
            }
            block->GpuId = Gpu->AddBlock(desc, block->BufferId);
            block->Serial = ++BlockSerial;
            block->HasParent = false;
        }

        void UnregisterBlock(TBlock* block) {
            if (block->GpuId >= 0) Gpu->RemoveBlock(block->GpuId);
            block->GpuId = -1;
        }

        void ReleasePack(TPack* pack) {
            for (auto& block : pack->Blocks) {
                UnregisterBlock(&block);
                Gpu->FreeBuffer(block.BufferId);
            }
        }

        TVector<TCtrSpec> MakeSpecs(const TVector<NCatboostOptions::TCtrDescription>& descriptions) const {
            TVector<TCtrSpec> result;
            for (const auto& description : descriptions) {
                const ECtrType type = description.Type;
                const ui32 borderCount = description.GetCtrBinarization().BorderCount;
                CB_ENSURE(borderCount >= 1 && borderCount <= 255, "Metal CTR border count must be in [1, 255]");
                const ui32 targetVariants = type == ECtrType::Borders ? TargetBorders
                    : type == ECtrType::Buckets ? TargetBorders + 1 : 1;
                for (ui32 border = 0; border < targetVariants; ++border) {
                    for (const auto& prior : description.GetPriors()) {
                        TCtrSpec spec;
                        spec.Type = type;
                        spec.TargetBorderIdx = border;
                        spec.PriorNum = prior[0];
                        spec.PriorDenom = prior.size() > 1 ? prior[1] : 1.0f;
                        spec.BorderCount = borderCount;
                        result.push_back(spec);
                    }
                }
            }
            return result;
        }

        static bool IsCounter(ECtrType type) {
            return type == ECtrType::FeatureFreq || type == ECtrType::Counter;
        }

        // Builds every column of a set of projections that share one base grouping. The
        // projections are spread over one block per worker so each worker streams
        // through its own buffer.
        void GeneratePack(TVector<TCtrTask>&& tasks, const ui32* groups, ui64 groupCount, ui32 permutation, TPack* pack,
                          bool registerBlocks = false, const std::function<void(ui32)>* ready = nullptr) {
            pack->Tasks = std::move(tasks);
            if (pack->Tasks.empty()) return;
            // Small blocks (about BlockWords words per row): each is filled by one thread
            // in sequential sweeps, and there are enough of them to balance fast and slow cores.
            ui32 blocks;
            {
                ui64 columns = 0;
                bool wide = false;
                for (const auto& task : pack->Tasks) {
                    columns += task.Specs->size();
                    for (const auto& spec : *task.Specs) wide |= spec.BorderCount > 15;
                }
                const ui64 perBlock = ui64(CtrBlockWords) * (wide ? 4 : 8);
                blocks = static_cast<ui32>(Min<ui64>(pack->Tasks.size(), Max<ui64>(1, (columns + perBlock - 1) / perBlock)));
            }
            TVector<TVector<ui32>> assignment(blocks);
            {
                TVector<ui32> byCost(pack->Tasks.size());
                Iota(byCost.begin(), byCost.end(), ui32(0));
                auto cost = [&](ui32 task) { return Min<ui64>(groupCount * CtrCats[pack->Tasks[task].Cat].Card, AllRows); };
                StableSort(byCost.begin(), byCost.end(), [&](ui32 a, ui32 b) { return cost(a) > cost(b); });
                TVector<ui64> load(blocks, 0);
                for (ui32 task : byCost) {
                    const ui32 target = MinElement(load.begin(), load.end()) - load.begin();
                    assignment[target].push_back(task);
                    load[target] += cost(task) + AllRows / 8;
                }
            }
            pack->Blocks.resize(blocks);
            for (ui32 b = 0; b < blocks; ++b) {
                auto& block = pack->Blocks[b];
                block.Remapped = true;
                block.Tasks = &pack->Tasks;
                bool wide = false;
                Sort(assignment[b]);
                for (ui32 task : assignment[b]) {
                    for (const auto& spec : *pack->Tasks[task].Specs) {
                        TColumn column;
                        column.Kind = TColumn::Ctr;
                        column.Task = task;
                        column.Feature = CtrCats[pack->Tasks[task].Cat].CatIndex;
                        column.Spec = spec;
                        column.Bins = spec.BorderCount + 1;
                        wide |= spec.BorderCount > 15;
                        if (!IsCounter(spec.Type)) {
                            column.Borders.yresize(spec.BorderCount);
                            for (ui32 i = 0; i < spec.BorderCount; ++i) {
                                column.Borders[i] = float(i + 1) / float(spec.BorderCount + 1);
                            }
                        }
                        block.Columns.push_back(std::move(column));
                    }
                }
                block.Bits = wide ? 8 : 4;
                AllocateBlock(&block);
                if (registerBlocks) RegisterBlock(&block);
            }
            THPTimer timer;
            TPackKeys keys;
            BuildPackKeys(groups, groupCount, Orders[permutation].data(), &keys);
            // Work units are runs of projections that fill whole words of a block, so
            // faster cores can take more of them and no two units share a word.
            struct TUnit {
                ui32 Block, FirstColumn;
                TVector<ui32> Tasks;
            };
            TVector<TUnit> units;
            TVector<char> direct(pack->Tasks.size(), 0), needIndex(CtrCats.size(), 0), needValues(CtrCats.size(), 0);
            for (ui32 b = 0; b < blocks; ++b) {
                const ui32 bits = pack->Blocks[b].Bits, perWord = 32 / bits;
                ui32 column = 0;
                TUnit unit{b, 0, {}};
                for (ui32 task : assignment[b]) {
                    const auto& info = pack->Tasks[task];
                    const ui32 columns = info.Specs->size();
                    const auto& fast = FastSpecs.at(info.Specs);
                    const auto& cat = CtrCats[info.Cat];
                    direct[task] = fast.Ok && fast.OrderedFirst && bits == 4 && cat.Width == 1 &&
                        groupCount * cat.Card <= 32768 && column % perWord + columns <= perWord;
                    (direct[task] ? needValues : needIndex)[info.Cat] = 1;
                    unit.Tasks.push_back(task);
                    column += columns;
                    if (column % perWord == 0) {
                        units.push_back(std::move(unit));
                        unit = TUnit{b, column, {}};
                    }
                }
                if (!unit.Tasks.empty()) units.push_back(std::move(unit));
            }
            EnsurePermutationData(permutation, needIndex, needValues);
            const auto& indexes = CatIndexes[permutation];
            const auto& posValues = PosValues[permutation];
            Detail[0] += timer.PassedReset();
            // Each block is handed over (to the GPU) by the worker that fills its
            // last unit, while the other blocks are still being filled.
            TVector<std::atomic<ui32>> remaining(blocks);
            for (auto& count : remaining) count.store(0, std::memory_order_relaxed);
            for (const auto& unit : units) remaining[unit.Block].fetch_add(1, std::memory_order_relaxed);
            std::mutex handover;
            DynamicFor(Executor, units.size(), [&](int u) {
                FillCtrBlock(units[u].Tasks, units[u].FirstColumn, keys, indexes, posValues, direct, &pack->Blocks[units[u].Block]);
                if (ready && remaining[units[u].Block].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> guard(handover);
                    (*ready)(units[u].Block);
                }
            });
            Detail[1] += timer.PassedReset();
            Detail[3] += 1;
            Detail[4] += pack->Tasks.size();
        }

        template <class F>
        void DispatchWidth(const TCtrCat& cat, F&& body) const {
            if (cat.Width == 1) {
                body(cat.V8.data());
            } else if (cat.Width == 2) {
                body(cat.V16.data());
            } else {
                body(cat.V32.data());
            }
        }

        // Positions of every row grouped by category value. Inside a value the learn
        // rows come first in permutation order, followed by the evaluation rows.
        struct TCatIndex {
            TVector<ui32> Positions;
            TVector<ui32> Begin;      // Card + 1
            TVector<ui32> LearnEnd;   // Card
        };

        void BuildCatIndex(const TCtrCat& cat, const ui32* order, TCatIndex* index) const {
            const ui32 card = cat.Card;
            index->Positions.yresize(AllRows);
            index->Begin.assign(card + 1, 0);
            index->LearnEnd.assign(card, 0);
            TVector<ui32> evalCount(card, 0);
            DispatchWidth(cat, [&](const auto* values) {
                ui32* learnCount = index->LearnEnd.data();
                for (ui64 row = 0; row < LearnRows; ++row) ++learnCount[values[row]];
                for (ui64 row = LearnRows; row < AllRows; ++row) ++evalCount[values[row]];
                ui32 offset = 0;
                for (ui32 value = 0; value < card; ++value) {
                    const ui32 learn = learnCount[value], eval = evalCount[value];
                    index->Begin[value] = offset;
                    learnCount[value] = offset;          // learn cursor, ends at LearnEnd
                    evalCount[value] = offset + learn;   // eval cursor
                    offset += learn + eval;
                }
                index->Begin[card] = offset;
                ui32* positions = index->Positions.data();
                for (ui64 position = 0; position < LearnRows; ++position) {
                    positions[learnCount[values[order[position]]]++] = position;
                }
                for (ui64 row = LearnRows; row < AllRows; ++row) positions[evalCount[values[row]]++] = row;
            });
        }

        // Builds, for one permutation, the category indexes and the category values in
        // position order that the coming pack needs.
        void EnsurePermutationData(ui32 permutation, const TVector<char>& needIndex, const TVector<char>& needValues) {
            auto& indexes = CatIndexes[permutation];
            auto& values = PosValues[permutation];
            if (indexes.empty()) {
                // Bound the memory spent on cached indexes: keep the current
                // permutation only when all of them would not fit.
                const ui64 perPermutation = ui64(CtrCats.size()) * AllRows * sizeof(ui32);
                if (perPermutation * CatIndexes.size() > CatIndexBudget) {
                    for (auto& other : CatIndexes) TVector<TCatIndex>().swap(other);
                }
                indexes.resize(CtrCats.size());
            }
            if (values.empty()) values.resize(CtrCats.size());
            TVector<std::pair<ui32, bool>> work;
            for (ui32 cat = 0; cat < CtrCats.size(); ++cat) {
                if (needIndex[cat] && indexes[cat].Positions.empty()) work.push_back({cat, true});
                if (needValues[cat] && values[cat].empty()) work.push_back({cat, false});
            }
            if (work.empty()) return;
            const ui32* order = Orders[permutation].data();
            DynamicFor(Executor, work.size(), [&](int item) {
                const ui32 cat = work[item].first;
                if (work[item].second) {
                    BuildCatIndex(CtrCats[cat], order, &indexes[cat]);
                } else {
                    auto& target = values[cat];
                    target.yresize(AllRows);
                    const ui8* source = CtrCats[cat].V8.data();
                    for (ui64 position = 0; position < LearnRows; ++position) target[position] = source[order[position]];
                    for (ui64 row = LearnRows; row < AllRows; ++row) target[row] = source[row];
                }
            });
        }

        struct TOrderedSpec {
            bool Buckets = false;
            ui32 TargetBorderIdx = 0;
            float PriorNum = 0, PriorDenom = 1;
            ui32 BorderCount = 15;
            float* Raw = nullptr;   // receives the CTR value of every position
        };

        // Borders of an ordered CTR between the smallest and largest value seen, the
        // way the CUDA trainer places them: simple CTRs take the exact range of the
        // learn values (uniform grid builder), CTRs built for a tree take the range
        // of a sample, slightly widened.
        static TVector<float> CtrBorders(float low, float high, ui32 count, bool simple) {
            TVector<float> borders(count);
            if (simple) {
                for (ui32 i = 0; i < count; ++i) {
                    borders[i] = low < high ? low + float(i + 1) * (high - low) / float(count + 1) : 0.5f;
                }
            } else {
                const float from = low * 0.999f, to = high * 1.001f;
                for (ui32 i = 0; i < count; ++i) {
                    borders[i] = (from + float(i + 1) / float(count) * (to - from)) * 0.9999f;
                }
            }
            return borders;
        }

        static bool IsSimpleCtr(const TCtrTask& task) {
            const auto& combination = task.Combination;
            return combination.CatFeatures.size() == 1 && combination.BinFeatures.empty() &&
                combination.OneHotFeatures.empty();
        }

        // Simple CTRs keep the borders of the permutation that computed them first.
        TVector<float> SimpleCtrBorders(const TCtrTask& task, const TCtrSpec& spec, float low, float high) const {
            const ui64 key = CtrKey(task.Combination, spec);
            with_lock (SimpleBordersLock) {
                auto [it, inserted] = SimpleBorders.emplace(key, TVector<float>());
                if (inserted) it->second = CtrBorders(low, high, spec.BorderCount, true);
                return it->second;
            }
        }

        // Evenly spaced learn positions for the border sample of a tree CTR.
        ui32 CtrSampleSize() const {
            return static_cast<ui32>(Min<ui64>(LearnRows, 32768));
        }

        // Cell counts are kept in 16 bits: exact below 32768, coarser above.
        inline ui32 EncodeCount(ui32 count) const {
            return count < 32768 ? count : Min<ui32>(65535, 32768 + ((count - 32768) >> CountShift));
        }
        inline ui64 DecodeCount(ui32 code) const {
            return code < 32768 ? code : 32768 + (ui64(code - 32768) << CountShift);
        }

        // One projection. Rows are visited per category value, so the running
        // statistics live in a table indexed by base group that stays in cache.
        // keys[position] = group * stride + target class.
        template <class TKey>
        void RunCtrTask(const TCatIndex& index, ui32 card, const TKey* keys, ui64 groupCount,
                        TVector<TOrderedSpec>& ordered, ui16* counts, ui16* fullCounts, ui32* maxCount,
                        ui32* maxFullCount, TVector<ui32>& table, TVector<ui32>& evalCounts) const {
            const ui32 stride = 1 + TargetBorders;
            table.assign(groupCount * stride, 0);
            const bool fullCounters = fullCounts != nullptr;
            if (fullCounters) evalCounts.assign(groupCount, 0);
            const ui32* positions = index.Positions.data();
            ui32* stats = table.data();
            const bool simple = stride == 2 && ordered.size() == 1 && !ordered[0].Buckets;
            const ui32 targetBorders = TargetBorders;
            ui32 largest = 0, largestFull = 0;
            for (ui32 value = 0; value < card; ++value) {
                const ui32 begin = index.Begin[value], learnEnd = index.LearnEnd[value], end = index.Begin[value + 1];
                if (begin == end) continue;
                if (simple) {
                    const TOrderedSpec spec = ordered[0];
                    for (ui32 i = begin; i < learnEnd; ++i) {
                        const ui32 position = positions[i];
                        const ui32 key = keys[position];
                        ui32* cell = stats + (key & ~ui32(1));
                        const ui32 total = cell[0], good = cell[1];
                        spec.Raw[position] = (float(good) + spec.PriorNum) / (float(total) + spec.PriorDenom);
                        cell[0] = total + 1;
                        cell[1] = good + (key & 1);
                    }
                    for (ui32 i = learnEnd; i < end; ++i) {
                        const ui32 position = positions[i];
                        const ui32* cell = stats + (keys[position] & ~ui32(1));
                        spec.Raw[position] = (float(cell[1]) + spec.PriorNum) / (float(cell[0]) + spec.PriorDenom);
                    }
                } else if (!ordered.empty() || learnEnd > begin) {
                    for (ui32 i = begin; i < end; ++i) {
                        const ui32 position = positions[i];
                        const ui32 key = keys[position];
                        const ui32 targetClass = key % stride;
                        ui32* cell = stats + (key - targetClass);
                        const ui32 total = cell[0];
                        for (const auto& spec : ordered) {
                            ui32 good;
                            if (spec.Buckets) {
                                const ui32 atLeast = spec.TargetBorderIdx ? cell[spec.TargetBorderIdx] : total;
                                good = atLeast - (spec.TargetBorderIdx < targetBorders ? cell[1 + spec.TargetBorderIdx] : 0);
                            } else {
                                good = cell[1 + spec.TargetBorderIdx];
                            }
                            spec.Raw[position] = (float(good) + spec.PriorNum) / (float(total) + spec.PriorDenom);
                        }
                        if (i < learnEnd) {
                            cell[0] = total + 1;
                            for (ui32 border = 0; border < targetClass; ++border) ++cell[1 + border];
                        }
                    }
                }
                if (counts || fullCounts) {
                    if (fullCounters) {
                        for (ui32 i = learnEnd; i < end; ++i) ++evalCounts[keys[positions[i]] / stride];
                    }
                    for (ui32 i = begin; i < end; ++i) {
                        const ui32 position = positions[i];
                        const ui32 group = keys[position] / stride;
                        const ui32 count = stats[ui64(group) * stride];
                        if (counts) {
                            counts[position] = static_cast<ui16>(EncodeCount(count));
                            largest = Max(largest, count);
                        }
                        if (fullCounters) {
                            const ui32 all = count + evalCounts[group];
                            fullCounts[position] = static_cast<ui16>(EncodeCount(all));
                            largestFull = Max(largestFull, all);
                        }
                    }
                }
                if (ui64(end - begin) * 4 < groupCount) {
                    for (ui32 i = begin; i < end; ++i) {
                        const ui32 group = keys[positions[i]] / stride;
                        ui32* cell = stats + ui64(group) * stride;
                        for (ui32 k = 0; k < stride; ++k) cell[k] = 0;
                        if (fullCounters) evalCounts[group] = 0;
                    }
                } else {
                    std::memset(stats, 0, groupCount * stride * sizeof(ui32));
                    if (fullCounters) std::memset(evalCounts.data(), 0, groupCount * sizeof(ui32));
                }
            }
            *maxCount = largest;
            *maxFullCount = largestFull;
        }

        // Common configuration (one target border, up to four Borders CTRs of at most
        // 15 borders sharing a denominator prior): all bins of a row come from one
        // table lookup on (total, good) and leave as one packed 16-bit value.
        // Online statistics leave the sequential sweep as 16-bit state codes, and are
        // binned afterwards, once the borders are known (see CtrBorders). Codes below
        // 32640 are exact (total, good) pairs with total < 255. The others quantize
        // larger totals to half-octave buckets and the ratio to 1/4096, far below
        // the width of a bin. Evaluation rows, whose bins must agree with the
        // exported model, are always binned from exact counts.
        struct TFastSpecs {
            static constexpr ui32 SmallTotals = 255;
            static constexpr ui32 Codes = 65536;
            bool Ok = false;
            ui32 Count = 0;
            float Prior[4] = {};
            float Denom = 1;
            ui32 BorderCount[4] = {};
            TVector<float> Value[4];    // CTR value of every state code
            bool OrderedFirst = true;   // every Borders column precedes the counters
            ui32 Counters = 0;

            static inline ui32 Code(ui32 total, ui32 good) {
                if (Y_LIKELY(total < SmallTotals)) return total * (total + 1) / 2 + good;
                ui32 bucket = 0;
                if (total >= 256) {
                    const ui32 top = 31 - __builtin_clz(total);
                    bucket = Min<ui32>(7, 2 * (top - 8) + ((total >> (top - 1)) & 1) + 1);
                }
                const ui32 ratio = static_cast<ui32>((float(good) + 0.5f) / (float(total) + 1.0f) * 4096.0f);
                return 32768 | (bucket << 12) | Min<ui32>(ratio, 4095);
            }
            inline float Exact(ui32 k, ui32 total, ui32 good) const {
                return (float(good) + Prior[k]) / (float(total) + Denom);
            }
        };

        struct TCtrBinner {
            const TFastSpecs* Fast = nullptr;
            TVector<float> Borders[4];
            TVector<ui16> Lut;

            inline ui32 BinOf(ui32 k, float value) const {
                ui32 bin = 0;
                for (float border : Borders[k]) bin += value > border;
                return bin;
            }
            inline ui32 PackExact(ui32 total, ui32 good) const {
                ui32 packed = 0;
                for (ui32 k = 0; k < Fast->Count; ++k) packed |= BinOf(k, Fast->Exact(k, total, good)) << (4 * k);
                return packed;
            }
            inline ui32 PackCode(ui32 code) const {
                if (!Lut.empty()) return Lut[code];
                ui32 packed = 0;
                for (ui32 k = 0; k < Fast->Count; ++k) packed |= BinOf(k, Fast->Value[k][code]) << (4 * k);
                return packed;
            }
            // Values grow with the code inside a total (and inside a bucket), so a
            // bin pointer walks each run once.
            void BuildLut() {
                Lut.assign(TFastSpecs::Codes, 0);
                ui16* lut = Lut.data();
                for (ui32 k = 0; k < Fast->Count; ++k) {
                    const float* value = Fast->Value[k].data();
                    const float* borders = Borders[k].data();
                    const ui32 count = Borders[k].size(), shift = 4 * k;
                    auto run = [&](ui32 begin, ui32 end) {
                        ui32 bin = 0;
                        for (ui32 code = begin; code < end; ++code) {
                            while (bin < count && value[code] > borders[bin]) ++bin;
                            lut[code] |= bin << shift;
                        }
                    };
                    ui32 code = 0;
                    for (ui32 total = 0; total < TFastSpecs::SmallTotals; ++total) {
                        run(code, code + total + 1);
                        code += total + 1;
                    }
                    for (ui32 bucket = 0; bucket < 8; ++bucket) run(32768 + bucket * 4096, 32768 + (bucket + 1) * 4096);
                }
            }
        };

        void BuildFastSpecs(const TVector<TCtrSpec>* specs) {
            auto& fast = FastSpecs[specs];
            if (TargetBorders != 1) return;
            for (const auto& spec : *specs) {
                if (IsCounter(spec.Type)) {
                    // counter_calc_method=Full statistics take the generic path.
                    if (spec.BorderCount > 15 || FullCounters) return;
                    ++fast.Counters;
                    continue;
                }
                if (fast.Counters) fast.OrderedFirst = false;
                if (spec.Type != ECtrType::Borders || spec.BorderCount > 15 || fast.Count == 4) return;
                if (fast.Count && spec.PriorDenom != fast.Denom) return;
                if (!(spec.PriorNum >= 0.0f) || !(spec.PriorDenom > 0.0f)) return;
                const ui32 k = fast.Count++;
                fast.Prior[k] = spec.PriorNum;
                fast.Denom = spec.PriorDenom;
                fast.BorderCount[k] = spec.BorderCount;
            }
            static const float bucketTotal[8] = {255, 316, 444, 632, 890, 1265, 1780, 4096};
            for (ui32 k = 0; k < fast.Count; ++k) {
                auto& value = fast.Value[k];
                value.assign(TFastSpecs::Codes, std::numeric_limits<float>::max());
                ui32 code = 0;
                for (ui32 total = 0; total < TFastSpecs::SmallTotals; ++total) {
                    for (ui32 good = 0; good <= total; ++good) value[code++] = fast.Exact(k, total, good);
                }
                for (ui32 bucket = 0; bucket < 8; ++bucket) {
                    const float total = bucketTotal[bucket];
                    for (ui32 ratio = 0; ratio < 4096; ++ratio) {
                        const float good = (float(ratio) + 0.5f) / 4096.0f * (total + 1.0f) - 0.5f;
                        value[32768 + bucket * 4096 + ratio] = (Max(good, 0.0f) + fast.Prior[k]) / (total + fast.Denom);
                    }
                }
            }
            fast.Ok = true;
        }

        // Range of the values behind `codes` (one per position, `stride` apart), then
        // borders and, for data large enough to repay it, the code-to-bins table.
        void PrepareBinner(const TFastSpecs& fast, const ui16* codes, ui64 stride, const TCtrTask& task,
                           TColumn* const* columns, TCtrBinner* binner) const {
            const bool simple = IsSimpleCtr(task);
            binner->Fast = &fast;
            float low[4], high[4];
            for (ui32 k = 0; k < fast.Count; ++k) {
                low[k] = std::numeric_limits<float>::max();
                high[k] = -low[k];
            }
            auto visit = [&](ui32 code) {
                for (ui32 k = 0; k < fast.Count; ++k) {
                    const float value = fast.Value[k][code];
                    low[k] = Min(low[k], value);
                    high[k] = Max(high[k], value);
                }
            };
            if (simple) {
                TVector<ui8> present(TFastSpecs::Codes, 0);
                for (ui64 position = 0; position < LearnRows; ++position) present[codes[position * stride]] = 1;
                for (ui32 code = 0; code < TFastSpecs::Codes; ++code) {
                    if (present[code]) visit(code);
                }
            } else {
                const ui32 sampleSize = CtrSampleSize();
                for (ui32 i = 0; i < sampleSize; ++i) visit(codes[(ui64(i) * LearnRows / sampleSize) * stride]);
            }
            for (ui32 k = 0; k < fast.Count; ++k) {
                binner->Borders[k] = simple ? SimpleCtrBorders(task, columns[k]->Spec, low[k], high[k])
                                            : CtrBorders(low[k], high[k], fast.BorderCount[k], false);
                columns[k]->Borders = binner->Borders[k];
            }
            if (AllRows >= 40000) binner->BuildLut();
        }

        struct TEvalFix {
            ui32 Position, Total, Good;
        };


        template <class TKey>
        void RunCtrTaskFast(const TCatIndex& index, ui32 card, const TKey* keys, ui64 groupCount,
                            ui16* out, ui16* counts, ui32* maxCount, TVector<ui32>& table,
                            TVector<TEvalFix>& fixes) const {
            fixes.clear();
            table.assign(groupCount * 2, 0);
            const ui32* positions = index.Positions.data();
            const ui32* begins = index.Begin.data();
            const ui32* learnEnds = index.LearnEnd.data();
            ui32* stats = table.data();
            const ui32 limit = TFastSpecs::SmallTotals;
            const ui16 empty = 0;   // the code of an empty cell
            ui32 largest = 0;
            for (ui32 value = 0; value < card; ++value) {
                const ui32 begin = begins[value], end = begins[value + 1];
                if (begin == end) continue;
                const ui32 learnEnd = learnEnds[value];
                if (end - begin == 1) {
                    const ui32 position = positions[begin];
                    out[position] = empty;
                    if (counts) counts[position] = learnEnd > begin;
                    largest = Max<ui32>(largest, learnEnd > begin);
                    continue;
                }
                for (ui32 i = begin; i < learnEnd; ++i) {
                    const ui32 position = positions[i];
                    const ui32 key = keys[position];
                    ui32* cell = stats + (key & ~ui32(1));
                    const ui32 total = cell[0], good = cell[1];
                    out[position] = static_cast<ui16>(TFastSpecs::Code(total, good));
                    cell[0] = total + 1;
                    cell[1] = good + (key & 1);
                }
                for (ui32 i = learnEnd; i < end; ++i) {
                    const ui32 position = positions[i];
                    const ui32* cell = stats + (keys[position] & ~ui32(1));
                    const ui32 total = cell[0], good = cell[1];
                    if (total < limit) {
                        out[position] = static_cast<ui16>(total * (total + 1) / 2 + good);
                    } else {
                        out[position] = 1;
                        fixes.push_back({position, total, good});
                    }
                }
                if (counts) {
                    // Backwards, so a cell is cleared when its first row is reached.
                    for (ui32 i = end; i-- > begin;) {
                        const ui32 position = positions[i];
                        ui32* cell = stats + (keys[position] & ~ui32(1));
                        const ui32 count = cell[0];
                        counts[position] = static_cast<ui16>(EncodeCount(count));
                        largest = Max(largest, count);
                        if (out[position] == 0) {
                            cell[0] = 0;
                            cell[1] = 0;
                        }
                    }
                } else if (ui64(end - begin) * 4 < groupCount) {
                    for (ui32 i = begin; i < end; ++i) {
                        ui32* cell = stats + (keys[positions[i]] & ~ui32(1));
                        cell[0] = 0;
                        cell[1] = 0;
                    }
                } else {
                    std::memset(stats, 0, groupCount * 2 * sizeof(ui32));
                }
            }
            *maxCount = largest;
        }

        struct TPackKeys {
            ui64 GroupCount = 1;
            TVector<ui16> Narrow;
            TVector<ui32> Wide;
        };

        void BuildPackKeys(const ui32* groups, ui64 groupCount, const ui32* order, TPackKeys* keys) const {
            const ui32 stride = 1 + TargetBorders;
            keys->GroupCount = groupCount;
            CB_ENSURE(groupCount * stride < (ui64(1) << 32),
                      "Too many category combinations times target borders for Metal CTR statistics");
            const bool narrow = groupCount * stride <= 65536;
            if (narrow) {
                keys->Narrow.yresize(AllRows);
            } else {
                keys->Wide.yresize(AllRows);
            }
            ParallelRanges(Executor, AllRows, 65536, [&](ui64 begin, ui64 end, ui32) {
                for (ui64 position = begin; position < end; ++position) {
                    const bool learn = position < LearnRows;
                    const ui32 row = learn ? order[position] : static_cast<ui32>(position);
                    const ui32 key = (groups ? groups[row] : 0) * stride + (learn ? TargetClass[row] : 0);
                    if (narrow) {
                        keys->Narrow[position] = static_cast<ui16>(key);
                    } else {
                        keys->Wide[position] = key;
                    }
                }
            });
        }

        // Count-code thresholds of one counter column from a sorted sample of codes;
        // also sets the column's value borders and bin count.
        // counter_calc_method=Full: like CUDA, frequency statistics of simple CTRs
        // (and Counter CTRs) count learn and evaluation rows during training; the
        // exported tables hold learn rows only.
        bool IsFullCounter(const TCtrTask& task, ECtrType type) const {
            if (!FullCounters) return false;
            if (type == ECtrType::Counter) return true;
            const auto& combination = task.Combination;
            return type == ECtrType::FeatureFreq && combination.CatFeatures.size() == 1 &&
                combination.BinFeatures.empty() && combination.OneHotFeatures.empty();
        }

        TVector<ui32> SetCounterBorders(const TVector<ui32>& sortedSample, ui32 maxCount, ui64 total, TColumn* info) const {
            const ui32 sampleSize = sortedSample.size();
            TVector<ui32> thresholds;
            for (ui32 i = 0; i < info->Spec.BorderCount; ++i) {
                const ui32 threshold = sortedSample[ui64(i + 1) * sampleSize / (info->Spec.BorderCount + 1)];
                if (threshold < sortedSample.back() && (thresholds.empty() || thresholds.back() < threshold)) {
                    thresholds.push_back(threshold);
                }
            }
            const double denominator = (info->Spec.Type == ECtrType::Counter ? double(maxCount) : double(total)) +
                info->Spec.PriorDenom;
            info->Borders.clear();
            for (ui32 threshold : thresholds) {
                // Largest count whose code does not exceed the threshold code.
                const double count = double(DecodeCount(threshold + 1)) - 1.0;
                info->Borders.push_back(static_cast<float>((count + 0.5 + info->Spec.PriorNum) / denominator));
            }
            info->Bins = thresholds.size() + 1;
            return thresholds;
        }

        struct TDirectTask {
            ui32 Task, FirstColumn;
        };

        // Low-cardinality projections of one block word, computed together in two
        // sequential sweeps over the positions: statistics tables indexed by
        // (group, value) are small enough to stay in cache.
        void RunDirect(const TVector<TDirectTask>& pending, ui32 word, const TPackKeys& keys,
                       const TVector<TVector<ui8>>& posValues, const ui32* accumulated, TBlock* block) {
            struct TState {
                const ui8* Values;
                ui32 Card, Shift;
                const TFastSpecs* Fast;
                TCtrBinner Binner;
                TVector<ui32> Stats, Extra;
                ui32* StatsPtr;
                ui32* ExtraPtr;
            };
            const ui32 count = pending.size(), words = block->Words;
            const ui64 groupCount = keys.GroupCount;
            const ui16* key = keys.Narrow.data();
            TVector<TState> states(count);
            bool anyCounter = false;
            for (ui32 t = 0; t < count; ++t) {
                const auto& task = (*block->Tasks)[pending[t].Task];
                auto& state = states[t];
                state.Values = posValues[task.Cat].data();
                state.Card = CtrCats[task.Cat].Card;
                state.Shift = (pending[t].FirstColumn % 8) * 4;
                state.Fast = &FastSpecs.at(task.Specs);
                state.Stats.assign(groupCount * state.Card * 2, 0);
                state.Extra.assign(groupCount * state.Card, 0);
                state.StatsPtr = state.Stats.data();
                state.ExtraPtr = state.Extra.data();
                anyCounter |= state.Fast->Counters > 0;
            }
            TState* all = states.data();
            if (anyCounter) {
                for (ui64 position = 0; position < LearnRows; ++position) {
                    const ui32 group = key[position] >> 1;
                    for (ui32 t = 0; t < count; ++t) ++all[t].ExtraPtr[group * all[t].Card + all[t].Values[position]];
                }
                const ui32 sampleSize = static_cast<ui32>(Min<ui64>(LearnRows, 8192));
                TVector<ui32> sample(sampleSize), bits;
                for (ui32 t = 0; t < count; ++t) {
                    auto& state = states[t];
                    const auto& task = (*block->Tasks)[pending[t].Task];
                    const ui64 cells = groupCount * state.Card;
                    if (!state.Fast->Counters) {
                        Fill(state.Extra.begin(), state.Extra.end(), 0);
                        continue;
                    }
                    for (ui32 i = 0; i < sampleSize; ++i) {
                        const ui64 position = ui64(i) * LearnRows / sampleSize;
                        sample[i] = EncodeCount(state.ExtraPtr[(key[position] >> 1) * state.Card + state.Values[position]]);
                    }
                    Sort(sample);
                    const ui32 maxCount = *MaxElement(state.Extra.begin(), state.Extra.end());
                    bits.assign(cells, 0);
                    ui32 column = pending[t].FirstColumn;
                    for (const auto& spec : *task.Specs) {
                        if (IsCounter(spec.Type)) {
                            const auto thresholds = SetCounterBorders(sample, maxCount, LearnRows, &block->Columns[column]);
                            const ui32 shift = (column - pending[t].FirstColumn) * 4;
                            for (ui64 cell = 0; cell < cells; ++cell) {
                                const ui32 code = EncodeCount(state.ExtraPtr[cell]);
                                ui32 bin = 0;
                                for (ui32 threshold : thresholds) bin += code > threshold;
                                bits[cell] |= bin << shift;
                            }
                        }
                        ++column;
                    }
                    std::memcpy(state.ExtraPtr, bits.data(), cells * sizeof(ui32));
                }
            }
            const ui32 limit = TFastSpecs::SmallTotals;
            ui32* __restrict destination = block->Data + word;
            // Local copies keep the per-task state in registers across the stores.
            constexpr ui32 MaxTasks = 8;
            CB_ENSURE(count <= MaxTasks, "Too many projections in one block word");
            const ui8* values[MaxTasks];
            ui32* statsOf[MaxTasks];
            const ui32* extraOf[MaxTasks];
            ui32 cards[MaxTasks], shifts[MaxTasks];
            for (ui32 t = 0; t < count; ++t) {
                values[t] = all[t].Values;
                statsOf[t] = all[t].StatsPtr;
                extraOf[t] = all[t].ExtraPtr;
                cards[t] = all[t].Card;
                shifts[t] = all[t].Shift;
            }
            // First sweep: the state code of every learn position, per task.
            TVector<ui16> codeStorage;
            codeStorage.yresize(LearnRows * count);
            ui16* __restrict codes = codeStorage.data();
            auto sweep = [&](const ui32 tasks) {
                for (ui64 position = 0; position < LearnRows; ++position) {
                    const ui32 packedKey = key[position];
                    const ui32 group = packedKey >> 1, targetClass = packedKey & 1;
                    for (ui32 t = 0; t < tasks; ++t) {
                        const ui32 cell = group * cards[t] + values[t][position];
                        ui32* stats = statsOf[t] + 2 * ui64(cell);
                        const ui32 total = stats[0], good = stats[1];
                        codes[position * tasks + t] = static_cast<ui16>(TFastSpecs::Code(total, good));
                        stats[0] = total + 1;
                        stats[1] = good + targetClass;
                    }
                }
            };
            // Constant trip counts let the per-task loop unroll.
            switch (count) {
                case 1: sweep(1); break;
                case 2: sweep(2); break;
                case 3: sweep(3); break;
                case 4: sweep(4); break;
                default: sweep(count); break;
            }
            const ui16* lutOf[MaxTasks];
            bool allLuts = true;
            for (ui32 t = 0; t < count; ++t) {
                const auto& task = (*block->Tasks)[pending[t].Task];
                TColumn* columns[4];
                for (ui32 k = 0; k < all[t].Fast->Count; ++k) columns[k] = &block->Columns[pending[t].FirstColumn + k];
                PrepareBinner(*all[t].Fast, codes + t, count, task, columns, &all[t].Binner);
                lutOf[t] = all[t].Binner.Lut.data();
                allLuts &= !all[t].Binner.Lut.empty();
            }
            // Second sweep: bins of the learn positions.
            auto emit = [&](const ui32 tasks) {
                for (ui64 position = 0; position < LearnRows; ++position) {
                    const ui32 group = key[position] >> 1;
                    ui32 value = accumulated[position];
                    for (ui32 t = 0; t < tasks; ++t) {
                        const ui32 cell = group * cards[t] + values[t][position];
                        value |= (ui32(lutOf[t][codes[position * tasks + t]]) | extraOf[t][cell]) << shifts[t];
                    }
                    destination[position * words] = value;
                }
            };
            if (allLuts) {
                switch (count) {
                    case 1: emit(1); break;
                    case 2: emit(2); break;
                    case 3: emit(3); break;
                    case 4: emit(4); break;
                    default: emit(count); break;
                }
            } else {
                for (ui64 position = 0; position < LearnRows; ++position) {
                    const ui32 group = key[position] >> 1;
                    ui32 value = accumulated[position];
                    for (ui32 t = 0; t < count; ++t) {
                        const ui32 cell = group * cards[t] + values[t][position];
                        value |= (all[t].Binner.PackCode(codes[position * count + t]) | extraOf[t][cell]) << shifts[t];
                    }
                    destination[position * words] = value;
                }
            }
            // Evaluation rows read the final statistics and are binned exactly.
            for (ui64 position = LearnRows; position < AllRows; ++position) {
                const ui32 group = key[position] >> 1;
                ui32 value = accumulated[position];
                for (ui32 t = 0; t < count; ++t) {
                    const ui32 cell = group * cards[t] + values[t][position];
                    const ui32* stats = statsOf[t] + 2 * ui64(cell);
                    const ui32 total = stats[0], good = stats[1];
                    const ui32 packed = total < limit ? all[t].Binner.PackCode(total * (total + 1) / 2 + good)
                                                      : all[t].Binner.PackExact(total, good);
                    value |= (packed | extraOf[t][cell]) << shifts[t];
                }
                destination[position * words] = value;
            }
        }

        void FillCtrBlock(const TVector<ui32>& tasks, ui32 unitFirstColumn, const TPackKeys& keys,
                          const TVector<TCatIndex>& indexes, const TVector<TVector<ui8>>& posValues,
                          const TVector<char>& direct, TBlock* block) {
            TVector<TDirectTask> pending;
            const ui32 bits = block->Bits, perWord = 32 / bits, words = block->Words;
            TVector<ui32> accumulated(AllRows, 0), table, evalCounts;
            TVector<ui16> counts, fullCounts, packedBins;
            TVector<TEvalFix> fixes;
            TVector<TVector<ui8>> bytes;
            ui32 column = unitFirstColumn;
            i64 openWord = -1;
            auto flush = [&]() {
                if (openWord < 0) return;
                if (!pending.empty()) {
                    THPTimer directTimer;
                    RunDirect(pending, openWord, keys, posValues, accumulated.data(), block);
                    PhaseNs[3] += static_cast<ui64>(directTimer.Passed() * 1e9);
                    pending.clear();
                } else {
                    ui32* destination = block->Data + openWord;
                    for (ui64 row = 0; row < AllRows; ++row) destination[row * words] = accumulated[row];
                }
                std::memset(accumulated.data(), 0, AllRows * sizeof(ui32));
                openWord = -1;
            };
            auto open = [&](ui32 columnIndex) {
                const i64 word = columnIndex / perWord;
                if (word != openWord) {
                    flush();
                    openWord = word;
                }
            };
            const ui32 sampleSize = static_cast<ui32>(Min<ui64>(LearnRows, 8192));
            TVector<ui32> sampleCounts(sampleSize);
            for (ui32 taskIndex : tasks) {
                const auto& task = (*block->Tasks)[taskIndex];
                const TCtrCat& cat = CtrCats[task.Cat];
                TVector<TOrderedSpec> ordered;
                TVector<ui32> orderedColumns, counterColumns;
                const ui32 firstColumn = column;
                for (const auto& spec : *task.Specs) {
                    if (IsCounter(spec.Type)) {
                        counterColumns.push_back(column);
                    } else {
                        TOrderedSpec item;
                        item.Buckets = spec.Type == ECtrType::Buckets;
                        item.TargetBorderIdx = spec.TargetBorderIdx;
                        item.PriorNum = spec.PriorNum;
                        item.PriorDenom = spec.PriorDenom;
                        item.BorderCount = spec.BorderCount;
                        ordered.push_back(item);
                        orderedColumns.push_back(column);
                    }
                    ++column;
                }
                if (direct[taskIndex]) {
                    open(firstColumn);
                    pending.push_back({taskIndex, firstColumn});
                    continue;
                }
                // counter_calc_method=Full makes Counter CTRs count the evaluation rows too.
                bool needCounts = false, needFull = false;
                for (ui32 counterColumn : counterColumns) {
                    const bool full = IsFullCounter(task, block->Columns[counterColumn].Spec.Type);
                    (full ? needFull : needCounts) = true;
                }
                if (needCounts && counts.empty()) counts.yresize(AllRows);
                if (needFull && fullCounts.empty()) fullCounts.yresize(AllRows);
                ui32 maxCount = 0, maxFullCount = 0;
                THPTimer phase;
                const TFastSpecs& fast = FastSpecs.at(task.Specs);
                const bool simpleCtr = IsSimpleCtr(task);
                if (fast.Ok) {
                    if (packedBins.empty()) packedBins.yresize(AllRows);
                    ui16* codes = packedBins.data();
                    if (!keys.Narrow.empty()) {
                        RunCtrTaskFast(indexes[task.Cat], cat.Card, keys.Narrow.data(), keys.GroupCount,
                                       codes, needCounts ? counts.data() : nullptr, &maxCount, table, fixes);
                    } else {
                        RunCtrTaskFast(indexes[task.Cat], cat.Card, keys.Wide.data(), keys.GroupCount,
                                       codes, needCounts ? counts.data() : nullptr, &maxCount, table, fixes);
                    }
                    // Codes become packed bins in place.
                    TColumn* columns[4];
                    for (ui32 k = 0; k < fast.Count; ++k) columns[k] = &block->Columns[orderedColumns[k]];
                    TCtrBinner binner;
                    PrepareBinner(fast, codes, 1, task, columns, &binner);
                    if (!binner.Lut.empty()) {
                        const ui16* lut = binner.Lut.data();
                        for (ui64 row = 0; row < AllRows; ++row) codes[row] = lut[codes[row]];
                    } else {
                        for (ui64 row = 0; row < AllRows; ++row) codes[row] = static_cast<ui16>(binner.PackCode(codes[row]));
                    }
                    for (const auto& fix : fixes) codes[fix.Position] = static_cast<ui16>(binner.PackExact(fix.Total, fix.Good));
                } else {
                    TVector<TVector<float>> raw(ordered.size());
                    for (ui32 i = 0; i < ordered.size(); ++i) {
                        raw[i].yresize(AllRows);
                        ordered[i].Raw = raw[i].data();
                    }
                    if (!keys.Narrow.empty()) {
                        RunCtrTask(indexes[task.Cat], cat.Card, keys.Narrow.data(), keys.GroupCount, ordered,
                                   needCounts ? counts.data() : nullptr, needFull ? fullCounts.data() : nullptr,
                                   &maxCount, &maxFullCount, table, evalCounts);
                    } else {
                        RunCtrTask(indexes[task.Cat], cat.Card, keys.Wide.data(), keys.GroupCount, ordered,
                                   needCounts ? counts.data() : nullptr, needFull ? fullCounts.data() : nullptr,
                                   &maxCount, &maxFullCount, table, evalCounts);
                    }
                    const ui32 ctrSample = CtrSampleSize();
                    for (ui32 i = 0; i < ordered.size(); ++i) {
                        const float* values = raw[i].data();
                        float low = std::numeric_limits<float>::max(), high = -low;
                        if (simpleCtr) {
                            for (ui64 row = 0; row < LearnRows; ++row) {
                                low = Min(low, values[row]);
                                high = Max(high, values[row]);
                            }
                        } else {
                            for (ui32 draw = 0; draw < ctrSample; ++draw) {
                                const float value = values[ui64(draw) * LearnRows / ctrSample];
                                low = Min(low, value);
                                high = Max(high, value);
                            }
                        }
                        auto& borders = block->Columns[orderedColumns[i]].Borders;
                        borders = simpleCtr ? SimpleCtrBorders(task, block->Columns[orderedColumns[i]].Spec, low, high)
                                            : CtrBorders(low, high, ordered[i].BorderCount, false);
                        if (bytes.size() <= i) bytes.emplace_back(AllRows);
                        ui8* out = bytes[i].data();
                        const float* first = borders.data();
                        const float* last = first + borders.size();
                        for (ui64 row = 0; row < AllRows; ++row) {
                            // Number of borders below the value.
                            out[row] = static_cast<ui8>(std::lower_bound(first, last, values[row]) - first);
                        }
                    }
                }
                {
                    const ui64 ns = static_cast<ui64>(phase.PassedReset() * 1e9);
                    PhaseNs[0] += ns;
                    ui32 bucket = 0;
                    while ((ui64(2) << bucket) < cat.Card) ++bucket;
                    CardNs[bucket] += ns;
                    CardTasks[bucket] += 1;
                }
                TVector<TVector<ui32>> thresholdsOf(counterColumns.size());
                for (int full = 0; full < 2; ++full) {
                    if (!(full ? needFull : needCounts)) continue;
                    const ui16* source = full ? fullCounts.data() : counts.data();
                    for (ui32 i = 0; i < sampleSize; ++i) sampleCounts[i] = source[ui64(i) * LearnRows / sampleSize];
                    Sort(sampleCounts);
                    for (ui32 c = 0; c < counterColumns.size(); ++c) {
                        auto& info = block->Columns[counterColumns[c]];
                        if (IsFullCounter(task, info.Spec.Type) != bool(full)) continue;
                        thresholdsOf[c] = SetCounterBorders(sampleCounts, full ? maxFullCount : maxCount, full ? AllRows : LearnRows, &info);
                    }
                }
                PhaseNs[1] += static_cast<ui64>(phase.PassedReset() * 1e9);
                // Columns leave in declaration order so each word is written once.
                ui32 nextOrdered = 0, nextCounter = 0;
                ui32* acc = accumulated.data();
                for (ui32 current = firstColumn; current < column; ++current) {
                    open(current);
                    const ui32 shift = (current % perWord) * bits;
                    if (nextOrdered < orderedColumns.size() && orderedColumns[nextOrdered] == current) {
                        if (fast.Ok) {
                            // Adjacent 4-bit columns of one word leave in a single pass.
                            ui32 run = 1;
                            while (bits == 4 && nextOrdered + run < orderedColumns.size() &&
                                   orderedColumns[nextOrdered + run] == current + run &&
                                   (current + run) / perWord == current / perWord) ++run;
                            const ui32 down = 4 * nextOrdered, mask = (ui32(1) << (4 * run)) - 1;
                            const ui16* packed = packedBins.data();
                            for (ui64 row = 0; row < AllRows; ++row) acc[row] |= ((ui32(packed[row]) >> down) & mask) << shift;
                            nextOrdered += run;
                            current += run - 1;
                            continue;
                        }
                        const ui8* values = bytes[nextOrdered++].data();
                        for (ui64 row = 0; row < AllRows; ++row) acc[row] |= ui32(values[row]) << shift;
                        continue;
                    }
                    const bool fullColumn = IsFullCounter(task, block->Columns[current].Spec.Type);
                    const auto& thresholds = thresholdsOf[nextCounter++];
                    if (thresholds.empty()) continue;
                    // Codes above the last threshold share the top bin.
                    const ui32 top = thresholds.back() + 1;
                    TVector<ui8> binOf(top + 1);
                    ui32 bin = 0;
                    for (ui32 code = 0; code <= top; ++code) {
                        while (bin < thresholds.size() && code > thresholds[bin]) ++bin;
                        binOf[code] = static_cast<ui8>(bin);
                    }
                    const ui16* source = fullColumn ? fullCounts.data() : counts.data();
                    const ui8* lookup = binOf.data();
                    for (ui64 row = 0; row < AllRows; ++row) {
                        acc[row] |= ui32(lookup[Min<ui32>(source[row], top)]) << shift;
                    }
                }
                PhaseNs[2] += static_cast<ui64>(phase.PassedReset() * 1e9);
            }
            flush();
        }

        // --- derivatives -------------------------------------------------------------------

        // Fills Der1/Der2 (sample-weighted) at Approx plus optional per-leaf deltas.
        void ComputeDerivatives(TConstArrayRef<double> leafDeltas) {
            const bool exponent = Calcer->GetIsExpApprox();
            const float* weights = Weights.empty() ? nullptr : Weights.data();
            ParallelRanges(Executor, LearnRows, 8192, [&](ui64 begin, ui64 end, ui32) {
                const ui32 count = end - begin;
                TVector<TDers> ders(count);
                TVector<double> approx(count);
                for (ui32 i = 0; i < count; ++i) {
                    double value = Approx[begin + i];
                    if (!leafDeltas.empty()) value += leafDeltas[LeafOf[begin + i]];
                    approx[i] = exponent ? std::exp(value) : value;
                }
                Calcer->CalcDersRange(0, count, false, approx.data(), nullptr, Targets.data() + begin,
                                      weights ? weights + begin : nullptr, ders.data());
                for (ui32 i = 0; i < count; ++i) {
                    Der1[begin + i] = ders[i].Der1;
                    Der2[begin + i] = ders[i].Der2;
                }
            });
        }

        // Bootstrap weights and quantized (gradient, weight) pairs for the GPU.
        void PrepareGradients(ui64 seed, const TVector<ui32>& order) {
            Y_UNUSED(order);
            const auto& bootstrap = Options.ObliviousTreeOptions->BootstrapConfig.Get();
            const EBootstrapType type = bootstrap.GetBootstrapType();
            const float temperature = bootstrap.GetBaggingTemperature();
            const float fraction = bootstrap.GetTakenFraction();
            const double poissonLimit = type == EBootstrapType::Poisson && fraction < 1.0f
                ? std::exp(-double(bootstrap.GetPoissonLambda())) : 0.0;
            const ui32 blocks = (LearnRows + 65535) / 65536;
            // Minimal variance sampling: keep row i with probability
            // min(1, sqrt(g_i^2 + lambda) / threshold) and weight it by the inverse,
            // the threshold being chosen so that `subsample` of the rows survive.
            double mvsLambda = 0, mvsThreshold = 0;
            if (type == EBootstrapType::MVS && fraction < 1.0f) {
                if (const auto reg = bootstrap.GetMvsReg()) {
                    mvsLambda = *reg;
                } else {
                    double sum = 0;
                    for (ui64 row = 0; row < LearnRows; ++row) sum += std::fabs(Der1[row]);
                    mvsLambda = (sum / LearnRows) * (sum / LearnRows);
                }
                // The threshold is estimated from an evenly spaced sample of rows.
                const ui32 sampleSize = static_cast<ui32>(Min<ui64>(LearnRows, 1u << 17));
                TVector<double> sample(sampleSize);
                for (ui32 i = 0; i < sampleSize; ++i) {
                    const double g = Der1[ui64(i) * LearnRows / sampleSize];
                    sample[i] = std::sqrt(g * g + mvsLambda);
                }
                Sort(sample);
                // Largest-first scan: with k rows above the threshold kept surely,
                // threshold = (sum of the others) / (target - k).
                const double target = double(fraction) * sampleSize;
                double below = 0;
                for (double value : sample) below += value;
                mvsThreshold = below / target;
                for (ui32 k = 0; k < sampleSize && k < target; ++k) {
                    const double candidate = below / (target - k);
                    mvsThreshold = candidate;
                    if (sample[sampleSize - 1 - k] <= candidate) break;
                    below -= sample[sampleSize - 1 - k];
                }
            }
            TVector<double> maxGradient(blocks, 0), maxWeight(blocks, 0), sumSquares(blocks, 0), sumWeights(blocks, 0);
            TVector<ui8> unitWeights(blocks, 1);
            if (SampleWeight.empty()) {
                SampleWeight.yresize(LearnRows);
                Gradient.yresize(LearnRows);
            }
            ParallelRanges(Executor, LearnRows, 65536, [&](ui64 begin, ui64 end, ui32 block) {
                double localMaxGradient = 0, localMaxWeight = 0, localSquares = 0, localWeightSum = 0;
                bool unit = true;
                for (ui64 row = begin; row < end; ++row) {
                    float sample = 1.0f;
                    if (type == EBootstrapType::Bayesian) {
                        const double u = UniformFromHash(Mix64(seed ^ (row * 0x9E3779B97F4A7C15ull)));
                        sample = temperature == 1.0f ? static_cast<float>(-std::log(u))
                            : static_cast<float>(std::pow(-std::log(u), double(temperature)));
                    } else if (type == EBootstrapType::Bernoulli) {
                        sample = UniformFromHash(Mix64(seed ^ (row * 0x9E3779B97F4A7C15ull))) <= fraction ? 1.0f : 0.0f;
                    } else if (type == EBootstrapType::Poisson && poissonLimit > 0.0) {
                        // Knuth's method; lambda = -log(1 - subsample) is small.
                        ui64 state = Mix64(seed ^ (row * 0x9E3779B97F4A7C15ull));
                        double product = UniformFromHash(state);
                        ui32 draws = 0;
                        while (product > poissonLimit && draws < 64) {
                            state = Mix64(state + 0x9E3779B97F4A7C15ull);
                            product *= UniformFromHash(state);
                            ++draws;
                        }
                        sample = static_cast<float>(draws);
                    } else if (mvsThreshold > 0.0) {
                        const double probability = std::sqrt(Der1[row] * Der1[row] + mvsLambda) / mvsThreshold;
                        if (probability < 1.0) {
                            sample = UniformFromHash(Mix64(seed ^ (row * 0x9E3779B97F4A7C15ull))) <= probability
                                ? static_cast<float>(1.0 / probability) : 0.0f;
                        }
                    }
                    // Newton split scores weigh rows by the (already sample-weighted) curvature.
                    const float weight = (NewtonScore ? static_cast<float>(Max(-Der2[row], 0.0))
                        : (Weights.empty() ? 1.0f : Weights[row])) * sample;
                    const float gradient = static_cast<float>(Der1[row]) * sample;
                    SampleWeight[row] = weight;
                    Gradient[row] = gradient;
                    localSquares += Der1[row] * Der1[row];
                    localMaxGradient = Max(localMaxGradient, double(std::fabs(gradient)));
                    localMaxWeight = Max(localMaxWeight, double(weight));
                    localWeightSum += weight;
                    unit &= weight == 1.0f;
                }
                maxGradient[block] = localMaxGradient;
                maxWeight[block] = localMaxWeight;
                sumSquares[block] = localSquares;
                sumWeights[block] = localWeightSum;
                unitWeights[block] = unit;
            });
            double gradientLimit = 0, weightLimit = 0, squares = 0, weightSum = 0;
            Y_UNUSED(weightSum);
            bool unit = true;
            for (ui32 block = 0; block < blocks; ++block) {
                gradientLimit = Max(gradientLimit, maxGradient[block]);
                weightLimit = Max(weightLimit, maxWeight[block]);
                squares += sumSquares[block];
                weightSum += sumWeights[block];
                unit &= bool(unitWeights[block]);
            }
            DerivativeStDev = std::sqrt(squares / LearnRows);
            // |value| <= 2^17 keeps every tile sum (<= 8192 rows) inside int32.
            const double gradientFactor = gradientLimit > 0 ? HistogramQuanta / gradientLimit : 1.0;
            const double weightFactor = unit ? 1.0 : (weightLimit > 0 ? HistogramQuanta / weightLimit : 1.0);
            GradientScale = static_cast<float>(1.0 / gradientFactor);
            WeightScale = static_cast<float>(1.0 / weightFactor);
            // Randomized rounding keeps the histogram sums unbiased: with plain
            // rounding, rows far below the largest gradient or weight (heavy tails,
            // outliers, one dominant sample weight) would all become zero, or all
            // round the same way, and vanish from or distort the split search.
            // It is decided per row: a value of at least 128 quanta is rounded to
            // nearest, which is accurate to a fraction of a percent and keeps runs
            // comparable with the CPU trainer; a smaller one is rounded up with
            // probability equal to its fraction. Whole numbers (unit weights) stay
            // exact either way. No statistic of the whole sample decides this: one
            // huge row must not switch the rounding of all the others.
            i32* quantized = Gpu->GradientWeights();
            const ui64 ditherSeed = Mix64(seed ^ 0xD1B54A32D192ED03ull);
            constexpr double exactFrom = 128.0;
            ParallelRanges(Executor, LearnRows, 65536, [&](ui64 begin, ui64 end, ui32) {
                for (ui64 row = begin; row < end; ++row) {
                    const double g = Gradient[row] * gradientFactor, w = SampleWeight[row] * weightFactor;
                    const bool ditherGradient = std::fabs(g) < exactFrom, ditherWeight = !unit && w < exactFrom;
                    const ui64 hash = ditherGradient || ditherWeight ? Mix64(ditherSeed + row) : 0;
                    quantized[2 * row] = static_cast<i32>(ditherGradient
                        ? std::floor(g + double(hash >> 40) * (1.0 / 16777216.0)) : std::rint(g));
                    quantized[2 * row + 1] = static_cast<i32>(ditherWeight
                        ? std::floor(w + double((hash >> 8) & 0xFFFFFF) * (1.0 / 16777216.0)) : std::rint(w));
                }
            });
        }

        // --- tree growing ------------------------------------------------------------------

        // Jobs for the leaves [firstLeaf, firstLeaf + leaves): slot = leaf - firstLeaf.
        // With `small`, firstLeaf is 0 and only the smaller child of each pair is built.
        void BuildJobs(ui32 firstLeaf, ui32 leaves, bool small, ui32* jobCount, ui32* reduceCount) {
            TJob* jobs = Gpu->Jobs(small);
            TReduce* reduces = Gpu->Reduces(small);
            ui32* smallIsRight = Gpu->SmallIsRight();
            ui32 nJobs = 0, nReduces = 0, scratch = 0;
            const ui32 half = leaves / 2;
            const ui32 count = small ? half : leaves;
            for (ui32 i = 0; i < count; ++i) {
                ui32 source = firstLeaf + i, slot = i;
                if (small) {
                    const ui32 left = SegEnd[i] - SegBegin[i], right = SegEnd[i + half] - SegBegin[i + half];
                    source = right <= left ? i + half : i;
                    smallIsRight[i] = source == i + half;
                    slot = i + half;
                }
                const ui32 begin = SegBegin[source], end = SegEnd[source];
                const ui32 tiles = end - begin <= TileRows ? 1 : (end - begin + TileRows - 1) / TileRows;
                CB_ENSURE(nJobs + tiles <= Gpu->JobCapacity() && (tiles == 1 || scratch + tiles <= Gpu->ScratchSlots()),
                          "Metal fast job capacity exceeded");
                if (tiles == 1) {
                    jobs[nJobs++] = {begin, end, slot, 0};
                    continue;
                }
                const ui32 first = scratch;
                for (ui32 start = begin; start < end; start += TileRows) {
                    jobs[nJobs++] = {start, Min(start + TileRows, end), HistSlots + scratch++, 0};
                }
                reduces[nReduces++] = {slot, HistSlots + first, scratch - first, 0};
            }
            CB_ENSURE(nJobs <= Gpu->JobCapacity() && scratch <= Gpu->ScratchSlots(), "Metal fast job capacity exceeded");
            *jobCount = nJobs;
            *reduceCount = nReduces;
        }

        bool FeatureSampled(ui64 seed, const TBlock& block, const TColumn& column, float rsm) const {
            Y_UNUSED(block);
            const ui64 key = (ui64(column.Kind) << 40) ^ ui64(column.Feature) ^ (column.Kind == TColumn::Ctr ? ui64(column.Task) << 20 : 0);
            return UniformFromHash(Mix64(seed * 31 + key)) <= rsm;
        }

        static ui64 CtrKey(const TFeatureCombination& combination, const TCtrSpec& spec) {
            ui64 key = combination.GetHash();
            key = Mix64(key ^ (ui64(spec.Type) + 0x9E3779B97F4A7C15ull));
            key = Mix64(key ^ ui64(spec.TargetBorderIdx) ^ (ui64(spec.BorderCount) << 32));
            key = Mix64(key ^ BitCast<ui32>(static_cast<float>(spec.PriorNum)));
            key = Mix64(key ^ (ui64(BitCast<ui32>(static_cast<float>(spec.PriorDenom))) << 32));
            return key;
        }

        double CtrUniqueValues(const TFeatureCombination& combination) const {
            double values = std::ldexp(1.0, static_cast<int>(combination.BinFeatures.size() + combination.OneHotFeatures.size()));
            for (int cat : combination.CatFeatures) {
                const auto found = CatUniqueValues.find(cat);
                values *= found == CatUniqueValues.end() ? 1.0 : double(found->second);
            }
            return Min(values, double(LearnRows));
        }

        TModelSplit MakeSplit(const TSelectedSplit& selected) {
            const auto& column = selected.Block->Columns[selected.Column];
            if (column.Kind == TColumn::Float) {
                const auto& feature = AllFloatFeatures[column.Feature];
                return TModelSplit(TFloatSplit{feature.Position.Index, feature.Borders[column.Base + selected.Bin]});
            }
            if (column.Kind == TColumn::OneHot) {
                return TModelSplit(TOneHotSplit(column.Feature, static_cast<int>(PerfectToHashed[column.Feature][selected.Bin])));
            }
            if (column.Kind == TColumn::Estimated) {
                return TModelSplit(TEstimatedFeatureSplit(EstimatedFeatures[column.Feature].Feature, column.Borders[selected.Bin]));
            }
            const auto& combination = (*selected.Block->Tasks)[column.Task].Combination;
            TModelCtrSplit ctr;
            ctr.Ctr.Base.Projection = combination;
            ctr.Ctr.Base.CtrType = column.Spec.Type;
            ctr.Ctr.Base.TargetBorderClassifierIdx = 0;
            ctr.Ctr.TargetBorderIdx = column.Spec.TargetBorderIdx;
            ctr.Ctr.PriorNum = column.Spec.PriorNum;
            ctr.Ctr.PriorDenom = column.Spec.PriorDenom;
            ctr.Ctr.Shift = 0.0f;
            ctr.Ctr.Scale = 1.0f;
            ctr.Border = column.Borders[selected.Bin];
            if (!Projections.contains(combination)) Projections[combination] = MakeProjection(combination);
            return TModelSplit(ctr);
        }

        static ui64 FloatKey(ui32 feature, ui32 part) {
            return (ui64(feature) << 16) | part;
        }

        // Index of the split's border within its feature; `block`/`column` receive the
        // byte column that holds it and `local` the bin to compare that column with.
        ui32 FloatSplitIndex(const TFloatSplit& split, const TBlock** block, ui32* column, ui32* local = nullptr) const {
            // TFloatSplit stores the model float index (Position.Index).
            for (ui32 i = 0; i < AllFloatFeatures.size(); ++i) {
                const auto& feature = AllFloatFeatures[i];
                if (feature.Position.Index != split.FloatFeature) continue;
                const auto border = LowerBound(feature.Borders.begin(), feature.Borders.end(), split.Split);
                CB_ENSURE(border != feature.Borders.end() && *border == split.Split, "Metal fast tensor border is unknown");
                const ui32 index = border - feature.Borders.begin();
                const auto found = FloatColumn.find(FloatKey(i, index / WideFloatPart));
                CB_ENSURE(found != FloatColumn.end(), "Metal fast tensor references an unavailable float feature");
                *block = found->second.first;
                *column = found->second.second;
                if (local) *local = index % WideFloatPart;
                return index;
            }
            CB_ENSURE(false, "Metal fast tensor references an unknown float feature");
        }

        ui32 OneHotBin(const TOneHotSplit& split, const TBlock** block, ui32* column) const {
            const auto found = OneHotColumn.find(split.CatFeatureIdx);
            CB_ENSURE(found != OneHotColumn.end(), "Metal fast tensor references an unknown one-hot feature");
            *block = found->second.first;
            *column = found->second.second;
            const auto& hashes = PerfectToHashed[split.CatFeatureIdx];
            for (ui32 bin = 0; bin < hashes.size(); ++bin) {
                if (static_cast<int>(hashes[bin]) == split.Value) return bin;
            }
            CB_ENSURE(false, "Metal fast tensor references an unknown one-hot value");
        }

        TProjection MakeProjection(const TFeatureCombination& combination) const {
            TProjection projection;
            projection.CatFeatures = combination.CatFeatures;
            const TBlock* block = nullptr;
            ui32 column = 0;
            for (const auto& split : combination.BinFeatures) {
                TBinFeature feature;
                feature.FloatFeature = split.FloatFeature;
                feature.SplitIdx = FloatSplitIndex(split, &block, &column);
                projection.BinFeatures.push_back(feature);
            }
            for (const auto& split : combination.OneHotFeatures) {
                projection.OneHotFeatures.push_back(TOneHotSplit(split.CatFeatureIdx, OneHotBin(split, &block, &column)));
            }
            return projection;
        }

        void ApplySplit(const TSelectedSplit& selected, ui32 depth) {
            const TBlock& block = *selected.Block;
            const auto& column = block.Columns[selected.Column];
            const bool oneHot = column.Kind == TColumn::OneHot;
            // Estimated predicates never join a tree-CTR base (see the tensor scheduler).
            const bool pure = column.Kind != TColumn::Ctr && column.Kind != TColumn::Estimated;
            const ui32* position = block.Remapped ? CurrentPosition : nullptr;
            const ui32 bin = selected.Bin, splitColumn = selected.Column;
            ParallelRanges(Executor, AllRows, 32768, [&](ui64 begin, ui64 end, ui32) {
                for (ui64 row = begin; row < end; ++row) {
                    const ui32 value = block.Read(position ? position[row] : row, splitColumn);
                    const ui32 bit = oneHot ? value == bin : value > bin;
                    SplitBit[row] = bit;
                    LeafOf[row] |= bit << depth;
                    if (pure) PureGroup[row] = PureGroup[row] * 2 + bit;
                }
            });
            if (pure) ++PureBits;
            const ui32 leaves = ui32(1) << depth;
            ui32* index = Gpu->RowIndex();
            auto partition = [&](ui32 leaf, TVector<ui32>& right) {
                const ui32 begin = SegBegin[leaf], end = SegEnd[leaf];
                right.clear();
                ui32 write = begin;
                for (ui32 i = begin; i < end; ++i) {
                    const ui32 row = index[i];
                    if (SplitBit[row]) {
                        right.push_back(row);
                    } else {
                        index[write++] = row;
                    }
                }
                std::memcpy(index + write, right.data(), right.size() * sizeof(ui32));
                SegEnd[leaf] = write;
                SegBegin[leaf + leaves] = write;
                SegEnd[leaf + leaves] = end;
            };
            if (leaves < 8) {
                TVector<ui32> right;
                for (ui32 leaf = 0; leaf < leaves; ++leaf) partition(leaf, right);
            } else {
                ParallelRanges(Executor, leaves, Max<ui32>(1, leaves / (4 * ThreadCount)), [&](ui64 begin, ui64 end, ui32) {
                    TVector<ui32> right;
                    for (ui64 leaf = begin; leaf < end; ++leaf) partition(leaf, right);
                });
            }
        }

        // Dense group ids of a base tensor for every row.
        void ComputeGroups(const TFeatureCombination& base, TVector<ui32>* groups, ui64* groupCount) {
            groups->assign(AllRows, 0);
            ui64 count = 1;
            auto densify = [&]() {
                TCtrTable table;
                table.Init(count, AllRows, 1);
                ui32 next = 0;
                for (ui64 row = 0; row < AllRows; ++row) {
                    ui32& slot = table.Stats[table.Find((*groups)[row])];
                    if (!slot) slot = ++next;
                    (*groups)[row] = slot - 1;
                }
                count = next;
            };
            for (const auto& split : base.BinFeatures) {
                const TBlock* block = nullptr;
                ui32 column = 0;
                ui32 border = 0;
                FloatSplitIndex(split, &block, &column, &border);
                ParallelRanges(Executor, AllRows, 65536, [&](ui64 begin, ui64 end, ui32) {
                    for (ui64 row = begin; row < end; ++row) (*groups)[row] = (*groups)[row] * 2 + (block->Read(row, column) > border);
                });
                count *= 2;
            }
            for (const auto& split : base.OneHotFeatures) {
                const TBlock* block = nullptr;
                ui32 column = 0;
                const ui32 bin = OneHotBin(split, &block, &column);
                ParallelRanges(Executor, AllRows, 65536, [&](ui64 begin, ui64 end, ui32) {
                    for (ui64 row = begin; row < end; ++row) (*groups)[row] = (*groups)[row] * 2 + (block->Read(row, column) == bin);
                });
                count *= 2;
            }
            for (int catIndex : base.CatFeatures) {
                const auto slot = CatSlot.find(catIndex);
                CB_ENSURE(slot != CatSlot.end(), "Metal fast tensor references a non-CTR categorical feature");
                const auto& cat = CtrCats[slot->second];
                if (count * cat.Card >= (ui64(1) << 31)) densify();
                const ui32 card = cat.Card;
                if (count * card >= (ui64(1) << 31)) {
                    // Even the dense ids times this cardinality leave 32 bits
                    // (two very high-cardinality features): number the pairs.
                    THashMap<ui64, ui32> ids;
                    ids.reserve(Min<ui64>(AllRows, count * card));
                    for (ui64 row = 0; row < AllRows; ++row) {
                        const ui64 key = ui64((*groups)[row]) * card + cat.Get(row);
                        (*groups)[row] = ids.emplace(key, static_cast<ui32>(ids.size())).first->second;
                    }
                    count = ids.size();
                    continue;
                }
                ParallelRanges(Executor, AllRows, 65536, [&](ui64 begin, ui64 end, ui32) {
                    for (ui64 row = begin; row < end; ++row) (*groups)[row] = (*groups)[row] * card + cat.Get(row);
                });
                count *= card;
            }
            if (count > 32768) densify();
            *groupCount = count;
        }

        // Submits the coming level's GPU work of blocks whose data is complete.
        void LaunchAhead(const TVector<TBlock*>& blocks) {
            if (!AheadReady) return;
            TLevelParams params = Ahead;
            for (TBlock* block : blocks) {
                if (block->Launched) continue;
                (block->HasParent ? params.SmallBlocks : params.FullBlocks).push_back(block->GpuId);
                block->Launched = true;
            }
            if (!params.SmallBlocks.empty() || !params.FullBlocks.empty()) Gpu->BeginLevel(params);
        }

        // Reconciles the generated packs with the scheduler's active tensors.
        void UpdateTreePacks(const ui32* order, TVector<TBlock*>* active) {
            const auto wanted = Scheduler->GetActiveTensorPacks();
            TSet<TFeatureCombination> wantedBases;
            for (const auto& pack : wanted) wantedBases.insert(pack.Base);
            bool removed = false;
            for (auto it = TreePacks.begin(); it != TreePacks.end();) {
                if (wantedBases.contains(it->first)) {
                    ++it;
                    continue;
                }
                for (const auto& task : it->second->Tasks) GeneratedTensors.erase(task.Combination);
                ReleasePack(it->second.Get());
                it = TreePacks.erase(it);
                removed = true;
            }
            if (removed) {
                active->clear();
                for (auto& block : StaticBlocks) active->push_back(&block);
                if (!EstimatedBlocks.empty()) {
                    for (auto& block : EstimatedBlocks[CurrentPermutation]) active->push_back(&block);
                }
                for (TBlock* block : CurrentSimpleBlocks()) active->push_back(block);
                for (auto& [base, pack] : TreePacks) {
                    for (auto& block : pack->Blocks) active->push_back(&block);
                }
            }
            LaunchAhead(*active);
            for (const auto& pack : wanted) {
                if (TreePacks.contains(pack.Base)) continue;
                TVector<TCtrTask> tasks;
                for (const auto& tensor : pack.Tensors) {
                    if (GeneratedTensors.contains(tensor)) continue;
                    int crossed = -1;
                    for (int catIndex : tensor.CatFeatures) {
                        if (!BinarySearch(pack.Base.CatFeatures.begin(), pack.Base.CatFeatures.end(), catIndex)) crossed = catIndex;
                    }
                    CB_ENSURE(crossed >= 0, "Metal fast tensor has no crossed category");
                    TCtrTask task;
                    task.Combination = tensor;
                    task.Cat = CatSlot.at(crossed);
                    task.Specs = &TreeSpecs;
                    tasks.push_back(std::move(task));
                    GeneratedTensors.insert(tensor);
                }
                auto holder = MakeHolder<TPack>();
                const ui32* groups = PureGroup.data();
                ui64 groupCount = ui64(1) << PureBits;
                TVector<ui32> baseGroups;
                const bool pure = pack.Base.CatFeatures.empty() &&
                    pack.Base.BinFeatures.size() + pack.Base.OneHotFeatures.size() == PureBits;
                if (!pure) {
                    THPTimer groupTimer;
                    ComputeGroups(pack.Base, &baseGroups, &groupCount);
                    groups = baseGroups.data();
                    Detail[2] += groupTimer.Passed();
                    Detail[6] += 1;
                }
                TPack* target = holder.Get();
                // Called under a lock from the worker that completed a block. The GPU
                // runtime is used by nothing else while the pack is being filled.
                const std::function<void(ui32)> ready = [&](ui32 block) {
                    LaunchAhead({&target->Blocks[block]});
                };
                GeneratePack(std::move(tasks), groups, groupCount, CurrentPermutation, target, true, AheadReady ? &ready : nullptr);
                for (auto& block : target->Blocks) active->push_back(&block);
                TreePacks[pack.Base] = std::move(holder);
            }
        }

        TVector<TBlock*> CurrentSimpleBlocks() {
            TVector<TBlock*> result;
            for (ui32 p = 0; p < SimplePacks.size(); ++p) {
                if (!SimplePacks[p]) continue;
                for (auto& block : SimplePacks[p]->Blocks) {
                    if (block.GpuId >= 0) result.push_back(&block);
                }
            }
            return result;
        }


        // --- trees grown leaf by leaf (Lossguide) -------------------------------------------
        //
        // The leaf with the best split is split next until max_leaves. A split costs
        // one histogram of the smaller child (on the GPU when the leaf is large, on
        // the host otherwise); the sibling is the parent minus that child. Leaf
        // histograms and the split search itself live on the host, in double.

        struct TGreedyLeaf {
            ui32 Begin = 0, End = 0;           // learn rows: positions in the row index
            ui32 EvalBegin = 0, EvalEnd = 0;   // evaluation rows: positions in EvalIndex
            ui32 Depth = 0;
            ui32 Node = 0;
            TVector<TVector<double>> Hist;     // per active block: (gradient, weight) per cell
            bool Valid = false;                // has a split that improves the score
            double Gain = 0;                   // after - before, negative is better
            ui32 Block = 0, Column = 0, Bin = 0;
        };

        struct TGreedyNode {
            TModelSplit Split;
            ui32 Left = 0, Right = 0;
            ui32 Leaf = 0;
            bool IsLeaf = true;
        };

        void GreedyHistogram(const TVector<TBlock*>& active, ui32 begin, ui32 end, TVector<TVector<double>>* hist) {
            hist->resize(active.size());
            const ui32 rows = end - begin;
            ui64 features = 0;
            for (const TBlock* block : active) features += block->Columns.size();
            if (ui64(rows) * features >= GreedyGpuWork) {
                TJob* jobs = Gpu->Jobs(false);
                TReduce* reduces = Gpu->Reduces(false);
                ui32 jobCount = 0, reduceCount = 0;
                if (rows <= TileRows) {
                    jobs[jobCount++] = {begin, end, 0, 0};
                } else {
                    const ui32 tiles = (rows + TileRows - 1) / TileRows;
                    CB_ENSURE(tiles <= Gpu->JobCapacity() && tiles <= Gpu->ScratchSlots(), "Metal fast job capacity exceeded");
                    for (ui32 start = begin; start < end; start += TileRows, ++jobCount) {
                        jobs[jobCount] = {start, Min(start + TileRows, end), HistSlots + jobCount, 0};
                    }
                    reduces[reduceCount++] = {0, HistSlots, jobCount, 0};
                }
                std::vector<uint32_t> ids;
                for (const TBlock* block : active) ids.push_back(block->GpuId);
                Gpu->RunHistograms(ids, jobCount, reduceCount, GradientScale, WeightScale);
                for (ui32 b = 0; b < active.size(); ++b) {
                    const ui32 cells = Gpu->CellOffsets(active[b]->GpuId)[active[b]->Columns.size()];
                    const float* source = Gpu->Histogram(active[b]->GpuId);
                    (*hist)[b].assign(source, source + 2 * ui64(cells));
                }
                return;
            }
            const i32* quantized = Gpu->GradientWeights();
            const ui32* index = Gpu->RowIndex();
            auto run = [&](ui32 b) {
                const TBlock& block = *active[b];
                const ui32* offsets = Gpu->CellOffsets(block.GpuId);
                const ui32 columns = block.Columns.size();
                const ui32 cells = offsets[columns];
                TVector<i64> sums(2 * ui64(cells), 0);
                const ui32* position = block.Remapped ? CurrentPosition : nullptr;
                const ui32 perWord = 32 / block.Bits, mask = (1u << block.Bits) - 1u;
                for (ui32 i = begin; i < end; ++i) {
                    const ui64 row = index[i];
                    const i64 gradient = quantized[2 * row], weight = quantized[2 * row + 1];
                    const ui32* words = block.Data + (position ? position[row] : row) * block.Words;
                    ui32 column = 0;
                    for (ui32 word = 0; word < block.Words; ++word) {
                        ui32 value = words[word];
                        for (ui32 k = 0; k < perWord && column < columns; ++k, ++column, value >>= block.Bits) {
                            const ui32 bin = value & mask;
                            if (bin >= offsets[column + 1] - offsets[column]) continue;
                            i64* cell = sums.data() + 2 * ui64(offsets[column] + bin);
                            cell[0] += gradient;
                            cell[1] += weight;
                        }
                    }
                }
                auto& out = (*hist)[b];
                out.yresize(2 * ui64(cells));
                const double gradientScale = GradientScale, weightScale = WeightScale;
                for (ui32 cell = 0; cell < cells; ++cell) {
                    out[2 * cell] = sums[2 * cell] * gradientScale;
                    out[2 * cell + 1] = sums[2 * cell + 1] * weightScale;
                }
            };
            if (active.size() > 1 && ui64(rows) * features >= 100000) {
                DynamicFor(Executor, active.size(), [&](int b) { run(b); });
            } else {
                for (ui32 b = 0; b < active.size(); ++b) run(b);
            }
        }

        // Best split of one leaf: the candidate with the most negative gain, the
        // first one on ties. Candidates that leave a child without weight are skipped.
        void GreedyFindBest(const TVector<TBlock*>& active, const TVector<TVector<ui8>>& allowed,
                            const TVector<TVector<float>>& ctrWeights, double l2, TGreedyLeaf* leaf) const {
            leaf->Valid = false;
            leaf->Gain = 0;
            // Every column's bins add up to the leaf totals.
            ui32 first = 0;
            while (first < active.size() && active[first]->Columns.empty()) ++first;
            if (first == active.size()) return;
            double totalGradient = 0, totalWeight = 0;
            {
                const ui32 bins = Gpu->CellOffsets(active[first]->GpuId)[1];
                const double* cells = leaf->Hist[first].data();
                for (ui32 bin = 0; bin < bins; ++bin) {
                    totalGradient += cells[2 * bin];
                    totalWeight += cells[2 * bin + 1];
                }
            }
            const bool cosine = CosineScore;
            // L2: -sum^2 / (weight + l2) per part. Cosine: -(sum mu) / sqrt(weight mu^2)
            // over the parts, mu being the part's regularized mean.
            auto score = [&](double sumA, double weightA, double sumB, double weightB) {
                if (!cosine) {
                    double result = 0;
                    if (weightA > 1e-20) result -= sumA * (sumA / (weightA + l2));
                    if (weightB > 1e-20) result -= sumB * (sumB / (weightB + l2));
                    return result;
                }
                const double muA = weightA > 0 ? sumA / (weightA + l2) : 0;
                const double muB = weightB > 0 ? sumB / (weightB + l2) : 0;
                return -(sumA * muA + sumB * muB) / std::sqrt(1e-10 + weightA * muA * muA + weightB * muB * muB);
            };
            const double before = score(totalGradient, totalWeight, 0, 0);
            double best = 0;
            ui64 featureOrdinal = 0, bestOrdinal = 0;
            for (ui32 b = 0; b < active.size(); ++b) {
                const TBlock& block = *active[b];
                const ui32* offsets = Gpu->CellOffsets(block.GpuId);
                for (ui32 column = 0; column < block.Columns.size(); ++column) {
                    ++featureOrdinal;
                    if (!allowed[b][column]) continue;
                    const auto& info = block.Columns[column];
                    const ui64 ordinal = info.Order ? info.Order : featureOrdinal;
                    const double* cells = leaf->Hist[b].data() + 2 * ui64(offsets[column]);
                    const double factor = ctrWeights.empty() ? 1.0 : ctrWeights[b][column];
                    const bool oneHot = info.Kind == TColumn::OneHot;
                    const ui32 candidates = oneHot ? (info.Bins == 2 ? 1 : info.Bins) : info.Bins - 1;
                    double sum = 0, weight = 0;
                    for (ui32 bin = 0; bin < candidates; ++bin) {
                        if (oneHot) {
                            sum = cells[2 * bin];
                            weight = cells[2 * bin + 1];
                        } else {
                            sum += cells[2 * bin];
                            weight += cells[2 * bin + 1];
                        }
                        const double otherWeight = totalWeight - weight;
                        if (weight < 1e-20 || otherWeight < 1e-20) continue;
                        const double gain = (score(sum, weight, totalGradient - sum, otherWeight) - before) * factor;
                        if (!(gain < best || (gain == best && leaf->Valid && ordinal < bestOrdinal))) continue;
                        best = gain;
                        bestOrdinal = ordinal;
                        leaf->Valid = true;
                        leaf->Gain = gain;
                        leaf->Block = b;
                        leaf->Column = column;
                        leaf->Bin = bin;
                    }
                }
            }
        }

        // Stable partition of data[0, count): rows for which goesRight is false come
        // first. Returns their number.
        template <class F>
        ui32 GreedyPartition(ui32* data, ui32 count, F&& goesRight) {
            if (count < 65536) {
                GreedyScratch.clear();
                ui32 write = 0;
                for (ui32 i = 0; i < count; ++i) {
                    const ui32 row = data[i];
                    if (goesRight(row)) {
                        GreedyScratch.push_back(row);
                    } else {
                        data[write++] = row;
                    }
                }
                std::memcpy(data + write, GreedyScratch.data(), GreedyScratch.size() * sizeof(ui32));
                return write;
            }
            const ui32 chunk = 16384, chunks = (count + chunk - 1) / chunk;
            GreedyScratch.yresize(count);
            TVector<ui32> lefts(chunks + 1, 0);
            // Each chunk is partitioned in place inside the scratch copy first.
            ParallelRanges(Executor, count, chunk, [&](ui64 begin, ui64 end, ui32 block) {
                ui32 left = begin, right = end;
                for (ui64 i = begin; i < end; ++i) {
                    const ui32 row = data[i];
                    if (goesRight(row)) {
                        GreedyScratch[--right] = row;   // reversed; restored below
                    } else {
                        GreedyScratch[left++] = row;
                    }
                }
                lefts[block + 1] = left - begin;
            });
            for (ui32 block = 0; block < chunks; ++block) lefts[block + 1] += lefts[block];
            const ui32 totalLeft = lefts[chunks];
            ParallelRanges(Executor, count, chunk, [&](ui64 begin, ui64 end, ui32 block) {
                const ui32 left = lefts[block + 1] - lefts[block];
                const ui32 rightBefore = begin - lefts[block];
                std::memcpy(data + lefts[block], GreedyScratch.data() + begin, left * sizeof(ui32));
                ui32* out = data + totalLeft + rightBefore;
                for (ui64 i = end; i > begin + left; --i) *out++ = GreedyScratch[i - 1];
            });
            return totalLeft;
        }

        // Grows one tree; LeafOf receives the leaf of every learn and evaluation row.
        ui32 GrowGreedyTree(const TVector<TBlock*>& active, ui64 seed, double l2, float rsm) {
            const ui32 evalRows = AllRows - LearnRows;
            EvalIndex.yresize(evalRows);
            for (ui32 i = 0; i < evalRows; ++i) EvalIndex[i] = LearnRows + i;
            TVector<TVector<ui8>> allowed(active.size());
            for (ui32 b = 0; b < active.size(); ++b) {
                allowed[b].resize(active[b]->Columns.size());
                for (ui32 column = 0; column < allowed[b].size(); ++column) {
                    const auto& info = active[b]->Columns[column];
                    allowed[b][column] = info.Bins >= 2 && (rsm >= 1.0f || FeatureSampled(seed, *active[b], info, rsm));
                }
            }
            const TVector<TVector<float>> ctrWeights = CtrScoreWeights(active);
            const double minWeight = 0.5 * WeightScale;
            GreedyNodes.clear();
            GreedyNodes.emplace_back();
            TVector<TGreedyLeaf> leaves;
            leaves.reserve(MaxLeaves);
            leaves.emplace_back();
            leaves[0].End = LearnRows;
            leaves[0].EvalEnd = evalRows;
            auto splittable = [&](const TGreedyLeaf& leaf, bool root) {
                const ui32 rows = leaf.End - leaf.Begin;
                return leaf.Depth < Depth && rows >= 2 && (root || rows > MinDataInLeaf);
            };
            // (gain, leaf): the most negative gain first, the older leaf on ties.
            std::priority_queue<std::pair<double, ui32>, std::vector<std::pair<double, ui32>>,
                                std::greater<std::pair<double, ui32>>> queue;
            if (MaxLeaves > 1 && splittable(leaves[0], true)) {
                GreedyHistogram(active, 0, LearnRows, &leaves[0].Hist);
                GreedyFindBest(active, allowed, ctrWeights, l2, &leaves[0]);
                if (leaves[0].Valid) queue.emplace(leaves[0].Gain, 0);
            }
            ui32* index = Gpu->RowIndex();
            while (leaves.size() < MaxLeaves && !queue.empty()) {
                const ui32 parentId = queue.top().second;
                queue.pop();
                const ui32 childId = leaves.size();
                leaves.emplace_back();
                TGreedyLeaf& parent = leaves[parentId];
                TGreedyLeaf& child = leaves[childId];

                TBlock* block = active[parent.Block];
                const TSelectedSplit selected{block, parent.Column, parent.Bin, block->Serial};
                const auto& info = block->Columns[parent.Column];
                if (info.Kind == TColumn::Ctr) {
                    const auto& task = (*block->Tasks)[info.Task];
                    if (DocParallelCtrRules || !IsSimpleCtr(task)) UsedCtrs.insert(CtrKey(task.Combination, info.Spec));
                }
                const bool oneHot = info.Kind == TColumn::OneHot;
                const ui32* position = block->Remapped ? CurrentPosition : nullptr;
                const ui32 bin = parent.Bin, column = parent.Column;
                auto goesRight = [&](ui32 row) {
                    const ui32 value = block->Read(position ? position[row] : row, column);
                    return oneHot ? value == bin : value > bin;
                };
                const ui32 left = GreedyPartition(index + parent.Begin, parent.End - parent.Begin, goesRight);
                const ui32 evalLeft = GreedyPartition(EvalIndex.data() + parent.EvalBegin, parent.EvalEnd - parent.EvalBegin, goesRight);
                child.Begin = parent.Begin + left;
                child.End = parent.End;
                parent.End = child.Begin;
                child.EvalBegin = parent.EvalBegin + evalLeft;
                child.EvalEnd = parent.EvalEnd;
                parent.EvalEnd = child.EvalBegin;
                child.Depth = ++parent.Depth;
                ParallelRanges(Executor, child.End - child.Begin, 65536, [&](ui64 begin, ui64 end, ui32) {
                    for (ui64 i = begin; i < end; ++i) LeafOf[index[child.Begin + i]] = childId;
                });
                for (ui32 i = child.EvalBegin; i < child.EvalEnd; ++i) LeafOf[EvalIndex[i]] = childId;

                const ui32 node = parent.Node, leftNode = GreedyNodes.size(), rightNode = leftNode + 1;
                GreedyNodes.emplace_back();
                GreedyNodes.emplace_back();
                GreedyNodes[node].Split = MakeSplit(selected);
                GreedyNodes[node].IsLeaf = false;
                GreedyNodes[node].Left = leftNode;
                GreedyNodes[node].Right = rightNode;
                GreedyNodes[leftNode].Leaf = parentId;
                GreedyNodes[rightNode].Leaf = childId;
                parent.Node = leftNode;
                child.Node = rightNode;

                TVector<TVector<double>> parentHist = std::move(parent.Hist);
                parent.Hist.clear();
                parent.Valid = child.Valid = false;
                const bool smallIsChild = child.End - child.Begin <= parent.End - parent.Begin;
                TGreedyLeaf& small = smallIsChild ? child : parent;
                TGreedyLeaf& large = smallIsChild ? parent : child;
                const bool smallOk = splittable(small, false), largeOk = splittable(large, false);
                if (!smallOk && !largeOk) continue;
                GreedyHistogram(active, small.Begin, small.End, &small.Hist);
                if (largeOk) {
                    large.Hist = std::move(parentHist);
                    for (ui32 b = 0; b < active.size(); ++b) {
                        double* other = large.Hist[b].data();
                        const double* part = small.Hist[b].data();
                        const ui64 cells = large.Hist[b].size() / 2;
                        for (ui64 cell = 0; cell < cells; ++cell) {
                            const double parentWeight = other[2 * cell + 1];
                            other[2 * cell] -= part[2 * cell];
                            other[2 * cell + 1] -= part[2 * cell + 1];
                            // Below half a weight quantum, or within the rounding error
                            // of the parent cell, the difference is an empty cell.
                            if (other[2 * cell + 1] < Max(minWeight, parentWeight * 4e-7)) {
                                other[2 * cell] = other[2 * cell + 1] = 0;
                            }
                        }
                    }
                    GreedyFindBest(active, allowed, ctrWeights, l2, &large);
                    if (large.Valid) {
                        queue.emplace(large.Gain, smallIsChild ? parentId : childId);
                    } else {
                        TVector<TVector<double>>().swap(large.Hist);
                    }
                }
                if (smallOk) GreedyFindBest(active, allowed, ctrWeights, l2, &small);
                if (small.Valid) {
                    queue.emplace(small.Gain, smallIsChild ? childId : parentId);
                } else {
                    TVector<TVector<double>>().swap(small.Hist);
                }
            }
            return leaves.size();
        }

    public:
        // The tree grown by the last TrainTree call, with its leaf values.
        THolder<TNonSymmetricTreeNode> MakeGreedyRoot(const TVector<double>& values, const TVector<double>& weights,
                                                      ui32 node = 0) const {
            auto result = MakeHolder<TNonSymmetricTreeNode>();
            const auto& source = GreedyNodes[node];
            if (source.IsLeaf) {
                result->Value = values[source.Leaf];
                result->NodeWeight = weights[source.Leaf];
            } else {
                result->SplitCondition = source.Split;
                result->Left = MakeGreedyRoot(values, weights, source.Left);
                result->Right = MakeGreedyRoot(values, weights, source.Right);
            }
            return result;
        }

    private:

        // --- leaves ------------------------------------------------------------------------

        void EstimateLeaves(ui32 leaves, TVector<double>* values, TVector<double>* weights) {
            const auto& tree = Options.ObliviousTreeOptions.Get();
            const bool newton = tree.LeavesEstimationMethod.Get() == ELeavesEstimation::Newton;
            const ui32 iterations = Max<ui32>(1, tree.LeavesEstimationIterations.Get());
            const double l2 = tree.L2Reg.Get() * (SumWeights / LearnRows);
            const ui32 blocks = (LearnRows + 32767) / 32768;
            values->assign(leaves, 0.0);
            weights->assign(leaves, 0.0);
            if (tree.LeavesEstimationMethod.Get() == ELeavesEstimation::Exact) {
                // The loss' exact optimum over each leaf's residuals, as on CPU.
                TVector<ui32> offsets(leaves + 1, 0);
                for (ui64 row = 0; row < LearnRows; ++row) ++offsets[LeafOf[row] + 1];
                for (ui32 leaf = 0; leaf < leaves; ++leaf) offsets[leaf + 1] += offsets[leaf];
                TVector<float> residuals(LearnRows), leafWeights(LearnRows);
                {
                    TVector<ui32> cursor(offsets.begin(), offsets.end() - 1);
                    for (ui64 row = 0; row < LearnRows; ++row) {
                        const ui32 slot = cursor[LeafOf[row]]++;
                        residuals[slot] = static_cast<float>(Targets[row] - Approx[row]);
                        leafWeights[slot] = Weights.empty() ? 1.0f : Weights[row];
                    }
                }
                const auto& loss = Options.LossFunctionDescription.Get();
                DynamicFor(Executor, leaves, [&](int leaf) {
                    const ui32 begin = offsets[leaf], end = offsets[leaf + 1];
                    if (begin == end) return;
                    const TConstArrayRef<float> samples(residuals.data() + begin, end - begin);
                    const TConstArrayRef<float> sampleWeights(leafWeights.data() + begin, end - begin);
                    double total = 0;
                    for (float weight : sampleWeights) total += weight;
                    (*weights)[leaf] = total;
                    const auto optimum = NCB::CalcOneDimensionalOptimumConstApprox(loss, samples, sampleWeights);
                    (*values)[leaf] = optimum && std::isfinite(*optimum) ? *optimum : 0.0;
                });
                return;
            }
            TVector<TVector<double>> partial(blocks);
            TVector<double> step(leaves, 0.0);
            auto computeStep = [&](bool first) {
                if (!first) ComputeDerivatives(*values);
                ParallelRanges(Executor, LearnRows, 32768, [&](ui64 begin, ui64 end, ui32 block) {
                    auto& sums = partial[block];
                    sums.assign(ui64(leaves) * 3, 0.0);
                    for (ui64 row = begin; row < end; ++row) {
                        double* leaf = sums.data() + ui64(LeafOf[row]) * 3;
                        leaf[0] += Der1[row];
                        leaf[1] += Der2[row];
                        leaf[2] += Weights.empty() ? 1.0 : Weights[row];
                    }
                });
                TVector<double> total(ui64(leaves) * 3, 0.0);
                for (const auto& sums : partial) {
                    for (ui64 i = 0; i < total.size(); ++i) total[i] += sums[i];
                }
                for (ui32 leaf = 0; leaf < leaves; ++leaf) {
                    const double der1 = total[leaf * 3], der2 = total[leaf * 3 + 1], weight = total[leaf * 3 + 2];
                    (*weights)[leaf] = weight;
                    double value = 0;
                    if (weight > 0) {
                        value = newton ? der1 / (-der2 + l2) : der1 / (weight + l2);
                    }
                    step[leaf] = std::isfinite(value) ? value : 0.0;
                }
            };
            const bool backtracking = iterations > 1 &&
                tree.LeavesEstimationBacktrackingType.Get() != ELeavesEstimationStepBacktracking::No;
            if (!backtracking) {
                for (ui32 iteration = 0; iteration < iterations; ++iteration) {
                    computeStep(iteration == 0);
                    for (ui32 leaf = 0; leaf < leaves; ++leaf) (*values)[leaf] += step[leaf];
                }
                return;
            }
            // CatBoost's gradient walker: halve a step until the objective improves;
            // every rejected trial consumes one estimation iteration.
            if (BacktrackingMetric.empty()) {
                BacktrackingMetric = CreateMetricFromDescription(Options.LossFunctionDescription.Get(), 1);
                BacktrackingSign = GetMinimizeSign(BacktrackingMetric[0]);
            }
            TVector<double> point(LearnRows);
            const TConstArrayRef<double> pointRef(point);
            auto lossAt = [&](const TVector<double>& deltas) {
                ParallelRanges(Executor, LearnRows, 65536, [&](ui64 begin, ui64 end, ui32) {
                    for (ui64 row = begin; row < end; ++row) point[row] = Approx[row] + deltas[LeafOf[row]];
                });
                const auto& metric = *BacktrackingMetric[0];
                const TMetricHolder holder = EvalErrors(
                    TConstArrayRef<TConstArrayRef<double>>(&pointRef, 1), {}, false,
                    TConstArrayRef<float>(Targets.data(), LearnRows), Weights, {}, metric, Executor);
                return BacktrackingSign * metric.GetFinalError(holder);
            };
            double lossValue = lossAt(*values);
            TVector<double> trial(leaves);
            for (ui32 iteration = 0; iteration < iterations; ++iteration) {
                computeStep(iteration == 0);
                double scale = 1.0;
                do {
                    for (ui32 leaf = 0; leaf < leaves; ++leaf) trial[leaf] = (*values)[leaf] + scale * step[leaf];
                    const double after = lossAt(trial);
                    if (after < lossValue) {
                        lossValue = after;
                        *values = trial;
                        break;
                    }
                    scale /= 2;
                    ++iteration;
                } while (iteration < iterations);
            }
        }

    private:
        const NCatboostOptions::TCatBoostOptions& Options;
        const TTrainingDataProviders& Data;
        NPar::ILocalExecutor* Executor;
        THolder<IDerCalcer> Calcer;
        std::unique_ptr<TGpu> Gpu;
        ui32 ThreadCount = 1;
        double Detail[8] = {};
        ui32 CtrBlockWords = 4;
        THashMap<const TVector<TCtrSpec>*, TFastSpecs> FastSpecs;
        TVector<TVector<TCatIndex>> CatIndexes;
        TVector<TVector<TVector<ui8>>> PosValues;
        ui64 CatIndexBudget = 0;
        ui32 CountShift = 0;
        ui32 CurrentPermutation = 0;
        std::atomic<ui64> PhaseNs[4] = {};
        std::atomic<ui64> CardNs[32] = {};
        std::atomic<ui64> CardTasks[32] = {};
        bool Profile = false;
        THashMap<int, ui32> CatUniqueValues;
        THashSet<ui64> UsedCtrs;
        bool DocParallelCtrRules = false;   // CUDA picks doc-parallel when there are no CTR combinations
        mutable TMutex SimpleBordersLock;
        mutable THashMap<ui64, TVector<float>> SimpleBorders;   // simple CTR borders, set by the first permutation
        TVector<THolder<IMetric>> BacktrackingMetric;
        double BacktrackingSign = 1.0;
        double Times[7] = {0, 0, 0, 0, 0, 0, 0};

        ui64 LearnRows = 0, AllRows = 0;
        TVector<ui64> EvalOffsets;
        ui32 Depth = 6, HistSlots = 1;
        ui32 StaticColumnCount = 0;
        ui32 ExtraFloatSlices = 0;
        TLevelParams Ahead;
        bool AheadReady = false;
        bool OverlapLevels = GetEnv("CATBOOST_METAL_FAST_OVERLAP") != "0";
        bool Greedy = false;                 // grow_policy=Lossguide
        ui32 MaxLeaves = 0, MinDataInLeaf = 1;
        bool NewtonScore = false, CosineScore = true;
        ui64 GreedyGpuWork = 400000;         // rows x features from which a leaf's histogram runs on the GPU
        TVector<TGreedyNode> GreedyNodes;
        TVector<ui32> EvalIndex, GreedyScratch;
        TVector<TFloatFeature> AllFloatFeatures;
        TVector<TCatFeature> AllCatFeatures;
        TPerfectHashedToHashedCatValuesMap PerfectToHashed;
        TConstArrayRef<float> Targets, Weights;
        double SumWeights = 0;

        TVector<TBlock> StaticBlocks;
        TVector<TVector<TBlock>> EstimatedBlocks;   // online estimated features per permutation
        TVector<TEstimatedFeature> EstimatedFeatures;
        TMap<std::pair<ui64, ui32>, ui32> EstimatedSlot;
        THashMap<ui32, TVector<ui8>> EstimatedEvalBins;
        TVector<TTextFeature> AllTextFeatures;
        TVector<TEmbeddingFeature> AllEmbeddingFeatures;
        static constexpr ui32 WideFloatPart = 255;   // borders per byte column of a numeric feature
        THashMap<ui64, std::pair<TBlock*, ui32>> FloatColumn;
        THashMap<int, std::pair<TBlock*, ui32>> OneHotColumn;

        TVector<TCtrCat> CtrCats;
        THashMap<int, ui32> CatSlot;
        TTargetClassifier TargetClassifier;
        ui32 TargetBorders = 1;
        TVector<ui8> TargetClass;
        bool FullCounters = false;
        TVector<TCtrSpec> TreeSpecs;
        TVector<TVector<TCtrSpec>> SimpleSpecs;
        TVector<TVector<ui32>> Orders;
        TVector<ui32*> PositionOfRow;
        TVector<ui32> PositionBuffers;
        TVector<THolder<TPack>> SimplePacks;
        THolder<TMetalTreeCtrTensorScheduler> Scheduler;
        ui64 BlockSerial = 0;
        TMap<TFeatureCombination, THolder<TPack>> TreePacks;
        TSet<TFeatureCombination> GeneratedTensors;
        THashMap<TFeatureCombination, TProjection> Projections;

        const ui32* CurrentPosition = nullptr;
        TVector<ui32> LeafOf, PureGroup;
        ui32 PureBits = 0;
        TVector<ui8> SplitBit;
        TVector<double> Approx, Der1, Der2;
        TVector<float> SampleWeight, Gradient;
        TVector<ui32> SegBegin, SegEnd;
        double DerivativeStDev = 0;
        float GradientScale = 1, WeightScale = 1;
    };

    bool Eligible(const TTrainModelInternalOptions& internalOptions,
                  const NCatboostOptions::TCatBoostOptions& options,
                  const NCatboostOptions::TOutputFilesOptions& outputOptions,
                  const TMaybe<TCustomObjectiveDescriptor>& objectiveDescriptor,
                  const TTrainingDataProviders& data, bool hasInitModel, TString* reason) {
        Y_UNUSED(internalOptions);
        auto no = [&](const char* why) {
            *reason = why;
            return false;
        };
        const TString engine = GetEnv("CATBOOST_METAL_ENGINE");
        if (engine == "legacy") return no("CATBOOST_METAL_ENGINE=legacy");
        const auto& boosting = options.BoostingOptions.Get();
        const auto& tree = options.ObliviousTreeOptions.Get();
        const auto& cat = options.CatFeatureParams.Get();
        if (boosting.BoostingType.IsSet() && boosting.BoostingType != EBoostingType::Plain) return no("boosting_type is not Plain");
        const bool lossguide = tree.GrowPolicy == EGrowPolicy::Lossguide;
        if (tree.GrowPolicy != EGrowPolicy::SymmetricTree && !lossguide) return no("grow_policy is Depthwise or Region");
        if (lossguide && tree.MaxLeaves.Get() > 16384) return no("more than 16384 leaves");
        const ELossFunction loss = options.LossFunctionDescription->GetLossFunction();
        if (objectiveDescriptor || loss == ELossFunction::PythonUserDefinedPerObject) return no("custom objective");
        if (IsMultiClassOnlyMetric(loss) || IsMultiTargetObjective(loss) || IsGroupwiseMetric(loss) || IsPairwiseMetric(loss) ||
            loss == ELossFunction::Combination) return no("objective is not a one-dimensional per-object loss");
        if (loss == ELossFunction::RMSEWithUncertainty || loss == ELossFunction::MultiQuantile ||
            loss == ELossFunction::SurvivalAft || loss == ELossFunction::Cox) {
            return no("objective is not a one-dimensional per-object loss");
        }
        {
            const auto targets = data.Learn->TargetData->GetTarget();
            if (!targets || targets->size() != 1) return no("objective needs other than one target column");
        }
        if (hasInitModel) return no("initial model");
        if (const auto baseline = data.Learn->TargetData->GetBaseline()) {
            if (baseline->size() != 1) return no("multi-dimensional baseline");
        }
        if (outputOptions.SaveSnapshot()) return no("snapshots");
        const auto& layout = *data.Learn->ObjectsData->GetFeaturesLayout();
        // CUDA builds tree CTRs only with feature-parallel data; the general engine
        // reports that combination.
        if (!lossguide && boosting.DataPartitionType == EDataPartitionType::DocParallel && layout.GetCatFeatureCount() &&
            cat.MaxTensorComplexity.Get() > 1) return no("DocParallel data partition with CTR combinations");
        const EBootstrapType bootstrap = tree.BootstrapConfig->GetBootstrapType();
        if (bootstrap != EBootstrapType::No && bootstrap != EBootstrapType::Bayesian &&
            bootstrap != EBootstrapType::Bernoulli && bootstrap != EBootstrapType::Poisson &&
            bootstrap != EBootstrapType::MVS) return no("bootstrap type");
        const ELeavesEstimation leaves = tree.LeavesEstimationMethod;
        if (leaves != ELeavesEstimation::Newton && leaves != ELeavesEstimation::Gradient &&
            leaves != ELeavesEstimation::Exact) return no("leaf estimation method");
        if (tree.LeavesEstimationBacktrackingType == ELeavesEstimationStepBacktracking::Armijo &&
            tree.LeavesEstimationIterations.Get() > 1) return no("Armijo backtracking");
        if (tree.ScoreFunction != EScoreFunction::Cosine && tree.ScoreFunction != EScoreFunction::L2 &&
            !(lossguide && (tree.ScoreFunction == EScoreFunction::NewtonL2 ||
                            tree.ScoreFunction == EScoreFunction::NewtonCosine))) return no("score function");
        if (boosting.Langevin) return no("Langevin");
        if (static_cast<float>(tree.MetaL2Exponent.Get()) != 1.0f && tree.MetaL2Frequency.Get() > 0) return no("meta L2 regularization");
        if (tree.MaxDepth < 1 || tree.MaxDepth > 16) return no("depth");
        if (!tree.FeaturePenalties->FeatureWeights->empty() || !tree.FeaturePenalties->FirstFeatureUsePenalty->empty() ||
            !tree.FeaturePenalties->PerObjectFeaturePenalty->empty()) return no("feature penalties");
        if (tree.FixedBinarySplits.IsSet() && !tree.FixedBinarySplits->empty()) return no("fixed splits");
        if (cat.CtrHistoryUnit.IsSet() && cat.CtrHistoryUnit != ECtrHistoryUnit::Sample) return no("ctr_history_unit");
        auto supported = [](const TVector<NCatboostOptions::TCtrDescription>& descriptions) {
            for (const auto& description : descriptions) {
                const ECtrType type = description.Type;
                if (type != ECtrType::Borders && type != ECtrType::Buckets && type != ECtrType::FeatureFreq &&
                    type != ECtrType::Counter) return false;
                if (description.PriorEstimation != EPriorEstimation::No) return false;
            }
            return true;
        };
        if (!supported(cat.SimpleCtrs.Get()) || !supported(cat.CombinationCtrs.Get())) return no("CTR type");
        for (const auto& [feature, descriptions] : cat.PerFeatureCtrs.Get()) {
            if (!supported(descriptions)) return no("per-feature CTR type");
        }
        if (!data.Learn->ObjectsGrouping->IsTrivial()) return no("grouped data");
        return true;
    }
}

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
    TString* reason)
{
    if (!Eligible(internalOptions, catboostOptions, outputOptions, objectiveDescriptor, trainingData, hasInitModel, reason)) {
        return false;
    }
    NCatboostOptions::TCatBoostOptions options(catboostOptions);
    options.BoostingOptions->BoostingType.Set(EBoostingType::Plain);
    THPTimer setupTimer;
    TFastTrainer trainer(options, trainingData, objectiveDescriptor, executor);
    try {
        trainer.Prepare();
    } catch (const TFastUnavailable& unavailable) {
        *reason = unavailable.Reason;
        return false;
    } catch (const std::runtime_error& error) {
        // Buffer limits and allocation failures of the GPU layer, before any tree.
        *reason = error.what();
        return false;
    }

    const auto targets = (*trainingData.Learn->TargetData->GetTarget())[0];
    const auto weights = GetWeights(*trainingData.Learn->TargetData);
    float bias = 0.0f;
    if (trainingData.Learn->TargetData->GetBaseline()) {
        options.BoostingOptions->BoostFromAverage.SetDefault(false);
        CB_ENSURE(!options.BoostingOptions->BoostFromAverage,
                  "boost_from_average cannot be combined with an initial model or baseline");
    }
    if (options.BoostingOptions->BoostFromAverage.Get()) {
        bias = CalcMetalInitialBias(options.LossFunctionDescription.Get(), targets, weights);
    }
    trainer.SetBias(bias);
    if (trainer.NeedsHigherGradientPrecision()) {
        *reason = "most nonzero initial RMSE gradients are below one fast histogram quantum";
        return false;
    }
    TMetalTrainingProgress progress(options, outputOptions, trainingData, bias, executor, nullptr, nullptr,
        internalOptions.ForceCalcEvalMetricOnEveryIteration, evalMetricDescriptor, 1);
    TObliviousTreeBuilder builder(trainer.GetFloatFeatures(), trainer.GetCatFeatures(),
        trainer.GetTextFeatures(), trainer.GetEmbeddingFeatures(), 1);
    TNonSymmetricTreeModelBuilder greedyBuilder(trainer.GetFloatFeatures(), trainer.GetCatFeatures(),
        trainer.GetTextFeatures(), trainer.GetEmbeddingFeatures(), 1);
    const ui32 iterations = options.BoostingOptions->IterationCount;
    const double setupSeconds = setupTimer.Passed();

    const ui64 learnRows = trainer.GetLearnRows();
    TVector<float> learnCursor(learnRows);
    TVector<TVector<float>> testCursors(trainingData.Test.size());
    TVector<TConstArrayRef<float>> testRefs(trainingData.Test.size());
    for (ui32 test = 0; test < trainingData.Test.size(); ++test) {
        testCursors[test].yresize(trainingData.Test[test]->GetObjectCount());
    }
    TVector<TModelSplit> splits;
    TVector<double> leafValues, leafWeights;
    bool continueTraining = true;
    ui32 trained = 0;
    for (ui32 iteration = 0; iteration < iterations && continueTraining; ++iteration) {
        CheckInterrupted();
        progress.StartIteration();
        try {
            trainer.TrainTree(iteration, &splits, &leafValues, &leafWeights);
        } catch (const std::runtime_error& error) {
            ythrow TCatBoostException() << "Metal training failed: " << error.what();
        }
        if (!internalOptions.CalcMetricsOnly) {
            if (trainer.IsGreedy()) {
                greedyBuilder.AddTree(trainer.MakeGreedyRoot(leafValues, leafWeights));
            } else {
                builder.AddTree(splits, leafValues, leafWeights);
            }
        }
        const auto& approx = trainer.GetApprox();
        NPar::ParallelFor(*executor, 0, 1 + trainingData.Test.size(), [&](int part) {
            if (part == 0) {
                for (ui64 row = 0; row < learnRows; ++row) learnCursor[row] = static_cast<float>(approx[row]);
            } else {
                const ui64 offset = trainer.GetEvalOffsets()[part - 1];
                auto& cursor = testCursors[part - 1];
                for (ui64 row = 0; row < cursor.size(); ++row) cursor[row] = static_cast<float>(approx[offset + row]);
            }
        });
        for (ui32 test = 0; test < testCursors.size(); ++test) testRefs[test] = testCursors[test];
        continueTraining = progress.OnIterationWithCursors(iteration, learnCursor, testRefs);
        const auto& history = progress.GetHistory();
        continueTraining = continueTraining &&
            (!trainingCallbacks || trainingCallbacks->IsContinueTraining(history)) &&
            (!customCallbacks || customCallbacks->AfterIteration(history));
        ++trained;
    }
    if (!GetEnv("CATBOOST_METAL_FAST_PROFILE").empty()) Cerr << "Metal fast setup seconds: " << setupSeconds << Endl;
    trainer.PrintProfile(trained);

    const auto& history = progress.GetHistory();
    if (internalOptions.CalcMetricsOnly) {
        progress.Finish(nullptr, evalResultPtrs);
        if (metricsAndTimeHistory) {
            *metricsAndTimeHistory = history;
            metricsAndTimeHistory->MetalGpuSeconds = trainer.GpuSeconds();
            metricsAndTimeHistory->MetalKernelDispatches = trainer.KernelDispatches();
        }
        return true;
    }
    TFullModel model;
    if (trainer.IsGreedy()) {
        greedyBuilder.Build(model.ModelTrees.GetMutable());
    } else {
        builder.Build(model.ModelTrees.GetMutable());
    }
    model.SetScaleAndBias({1.0, {static_cast<double>(bias)}});
    model.UpdateDynamicData();
    TClassificationTargetHelper classificationTargetHelper(labelConverter, options.DataProcessingOptions.Get());
    if (classificationTargetHelper.IsInitialized()) {
        model.ModelInfo["class_params"] = classificationTargetHelper.Serialize();
    }
    progress.Finish(&model, evalResultPtrs);
    if (metricsAndTimeHistory) {
        *metricsAndTimeHistory = history;
        metricsAndTimeHistory->MetalGpuSeconds = trainer.GpuSeconds();
            metricsAndTimeHistory->MetalKernelDispatches = trainer.KernelDispatches();
    }
    model.ModelInfo["metal_backend"] = "METAL";
    model.ModelInfo["metal_engine"] = "fast";
    model.ModelInfo["metal_device"] = trainer.DeviceName();
    model.ModelInfo["metal_permutations"] = ToString(trainer.PermutationCount());
    model.ModelInfo["metal_setup_seconds"] = ToString(setupSeconds);
    const bool hasCtrs = !model.ModelTrees->GetCtrFeatures().empty();
    {
        ui64 treeCtrs = 0;
        for (const auto& ctr : model.ModelTrees->GetCtrFeatures()) {
            const auto& projection = ctr.Ctr.Base.Projection;
            treeCtrs += projection.CatFeatures.size() + projection.BinFeatures.size() + projection.OneHotFeatures.size() > 1;
        }
        if (treeCtrs) model.ModelInfo["metal_tree_ctr_features"] = ToString(treeCtrs);
    }
    TCoreModelToFullModelConverter converter(options, outputOptions, classificationTargetHelper,
        Max<ui64>(), false,
        hasCtrs && outputOptions.GetFinalCtrComputationMode() == EFinalCtrComputationMode::Default
            ? EFinalCtrComputationMode::Default : EFinalCtrComputationMode::Skip,
        outputOptions.GetFinalFeatureCalcerComputationMode());
    const auto targetClassifiers = trainer.GetTargetClassifiers();
    converter.WithBinarizedDataComputedFrom(trainingData, std::move(trainer.GetProjections()), targetClassifiers)
        .WithPerfectHashedToHashedCatValuesMap(&trainer.GetPerfectToHashed())
        .WithCoreModelFrom(&model)
        .WithObjectsDataFrom(trainingData.Learn->ObjectsData)
        .WithFeatureEstimators(trainingData.FeatureEstimators)
        .WithMetrics(history);
    if (dstModel) {
        converter.Do(true, dstModel, executor, &targetClassifiers);
    } else {
        converter.Do(outputOptions.CreateResultModelFullPath(), outputOptions.GetModelFormats(),
                     outputOptions.AddFileFormatExtension(), executor, &targetClassifiers);
    }
    return true;
}
}

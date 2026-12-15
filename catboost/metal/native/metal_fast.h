#pragma once

// GPU half of the fast Plain symmetric-tree trainer. Feature bins live in
// row-major packed uint32 words inside shared (unified-memory) buffers that the
// host fills directly. The GPU builds per-leaf histograms from quantized
// gradient/weight pairs, derives siblings by subtraction in place and scores
// every split candidate. Everything sequential (CTR statistics, partitions,
// leaf estimation) stays on the host and shares these buffers without copies.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace NCBMetalFast {

    constexpr uint32_t TileRows = 8192;

    struct TJob {
        uint32_t Begin;   // first position in the row index buffer
        uint32_t End;     // one past the last position
        uint32_t Slot;    // destination histogram slot
        uint32_t Pad;
    };

    struct TReduce {
        uint32_t Slot;    // destination leaf slot
        uint32_t First;   // first scratch slot
        uint32_t Count;   // scratch slots to add
        uint32_t Pad;
    };

    struct TBlockDesc {
        uint32_t Bits = 8;                 // 1 (two bins), 4 or 8 bits per feature
        uint32_t Features = 0;
        std::vector<uint32_t> BinCounts;   // per feature, <= 1 << Bits
        std::vector<uint8_t> OneHot;       // per feature: equality splits
        bool Remapped = false;             // rows are addressed through the remap buffer
        uint32_t MaxLeaves = 1;            // histogram slots that must stay resident
    };

    struct TLevelParams {
        uint32_t Leaves = 1;          // leaves entering this level (power of two)
        float L2 = 0;                 // already scaled
        uint32_t Cosine = 1;          // 1: Cosine, 0: L2
        float GradientScale = 1;      // quantized int -> real
        float WeightScale = 1;
        float NoiseStDev = 0;
        uint32_t Seed = 0;
        uint32_t FullJobs = 0, FullReduces = 0;
        uint32_t SmallJobs = 0, SmallReduces = 0;
        std::vector<uint32_t> FullBlocks;    // histograms for every leaf from scratch
        std::vector<uint32_t> SmallBlocks;   // smaller children + sibling subtraction
        // Deep levels whose leaves exceed the histogram slots run as several tiles
        // of leaves: the per-candidate partial sums accumulate over the tiles and the
        // final scores are produced with the last one.
        bool Accumulate = false;
        bool Finalize = true;
    };

    class TGpu {
    public:
        static std::unique_ptr<TGpu> Create(uint32_t rows, uint32_t maxLeaves, std::string* error);
        virtual ~TGpu() = default;

        virtual std::string DeviceName() const = 0;
        virtual uint64_t RecommendedWorkingSet() const = 0;
        virtual uint64_t AllocatedBytes() const = 0;
        virtual uint64_t MaxBufferLength() const = 0;

        // Shared buffers. The pointer stays valid until FreeBuffer.
        virtual void* NewBuffer(uint64_t bytes, uint32_t* id) = 0;
        virtual void FreeBuffer(uint32_t id) = 0;

        // Row plumbing: positions -> rows, quantized (gradient, weight) pairs per
        // row, and the optional row -> position remap of the current permutation.
        virtual uint32_t* RowIndex() = 0;
        virtual int32_t* GradientWeights() = 0;
        virtual void SetRemap(uint32_t bufferId) = 0;

        virtual TJob* Jobs(bool small) = 0;
        virtual uint32_t JobCapacity() const = 0;
        virtual TReduce* Reduces(bool small) = 0;
        virtual uint32_t* SmallIsRight() = 0;
        virtual uint32_t ScratchSlots() const = 0;

        virtual uint32_t AddBlock(const TBlockDesc& desc, uint32_t dataBufferId) = 0;
        virtual void RemoveBlock(uint32_t block) = 0;
        // Four floats per cell: numerator high and low parts, denominator high and
        // low parts. L2 score = numerator; Cosine score = numerator / sqrt(denominator).
        virtual const float* Scores(uint32_t block) const = 0;
        virtual const uint32_t* CellOffsets(uint32_t block) const = 0; // Features + 1

        virtual void RunLevel(const TLevelParams& params) = 0;
        // The same work without waiting for it: the blocks of one level may be
        // submitted in several parts while the host prepares the remaining ones.
        // Job, reduce and sibling tables must stay untouched until FinishLevels.
        virtual void BeginLevel(const TLevelParams& params) = 0;
        virtual void FinishLevels() = 0;
        // Histograms only, for trees grown leaf by leaf: runs the first `jobs`
        // entries of Jobs(false) and `reduces` of Reduces(false) for every listed
        // block. Histogram(block) then holds two floats (gradient sum, weight sum)
        // per cell, slot after slot.
        virtual void RunHistograms(const std::vector<uint32_t>& blocks, uint32_t jobs, uint32_t reduces,
                                   float gradientScale, float weightScale) = 0;
        virtual const float* Histogram(uint32_t block) const = 0;
        virtual double GpuSeconds() const = 0;
        virtual uint64_t KernelDispatches() const = 0;
        // Profiling: 0 = full histograms, 1 = smaller-child histograms, 2 = scoring.
        virtual double PhaseSeconds(int phase) const = 0;
        virtual void SetProfilePhases(bool enabled) = 0;
    };

    inline uint32_t WordsPerRow(uint32_t features, uint32_t bits) {
        const uint32_t perWord = 32 / bits;
        return (features + perWord - 1) / perWord;
    }
}

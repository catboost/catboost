#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_fast.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <unordered_map>

namespace NCBMetalFast {
namespace {

const char* Source = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct HistParams {
    uint rows, words, features, cells;
    uint remap, half_leaves, reserved0, reserved1;
    float gscale, wscale, wmin, wrel;
};
struct Job { uint begin, end, slot, pad; };
struct Red { uint slot, first, count, pad; };

#define FPW (32 / BITS)
#define MASK ((1u << BITS) - 1u)
#define LCELLS (WPG * FPW << BITS)

// One threadgroup per (job, word group). Integer atomics in threadgroup memory
// make the accumulation exact and order independent; the result is written
// once, so no device atomics or clears are needed.
kernel void Hist(const device uint* data [[buffer(0)]],
                 const device int* gw [[buffer(1)]],
                 const device uint* idx [[buffer(2)]],
                 const device uint* remap [[buffer(3)]],
                 const device Job* jobs [[buffer(4)]],
                 const device uint* offsets [[buffer(5)]],
                 device float* hist [[buffer(6)]],
                 constant HistParams& p [[buffer(7)]],
                 uint3 local [[thread_position_in_threadgroup]],
                 uint3 group [[threadgroup_position_in_grid]]) {
    threadgroup atomic_int h[2 * LCELLS];
#if BITS == 1
    // Two-bin features: only set bits are added, and bin 0 is the group's
    // total minus bin 1. Sparse columns (bag-of-words tokens) cost what their
    // set bits cost.
    threadgroup atomic_int total[2];
    if (local.x < 2) atomic_store_explicit(total + local.x, 0, memory_order_relaxed);
    int total_g = 0, total_w = 0;
#endif
    const uint tid = local.x;
    for (uint c = tid; c < 2 * LCELLS; c += TG) atomic_store_explicit(h + c, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const Job job = jobs[group.x];
    const uint w0 = group.y * WPG;
    const uint wcount = min(uint(WPG), p.words - w0);
    for (uint pos = job.begin + tid; pos < job.end; pos += TG) {
        const uint row = idx[pos];
        const int g = gw[2 * row], wt = gw[2 * row + 1];
        const ulong r = p.remap ? remap[row] : row;
        const ulong base = r * p.words + w0;
#if BITS == 1
        total_g += g; total_w += wt;
        for (uint j = 0; j < wcount; ++j) {
            uint word = data[base + j];
            while (word) {
                const uint c = 2 * (((j * FPW + ctz(word)) << 1) + 1u);
                word &= word - 1u;
                atomic_fetch_add_explicit(h + c, g, memory_order_relaxed);
                atomic_fetch_add_explicit(h + c + 1, wt, memory_order_relaxed);
            }
        }
#else
        for (uint j = 0; j < wcount; ++j) {
            const uint word = data[base + j];
            for (uint k = 0; k < FPW; ++k) {
                const uint bin = (word >> (k * BITS)) & MASK;
                const uint c = 2 * (((j * FPW + k) << BITS) + bin);
                atomic_fetch_add_explicit(h + c, g, memory_order_relaxed);
                atomic_fetch_add_explicit(h + c + 1, wt, memory_order_relaxed);
            }
        }
#endif
    }
#if BITS == 1
    atomic_fetch_add_explicit(total, total_g, memory_order_relaxed);
    atomic_fetch_add_explicit(total + 1, total_w, memory_order_relaxed);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong slot_base = ulong(job.slot) * p.cells;
    for (uint c = tid; c < LCELLS; c += TG) {
        const uint f = w0 * FPW + (c >> BITS);
        if (f >= p.features) continue;
        const uint off = offsets[f];
        const uint bin = c & MASK;
        if (bin >= offsets[f + 1] - off) continue;
        const ulong cell = (slot_base + off + bin) * 2;
#if BITS == 1
        const uint set = 2 * (c | 1u);
        int sum_g = atomic_load_explicit(h + set, memory_order_relaxed);
        int sum_w = atomic_load_explicit(h + set + 1, memory_order_relaxed);
        if (!bin) {
            sum_g = atomic_load_explicit(total, memory_order_relaxed) - sum_g;
            sum_w = atomic_load_explicit(total + 1, memory_order_relaxed) - sum_w;
        }
        hist[cell] = float(sum_g) * p.gscale;
        hist[cell + 1] = float(sum_w) * p.wscale;
#else
        hist[cell] = float(atomic_load_explicit(h + 2 * c, memory_order_relaxed)) * p.gscale;
        hist[cell + 1] = float(atomic_load_explicit(h + 2 * c + 1, memory_order_relaxed)) * p.wscale;
#endif
    }
}

#ifdef SHARED_KERNELS
kernel void Reduce(device float* hist [[buffer(0)]],
                   const device Red* reds [[buffer(1)]],
                   constant HistParams& p [[buffer(2)]],
                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.cells) return;
    const Red r = reds[gid.y];
    // Compensated (Neumaier) sum: a cell of a large dataset adds thousands of
    // tile sums, and plain float32 addition would lose the small ones.
    float2 sum = 0.0f, lost = 0.0f;
    for (uint i = 0; i < r.count; ++i) {
        const ulong cell = (ulong(r.first + i) * p.cells + gid.x) * 2;
        const float2 v = float2(hist[cell], hist[cell + 1]);
        const float2 t = sum + v;
        const bool2 big = fabs(sum) >= fabs(v);
        lost += select((v - t) + sum, (sum - t) + v, big);
        sum = t;
    }
    sum += lost;
    const ulong out = (ulong(r.slot) * p.cells + gid.x) * 2;
    hist[out] = sum.x;
    hist[out + 1] = sum.y;
}

// Slot i holds the parent, slot i + half the freshly computed smaller child.
kernel void Sibling(device float* hist [[buffer(0)]],
                    const device uint* small_is_right [[buffer(1)]],
                    constant HistParams& p [[buffer(2)]],
                    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.cells) return;
    const ulong a = (ulong(gid.y) * p.cells + gid.x) * 2;
    const ulong b = (ulong(gid.y + p.half_leaves) * p.cells + gid.x) * 2;
    const float2 parent = float2(hist[a], hist[a + 1]);
    const float2 small = float2(hist[b], hist[b + 1]);
    float2 other = parent - small;
    // Below half a weight quantum, or within the rounding error of the parent
    // cell, the difference is an empty cell.
    if (other.y < max(p.wmin, parent.y * p.wrel)) other = float2(0.0f);
    if (small_is_right[gid.y]) {
        hist[a] = other.x; hist[a + 1] = other.y;
    } else {
        hist[a] = small.x; hist[a + 1] = small.y;
        hist[b] = other.x; hist[b + 1] = other.y;
    }
}

struct ScoreParams {
    uint leaves, chunk, chunks, features;
    uint cells, cosine, seed, block;
    float l2, noise, wmin, reserved;
};

// Running sum with its rounding error kept aside (Neumaier). The split search
// compares sums over all leaves whose differences are far smaller than the sums,
// so plain float32 accumulation would decide close candidates by rounding.
inline void Accumulate(thread float& sum, thread float& lost, float v) {
    const float t = sum + v;
    lost += fabs(sum) >= fabs(v) ? (sum - t) + v : (v - t) + sum;
    sum = t;
}

// partial: per chunk and cell {numerator, denominator, numerator error, denominator error}.
kernel void ScorePartial(const device float* hist [[buffer(0)]],
                         const device uint* offsets [[buffer(1)]],
                         const device uchar* onehot [[buffer(2)]],
                         device float* partial [[buffer(3)]],
                         constant ScoreParams& p [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.features || gid.y >= p.chunks) return;
    const uint off = offsets[gid.x];
    const uint bins = offsets[gid.x + 1] - off;
    const bool one_hot = onehot[gid.x] != 0;
    const ulong pbase = (ulong(gid.y) * p.cells + off) * 4;
    if (p.reserved < 0.5f) {
        for (uint b = 0; b < 4 * bins; ++b) partial[pbase + b] = 0.0f;
    }
    const uint first = gid.y * p.chunk;
    const uint last = min(p.leaves, first + p.chunk);
    for (uint leaf = first; leaf < last; ++leaf) {
        const ulong hbase = (ulong(leaf) * p.cells + off) * 2;
        float tx = 0.0f, ty = 0.0f, txl = 0.0f, tyl = 0.0f;
        for (uint b = 0; b < bins; ++b) {
            Accumulate(tx, txl, hist[hbase + 2 * b]);
            Accumulate(ty, tyl, hist[hbase + 2 * b + 1]);
        }
        const float2 total = float2(tx + txl, ty + tyl);
        if (total.y < p.wmin) continue;
        float px = 0.0f, py = 0.0f, pxl = 0.0f, pyl = 0.0f;
        for (uint b = 0; b < bins; ++b) {
            const float2 v = float2(hist[hbase + 2 * b], hist[hbase + 2 * b + 1]);
            float2 l, r;
            if (one_hot) {
                r = v;
                l = total - v;
            } else {
                Accumulate(px, pxl, v.x);
                Accumulate(py, pyl, v.y);
                l = float2(px + pxl, py + pyl);
                r = float2((tx - px) + (txl - pxl), (ty - py) + (tyl - pyl));
            }
            const float al = l.y >= p.wmin ? l.x / (l.y + p.l2) : 0.0f;
            const float ar = r.y >= p.wmin ? r.x / (r.y + p.l2) : 0.0f;
            const ulong cell = pbase + 4 * b;
            float num = partial[cell], den = partial[cell + 1], numLost = partial[cell + 2], denLost = partial[cell + 3];
            Accumulate(num, numLost, al * l.x);
            Accumulate(num, numLost, ar * r.x);
            Accumulate(den, denLost, al * al * max(l.y, 0.0f));
            Accumulate(den, denLost, ar * ar * max(r.y, 0.0f));
            partial[cell] = num; partial[cell + 1] = den; partial[cell + 2] = numLost; partial[cell + 3] = denLost;
        }
    }
}

// scores: per cell {numerator, its low part, denominator, its low part}; the host
// combines them in double precision.
kernel void ScoreFinal(const device float* partial [[buffer(0)]],
                       device float* scores [[buffer(1)]],
                       constant ScoreParams& p [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= p.cells) return;
    float num = 0.0f, den = 0.0f, numLost = 0.0f, denLost = 0.0f;
    for (uint c = 0; c < p.chunks; ++c) {
        const ulong base = (ulong(c) * p.cells + gid) * 4;
        Accumulate(num, numLost, partial[base]);
        Accumulate(den, denLost, partial[base + 1]);
        numLost += partial[base + 2];
        denLost += partial[base + 3];
    }
    const float numHigh = num + numLost, denHigh = den + denLost;
    scores[4 * gid] = numHigh;
    scores[4 * gid + 1] = numLost - (numHigh - num);
    scores[4 * gid + 2] = denHigh;
    scores[4 * gid + 3] = denLost - (denHigh - den);
}
#endif
)METAL";

struct THistParams {
    uint32_t Rows, Words, Features, Cells;
    uint32_t Remap, HalfLeaves, Reserved0, Reserved1;
    float GScale, WScale, WMin, WRel;
};

struct TScoreParams {
    uint32_t Leaves, Chunk, Chunks, Features;
    uint32_t Cells, Cosine, Seed, Block;
    float L2, Noise, WMin, Reserved;
};

constexpr uint32_t ScoreChunks = 64;
constexpr uint32_t ThreadsPerGroup = 256;

struct TBlock {
    bool Live = false;
    TBlockDesc Desc;
    uint32_t Words = 0, Cells = 0, WordsPerGroup = 1;
    uint32_t Data = 0, Offsets = 0, OneHot = 0, Hist = 0, Partial = 0, Scores = 0;
};

class TImpl final : public TGpu {
public:
    TImpl(uint32_t rows, uint32_t maxLeaves)
        : Rows(rows)
        , MaxLeaves(maxLeaves)
    {
        Device = MTLCreateSystemDefaultDevice();
        if (!Device) throw std::runtime_error("No Metal device is available");
        Queue = [Device newCommandQueue];
        Hist8 = Compile(@"Hist", 8, 1, false);
        Hist4 = Compile(@"Hist", 4, 4, false);
        Hist1 = Compile(@"Hist", 1, 8, false);
        ReduceKernel = Compile(@"Reduce", 8, 1, true);
        SiblingKernel = Compile(@"Sibling", 8, 1, true);
        ScorePartialKernel = Compile(@"ScorePartial", 8, 1, true);
        ScoreFinalKernel = Compile(@"ScoreFinal", 8, 1, true);
        Libraries.clear();
        if (Hist8.maxTotalThreadsPerThreadgroup < ThreadsPerGroup || Hist4.maxTotalThreadsPerThreadgroup < ThreadsPerGroup
            || Hist1.maxTotalThreadsPerThreadgroup < ThreadsPerGroup) {
            throw std::runtime_error("This Metal device cannot run the histogram kernel's threadgroup size");
        }
        Scratch = 2 * (rows / TileRows) + 4;
        JobCap = 2 * maxLeaves + rows / TileRows + 8;
        RowIndexPtr = static_cast<uint32_t*>(NewBuffer(uint64_t(rows) * 4, &RowIndexId));
        GwPtr = static_cast<int32_t*>(NewBuffer(uint64_t(rows) * 8, &GwId));
        for (int i = 0; i < 2; ++i) {
            JobsPtr[i] = static_cast<TJob*>(NewBuffer(uint64_t(JobCap) * sizeof(TJob), &JobsId[i]));
            ReducesPtr[i] = static_cast<TReduce*>(NewBuffer(uint64_t(maxLeaves + 1) * sizeof(TReduce), &ReducesId[i]));
        }
        SmallIsRightPtr = static_cast<uint32_t*>(NewBuffer(uint64_t(maxLeaves) * 4, &SmallIsRightId));
        RemapId = RowIndexId;
    }

    std::string DeviceName() const override { return Device.name.UTF8String; }
    uint64_t RecommendedWorkingSet() const override { return Device.recommendedMaxWorkingSetSize; }
    uint64_t AllocatedBytes() const override { return Allocated; }
    uint64_t MaxBufferLength() const override { return Device.maxBufferLength; }

    void* NewBuffer(uint64_t bytes, uint32_t* outHandle) override {
        const uint64_t size = Round(bytes);
        id<MTLBuffer> buffer = nil;
        // Best fit among idle buffers: block shapes differ from tree to tree, so an
        // exact-size match would leave the pool growing without bound.
        auto pool = Pool.lower_bound(size);
        while (pool != Pool.end() && pool->second.empty()) pool = Pool.erase(pool);
        if (pool != Pool.end() && pool->first <= size + size / 2 + 65536) {
            buffer = pool->second.back().first;
            pool->second.pop_back();
            Pooled -= pool->first;
        } else {
            if (size > Device.maxBufferLength) throw std::runtime_error("A Metal buffer exceeds the device limit");
            Trim(size);
            buffer = [Device newBufferWithLength:size options:MTLResourceStorageModeShared];
            if (!buffer) throw std::runtime_error("Metal buffer allocation failed (" + std::to_string(size) + " bytes)");
            Allocated += size;
        }
        const uint32_t handle = NextId++;
        Buffers[handle] = buffer;
        *outHandle = handle;
        return buffer.contents;
    }

    void FreeBuffer(uint32_t handle) override {
        auto found = Buffers.find(handle);
        if (found == Buffers.end()) return;
        Pool[found->second.length].push_back({found->second, ++Stamp});
        Pooled += found->second.length;
        Buffers.erase(found);
    }

    // Keeps idle memory bounded: before growing, drop the idle buffers that have
    // gone unused the longest.
    void Trim(uint64_t incoming) {
        const uint64_t limit = std::max<uint64_t>(uint64_t(256) << 20, Device.recommendedMaxWorkingSetSize / 4);
        while (Pooled > 0 && Pooled + incoming > limit) {
            auto oldest = Pool.end();
            size_t index = 0;
            uint64_t stamp = ~uint64_t(0);
            for (auto it = Pool.begin(); it != Pool.end(); ++it) {
                for (size_t i = 0; i < it->second.size(); ++i) {
                    if (it->second[i].second < stamp) {
                        stamp = it->second[i].second;
                        oldest = it;
                        index = i;
                    }
                }
            }
            if (oldest == Pool.end()) break;
            Pooled -= oldest->first;
            Allocated -= oldest->first;
            oldest->second.erase(oldest->second.begin() + index);
        }
    }

    uint32_t* RowIndex() override { return RowIndexPtr; }
    int32_t* GradientWeights() override { return GwPtr; }
    void SetRemap(uint32_t bufferId) override { RemapId = bufferId; }
    TJob* Jobs(bool small) override { return JobsPtr[small]; }
    uint32_t JobCapacity() const override { return JobCap; }
    TReduce* Reduces(bool small) override { return ReducesPtr[small]; }
    uint32_t* SmallIsRight() override { return SmallIsRightPtr; }
    uint32_t ScratchSlots() const override { return Scratch; }

    uint32_t AddBlock(const TBlockDesc& desc, uint32_t dataBufferId) override {
        if (desc.Bits != 1 && desc.Bits != 4 && desc.Bits != 8) {
            throw std::runtime_error("Metal fast blocks use 1, 4 or 8 bits per feature");
        }
        uint32_t index = 0;
        while (index < Blocks.size() && Blocks[index].Live) ++index;
        if (index == Blocks.size()) Blocks.emplace_back();
        TBlock& block = Blocks[index];
        block = TBlock();
        block.Desc = desc;
        block.Words = WordsPerRow(desc.Features, desc.Bits);
        block.WordsPerGroup = desc.Bits == 1 ? 8 : desc.Bits == 4 ? 4 : 1;
        block.Data = dataBufferId;
        try {
            auto* offsets = static_cast<uint32_t*>(NewBuffer(uint64_t(desc.Features + 1) * 4, &block.Offsets));
            auto* oneHot = static_cast<uint8_t*>(NewBuffer(desc.Features + 1, &block.OneHot));
            uint32_t cells = 0;
            for (uint32_t f = 0; f < desc.Features; ++f) {
                offsets[f] = cells;
                cells += desc.BinCounts[f];
                oneHot[f] = desc.OneHot.empty() ? 0 : desc.OneHot[f];
            }
            offsets[desc.Features] = cells;
            block.Cells = cells;
            const uint64_t slots = uint64_t(desc.MaxLeaves) + Scratch;
            NewBuffer(slots * cells * 8, &block.Hist);
            NewBuffer(uint64_t(ScoreChunks) * cells * 16, &block.Partial);
            NewBuffer(uint64_t(cells) * 16, &block.Scores);
        } catch (...) {
            for (uint32_t handle : {block.Offsets, block.OneHot, block.Hist, block.Partial, block.Scores}) FreeBuffer(handle);
            block = TBlock();
            throw;
        }
        block.Live = true;
        return index;
    }

    void RemoveBlock(uint32_t index) override {
        TBlock& block = Blocks.at(index);
        if (!block.Live) return;
        for (uint32_t handle : {block.Offsets, block.OneHot, block.Hist, block.Partial, block.Scores}) FreeBuffer(handle);
        block.Live = false;
    }

    const float* Scores(uint32_t block) const override {
        return static_cast<const float*>(Buffers.at(Blocks.at(block).Scores).contents);
    }
    const uint32_t* CellOffsets(uint32_t block) const override {
        return static_cast<const uint32_t*>(Buffers.at(Blocks.at(block).Offsets).contents);
    }

    void BeginLevel(const TLevelParams& params) override {
        if (ProfilePhases) {
            RunLevel(params, false);
            return;
        }
        RunLevel(params, true);
    }

    void FinishLevels() override {
        std::string failure;
        for (id<MTLCommandBuffer> command : Pending) {
            [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted) {
                failure = std::string("Metal fast level failed: ") +
                    (command.error ? command.error.localizedDescription.UTF8String : "unknown error");
            }
            GpuTime += command.GPUEndTime - command.GPUStartTime;
        }
        Pending.clear();
        if (!failure.empty()) throw std::runtime_error(failure);
    }

    void RunLevel(const TLevelParams& params) override {
        FinishLevels();
        RunLevel(params, false);
    }

    void RunLevel(const TLevelParams& params, bool detached) {
        @autoreleasepool {
            const float wmin = 0.5f * params.WeightScale;
            id<MTLCommandBuffer> command = nil;
            id<MTLComputeCommandEncoder> encoder = nil;
            auto begin = [&]() {
                command = [Queue commandBuffer];
                encoder = [command computeCommandEncoder];
            };
            auto finish = [&](int phase) {
                [encoder endEncoding];
                [command commit];
                if (detached) {
                    Pending.push_back(command);
                    return;
                }
                [command waitUntilCompleted];
                if (command.status != MTLCommandBufferStatusCompleted) {
                    throw std::runtime_error(std::string("Metal fast level failed: ") +
                        (command.error ? command.error.localizedDescription.UTF8String : "unknown error"));
                }
                const double seconds = command.GPUEndTime - command.GPUStartTime;
                GpuTime += seconds;
                PhaseTime[phase] += seconds;
            };
            begin();
            for (int small = 0; small < 2; ++small) {
                const auto& list = small ? params.SmallBlocks : params.FullBlocks;
                const uint32_t jobs = small ? params.SmallJobs : params.FullJobs;
                const uint32_t reduces = small ? params.SmallReduces : params.FullReduces;
                for (uint32_t index : list) {
                    const TBlock& block = Blocks.at(index);
                    THistParams h = {Rows, block.Words, block.Desc.Features, block.Cells,
                                     uint32_t(block.Desc.Remapped), params.Leaves / 2, 0, 0,
                                     params.GradientScale, params.WeightScale, wmin, 4.0e-7f};
                    if (jobs) {
                        [encoder setComputePipelineState:block.Desc.Bits == 1 ? Hist1 : block.Desc.Bits == 4 ? Hist4 : Hist8];
                        [encoder setBuffer:Buffers.at(block.Data) offset:0 atIndex:0];
                        [encoder setBuffer:Buffers.at(GwId) offset:0 atIndex:1];
                        [encoder setBuffer:Buffers.at(RowIndexId) offset:0 atIndex:2];
                        [encoder setBuffer:Buffers.at(RemapId) offset:0 atIndex:3];
                        [encoder setBuffer:Buffers.at(JobsId[small]) offset:0 atIndex:4];
                        [encoder setBuffer:Buffers.at(block.Offsets) offset:0 atIndex:5];
                        [encoder setBuffer:Buffers.at(block.Hist) offset:0 atIndex:6];
                        [encoder setBytes:&h length:sizeof(h) atIndex:7];
                        const uint32_t groups = (block.Words + block.WordsPerGroup - 1) / block.WordsPerGroup;
                        [encoder dispatchThreadgroups:MTLSizeMake(jobs, groups, 1)
                                threadsPerThreadgroup:MTLSizeMake(ThreadsPerGroup, 1, 1)]; ++Dispatches;
                    }
                    if (reduces) {
                        [encoder setComputePipelineState:ReduceKernel];
                        [encoder setBuffer:Buffers.at(block.Hist) offset:0 atIndex:0];
                        [encoder setBuffer:Buffers.at(ReducesId[small]) offset:0 atIndex:1];
                        [encoder setBytes:&h length:sizeof(h) atIndex:2];
                        Dispatch2D(encoder, ReduceKernel, block.Cells, reduces);
                    }
                    if (small) {
                        [encoder setComputePipelineState:SiblingKernel];
                        [encoder setBuffer:Buffers.at(block.Hist) offset:0 atIndex:0];
                        [encoder setBuffer:Buffers.at(SmallIsRightId) offset:0 atIndex:1];
                        [encoder setBytes:&h length:sizeof(h) atIndex:2];
                        Dispatch2D(encoder, SiblingKernel, block.Cells, params.Leaves / 2);
                    }
                }
                if (ProfilePhases) {
                    finish(small);
                    begin();
                }
            }
            for (int small = 0; small < 2; ++small) {
                for (uint32_t index : small ? params.SmallBlocks : params.FullBlocks) {
                    const TBlock& block = Blocks.at(index);
                    const uint32_t chunks = std::min(params.Leaves, ScoreChunks);
                    TScoreParams s = {params.Leaves, (params.Leaves + chunks - 1) / chunks, chunks, block.Desc.Features,
                                      block.Cells, params.Cosine, params.Seed, index,
                                      params.L2, params.NoiseStDev, wmin, params.Accumulate ? 1.0f : 0.0f};
                    [encoder setComputePipelineState:ScorePartialKernel];
                    [encoder setBuffer:Buffers.at(block.Hist) offset:0 atIndex:0];
                    [encoder setBuffer:Buffers.at(block.Offsets) offset:0 atIndex:1];
                    [encoder setBuffer:Buffers.at(block.OneHot) offset:0 atIndex:2];
                    [encoder setBuffer:Buffers.at(block.Partial) offset:0 atIndex:3];
                    [encoder setBytes:&s length:sizeof(s) atIndex:4];
                    Dispatch2D(encoder, ScorePartialKernel, block.Desc.Features, chunks);
                    if (!params.Finalize) continue;
                    [encoder setComputePipelineState:ScoreFinalKernel];
                    [encoder setBuffer:Buffers.at(block.Partial) offset:0 atIndex:0];
                    [encoder setBuffer:Buffers.at(block.Scores) offset:0 atIndex:1];
                    [encoder setBytes:&s length:sizeof(s) atIndex:2];
                    Dispatch2D(encoder, ScoreFinalKernel, block.Cells, 1);
                }
            }
            finish(2);
        }
    }

    const float* Histogram(uint32_t block) const override {
        return static_cast<const float*>(Buffers.at(Blocks.at(block).Hist).contents);
    }

    void RunHistograms(const std::vector<uint32_t>& blocks, uint32_t jobs, uint32_t reduces,
                       float gradientScale, float weightScale) override {
        if (!jobs || blocks.empty()) return;
        @autoreleasepool {
            id<MTLCommandBuffer> command = [Queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            for (uint32_t index : blocks) {
                const TBlock& block = Blocks.at(index);
                THistParams h = {Rows, block.Words, block.Desc.Features, block.Cells,
                                 uint32_t(block.Desc.Remapped), 0, 0, 0,
                                 gradientScale, weightScale, 0.5f * weightScale, 4.0e-7f};
                [encoder setComputePipelineState:block.Desc.Bits == 1 ? Hist1 : block.Desc.Bits == 4 ? Hist4 : Hist8];
                [encoder setBuffer:Buffers.at(block.Data) offset:0 atIndex:0];
                [encoder setBuffer:Buffers.at(GwId) offset:0 atIndex:1];
                [encoder setBuffer:Buffers.at(RowIndexId) offset:0 atIndex:2];
                [encoder setBuffer:Buffers.at(RemapId) offset:0 atIndex:3];
                [encoder setBuffer:Buffers.at(JobsId[0]) offset:0 atIndex:4];
                [encoder setBuffer:Buffers.at(block.Offsets) offset:0 atIndex:5];
                [encoder setBuffer:Buffers.at(block.Hist) offset:0 atIndex:6];
                [encoder setBytes:&h length:sizeof(h) atIndex:7];
                const uint32_t groups = (block.Words + block.WordsPerGroup - 1) / block.WordsPerGroup;
                [encoder dispatchThreadgroups:MTLSizeMake(jobs, groups, 1)
                        threadsPerThreadgroup:MTLSizeMake(ThreadsPerGroup, 1, 1)]; ++Dispatches;
                if (reduces) {
                    [encoder setComputePipelineState:ReduceKernel];
                    [encoder setBuffer:Buffers.at(block.Hist) offset:0 atIndex:0];
                    [encoder setBuffer:Buffers.at(ReducesId[0]) offset:0 atIndex:1];
                    [encoder setBytes:&h length:sizeof(h) atIndex:2];
                    Dispatch2D(encoder, ReduceKernel, block.Cells, reduces);
                }
            }
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error(std::string("Metal fast histograms failed: ") +
                    (command.error ? command.error.localizedDescription.UTF8String : "unknown error"));
            }
            const double seconds = command.GPUEndTime - command.GPUStartTime;
            GpuTime += seconds;
            PhaseTime[0] += seconds;
        }
    }

    double PhaseSeconds(int phase) const override { return PhaseTime[phase]; }
    void SetProfilePhases(bool enabled) override { ProfilePhases = enabled; }
    double GpuSeconds() const override { return GpuTime; }
    uint64_t KernelDispatches() const override { return Dispatches; }
    uint64_t Dispatches = 0;

private:
    static uint64_t Round(uint64_t bytes) {
        const uint64_t unit = bytes > (uint64_t(1) << 24) ? (uint64_t(1) << 22) : (uint64_t(1) << 14);
        return std::max<uint64_t>(unit, (bytes + unit - 1) / unit * unit);
    }

    id<MTLComputePipelineState> Compile(NSString* name, int bits, int wordsPerGroup, bool shared) {
        MTLCompileOptions* options = [MTLCompileOptions new];
        NSMutableDictionary* macros = [@{@"BITS": @(bits), @"WPG": @(wordsPerGroup), @"TG": @(ThreadsPerGroup)} mutableCopy];
        if (shared) macros[@"SHARED_KERNELS"] = @1;
        options.preprocessorMacros = macros;
        // IEEE arithmetic: the compensated sums and the empty-cell tests rely on it.
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        auto describe = [](NSError* error) {
            return std::string(error && error.localizedDescription ? error.localizedDescription.UTF8String : "unknown error");
        };
        NSError* error = nil;
        const int key = bits * 100 + wordsPerGroup * 2 + (shared ? 1 : 0);
        id<MTLLibrary> library = Libraries[key];
        if (!library) {
            library = [Device newLibraryWithSource:@(Source) options:options error:&error];
            if (!library) throw std::runtime_error("Metal fast shader compilation failed: " + describe(error));
            Libraries[key] = library;
        }
        id<MTLFunction> function = [library newFunctionWithName:name];
        if (!function) throw std::runtime_error(std::string("Metal fast kernel is missing: ") + name.UTF8String);
        id<MTLComputePipelineState> state = [Device newComputePipelineStateWithFunction:function error:&error];
        if (!state) throw std::runtime_error("Metal fast pipeline creation failed: " + describe(error));
        return state;
    }

    void Dispatch2D(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state, uint64_t width, uint64_t height) {
        const NSUInteger w = state.threadExecutionWidth;
        const NSUInteger h = std::max<NSUInteger>(1, std::min<NSUInteger>(height, state.maxTotalThreadsPerThreadgroup / w));
        [encoder dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(w, h, 1)]; ++Dispatches;
    }

    uint32_t Rows, MaxLeaves;
    id<MTLDevice> Device;
    id<MTLCommandQueue> Queue;
    id<MTLComputePipelineState> Hist8, Hist4, Hist1, ReduceKernel, SiblingKernel, ScorePartialKernel, ScoreFinalKernel;
    std::unordered_map<uint32_t, id<MTLBuffer>> Buffers;
    std::map<int, id<MTLLibrary>> Libraries;
    std::map<uint64_t, std::vector<std::pair<id<MTLBuffer>, uint64_t>>> Pool;
    double PhaseTime[3] = {0, 0, 0};
    bool ProfilePhases = false;
    std::vector<id<MTLCommandBuffer>> Pending;
    uint64_t Pooled = 0;
    uint64_t Stamp = 0;
    std::vector<TBlock> Blocks;
    uint32_t NextId = 1;
    uint64_t Allocated = 0;
    uint32_t Scratch = 0, JobCap = 0;
    uint32_t RowIndexId = 0, GwId = 0, JobsId[2] = {0, 0}, ReducesId[2] = {0, 0}, SmallIsRightId = 0, RemapId = 0;
    uint32_t* RowIndexPtr = nullptr;
    int32_t* GwPtr = nullptr;
    TJob* JobsPtr[2] = {nullptr, nullptr};
    TReduce* ReducesPtr[2] = {nullptr, nullptr};
    uint32_t* SmallIsRightPtr = nullptr;
    double GpuTime = 0;
};

}

std::unique_ptr<TGpu> TGpu::Create(uint32_t rows, uint32_t maxLeaves, std::string* error) {
    try {
        return std::make_unique<TImpl>(rows, maxLeaves);
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return nullptr;
    }
}

}

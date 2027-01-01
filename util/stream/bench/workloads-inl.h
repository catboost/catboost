#pragma once

#include "workloads.h"

#include <library/cpp/testing/gbenchmark/benchmark.h>

#include <util/stream/input.h>
#include <util/stream/output.h>
#include <util/stream/zerocopy.h>

#include <algorithm>
#include <array>
#include <istream>
#include <ostream>
#include <type_traits>

namespace NStreamBench::NDetail {
    inline constexpr std::array<size_t, 4> Chunks = {1, 5, 10, 32};
    inline constexpr char Block[LineSize] = {};

    template <size_t Chunk, class TRead>
    Y_FORCE_INLINE TReadStats ReadChunks(TRead read) {
        TReadStats stats;
        for (;;) {
            const size_t len = Chunk ? Chunk : Chunks[stats.Items % Chunks.size()];
            const size_t n = read(len);
            if (!n) {
                return stats;
            }
            stats.BytesRead += n;
            ++stats.Items;
        }
    }

    template <class TRead>
    Y_FORCE_INLINE TReadStats ReadChunks(ERead mode, TRead read) {
        switch (mode) {
            case ERead::Byte:
                return ReadChunks<1>(read);
            case ERead::Block:
                return ReadChunks<LineSize>(read);
            case ERead::LongBlock:
                return ReadChunks<LongLineSize>(read);
            case ERead::Alternating:
                return ReadChunks<Alternating>(read);
            default:
                Y_ABORT("Expected a block read mode");
        }
    }

    template <class TReadChar>
    Y_FORCE_INLINE TReadStats ReadChars(TReadChar readChar) {
        size_t bytes = 0;
        char c;
        while (readChar(c)) {
            // Inlined reads can otherwise collapse into a size calculation.
            benchmark::DoNotOptimize(c);
            ++bytes;
        }
        return {bytes, bytes};
    }

    template <class TStream>
    Y_FORCE_INLINE TReadStats ReadBatchImpl(TStream& in, ERead mode) {
        constexpr bool isStd = std::is_base_of_v<std::istream, TStream>;
        if (mode == ERead::Char) {
            if constexpr (isStd) {
                return ReadChars([&](char& c) { return static_cast<bool>(in.get(c)); });
            } else {
                return ReadChars([&](char& c) { return in.ReadChar(c); });
            }
        }
        if (mode == ERead::Line || mode == ERead::LongLine) {
            TReadStats stats;
            if constexpr (isStd) {
                std::string line;
                while (std::getline(in, line)) {
                    stats.BytesRead += line.size() + 1;
                    ++stats.Items;
                }
            } else {
                TString line;
                while (in.ReadLine(line)) {
                    stats.BytesRead += line.size() + 1;
                    ++stats.Items;
                }
            }
            return stats;
        }
        char block[LongLineSize];
        return ReadChunks(mode, [&](size_t len) {
            if constexpr (isStd) {
                in.read(block, len);
                return in.gcount(); // Include the last short read.
            } else {
                return in.Read(block, len);
            }
        });
    }

    template <class TStream>
    Y_FORCE_INLINE TReadStats NextBatchImpl(TStream& in, ERead mode) {
        return ReadChunks(mode, [&](size_t len) {
            const void* ptr;
            return in.IZeroCopyInput::Next(&ptr, len);
        });
    }

    template <class TStream>
    Y_FORCE_INLINE size_t WriteBatchImpl(TStream& out, size_t chunk) {
        constexpr bool isStd = std::is_base_of_v<std::ostream, TStream>;
        if (chunk == 1) {
            for (size_t i = 0; i < Bytes; ++i) {
                if constexpr (isStd) {
                    out.put('x');
                } else {
                    out.Write('x');
                }
            }
            return Bytes;
        }

        const auto write = [&](size_t len) {
            if constexpr (isStd) {
                out.write(Block, len);
            } else {
                out.Write(Block, len);
            }
        };
        if (chunk == Alternating) {
            // Mirror ReadAlternating: even the one-byte request uses the block API.
            size_t items = 0;
            for (size_t left = Bytes; left;) {
                const size_t len = std::min(left, Chunks[items % Chunks.size()]);
                write(len);
                left -= len;
                ++items;
            }
            return items;
        }
        for (size_t i = 0; i < Bytes; i += chunk) {
            write(chunk);
        }
        return Bytes / chunk;
    }
} // namespace NStreamBench::NDetail

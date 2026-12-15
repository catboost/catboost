#pragma once

#include <util/stream/fwd.h>

#include <iosfwd>

namespace NStreamBench {
    constexpr size_t LineSize = 100; // Including the trailing LF.
    constexpr size_t LongLineSize = 4096;
    constexpr size_t Lines = 200'000;
    constexpr size_t Bytes = Lines * LineSize;
    constexpr size_t Alternating = 0;

    enum class ERead {
        Char,
        Byte,
        Block,
        LongBlock,
        Alternating,
        Line,
        LongLine,
    };

    struct TReadStats {
        size_t BytesRead = 0;
        size_t Items = 0;
    };

    // Interface runs these loops in a separate TU. Concrete instantiates the
    // same helpers in the caller, with the concrete stream type visible.
    TReadStats ReadBatch(IInputStream& in, ERead mode);
    TReadStats ReadBatch(std::istream& in, ERead mode);
    TReadStats ReadZeroCopyBatch(IZeroCopyInput& in, ERead mode);
    TReadStats NextBatch(IZeroCopyInput& in, ERead mode);
    void WriteZeroCopyChars(IZeroCopyOutput& out);
    void WriteNextChars(IZeroCopyOutput& out);
    size_t WriteBatch(IOutputStream& out, size_t chunk);
    size_t WriteBatch(std::ostream& out, size_t chunk);
} // namespace NStreamBench

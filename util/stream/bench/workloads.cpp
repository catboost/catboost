#include "workloads-inl.h"

#include <util/stream/zerocopy_output.h>

namespace NStreamBench {
    TReadStats ReadBatch(IInputStream& in, ERead mode) {
        return NDetail::ReadBatchImpl(in, mode);
    }

    TReadStats ReadBatch(std::istream& in, ERead mode) {
        return NDetail::ReadBatchImpl(in, mode);
    }

    TReadStats ReadZeroCopyBatch(IZeroCopyInput& in, ERead mode) {
        return NDetail::ReadBatchImpl(in, mode);
    }

    TReadStats NextBatch(IZeroCopyInput& in, ERead mode) {
        return NDetail::NextBatchImpl(in, mode);
    }

    void WriteZeroCopyChars(IZeroCopyOutput& out) {
        NDetail::WriteBatchImpl(out, 1);
    }

    void WriteNextChars(IZeroCopyOutput& out) {
        // Emulate a single Write(char): commit exactly one byte before returning
        // control to the caller, which may inspect the stream after every write.
        for (size_t i = 0; i < Bytes; ++i) {
            char* ptr;
            const size_t available = out.Next(&ptr);
            *ptr = 'x';
            if (available > 1) {
                out.Undo(available - 1);
            }
        }
    }

    size_t WriteBatch(IOutputStream& out, size_t chunk) {
        return NDetail::WriteBatchImpl(out, chunk);
    }

    size_t WriteBatch(std::ostream& out, size_t chunk) {
        return NDetail::WriteBatchImpl(out, chunk);
    }
} // namespace NStreamBench

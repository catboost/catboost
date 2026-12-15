#include "frozen_memory_input.h"

#include <algorithm>
#include <cstring>

namespace NStreamBench {
    size_t IFrozenZeroCopyInput::DoRead(void* buf, size_t len) {
        const void* ptr;
        const size_t result = DoNext(&ptr, len);
        if (result) {
            std::memcpy(buf, ptr, result);
        }
        return result;
    }

    size_t TFrozenMemoryInput::DoNext(const void** ptr, size_t len) {
        len = std::min(Len_, len);
        *ptr = Buf_;
        Len_ -= len;
        Buf_ += len;
        return len;
    }

    TReadStats ReadBatch(IFrozenInputStream& in, ERead mode) {
        Y_ASSERT(mode == ERead::Char);
        return NDetail::ReadChars([&](char& c) { return in.ReadChar(c); });
    }
} // namespace NStreamBench

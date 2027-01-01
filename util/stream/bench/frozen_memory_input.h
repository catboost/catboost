#pragma once

#include "workloads-inl.h"

namespace NStreamBench {
    // Snapshot of the TMemoryInput read path before ReadChar became virtual.
    // Preserve both dispatches and keep DoRead / DoNext out of line.
    class IFrozenInputStream {
    public:
        virtual ~IFrozenInputStream() = default;

        bool ReadChar(char& c) {
            return DoRead(&c, 1) > 0;
        }

    private:
        virtual size_t DoRead(void* buf, size_t len) = 0;
    };

    class IFrozenZeroCopyInput: public IFrozenInputStream {
    private:
        size_t DoRead(void* buf, size_t len) override;
        virtual size_t DoNext(const void** ptr, size_t len) = 0;
    };

    class TFrozenMemoryInput: public IFrozenZeroCopyInput {
    public:
        explicit TFrozenMemoryInput(const TString& text Y_LIFETIME_BOUND) noexcept
            : Buf_(text.data())
            , Len_(text.size())
        {
        }

    private:
        size_t DoNext(const void** ptr, size_t len) override;

        const char* Buf_;
        size_t Len_;
    };

    TReadStats ReadBatch(IFrozenInputStream& in, ERead mode);

    namespace NDetail {
        inline TReadStats ReadBatchImpl(TFrozenMemoryInput& in, ERead mode) {
            Y_ASSERT(mode == ERead::Char);
            return ReadChars([&](char& c) { return in.ReadChar(c); });
        }
    } // namespace NDetail
} // namespace NStreamBench

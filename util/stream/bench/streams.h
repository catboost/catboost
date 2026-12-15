#pragma once

#include <util/stream/str.h>

#include <string>

namespace NStreamBench {
    // Benchmark-only alternative: cache the mutable std::string until a
    // reference to the COW string has escaped.
    class TCachedRefStream: public TStringStream {
    public:
        using TStringStream::TStringStream;

        TCachedRefStream() = default;
        TCachedRefStream(const TCachedRefStream&) = delete;
        TCachedRefStream& operator=(const TCachedRefStream&) = delete;

        const TString& Str() const {
            if (TStringUseCow) {
                Cached_ = nullptr;
            }
            return TStringStream::Str();
        }

    private:
        std::string& WriteBuffer() {
            auto& target = TStringStream::Str();
            if (Y_LIKELY(Cached_ == &target.ConstRef())) {
                return *Cached_;
            }
            auto& buffer = target.MutRef();
            if (Cached_) {
                Cached_ = &buffer;
            }
            return buffer;
        }

        void DoWrite(const void* buf, size_t len) override {
            WriteBuffer().append(static_cast<const char*>(buf), len);
        }

        void DoWriteC(char c) override {
            WriteBuffer().push_back(c);
        }

        mutable std::string* Cached_ = &TStringStream::Str().MutRef();
    };
} // namespace NStreamBench

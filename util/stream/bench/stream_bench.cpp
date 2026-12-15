#include "streams.h"
#include "workloads-inl.h"

#include <library/cpp/testing/gbenchmark/benchmark.h>

#include <util/generic/buffer.h>
#include <util/generic/yexception.h>
#include <util/stream/buffer.h>
#include <util/string/builder.h>

#include <sstream>
#include <type_traits>

namespace {
    using namespace NStreamBench;

    template <class TStream>
    void CheckSize(TStream& out) {
        if constexpr (std::is_same_v<TStream, TStringBuilder>) {
            Y_ENSURE(out.size() == Bytes);
        } else if constexpr (std::is_same_v<TStream, TBufferStream>) {
            Y_ENSURE(out.Buffer().Size() == Bytes);
        } else if constexpr (std::is_same_v<TStream, std::ostringstream>) {
            Y_ENSURE(out.tellp() == std::streampos(Bytes));
        } else {
            Y_ENSURE(out.Size() == Bytes);
        }
    }

    template <class TStream, void (*WriteChars)(IZeroCopyOutput&)>
    void WriteZeroCopy(benchmark::State& state) {
        for (auto _ : state) {
            TStream out;
            WriteChars(out);
            CheckSize(out);
            benchmark::DoNotOptimize(out);
            benchmark::ClobberMemory();
        }
        state.SetBytesProcessed(state.iterations() * Bytes);
        state.SetItemsProcessed(state.iterations() * Bytes);
    }

    template <class TStream, size_t Chunk, bool Reserved, bool Concrete>
    void Write(benchmark::State& state) {
        static_assert(Chunk == Alternating || (Bytes % Chunk == 0 && Chunk <= LineSize));
        size_t items = 0;
        for (auto _ : state) {
            TStream out;
            if constexpr (Reserved) {
                if constexpr (std::is_same_v<TStream, TStringBuilder>) {
                    out.reserve(Bytes);
                } else if constexpr (std::is_same_v<TStream, TBufferStream>) {
                    out.Buffer().Reserve(Bytes);
                } else {
                    out.Reserve(Bytes);
                }
            }
            auto& stream = [&]() -> auto& {
                if constexpr (std::is_same_v<TStream, TStringBuilder>) {
                    return out.Out;
                } else {
                    return out;
                }
            }();
            if constexpr (Concrete) {
                items += NStreamBench::NDetail::WriteBatchImpl(stream, Chunk);
            } else {
                items += WriteBatch(stream, Chunk);
            }
            CheckSize(out);
            benchmark::DoNotOptimize(out);
            benchmark::ClobberMemory();
        }
        state.SetBytesProcessed(state.iterations() * Bytes);
        state.SetItemsProcessed(items);
    }

#define REGISTER_WRITE(T, Label, Chunk, Reserved)                                                                      \
    BENCHMARK_TEMPLATE(Write, T, Chunk, Reserved, false)->Name(#Label "<" #T ", " #Chunk ">/Interface")->MinTime(0.1); \
    BENCHMARK_TEMPLATE(Write, T, Chunk, Reserved, true)->Name(#Label "<" #T ", " #Chunk ">/Concrete")->MinTime(0.1)

#define REGISTER_STREAM(T)                        \
    REGISTER_WRITE(T, Write, 1, false);           \
    REGISTER_WRITE(T, Write, 100, false);         \
    REGISTER_WRITE(T, Write, Alternating, false); \
    REGISTER_WRITE(T, WriteReserved, 1, true);    \
    REGISTER_WRITE(T, WriteReserved, 100, true);  \
    REGISTER_WRITE(T, WriteReserved, Alternating, true)

    REGISTER_STREAM(TStringStream);
    REGISTER_STREAM(TCachedRefStream);
    REGISTER_STREAM(TStdStringOutputStream);
    REGISTER_STREAM(TStdStringStream);
    REGISTER_STREAM(TBufferStream);
    REGISTER_STREAM(TStringBuilder);
#undef REGISTER_STREAM

    using TStdOStringStream = std::ostringstream;
    REGISTER_WRITE(TStdOStringStream, Write, 1, false);
    REGISTER_WRITE(TStdOStringStream, Write, 100, false);
    REGISTER_WRITE(TStdOStringStream, Write, Alternating, false);
#undef REGISTER_WRITE

#define REGISTER_CHAR_OUTPUT(T)                                                                                       \
    BENCHMARK_TEMPLATE(WriteZeroCopy, T, WriteZeroCopyChars)->Name("Write<" #T ", 1>/IZeroCopyOutput")->MinTime(0.1); \
    BENCHMARK_TEMPLATE(WriteZeroCopy, T, WriteNextChars)->Name("WriteNextChar<" #T ">/IZeroCopyOutput")->MinTime(0.1)

    REGISTER_CHAR_OUTPUT(TBufferStream);
    // Without resize_uninitialized, each Next() zero-fills all spare capacity.
#if defined(_YNDX_LIBCXX_ENABLE_STRING_RESIZE_UNINITIALIZED) && _YNDX_LIBCXX_ENABLE_STRING_RESIZE_UNINITIALIZED
    REGISTER_CHAR_OUTPUT(TStringStream);
    REGISTER_CHAR_OUTPUT(TStdStringOutputStream);
#endif
#undef REGISTER_CHAR_OUTPUT
} // namespace

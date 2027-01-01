#include "frozen_memory_input.h"
#include "streams.h"
#include "workloads-inl.h"

#include <library/cpp/testing/gbenchmark/benchmark.h>

#include <util/generic/buffer.h>
#include <util/generic/yexception.h>
#include <util/stream/buffer.h>
#include <util/stream/length.h>
#include <util/stream/mem.h>
#include <util/stream/zerocopy.h>

#include <sstream>
#include <type_traits>
#include <utility>

namespace {
    using namespace NStreamBench;

    // Control for streams that inherit the default IInputStream::ReadChar.
    class TCountingMemoryInput: private TEmbedPolicy<TMemoryInput>, public TCountingInput {
    public:
        explicit TCountingMemoryInput(const TString& text)
            : TEmbedPolicy<TMemoryInput>(text.data(), text.size())
            , TCountingInput(Ptr())
        {
        }
    };

    template <size_t RecordSize>
    const TString& InputData() {
        static const TString text = [] {
            TString result(Bytes, 'x');
            auto& data = result.MutRef();
            for (size_t i = RecordSize - 1; i < Bytes; i += RecordSize) {
                data[i] = '\n';
            }
            data.back() = '\n'; // Terminate the last, possibly shorter, record.
            return result;
        }();
        return text;
    }

    template <class TStream, size_t RecordSize>
    decltype(auto) PrepareData() {
        const auto& text = InputData<RecordSize>();
        if constexpr (std::is_same_v<TStream, TBufferStream> || std::is_same_v<TStream, TBufferInput>) {
            static TBuffer buffer(text.data(), text.size());
            return (buffer);
        } else if constexpr (std::is_base_of_v<TStringStream, TStream>) {
            return TString(text);
        } else if constexpr (std::is_same_v<TStream, TStdStringStream> || std::is_same_v<TStream, std::istringstream>) {
            return std::string(text.ConstRef());
        } else {
            return text;
        }
    }

    template <class TStream, class TData>
    TStream MakeInput(TData& data) {
        if constexpr (std::is_same_v<TStream, TMemoryInput>) {
            return TStream(data.data(), data.size());
        } else if constexpr (std::is_same_v<TData, TString> || std::is_same_v<TData, std::string>) {
            return TStream(std::move(data));
        } else {
            return TStream(data);
        }
    }

    enum class EAccess {
        Interface,
        Concrete,
        ZeroCopyInterface,
    };

    template <class TStream, ERead Mode, bool Next, EAccess Access>
    void Read(benchmark::State& state) {
        constexpr size_t recordSize = Mode == ERead::LongBlock || Mode == ERead::LongLine ? LongLineSize : LineSize;
        // Reuse the backing allocation. Copying 20 MB before each iteration
        // changes cache state even when the copy is outside the timer.
        decltype(auto) data = PrepareData<TStream, recordSize>();
        size_t items = 0;
        for (auto _ : state) {
            state.PauseTiming();
            {
                auto input = MakeInput<TStream>(data);
                state.ResumeTiming();
                TReadStats stats;
                if constexpr (Access == EAccess::ZeroCopyInterface) {
                    stats = ReadZeroCopyBatch(input, Mode);
                } else if constexpr (Access == EAccess::Concrete && Next) {
                    stats = NStreamBench::NDetail::NextBatchImpl(input, Mode);
                } else if constexpr (Access == EAccess::Concrete) {
                    stats = NStreamBench::NDetail::ReadBatchImpl(input, Mode);
                } else if constexpr (Next) {
                    stats = NextBatch(input, Mode);
                } else {
                    stats = ReadBatch(input, Mode);
                }
                state.PauseTiming();
                Y_ENSURE(stats.BytesRead == Bytes, "expected " << Bytes << " bytes, got " << stats.BytesRead);
                if constexpr (Mode == ERead::Line || Mode == ERead::LongLine) {
                    Y_ENSURE(stats.Items == (Bytes + recordSize - 1) / recordSize);
                }
                items += stats.Items;
                if constexpr (std::is_base_of_v<TStringStream, TStream>) {
                    data = std::move(input).TStringStream::Str();
                } else if constexpr (std::is_same_v<TStream, TStdStringStream>) {
                    data = std::move(input).Str();
                } else if constexpr (std::is_same_v<TStream, std::istringstream>) {
                    data = std::move(input).str();
                }
            }
            state.ResumeTiming();
        }
        state.SetBytesProcessed(state.iterations() * Bytes);
        state.SetItemsProcessed(items);
    }

#define REGISTER_ACCESS(T, Label, Mode, Next, Access, NameSuffix) \
    BENCHMARK_TEMPLATE(Read, T, ERead::Mode, Next, EAccess::Access)->Name(#Label "<" #T ">/" #NameSuffix)->MinTime(0.1)

#define REGISTER_READ(T, Label, Mode, Next)                      \
    REGISTER_ACCESS(T, Label, Mode, Next, Interface, Interface); \
    REGISTER_ACCESS(T, Label, Mode, Next, Concrete, Concrete)

#define REGISTER_INPUT(T)                                  \
    REGISTER_READ(T, ReadChar, Char, false);               \
    REGISTER_READ(T, Read1, Byte, false);                  \
    REGISTER_READ(T, Read100, Block, false);               \
    REGISTER_READ(T, Read4096, LongBlock, false);          \
    REGISTER_READ(T, ReadAlternating, Alternating, false); \
    REGISTER_READ(T, ReadLine, Line, false);               \
    REGISTER_READ(T, ReadLine4096, LongLine, false)

#define REGISTER_ZERO_COPY(T)                                                                   \
    REGISTER_INPUT(T);                                                                          \
    REGISTER_ACCESS(T, ReadChar, Char, false, ZeroCopyInterface, IZeroCopyInput);               \
    REGISTER_ACCESS(T, Read1, Byte, false, ZeroCopyInterface, IZeroCopyInput);                  \
    REGISTER_ACCESS(T, Read100, Block, false, ZeroCopyInterface, IZeroCopyInput);               \
    REGISTER_ACCESS(T, Read4096, LongBlock, false, ZeroCopyInterface, IZeroCopyInput);          \
    REGISTER_ACCESS(T, ReadAlternating, Alternating, false, ZeroCopyInterface, IZeroCopyInput); \
    REGISTER_ACCESS(T, ReadLine, Line, false, ZeroCopyInterface, IZeroCopyInput);               \
    REGISTER_ACCESS(T, ReadLine4096, LongLine, false, ZeroCopyInterface, IZeroCopyInput);       \
    REGISTER_READ(T, Next1, Byte, true);                                                        \
    REGISTER_READ(T, Next100, Block, true);                                                     \
    REGISTER_READ(T, Next4096, LongBlock, true);                                                \
    REGISTER_READ(T, NextAlternating, Alternating, true)

    REGISTER_ZERO_COPY(TMemoryInput);
    REGISTER_READ(TFrozenMemoryInput, ReadChar, Char, false);
    REGISTER_ZERO_COPY(TStringInput);
    REGISTER_ZERO_COPY(TStringStream);
    REGISTER_ZERO_COPY(TCachedRefStream);
    REGISTER_INPUT(TStdStringStream);
    REGISTER_READ(TCountingMemoryInput, ReadChar, Char, false);
    REGISTER_ZERO_COPY(TBufferInput);
    REGISTER_ZERO_COPY(TBufferStream);
    // Keep '::' out of the benchmark name: ya uses it as a test separator.
    using TStdIStringStream = std::istringstream;
    REGISTER_INPUT(TStdIStringStream);
#undef REGISTER_ZERO_COPY
#undef REGISTER_INPUT
#undef REGISTER_READ
#undef REGISTER_ACCESS
} // namespace

#pragma once

#include <util/generic/noncopyable.h>
#include <util/generic/ylimits.h>
#include <util/system/compiler.h>
#include <util/system/datetime.h>
#include <util/system/guard.h>
#include <util/system/spinlock.h>
#include <util/system/yassert.h>

#include <array>
#include <atomic>
#include <new>
#include <type_traits>
#include <utility>

namespace NThreading {
    ////////////////////////////////////////////////////////////////////////////////
    // Platform helpers

#if !defined(PLATFORM_CACHE_LINE)
    #define PLATFORM_CACHE_LINE 64
#endif

#if !defined(PLATFORM_PAGE_SIZE)
    #define PLATFORM_PAGE_SIZE (4 * 1024)
#endif

    template <typename T, size_t PadSize = PLATFORM_CACHE_LINE>
    struct alignas(PadSize) TPadded: public T {
        char Pad[PadSize - sizeof(T) % PadSize];

        TPadded() {
            static_assert(sizeof(*this) % PadSize == 0, "padding does not work");
            Y_UNUSED(Pad);
        }

        template <typename... Args>
        TPadded(Args&&... args)
            : T(std::forward<Args>(args)...)
        {
            static_assert(sizeof(*this) % PadSize == 0, "padding does not work");
            Y_UNUSED(Pad);
        }
    };

    ////////////////////////////////////////////////////////////////////////////////
    // One producer/one consumer chunked queue.

    template <typename T, size_t ChunkSize = PLATFORM_PAGE_SIZE, size_t MaxSpareChunks = 0>
    class TOneOneQueue: private TNonCopyable {
        struct TChunk;

        // Reverse SPSC ring. The reader returns exhausted chunks to the writer.
        template <size_t PoolSize>
        class TChunkRingPool: private TNonCopyable {
            static_assert(PoolSize > 0);

            // Each position has one writer. Only the peer needs an acquire load.
            std::atomic<ui64> Read{0};
            std::atomic<ui64> Written{0};
            std::array<TChunk*, PoolSize> Slots;

        public:
            ~TChunkRingPool() {
                // Only [Read, Written) owns chunks. Other slots may be stale
                // or uninitialized; no need to clear them on the hot path.
                const ui64 written = Written.load(std::memory_order_relaxed);
                for (ui64 i = Read.load(std::memory_order_relaxed); i != written; ++i) {
                    delete Slots[i % PoolSize];
                }
            }

            TChunk* TryAcquire() {
                const ui64 read = Read.load(std::memory_order_relaxed);
                if (read == Written.load(std::memory_order_acquire)) {
                    return nullptr;
                }
                TChunk* chunk = Slots[read % PoolSize];
                // Publish that the slot can be overwritten.
                Read.store(read + 1, std::memory_order_release);
                return chunk;
            }

            bool TryRelease(TChunk* chunk) {
                const ui64 written = Written.load(std::memory_order_relaxed);
                if (written - Read.load(std::memory_order_acquire) == PoolSize) {
                    return false;
                }
                Slots[written % PoolSize] = chunk;
                // Publish the slot to the queue writer.
                Written.store(written + 1, std::memory_order_release);
                return true;
            }
        };

        class TSingleChunkPool: private TNonCopyable {
            // SPSC: only the queue reader fills the slot, only the writer
            // clears it. Each successful load stays valid until our store.
            std::atomic<TChunk*> Slot{nullptr};

        public:
            ~TSingleChunkPool() {
                delete Slot.load(std::memory_order_relaxed);
            }

            TChunk* TryAcquire() {
                TChunk* chunk = Slot.load(std::memory_order_acquire);
                if (chunk) {
                    Slot.store(nullptr, std::memory_order_release);
                }
                return chunk;
            }

            bool TryRelease(TChunk* chunk) {
                if (Slot.load(std::memory_order_acquire)) {
                    return false;
                }
                Slot.store(chunk, std::memory_order_release);
                return true;
            }
        };

        using TChunkPool = std::conditional_t<MaxSpareChunks == 1, TSingleChunkPool, TChunkRingPool<MaxSpareChunks>>;

        struct TChunkHeader {
            // Published with release after construction, read with acquire by the consumer.
            std::atomic<size_t> Count{0};
            // Set by the producer (release) when the chunk is exhausted, read by the
            // consumer (acquire) — publishes the next chunk and makes it safe for the
            // consumer to delete the exhausted one.
            std::atomic<TChunk*> Next{nullptr};
        };

        struct TChunk: public TChunkHeader {
            // Offset of Entries inside TChunk: the header size rounded up to the
            // alignment of T, so that every slot is properly aligned.
            static constexpr size_t EntriesOffset = (sizeof(TChunkHeader) + alignof(T) - 1) / alignof(T) * alignof(T);
            static constexpr size_t MaxCount = ChunkSize > EntriesOffset ? (ChunkSize - EntriesOffset) / sizeof(T) : 0;
            static_assert(MaxCount > 0, "ChunkSize is too small to hold at least one element of T");

            alignas(T) char Entries[MaxCount * sizeof(T)];

            TChunk() {
                Y_UNUSED(Entries); // uninitialized
            }

            // No concurrent access: the chunk is destroyed after the producer
            // finished with it (or in the queue destructor). Called
            // unconditionally: for trivially destructible T the destructor
            // calls are no-ops and the whole loop is optimized away.
            void DestroyRangeFrom(size_t start) {
                const size_t end = this->Count.load(std::memory_order_relaxed);
                Y_ASSERT(start <= end);
                T* const endPtr = GetPtr(end);

                for (T* ptr = GetPtr(start); ptr != endPtr; ++ptr) {
                    ptr->~T();
                }
            }

            T* GetPtr(size_t i) {
                return reinterpret_cast<T*>(Entries) + i;
            }
        };

        struct TWriterState {
            TChunk* Chunk = nullptr;
        };

        struct TReaderState {
            TChunk* Chunk = nullptr;
            size_t Count = 0;
            // Entries below this limit were already acquired from the producer.
            size_t Published = 0;
        };

        // Keep the shared pool off the reader's hot cache line. Instantiate
        // it only for nonzero sizes, even with explicit queue instantiation.
        template <class TPool>
        struct TPooledReader: TPadded<TReaderState> {
            TPool Pool;
        };

        TPadded<TWriterState> Writer;
        std::conditional_t<MaxSpareChunks == 0, TPadded<TReaderState>, TPooledReader<TChunkPool>> Reader;

        TChunk* AcquireChunk() {
            if constexpr (MaxSpareChunks > 0) {
                if (TChunk* chunk = Reader.Pool.TryAcquire(); chunk != nullptr) {
                    chunk->Count.store(0, std::memory_order_relaxed);
                    chunk->Next.store(nullptr, std::memory_order_relaxed);
                    return chunk;
                }
            }
            return new TChunk();
        }

        void ReleaseChunk(TChunk* chunk) {
            if constexpr (MaxSpareChunks > 0) {
                if (Reader.Pool.TryRelease(chunk)) {
                    return;
                }
            }
            delete chunk;
        }

    public:
        using TItem = T;

        TOneOneQueue() {
            Writer.Chunk = Reader.Chunk = new TChunk();
        }

        ~TOneOneQueue() {
            DestroyChunks(Reader.Chunk, Reader.Count);
        }

        template <typename TT>
        void Enqueue(TT&& value) {
            const auto slot = PrepareWrite();
            new (slot.GetPtr()) T(std::forward<TT>(value));
            slot.Publish();
        }

        bool Dequeue(T& value) {
            if (T* ptr = PrepareRead(); ptr) {
                value = std::move(*ptr);
                ptr->~T();
                CompleteRead();
                return true;
            }
            return false;
        }

        bool IsEmpty() {
            return !PrepareRead();
        }

    protected:
        struct TWriteSlot {
            TChunk* Chunk;
            size_t Index;

            T* GetPtr() const {
                return Chunk->GetPtr(Index);
            }

            void Publish() const {
                Chunk->Count.store(Index + 1, std::memory_order_release);
            }
        };

        TWriteSlot PrepareWrite() {
            TChunk* chunk = Writer.Chunk;
            Y_ASSERT(chunk);
            // Only the producer updates Count. Load it once and carry the index
            // through construction so publishing needs only a release store.
            const size_t index = chunk->Count.load(std::memory_order_relaxed);
            if (index == TChunk::MaxCount) [[unlikely]] {
                TChunk* const next = AcquireChunk();
                // Release-publishes the new chunk to the consumer
                chunk->Next.store(next, std::memory_order_release);
                Writer.Chunk = next;
                return {next, 0};
            }
            return {chunk, index};
        }

        T* PrepareRead() {
            TChunk* chunk = Reader.Chunk;
            Y_ASSERT(chunk);

            if (Reader.Count == Reader.Published) {
                if (Reader.Count == TChunk::MaxCount) [[unlikely]] {
                    TChunk* next = chunk->Next.load(std::memory_order_acquire);
                    if (!next) {
                        return nullptr;
                    }
                    ReleaseChunk(chunk);
                    Reader.Chunk = next;
                    Reader.Count = 0;
                    chunk = next;
                }
                Reader.Published = chunk->Count.load(std::memory_order_acquire);
                if (Reader.Count == Reader.Published) {
                    return nullptr;
                }
            }
            return chunk->GetPtr(Reader.Count);
        }

        void CompleteRead() {
            ++Reader.Count;
        }

        // Destroys the chunk chain starting at chunk, beginning with the
        // entries from offset `start` of the first chunk. Static and taking
        // only values (not the queue object) — see the destructor comment.
        static void DestroyChunks(TChunk* chunk, size_t start) {
            while (chunk) {
                chunk->DestroyRangeFrom(start);
                start = 0;
                TChunk* next = chunk->Next.load(std::memory_order_relaxed);
                delete chunk;
                chunk = next;
            }
        }
    };

    ////////////////////////////////////////////////////////////////////////////////
    // Multiple producers/single consumer partitioned queue.
    // Provides FIFO guaranties for each producer.

    template <typename T, size_t Concurrency = 4, size_t ChunkSize = PLATFORM_PAGE_SIZE, size_t MaxSpareChunksPerPartition = 0>
    class TManyOneQueue: private TNonCopyable {
        struct TEntry {
            T Value;
            ui64 Tag;
        };

        using TPartition = TOneOneQueue<TEntry, ChunkSize, MaxSpareChunksPerPartition>;

        struct TQueueType: public TPartition {
            TPadded<TSpinLock> WriteLock;

            using TPartition::PrepareWrite;

            using TPartition::PrepareRead;
            using TPartition::CompleteRead;
        };

    private:
        TPadded<std::atomic<ui64>> WriteTag{1};
        TQueueType Queues[Concurrency];

    public:
        using TItem = T;

        template <typename TT>
        void Enqueue(TT&& value) {
            ui64 tag = NextTag();
            while (!TryEnqueue(std::forward<TT>(value), tag)) {
                SpinLockPause();
            }
        }

        bool Dequeue(T& value) {
            size_t index = 0;
            if (TEntry* entry = PrepareRead(index)) {
                T* valuePtr = &entry->Value;
                value = std::move(*valuePtr);
                valuePtr->~T();
                Queues[index].CompleteRead();
                return true;
            }
            return false;
        }

        bool IsEmpty() {
            for (size_t i = 0; i < Concurrency; ++i) {
                if (!Queues[i].IsEmpty()) {
                    return false;
                }
            }
            return true;
        }

    private:
        ui64 NextTag() {
            // TODO: can we avoid synchronization here? it costs 1.5x performance penalty
            // return GetCycleCount();
            return WriteTag.fetch_add(1, std::memory_order_relaxed);
        }

        template <typename TT>
        bool TryEnqueue(TT&& value, ui64 tag) {
            const size_t reminder = tag % Concurrency;
            for (size_t i = reminder; i < Concurrency + reminder; ++i) {
                TQueueType& queue = Queues[i % Concurrency];
                if (queue.WriteLock.IsLocked()) {
                    continue;
                }
                TTryGuard guard{queue.WriteLock};
                if (!guard) {
                    continue;
                }
                const auto slot = queue.PrepareWrite();
                TEntry* entry = slot.GetPtr();
                new (&entry->Value) T(std::forward<TT>(value));
                entry->Tag = tag;
                slot.Publish();
                return true;
            }
            return false;
        }

        TEntry* PrepareRead(size_t& index) {
            TEntry* entry = nullptr;
            ui64 tag = Max();

            for (size_t i = 0; i < Concurrency; ++i) {
                TEntry* e = Queues[i].PrepareRead();
                if (e && e->Tag < tag) {
                    index = i;
                    entry = e;
                    tag = e->Tag;
                }
            }

            if (entry) {
                // need second pass to catch updates within already scanned range
                size_t candidate = index;
                for (size_t i = 0; i < candidate; ++i) {
                    TEntry* e = Queues[i].PrepareRead();
                    if (e && e->Tag < tag) {
                        index = i;
                        entry = e;
                        tag = e->Tag;
                    }
                }
            }

            return entry;
        }
    };

    ////////////////////////////////////////////////////////////////////////////////
    // Concurrent many-many queue with strong FIFO guaranties.
    // Writers will not block readers (and vice versa), but will block each other.

    template <typename T, size_t ChunkSize = PLATFORM_PAGE_SIZE, typename TLock = TAdaptiveLock>
    class TManyManyQueue: private TNonCopyable {
    private:
        TPadded<TLock> WriteLock;
        TPadded<TLock> ReadLock;

        TOneOneQueue<T, ChunkSize> Queue;

    public:
        using TItem = T;

        template <typename TT>
        void Enqueue(TT&& value) {
            with_lock (WriteLock) {
                Queue.Enqueue(std::forward<TT>(value));
            }
        }

        bool Dequeue(T& value) {
            with_lock (ReadLock) {
                return Queue.Dequeue(value);
            }
        }

        bool IsEmpty() {
            with_lock (ReadLock) {
                return Queue.IsEmpty();
            }
        }
    };

    ////////////////////////////////////////////////////////////////////////////////
    // Multiple producers/single consumer partitioned queue.
    // Because of random partitioning reordering possible - FIFO not guaranteed!

    template <typename T, size_t Concurrency = 4, size_t ChunkSize = PLATFORM_PAGE_SIZE>
    class TRelaxedManyOneQueue: private TNonCopyable {
        struct TQueueType: public TOneOneQueue<T, ChunkSize> {
            TPadded<TSpinLock> WriteLock;
        };

    private:
        union {
            size_t ReadPos = 0;
            char Pad[PLATFORM_CACHE_LINE];
        };

        TQueueType Queues[Concurrency];

    public:
        using TItem = T;

        template <typename TT>
        void Enqueue(TT&& value) {
            while (!TryEnqueue(std::forward<TT>(value))) {
                SpinLockPause();
            }
        }

        bool Dequeue(T& value) {
            for (size_t i = 0; i < Concurrency; ++i) {
                TQueueType& queue = Queues[ReadPos++ % Concurrency];
                if (queue.Dequeue(value)) {
                    return true;
                }
            }
            return false;
        }

        bool IsEmpty() {
            for (size_t i = 0; i < Concurrency; ++i) {
                if (!Queues[i].IsEmpty()) {
                    return false;
                }
            }
            return true;
        }

    private:
        template <typename TT>
        bool TryEnqueue(TT&& value) {
            size_t writePos = GetCycleCount();
            for (size_t i = 0; i < Concurrency; ++i) {
                TQueueType& queue = Queues[writePos++ % Concurrency];
                if (queue.WriteLock.IsLocked()) {
                    continue;
                }
                TTryGuard guard{queue.WriteLock};
                if (!guard) {
                    continue;
                }
                queue.Enqueue(std::forward<TT>(value));
                return true;
            }
            return false;
        }
    };

    ////////////////////////////////////////////////////////////////////////////////
    // Concurrent many-many partitioned queue.
    // Because of random partitioning reordering possible - FIFO not guaranteed!

    template <typename T, size_t Concurrency = 4, size_t ChunkSize = PLATFORM_PAGE_SIZE>
    class TRelaxedManyManyQueue: private TNonCopyable {
        struct TQueueType: public TOneOneQueue<T, ChunkSize> {
            TPadded<TSpinLock> WriteLock;
            TPadded<TSpinLock> ReadLock;
        };

    private:
        TQueueType Queues[Concurrency];

    public:
        using TItem = T;

        template <typename TT>
        void Enqueue(TT&& value) {
            while (!TryEnqueue(std::forward<TT>(value))) {
                SpinLockPause();
            }
        }

        bool Dequeue(T& value) {
            size_t readPos = GetCycleCount();
            for (size_t i = 0; i < Concurrency; ++i) {
                TQueueType& queue = Queues[readPos++ % Concurrency];
                if (queue.ReadLock.IsLocked()) {
                    continue;
                }
                TTryGuard guard{queue.ReadLock};
                if (!guard) {
                    continue;
                }
                if (queue.Dequeue(value)) {
                    return true;
                }
            }
            return false;
        }

        bool IsEmpty() {
            for (size_t i = 0; i < Concurrency; ++i) {
                TQueueType& queue = Queues[i];
                if (queue.ReadLock.IsLocked()) {
                    continue;
                }
                TTryGuard guard{queue.ReadLock};
                if (!guard) {
                    continue;
                }
                if (!queue.IsEmpty()) {
                    return false;
                }
            }
            return true;
        }

    private:
        template <typename TT>
        bool TryEnqueue(TT&& value) {
            size_t writePos = GetCycleCount();
            for (size_t i = 0; i < Concurrency; ++i) {
                TQueueType& queue = Queues[writePos++ % Concurrency];
                if (queue.WriteLock.IsLocked()) {
                    continue;
                }
                TTryGuard guard{queue.WriteLock};
                if (!guard) {
                    continue;
                }
                queue.Enqueue(std::forward<TT>(value));
                return true;
            }
            return false;
        }
    };
} // namespace NThreading

#include "queue.h"

#include <library/cpp/testing/unittest/registar.h>

#include <util/generic/set.h>
#include <util/generic/string.h>
#include <util/string/cast.h>

#include <array>
#include <memory>
#include <new>
#include <thread>

namespace NThreading {
    static_assert(sizeof(TOneOneQueue<int>) == 2 * PLATFORM_CACHE_LINE);
    static_assert(sizeof(TManyOneQueue<int, 4>) == (1 + 4 * 3) * PLATFORM_CACHE_LINE);

    ////////////////////////////////////////////////////////////////////////////////

    Y_UNIT_TEST_SUITE(TOneOneQueueTest){
        Y_UNIT_TEST(ShouldBeEmptyAtStart){
            TOneOneQueue<int> queue;

    int result = 0;
    UNIT_ASSERT(queue.IsEmpty());
    UNIT_ASSERT(!queue.Dequeue(result));
}

Y_UNIT_TEST(ShouldReturnEntries) {
    TOneOneQueue<int> queue;
    queue.Enqueue(1);
    queue.Enqueue(2);
    queue.Enqueue(3);

    int result = 0;
    UNIT_ASSERT(!queue.IsEmpty());
    UNIT_ASSERT(queue.Dequeue(result));
    UNIT_ASSERT_EQUAL(result, 1);

    UNIT_ASSERT(!queue.IsEmpty());
    UNIT_ASSERT(queue.Dequeue(result));
    UNIT_ASSERT_EQUAL(result, 2);

    UNIT_ASSERT(!queue.IsEmpty());
    UNIT_ASSERT(queue.Dequeue(result));
    UNIT_ASSERT_EQUAL(result, 3);

    UNIT_ASSERT(queue.IsEmpty());
    UNIT_ASSERT(!queue.Dequeue(result));
}

Y_UNIT_TEST(ShouldStoreMultipleChunks) {
    TOneOneQueue<int, 100> queue;
    for (int i = 0; i < 1000; ++i) {
        queue.Enqueue(i);
    }

    for (int i = 0; i < 1000; ++i) {
        int result = 0;
        UNIT_ASSERT(!queue.IsEmpty());
        UNIT_ASSERT(queue.Dequeue(result));
        UNIT_ASSERT_EQUAL(result, i);
    }
}

struct alignas(64) TOverAligned {
    size_t Value = 0;

    TOverAligned() = default;

    explicit TOverAligned(size_t value)
        : Value(value)
    {
        UNIT_ASSERT(reinterpret_cast<uintptr_t>(this) % alignof(TOverAligned) == 0);
    }
};

// ChunkSize = 128, alignof = 64: EntriesOffset = 64, sizeof = 64, so
// MaxCount = 1 — every Enqueue exercises the chunk hand-off.
Y_UNIT_TEST(ShouldKeepOverAlignedEntriesAligned) {
    TOneOneQueue<TOverAligned, 128> queue;

    for (size_t i = 0; i < 10; ++i) {
        queue.Enqueue(TOverAligned{i});
    }

    for (size_t i = 0; i < 10; ++i) {
        TOverAligned result;
        UNIT_ASSERT(queue.Dequeue(result));
        UNIT_ASSERT_EQUAL(result.Value, i);
    }

    UNIT_ASSERT(queue.IsEmpty());
}

Y_UNIT_TEST(ShouldWaitForPublicationAfterChunkHandoff) {
    struct TQueue: TOneOneQueue<TOverAligned, 128, 1> {
        using TOneOneQueue<TOverAligned, 128, 1>::PrepareWrite;
    } queue;

    // One slot per chunk. The reader can follow Next before the producer
    // publishes the first item, including when a chunk is reused.
    for (size_t i = 0; i < 10; ++i) {
        const auto slot = queue.PrepareWrite();
        new (slot.GetPtr()) TOverAligned{i};
        UNIT_ASSERT(queue.IsEmpty());
        slot.Publish();

        TOverAligned item;
        UNIT_ASSERT(queue.Dequeue(item));
        UNIT_ASSERT_EQUAL(item.Value, i);
        UNIT_ASSERT(queue.IsEmpty());
    }
}

Y_UNIT_TEST(ShouldDestroyQueueWithWrappedPool) {
    struct alignas(64) TItem {
        std::shared_ptr<int> Value;
    };

    auto value = std::make_shared<int>(42);
    for (int consumed = 0; consumed <= 3; ++consumed) {
        {
            // One entry per chunk. Cycle until the next batch wraps the pool.
            TOneOneQueue<TItem, 128, 3> queue;
            for (int i = 0; i < 6; ++i) {
                queue.Enqueue(TItem{value});
                TItem item;
                UNIT_ASSERT(queue.Dequeue(item));
            }
            // Leave 0..3 chunks in the pool and the rest of the batch unread.
            for (int i = 0; i < 3; ++i) {
                queue.Enqueue(TItem{value});
            }
            for (int i = 0; i < consumed; ++i) {
                TItem item;
                UNIT_ASSERT(queue.Dequeue(item));
                UNIT_ASSERT_EQUAL(item.Value.get(), value.get());
            }
            UNIT_ASSERT_EQUAL(value.use_count(), 1 + (3 - consumed));
        }
        UNIT_ASSERT_EQUAL(value.use_count(), 1);
    }
}

template <size_t PoolSize>
void CheckSlotReuse() {
    struct TQueue: TOneOneQueue<TOverAligned, 128, PoolSize> {
        using TOneOneQueue<TOverAligned, 128, PoolSize>::PrepareRead;
    } queue;

    // One entry per chunk: one chunk stays in the queue, the rest fill the pool.
    std::array<TOverAligned*, PoolSize + 1> slots{};
    for (size_t i = 0; i < slots.size(); ++i) {
        queue.Enqueue(TOverAligned{i});
    }
    for (size_t i = 0; i < 100; ++i) {
        if (i < slots.size()) {
            slots[i] = queue.PrepareRead();
        } else {
            queue.Enqueue(TOverAligned{i});
            UNIT_ASSERT_EQUAL(queue.PrepareRead(), slots[i % slots.size()]);
        }
        TOverAligned item;
        UNIT_ASSERT(queue.Dequeue(item));
        UNIT_ASSERT_EQUAL(item.Value, i);
    }
    UNIT_ASSERT(queue.IsEmpty());
}

Y_UNIT_TEST(ShouldReuseSingleSlot) {
    CheckSlotReuse<1>();
}

Y_UNIT_TEST(ShouldReuseAllSlotsOfNonPowerOfTwoPool) {
    CheckSlotReuse<3>();
}

Y_UNIT_TEST(ShouldHandlePoolOverflowAndDestroyPendingEntries) {
    auto value = std::make_shared<int>(42);
    {
        TOneOneQueue<std::shared_ptr<int>, 64, 1> queue;
        for (int round = 0; round < 10; ++round) {
            for (int i = 0; i < 100; ++i) {
                queue.Enqueue(value);
            }
            for (int i = 0; i < 100; ++i) {
                std::shared_ptr<int> item;
                UNIT_ASSERT(queue.Dequeue(item));
                UNIT_ASSERT_EQUAL(item.get(), value.get());
            }
            UNIT_ASSERT(queue.IsEmpty());
            UNIT_ASSERT_EQUAL(value.use_count(), 1);
        }
        for (int i = 0; i < 100; ++i) {
            queue.Enqueue(value);
        }
    }
    UNIT_ASSERT_EQUAL(value.use_count(), 1);
}

Y_UNIT_TEST(ShouldDestroyNonTrivialEntriesOnDestruction) {
    // Small chunks force the queue to span several chunks, and half of the
    // entries are still alive when the queue is destroyed: ~TOneOneQueue()
    // must destroy the leftovers in every chunk exactly once.
    TOneOneQueue<TString, 128> queue;

    for (int i = 0; i < 100; ++i) {
        queue.Enqueue(ToString(i));
    }

    for (int i = 0; i < 50; ++i) {
        TString result;
        UNIT_ASSERT(queue.Dequeue(result));
        UNIT_ASSERT_EQUAL(result, ToString(i));
    }

    UNIT_ASSERT(!queue.IsEmpty());
}
}

////////////////////////////////////////////////////////////////////////////////

Y_UNIT_TEST_SUITE(TManyOneQueueTest){
    Y_UNIT_TEST(ShouldBeEmptyAtStart){
        TManyOneQueue<int> queue;

int result;
UNIT_ASSERT(queue.IsEmpty());
UNIT_ASSERT(!queue.Dequeue(result));
}

Y_UNIT_TEST(ShouldReturnEntries) {
    TManyOneQueue<int> queue;
    queue.Enqueue(1);
    queue.Enqueue(2);
    queue.Enqueue(3);

    int result = 0;
    UNIT_ASSERT(!queue.IsEmpty());
    UNIT_ASSERT(queue.Dequeue(result));
    UNIT_ASSERT_EQUAL(result, 1);

    UNIT_ASSERT(!queue.IsEmpty());
    UNIT_ASSERT(queue.Dequeue(result));
    UNIT_ASSERT_EQUAL(result, 2);

    UNIT_ASSERT(!queue.IsEmpty());
    UNIT_ASSERT(queue.Dequeue(result));
    UNIT_ASSERT_EQUAL(result, 3);

    UNIT_ASSERT(queue.IsEmpty());
    UNIT_ASSERT(!queue.Dequeue(result));
}

template <size_t PoolSize>
void CheckConcurrentWriters() {
    constexpr size_t count = 10000;
    TManyOneQueue<size_t, 2, 64, PoolSize> queue;
    std::array<std::jthread, 4> writers;
    for (size_t id = 0; id < writers.size(); ++id) {
        writers[id] = std::jthread([&, id] {
            for (size_t i = 0; i < count; ++i) {
                queue.Enqueue(id * count + i);
            }
        });
    }
    std::array<size_t, 4> next{};
    for (size_t i = 0; i < writers.size() * count; ++i) {
        size_t item;
        while (!queue.Dequeue(item)) {
            std::this_thread::yield();
        }
        const size_t id = item / count;
        UNIT_ASSERT(id < next.size());
        UNIT_ASSERT_EQUAL(item % count, next[id]);
        ++next[id];
    }
    UNIT_ASSERT(queue.IsEmpty());
}

Y_UNIT_TEST(ShouldRecycleChunksWithConcurrentWriters) {
    CheckConcurrentWriters<3>();
}

Y_UNIT_TEST(ShouldRecycleSingleSlotWithConcurrentWriters) {
    CheckConcurrentWriters<1>();
}

Y_UNIT_TEST(ShouldHandleNonTrivialEntries) {
    TManyOneQueue<TString> queue;

    for (int i = 0; i < 100; ++i) {
        queue.Enqueue(ToString(i));
    }

    for (int i = 0; i < 100; ++i) {
        TString result;
        UNIT_ASSERT(queue.Dequeue(result));
        UNIT_ASSERT_EQUAL(result, ToString(i));
    }

    UNIT_ASSERT(queue.IsEmpty());
}
}

////////////////////////////////////////////////////////////////////////////////

Y_UNIT_TEST_SUITE(TManyManyQueueTest){
    Y_UNIT_TEST(ShouldBeEmptyAtStart){
        TManyManyQueue<int> queue;

int result = 0;
UNIT_ASSERT(queue.IsEmpty());
UNIT_ASSERT(!queue.Dequeue(result));
}

Y_UNIT_TEST(ShouldReturnEntries) {
    TManyManyQueue<int> queue;
    queue.Enqueue(1);
    queue.Enqueue(2);
    queue.Enqueue(3);

    int result = 0;
    UNIT_ASSERT(!queue.IsEmpty());
    UNIT_ASSERT(queue.Dequeue(result));
    UNIT_ASSERT_EQUAL(result, 1);

    UNIT_ASSERT(!queue.IsEmpty());
    UNIT_ASSERT(queue.Dequeue(result));
    UNIT_ASSERT_EQUAL(result, 2);

    UNIT_ASSERT(!queue.IsEmpty());
    UNIT_ASSERT(queue.Dequeue(result));
    UNIT_ASSERT_EQUAL(result, 3);

    UNIT_ASSERT(queue.IsEmpty());
    UNIT_ASSERT(!queue.Dequeue(result));
}
}

////////////////////////////////////////////////////////////////////////////////

Y_UNIT_TEST_SUITE(TRelaxedManyOneQueueTest){
    Y_UNIT_TEST(ShouldBeEmptyAtStart){
        TRelaxedManyOneQueue<int> queue;

int result;
UNIT_ASSERT(queue.IsEmpty());
UNIT_ASSERT(!queue.Dequeue(result));
}

Y_UNIT_TEST(ShouldReturnEntries) {
    TSet<int> items = {1, 2, 3};

    TRelaxedManyOneQueue<int> queue;
    for (int item : items) {
        queue.Enqueue(item);
    }

    int result = 0;
    UNIT_ASSERT(!queue.IsEmpty());
    UNIT_ASSERT(queue.Dequeue(result));
    UNIT_ASSERT(items.erase(result));

    UNIT_ASSERT(!queue.IsEmpty());
    UNIT_ASSERT(queue.Dequeue(result));
    UNIT_ASSERT(items.erase(result));

    UNIT_ASSERT(!queue.IsEmpty());
    UNIT_ASSERT(queue.Dequeue(result));
    UNIT_ASSERT(items.erase(result));

    UNIT_ASSERT(queue.IsEmpty());
    UNIT_ASSERT(!queue.Dequeue(result));
}
}

////////////////////////////////////////////////////////////////////////////////

Y_UNIT_TEST_SUITE(TRelaxedManyManyQueueTest){
    Y_UNIT_TEST(ShouldBeEmptyAtStart){
        TRelaxedManyManyQueue<int> queue;

int result = 0;
UNIT_ASSERT(queue.IsEmpty());
UNIT_ASSERT(!queue.Dequeue(result));
}

Y_UNIT_TEST(ShouldReturnEntries) {
    TSet<int> items = {1, 2, 3};

    TRelaxedManyManyQueue<int> queue;
    for (int item : items) {
        queue.Enqueue(item);
    }

    int result = 0;
    UNIT_ASSERT(!queue.IsEmpty());
    UNIT_ASSERT(queue.Dequeue(result));
    UNIT_ASSERT(items.erase(result));

    UNIT_ASSERT(!queue.IsEmpty());
    UNIT_ASSERT(queue.Dequeue(result));
    UNIT_ASSERT(items.erase(result));

    UNIT_ASSERT(!queue.IsEmpty());
    UNIT_ASSERT(queue.Dequeue(result));
    UNIT_ASSERT(items.erase(result));

    UNIT_ASSERT(queue.IsEmpty());
    UNIT_ASSERT(!queue.Dequeue(result));
}
}
}

#include <library/cpp/iterator/mapped.h>
#include <library/cpp/iterator/functools.h>

#include <library/cpp/testing/gtest/gtest.h>

#include <util/generic/map.h>
#include <util/generic/vector.h>
#include <util/generic/xrange.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <forward_list>
#include <list>
#include <limits>
#include <memory>
#include <ranges>
#include <sstream>
#include <type_traits>
#include <utility>
#include <vector>

using namespace testing;

namespace {
    template <class T>
    concept CDecrementable = requires(T value) { --value; };

    template <class T>
    concept CPostDecrementable = requires(T& value) { value--; };

    template <class T>
    concept CIndexable = requires(T value) { value[0]; };

    template <class T>
    concept CArrow = requires(T value) { value.operator->(); };

    template <class T>
    concept CDereferenceable = requires(T& value) { *value; };

    struct TUnsizedCursor {
        using difference_type = std::ptrdiff_t;
        using value_type = int;
        using reference = int&;
        using pointer = int*;
        using iterator_category = std::forward_iterator_tag;

        int* Position = nullptr;
        int& operator*() const {
            return *Position;
        }
        TUnsizedCursor& operator++() {
            Position += 2;
            return *this;
        }
        TUnsizedCursor operator++(int) {
            auto previous = *this;
            ++*this;
            return previous;
        }
        TUnsizedCursor operator+(difference_type offset) const {
            return {Position + offset * 2};
        }
        difference_type operator-(const TUnsizedCursor& other) const {
            return Position - other.Position;
        }
        bool operator==(const TUnsizedCursor&) const = default;
    };

    struct TRefQualifiedCursor {
        using difference_type = std::ptrdiff_t;
        using value_type = int;
        using reference = int&;
        using pointer = int*;
        using iterator_category = std::random_access_iterator_tag;

        int* Position = nullptr;
        int& operator*() const& {
            return *Position;
        }
        int& operator*() && = delete;
        int& operator[](difference_type offset) const {
            return Position[offset];
        }
        TRefQualifiedCursor& operator++() {
            ++Position;
            return *this;
        }
        TRefQualifiedCursor operator++(int) {
            auto previous = *this;
            ++*this;
            return previous;
        }
        TRefQualifiedCursor& operator--() {
            --Position;
            return *this;
        }
        TRefQualifiedCursor operator--(int) {
            auto previous = *this;
            --*this;
            return previous;
        }
        TRefQualifiedCursor& operator+=(difference_type offset) {
            Position += offset;
            return *this;
        }
        TRefQualifiedCursor& operator-=(difference_type offset) {
            Position -= offset;
            return *this;
        }
        TRefQualifiedCursor operator+(difference_type offset) const {
            return {Position + offset};
        }
        friend TRefQualifiedCursor operator+(difference_type offset, const TRefQualifiedCursor& iterator) {
            return iterator + offset;
        }
        TRefQualifiedCursor operator-(difference_type offset) const {
            return {Position - offset};
        }
        difference_type operator-(const TRefQualifiedCursor& other) const {
            return Position - other.Position;
        }
        auto operator<=>(const TRefQualifiedCursor&) const = default;
    };

    struct TSelectFirst {
        const auto& operator()(const auto& pair) const {
            return pair.first;
        }
    };
} // namespace

namespace std {
    template <>
    inline constexpr bool disable_sized_sentinel_for<TUnsizedCursor, TUnsizedCursor> = true;
} // namespace std

TEST(TIterator, TMappedIteratorTest) {
    TVector<int> x = {1, 2, 3, 4, 5};
    auto it = MakeMappedIterator(x.begin(), [](int x) { return x + 7; });

    EXPECT_EQ(*it, 8);
    EXPECT_EQ(it[2], 10);

    TVector<std::pair<int, int>> pairs = {{1, 2}, {3, 4}, {5, 6}};
    auto firstIt = MakeMappedIterator(pairs.begin(), TSelectFirst{});
    EXPECT_EQ(*std::next(firstIt, 0), 1);
    EXPECT_EQ(*std::next(firstIt, 1), 3);
    EXPECT_EQ(*std::next(firstIt, 2), 5);
#if defined(_compiler_clang_) && defined(_linux_)
    static_assert(sizeof(pairs.begin()) == sizeof(firstIt), "empty mapper should not add size overhead"); // this check expected to hold, but not guaranteed to
#endif
}

TEST(TIterator, TMappedRangeTest) {
    TVector<int> x = {1, 2, 3, 4, 5};

    EXPECT_THAT(
        MakeMappedRange(
            x,
            [](int x) { return x + 3; }),
        ElementsAre(4, 5, 6, 7, 8));
}

// TODO: replace with dedicated IterateKeys / IterateValues methods
TEST(TIterator, TMutableMappedRangeTest) {
    TMap<int, int> points = {{1, 2}, {3, 4}};

    EXPECT_THAT(
        MakeMappedRange(
            points.begin(), points.end(),
            [](TMap<int, int>::value_type& kv) -> int& { return kv.second; }),
        ElementsAre(2, 4));
}

TEST(TIterator, TOwningMappedMethodTest) {
    auto range = MakeMappedRange(
        TVector<std::pair<int, int>>{std::make_pair(1, 2), std::make_pair(3, 4)},
        [](auto& point) -> int& {
            return point.first;
        });
    EXPECT_EQ(range[0], 1);
    range[0] += 1;
    EXPECT_EQ(range[0], 2);
    (*range.begin()) += 1;
    EXPECT_EQ(range[0], 3);
    for (int& y : range) {
        y += 7;
    }

    EXPECT_EQ(*range.begin(), 10);
    EXPECT_EQ(*(range.begin() + 1), 10);
}

TEST(TIterator, MappedIteratorSupportsRandomAccess) {
    struct TDereference {
        int& operator()(int* pointer) const {
            return *pointer;
        }
    };
    using TIterator = TMappedIterator<int**, TDereference>;
    static_assert(std::random_access_iterator<TIterator>);

    const TIterator empty;
    EXPECT_EQ(empty.base(), nullptr);
    EXPECT_EQ(empty - empty, 0);

    int first = 10;
    int second = 20;
    int* pointers[] = {&first, &second};
    TIterator iterator(pointers);
    EXPECT_EQ(iterator.base(), pointers);
    EXPECT_EQ(*iterator++, 10);
    EXPECT_EQ(*iterator--, 20);
    EXPECT_EQ(iterator[1], 20);
    EXPECT_EQ((iterator + 1) - iterator, 1);
    EXPECT_EQ(iterator - (iterator + 1), -1);
    EXPECT_EQ(*(1 + iterator), 20);
    EXPECT_EQ(std::ranges::subrange(iterator, iterator + 2).size(), 2);
}

TEST(TIterator, MappedRangesPreserveValueAndReferenceResults) {
    std::vector<int> values{1, 2};
    auto mapped = MakeMappedRange(values, [](int value) { return value * 2; });
    static_assert(std::ranges::random_access_range<decltype(mapped)>);
    static_assert(std::same_as<decltype(mapped[0]), int>);
    static_assert(std::same_as<decltype(std::as_const(mapped)[0]), int>);
    static_assert(std::same_as<std::iter_value_t<decltype(mapped.begin())>, int>);
    static_assert(std::same_as<typename decltype(mapped)::iterator::iterator_category, std::input_iterator_tag>);
    static_assert(!CArrow<decltype(mapped.begin())>);
    EXPECT_EQ(mapped[0], 2);
    EXPECT_EQ(std::as_const(mapped)[1], 4);
    EXPECT_EQ(std::ranges::min(mapped), 2);
    EXPECT_EQ(std::ranges::max(mapped), 4);
    EXPECT_TRUE(std::ranges::equal(mapped, std::array{2, 4}));

    auto composed = MakeMappedRange(mapped, [](int&& value) { return value + 1; });
    EXPECT_EQ(composed[1], 5);

    const auto references = MakeMappedRange(values, [](int& value) -> int& { return value; });
    static_assert(std::same_as<decltype(references[0]), int&>);
    references[0] = 7;
    EXPECT_EQ(values[0], 7);

    const auto constants = MakeMappedRange(std::as_const(values), [](const int& value) -> const int& { return value; });
    static_assert(std::same_as<std::iter_value_t<decltype(constants.begin())>, int>);
    static_assert(std::same_as<decltype(constants[0]), const int&>);
}

TEST(TIterator, MappedIteratorInvokesTheStoredCallableAsLvalue) {
    struct TMapper {
        int operator()(int value) & {
            return value + 1;
        }
        int operator()(int value) const& {
            return value + 2;
        }
        const int& operator()(int) && {
            static const int result = 100;
            return result;
        }
    };
    int value = 10;
    auto iterator = MakeMappedIterator(&value, TMapper{});
    static_assert(std::same_as<decltype(*iterator), int>);
    EXPECT_EQ(*iterator, 11);
    EXPECT_EQ(iterator[0], 11);
    EXPECT_EQ(*std::as_const(iterator), 12);
    EXPECT_EQ(std::as_const(iterator)[0], 12);

    struct TLvalueOnlyMapper {
        int operator()(int value) & {
            return value * 3;
        }
    };
    auto lvalueOnly = MakeMappedIterator(&value, TLvalueOnlyMapper{});
    EXPECT_EQ(*lvalueOnly, 30);
}

TEST(TIterator, MappedIteratorUsesTheActualConstSourceExpression) {
    struct TCursor {
        using difference_type = std::ptrdiff_t;

        int* Position;
        int& operator*() {
            return *Position;
        }
        const int& operator*() const {
            return *Position;
        }
        TCursor operator+(difference_type offset) const {
            return {Position + offset};
        }
    };
    int values[] = {5, 7};
    auto iterator = MakeMappedIterator(TCursor{values}, std::identity{});
    using TIterator = decltype(iterator);
    static_assert(std::same_as<decltype(*iterator), int&>);
    static_assert(std::same_as<decltype(*std::as_const(iterator)), const int&>);
    static_assert(std::same_as<TIterator::const_reference, const int&>);
    static_assert(std::same_as<decltype(std::as_const(iterator).operator->()), const int*>);
    EXPECT_EQ(*std::as_const(iterator), 5);
    EXPECT_EQ(std::as_const(iterator).operator->(), values);
    static_assert(std::same_as<decltype(std::as_const(iterator)[1]), int&>);
    std::as_const(iterator)[1] = 9;
    EXPECT_EQ(values[1], 9);

    auto mutableMapper = MakeMappedIterator(TCursor{values}, [](int& value) -> int& { return value; });
    static_assert(!CDereferenceable<const decltype(mutableMapper)>);
    static_assert(!CArrow<const decltype(mutableMapper)>);
    EXPECT_EQ(*mutableMapper, 5);
    EXPECT_EQ(std::as_const(mutableMapper)[1], 9);

    struct TMutableCursor: TCursor {
        int& operator*() {
            return TCursor::operator*();
        }
    };
    auto mutableSource = MakeMappedIterator(TMutableCursor{{values}}, std::identity{});
    static_assert(!CDereferenceable<const decltype(mutableSource)>);
    static_assert(!CArrow<const decltype(mutableSource)>);
    EXPECT_EQ(*mutableSource, 5);
}

TEST(TIterator, MappedProjectionsAndArrowUseTheActualObject) {
    struct TRecord {
        int Value;
        TRecord* operator&() {
            return nullptr;
        }
    };
    TRecord records[] = {{5}, {7}};
    const auto fields = MakeMappedRange(records, &TRecord::Value);
    fields[0] = 9;
    EXPECT_EQ(records[0].Value, 9);
    EXPECT_EQ(fields[1], 7);

    auto iterator = MakeMappedIterator(records, [](TRecord& record) -> TRecord& { return record; });
    EXPECT_EQ(iterator.operator->(), std::addressof(records[0]));
    EXPECT_EQ(std::as_const(iterator).operator->(), std::addressof(records[0]));
}

TEST(TIterator, MappedRangesPreserveSourceTraversalCapabilities) {
    std::list<int> list{1, 2};
    auto mappedList = MakeMappedRange(list, [](int value) { return value * 2; });
    static_assert(std::ranges::bidirectional_range<decltype(mappedList)>);
    static_assert(!std::ranges::random_access_range<decltype(mappedList)>);
    auto last = mappedList.end();
    static_assert(!CIndexable<decltype(mappedList.begin())>);
    EXPECT_EQ(*--last, 4);

    std::forward_list<int> forward{3, 4};
    auto mappedForward = MakeMappedRange(forward, [](int& value) -> int& { return value; });
    static_assert(std::ranges::forward_range<decltype(mappedForward)>);
    static_assert(!std::ranges::bidirectional_range<decltype(mappedForward)>);
    static_assert(!CDecrementable<decltype(mappedForward.begin())>);
    EXPECT_TRUE(std::ranges::equal(mappedForward, std::array{3, 4}));

    auto integers = std::views::iota(0, 3);
    auto mappedIntegers = MakeMappedRange(integers, [](int value) { return value + 1; });
    static_assert(std::ranges::random_access_range<decltype(mappedIntegers)>);
    EXPECT_EQ(mappedIntegers.size(), 3);
    EXPECT_EQ(mappedIntegers[2], 3);

    std::istringstream input("1 2 3");
    auto mappedInput = MakeMappedRange(std::istream_iterator<int>(input), std::istream_iterator<int>(), [](int value) { return value * 2; });
    static_assert(std::ranges::input_range<decltype(mappedInput)>);
    static_assert(!std::ranges::forward_range<decltype(mappedInput)>);
    static_assert(!CIndexable<decltype(mappedInput.begin())>);
    static_assert(!CDecrementable<decltype(mappedInput.begin())>);
    EXPECT_TRUE(std::ranges::equal(mappedInput, std::array{2, 4, 6}));
}

TEST(TIterator, MappedIteratorAdvancesSinglePassSource) {
    std::istringstream input("ab");
    auto iterator = MakeMappedIterator(std::istreambuf_iterator<char>(input), [](char value) { return value; });
    static_assert(std::input_iterator<decltype(iterator)>);
    static_assert(!std::forward_iterator<decltype(iterator)>);
    static_assert(std::same_as<decltype(iterator++), void>);
    EXPECT_EQ(*iterator, 'a');
    iterator++;
    EXPECT_EQ(*iterator, 'b');
    iterator++;
    EXPECT_EQ(iterator.base(), std::istreambuf_iterator<char>());
}

TEST(TIterator, MappedIteratorAdvancesWithMoveOnlyMapper) {
    struct TMoveOnlyMapper {
        std::unique_ptr<int> Offset;
        int operator()(int value) const {
            return value + *Offset;
        }
    };
    int values[] = {10, 20};
    auto iterator = MakeMappedIterator(values, TMoveOnlyMapper{std::make_unique<int>(1)});
    static_assert(std::input_iterator<decltype(iterator)>);
    static_assert(!std::is_copy_constructible_v<decltype(iterator)>);
    static_assert(!std::forward_iterator<decltype(iterator)>);
    static_assert(std::same_as<decltype(iterator++), void>);
    static_assert(!CPostDecrementable<decltype(iterator)>);
    EXPECT_EQ(*iterator, 11);
    iterator++;
    EXPECT_EQ(*iterator, 21);
    --iterator;
    EXPECT_EQ(*iterator, 11);
}

TEST(TIterator, MappedRangesRespectDisabledSizedSentinels) {
    int values[] = {1, 2, 3, 4, 5, 6};
    const auto source = std::ranges::subrange(TUnsizedCursor{values}, TUnsizedCursor{values + 6});
    static_assert(std::ranges::forward_range<decltype(source)>);
    static_assert(!std::ranges::sized_range<decltype(source)>);
    EXPECT_EQ(source.end() - source.begin(), 6);
    EXPECT_EQ(std::ranges::distance(source), 3);

    const auto mapped = MakeMappedRange(source, std::identity{});
    static_assert(!std::ranges::sized_range<decltype(mapped)>);
    static_assert(!CIndexable<decltype(mapped)>);
    EXPECT_EQ(std::ranges::distance(mapped), 3);
    EXPECT_EQ(std::ranges::distance(mapped.begin(), mapped.end()), 3);

    const auto pair = MakeMappedRange(source.begin(), source.end(), std::identity{});
    static_assert(!std::ranges::sized_range<decltype(pair)>);
    static_assert(!CIndexable<decltype(pair)>);
    EXPECT_EQ(std::ranges::distance(pair), 3);

    struct TMutableReference {
        int& operator()(int& value) {
            return value;
        }
    };
    const auto mutablePair = MakeMappedRange(source.begin(), source.end(), TMutableReference{});
    static_assert(!std::input_iterator<decltype(mutablePair.begin())>);
    static_assert(std::ranges::range<decltype(mutablePair)>);
    static_assert(!std::ranges::sized_range<decltype(mutablePair)>);
    static_assert(!CIndexable<decltype(mutablePair)>);
    EXPECT_EQ(std::ranges::distance(mutablePair), 3);
    int sum = 0;
    for (auto value : mutablePair) {
        sum += value;
    }
    EXPECT_EQ(sum, 9);
}

TEST(TIterator, MappedRangesIndexSourcesWithoutTemporaryDereference) {
    static_assert(std::random_access_iterator<TRefQualifiedCursor>);
    int values[] = {5, 6, 7};
    const auto source = std::ranges::subrange(TRefQualifiedCursor{values}, 3 + TRefQualifiedCursor{values});
    const auto mapped = MakeMappedRange(source, std::identity{});
    static_assert(CIndexable<decltype(mapped)>);
    static_assert(std::same_as<decltype(mapped[0]), int&>);
    EXPECT_EQ(mapped[0], 5);
    mapped[1] = 9;
    EXPECT_EQ(values[1], 9);
    const auto pair = MakeMappedRange(source.begin(), source.end(), std::identity{});
    EXPECT_EQ(pair[1], 9);
    EXPECT_EQ(pair[2], 7);
}

TEST(TIterator, MappedRangesAcceptNonDefaultConstructibleSourceIterators) {
    std::array values{1, 2, 3};
    auto filtered = MakeFilteringRange(values, [](int value) { return value > 1; });
    auto mapper = [](int value) { return value * 2; };
    const auto mapped = MakeMappedRange(filtered, mapper);
    static_assert(!std::default_initializable<decltype(mapped.begin())>);
    EXPECT_THAT(mapped, ElementsAre(4, 6));

    const auto pair = MakeMappedRange(filtered.begin(), filtered.end(), mapper);
    EXPECT_THAT(pair, ElementsAre(4, 6));

    auto numbers = xrange(3);
    const auto mappedNumbers = MakeMappedRange(numbers.begin(), numbers.end(), mapper);
    EXPECT_THAT(mappedNumbers, ElementsAre(0, 2, 4));
}

TEST(TIterator, MappedRangesAcceptLegacyVoidDifferenceType) {
    struct TLegacyInputIterator: std::istream_iterator<int> {
        using std::istream_iterator<int>::istream_iterator;
        using difference_type = void;
    };
    static_assert(std::is_void_v<std::iter_difference_t<TLegacyInputIterator>>);
    std::istringstream input("1 2 3");
    const auto mapped = MakeMappedRange(TLegacyInputIterator{input}, TLegacyInputIterator{}, [](int value) { return value * 2; });
    static_assert(std::same_as<std::iter_difference_t<decltype(mapped.begin())>, std::ptrdiff_t>);
    static_assert(!CIndexable<decltype(mapped.begin())>);
    EXPECT_THAT(mapped, ElementsAre(2, 4, 6));
}

TEST(TIterator, MappedRangesNormalizeUnsignedDifferences) {
    auto mapper = [](auto value) { return value; };
    auto mapped = MakeMappedRange(xrange(3u), mapper);
    auto first = std::ranges::begin(mapped);
    auto last = mapped.end();
    static_assert(std::same_as<std::iter_difference_t<decltype(first)>, std::ptrdiff_t>);
    static_assert(std::input_iterator<decltype(first)>);
    static_assert(noexcept(first - last));
    EXPECT_EQ(*first, 0u);
    EXPECT_EQ(last - first, 3);
    EXPECT_EQ(first - last, -3);
    EXPECT_EQ(first - (first + 1), -1);
    EXPECT_EQ(first - first, 0);

    auto wide = MakeMappedRange(xrange(std::uint64_t{3}), mapper);
    EXPECT_EQ(wide.end() - wide.begin(), 3);
    EXPECT_EQ(wide.begin() - wide.end(), -3);

    if constexpr (sizeof(std::ptrdiff_t) == sizeof(std::uint64_t)) {
        auto half = MakeMappedRange(xrange(std::uint64_t{1} << 63), mapper);
        EXPECT_EQ(half.begin() - half.end(), std::numeric_limits<std::ptrdiff_t>::min());
    }

    if constexpr (sizeof(std::ptrdiff_t) > sizeof(unsigned)) {
        const auto count = std::numeric_limits<unsigned>::max();
        auto large = MakeMappedRange(xrange(count), mapper);
        const auto distance = static_cast<std::ptrdiff_t>(count);
        EXPECT_EQ(large.end() - large.begin(), distance);
        EXPECT_EQ(large.begin() - large.end(), -distance);
    }
}

TEST(TIterator, MappedRangesBorrowMapperAndOwnMoveOnlyTemporaries) {
    struct TCounter {
        int Calls = 0;
        int operator()(int value) {
            return value + Calls++;
        }
    };
    TCounter counter;
    std::vector<int> values{10, 20};
    const auto borrowed = MakeMappedRange(values, counter);
    EXPECT_EQ(borrowed[0], 10);
    EXPECT_EQ(counter.Calls, 1);
    EXPECT_EQ(borrowed[1], 21);
    EXPECT_EQ(counter.Calls, 2);

    struct TMoveOnlyMapper {
        std::unique_ptr<int> Offset;
        int operator()(int value) {
            return value + (*Offset)++;
        }
    };
    const auto owned = MakeMappedRange(std::vector<int>{10, 20}, TMoveOnlyMapper{std::make_unique<int>(1)});
    EXPECT_EQ(owned[0], 11);
    EXPECT_EQ(owned[1], 22);

    auto filtered = NFuncTools::Filter([](int value) { return value > 10; }, values);
    auto mappedFiltered = MakeMappedRange(filtered, [](int value) { return value + 1; });
    EXPECT_THAT(mappedFiltered, ElementsAre(21));
}

TEST(TIterator, MappedIteratorSupportsConstantEvaluationAndPositionComparisons) {
    static_assert([] {
        int values[] = {1, 2};
        auto iterator = MakeMappedIterator(values, [](int value) noexcept { return value + 1; });
        static_assert(noexcept(*iterator));
        return *iterator == 2 && iterator[1] == 3 && (1 + iterator) - iterator == 1;
    }());

    struct TOffset {
        int Value;
        int operator()(int value) const {
            return value + Value;
        }
    };
    int values[] = {1, 2};
    auto first = MakeMappedIterator(values, TOffset{10});
    auto samePosition = MakeMappedIterator(values, TOffset{20});
    EXPECT_EQ(first, samePosition);
    EXPECT_TRUE(first <= samePosition);
    EXPECT_TRUE(first >= samePosition);
    EXPECT_TRUE(first < first + 1);
    EXPECT_TRUE(first + 1 > first);
    EXPECT_NE(*first, *samePosition);
}

TEST(TIterator, IteratorPairRangesOwnTheirMapperCopies) {
    struct TOffset {
        int Value = 0;
        int operator()(int value) const {
            return value + Value;
        }
    };
    int values[] = {1, 2};
    TOffset mapper{3};
    auto iterator = MakeMappedRange(values, values + 2, mapper).begin();
    auto found = std::ranges::find(MakeMappedRange(values, values + 2, mapper), 5);
    using TRange = decltype(MakeMappedRange(values, values + 2, mapper));
    static_assert(std::ranges::borrowed_range<TRange>);
    static_assert(std::same_as<decltype(found), std::ranges::iterator_t<TRange>>);
    static_assert(!std::ranges::borrowed_range<decltype(MakeMappedRange(values, mapper))>);
    mapper.Value = 100;
    EXPECT_EQ(*iterator, 4);
    EXPECT_EQ(iterator[1], 5);
    EXPECT_EQ(found.base(), values + 1);
    EXPECT_EQ(*found, 5);

    auto capturingMapper = [offset = 7](int value) { return value + offset; };
    auto legacyRange = MakeMappedRange(values, values + 2, capturingMapper);
    EXPECT_EQ(legacyRange.size(), 2);
    EXPECT_EQ(legacyRange[1], 9);

    struct TMutableReference {
        int& operator()(int& value) {
            return value;
        }
    };
    auto mutableRange = MakeMappedRange(values, values + 2, TMutableReference{});
    static_assert(!std::input_iterator<decltype(mutableRange.begin())>);
    mutableRange[0] = 12;
    EXPECT_EQ(values[0], 12);
}

TEST(TIterator, IteratorPairRangesPreserveIndexingWithoutRandomAccess) {
    struct TCursor {
        using difference_type = std::ptrdiff_t;
        using value_type = int;
        using reference = int&;
        using pointer = int*;
        using iterator_category = std::input_iterator_tag;

        int* Position = nullptr;
        int& operator*() const {
            return *Position;
        }
        TCursor& operator++() {
            ++Position;
            return *this;
        }
        TCursor operator++(int) {
            auto previous = *this;
            ++*this;
            return previous;
        }
        TCursor operator+(difference_type offset) const {
            return {Position + offset};
        }
        difference_type operator-(const TCursor& other) const {
            return Position - other.Position;
        }
        bool operator==(const TCursor&) const = default;
    };
    int values[] = {5, 6, 7};
    const auto range = MakeMappedRange(TCursor{values}, TCursor{values + 3}, std::identity{});
    static_assert(std::ranges::input_range<decltype(range)>);
    static_assert(std::ranges::sized_range<decltype(range)>);
    static_assert(!std::ranges::bidirectional_range<decltype(range)>);
    static_assert(CIndexable<decltype(range)>);
    static_assert(std::same_as<decltype(range[0]), int&>);
    EXPECT_EQ(range.size(), 3);
    EXPECT_EQ(range[0], 5);
    EXPECT_EQ(range[2], 7);
    range[1] = 42;
    EXPECT_EQ(values[1], 42);
}

TEST(TIterator, MappedRangesPreserveInequalityOnlySources) {
    struct TCursor {
        using difference_type = std::ptrdiff_t;
        using value_type = int;
        using reference = int&;
        using pointer = int*;
        using iterator_category = std::input_iterator_tag;

        int* Position = nullptr;
        int& operator*() const noexcept {
            return *Position;
        }
        TCursor& operator++() noexcept {
            ++Position;
            return *this;
        }
        bool operator!=(const TCursor& other) const noexcept {
            return Position != other.Position;
        }
        difference_type operator-(const TCursor& other) const noexcept {
            return Position - other.Position;
        }
    };
    struct TRange {
        int* First;
        int* Last;
        TCursor begin() const {
            return {First};
        }
        TCursor end() const {
            return {Last};
        }
    };
    int values[] = {1, 2, 3};
    const auto range = MakeMappedRange(TRange{values, values + 3}, std::identity{});
    auto first = range.begin();
    auto last = range.end();
    static_assert(!std::equality_comparable<decltype(first)>);
    static_assert(noexcept(first != last));
    static_assert(noexcept(last - first));
    EXPECT_TRUE(first != last);
    EXPECT_EQ(first - first, 0);
    EXPECT_FALSE(range.empty());
    EXPECT_EQ(range.size(), 3);
    int sum = 0;
    for (auto value : range) {
        sum += value;
    }
    EXPECT_EQ(sum, 6);
    const auto empty = MakeMappedRange(TRange{values, values}, std::identity{});
    EXPECT_TRUE(empty.empty());
}

TEST(TIterator, MappedIteratorAdaptsLegacyTraversalAndOrdering) {
    struct TComparison {
        bool Value;
        operator bool() const {
            return Value;
        }
    };
    struct TLegacyCursor {
        using difference_type = std::ptrdiff_t;
        using value_type = int;
        using reference = int&;
        using pointer = int*;
        using iterator_category = std::forward_iterator_tag;

        int* Position = nullptr;
        int& operator*() const {
            return *Position;
        }
        TLegacyCursor& operator++() {
            ++Position;
            return *this;
        }
        TComparison operator==(const TLegacyCursor& other) const noexcept {
            return {Position == other.Position};
        }
        bool operator!=(const TLegacyCursor& other) const {
            return Position != other.Position;
        }
        bool operator<(const TLegacyCursor& other) const {
            return Position < other.Position;
        }
    };
    int values[] = {1, 2};
    auto mapper = [](int& value) -> int& { return value; };
    auto first = MakeMappedIterator(TLegacyCursor{values}, mapper);
    auto second = MakeMappedIterator(TLegacyCursor{values + 1}, mapper);
    static_assert(std::forward_iterator<decltype(first)>);
    static_assert(!noexcept(first == second));
    static_assert(!CDecrementable<decltype(first)>);
    EXPECT_TRUE(first < second);
    EXPECT_TRUE(first <= second);
    EXPECT_TRUE(second > first);
    EXPECT_TRUE(second >= first);
    EXPECT_EQ(*first++, 1);
    EXPECT_EQ(first, second);
}

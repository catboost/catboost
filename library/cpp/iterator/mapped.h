#pragma once

#include <util/generic/iterator_range.h>
#include <util/generic/store_policy.h>
#include <util/system/compiler.h>
#include <util/system/yassert.h>

#include <compare>
#include <concepts>
#include <cstddef>
#include <functional>
#include <iterator>
#include <memory>
#include <ranges>
#include <type_traits>
#include <utility>

namespace NIteratorPrivate {
    template <class TIterator, class TCategory>
    concept CIteratorCategory = requires { typename std::iterator_traits<TIterator>::iterator_category; } &&
                                std::derived_from<typename std::iterator_traits<TIterator>::iterator_category, TCategory>;

    template <class TIterator>
    constexpr bool HasRandomAccess() {
        return std::random_access_iterator<TIterator> || CIteratorCategory<TIterator, std::random_access_iterator_tag>;
    }

    template <class TIterator>
    struct TSubrange: std::ranges::subrange<TIterator> {
        using iterator = TIterator;
        using const_iterator = TIterator;
        using value_type = typename std::iterator_traits<TIterator>::value_type;
        using reference = std::iter_reference_t<TIterator>;
        using const_reference = reference;
        using difference_type = std::iter_difference_t<TIterator>;
        using size_type = std::size_t;
        using std::ranges::subrange<TIterator>::subrange;

        constexpr decltype(auto) operator[](size_type offset) const
            requires(std::sized_sentinel_for<TIterator, TIterator> && requires(const TIterator& it, difference_type n) { *(it + n); })
        {
            Y_ASSERT(offset < this->size());
            return *(this->begin() + static_cast<difference_type>(offset));
        }
    };

    // A singular iterator needs a nullable mapper reference; reference_wrapper has no default constructor.
    template <class TMapper>
    struct TMapperReference {
        TMapper* Mapper = nullptr;

        template <class TValue>
        constexpr decltype(auto) operator()(TValue&& value) const
            noexcept(std::is_nothrow_invocable_v<TMapper&, TValue>)
            requires std::invocable<TMapper&, TValue>
        {
            return std::invoke(*Mapper, std::forward<TValue>(value));
        }
    };
} // namespace NIteratorPrivate

namespace std::ranges {
    template <class TIterator>
    inline constexpr bool enable_borrowed_range<NIteratorPrivate::TSubrange<TIterator>> = true;
} // namespace std::ranges

template <class TIterator, class TMapper>
class TMappedIterator {
private:
    using TSelf = TMappedIterator<TIterator, TMapper>;
    using TSrcReference = std::iter_reference_t<TIterator>;
    using TSourceDifference = std::iter_difference_t<TIterator>;

public:
    using difference_type = std::conditional_t<std::is_void_v<TSourceDifference> || std::unsigned_integral<TSourceDifference>, std::ptrdiff_t, TSourceDifference>;
    using reference = std::invoke_result_t<TMapper&, TSrcReference>;
    using const_reference = typename decltype([] {
        if constexpr (requires(const TMapper& mapper, const TIterator& it) { std::invoke(mapper, *it); }) {
            return std::type_identity<decltype(std::invoke(std::declval<const TMapper&>(), *std::declval<const TIterator&>()))>{};
        } else {
            return std::type_identity<reference>{};
        }
    }())::type;
    using value_type = std::remove_cvref_t<reference>;
    using pointer = std::add_pointer_t<std::remove_reference_t<reference>>;
    using iterator_concept = std::conditional_t<
        NIteratorPrivate::HasRandomAccess<TIterator>(), std::random_access_iterator_tag,
        std::conditional_t<std::bidirectional_iterator<TIterator> || NIteratorPrivate::CIteratorCategory<TIterator, std::bidirectional_iterator_tag>,
                           std::bidirectional_iterator_tag,
                           std::conditional_t<std::forward_iterator<TIterator> || NIteratorPrivate::CIteratorCategory<TIterator, std::forward_iterator_tag>,
                                              std::forward_iterator_tag, std::input_iterator_tag>>>;
    using iterator_category = std::conditional_t<std::is_lvalue_reference_v<reference>, iterator_concept, std::input_iterator_tag>;

    TMappedIterator()
        requires(std::default_initializable<TIterator> && std::default_initializable<TMapper>)
    = default;

    constexpr TMappedIterator(TIterator it, TMapper mapper = {}) noexcept(std::is_nothrow_move_constructible_v<TIterator> && std::is_nothrow_move_constructible_v<TMapper>)
        : Iter(std::move(it))
        , Mapper(std::move(mapper))
    {
    }

    constexpr TIterator base() const noexcept(std::is_nothrow_copy_constructible_v<TIterator>) {
        return Iter;
    }

    constexpr TSelf& operator++() noexcept(noexcept(++Iter)) {
        ++Iter;
        return *this;
    }

    constexpr void operator++(int) noexcept(noexcept(++Iter)) {
        ++Iter;
    }

    constexpr TSelf operator++(int)
        requires(std::derived_from<iterator_concept, std::forward_iterator_tag> && std::is_copy_constructible_v<TSelf>)
    {
        auto previous = *this;
        ++*this;
        return previous;
    }

    constexpr TSelf& operator--() noexcept(noexcept(--Iter))
        requires requires(TIterator it) { --it; }
    {
        --Iter;
        return *this;
    }

    constexpr TSelf operator--(int)
        requires(std::is_copy_constructible_v<TSelf> && requires(TIterator it) { --it; })
    {
        auto previous = *this;
        --*this;
        return previous;
    }

    constexpr reference operator*() noexcept(noexcept(std::invoke(Mapper, *Iter))) {
        return std::invoke(Mapper, *Iter);
    }

    constexpr decltype(auto) operator*() const noexcept(noexcept(std::invoke(Mapper, *Iter)))
        requires requires(const TMapper& mapper, const TIterator& it) { std::invoke(mapper, *it); }
    {
        return std::invoke(Mapper, *Iter);
    }

    constexpr auto operator->()
        requires std::is_lvalue_reference_v<reference>
    {
        return std::addressof(**this);
    }

    constexpr auto operator->() const
        requires requires(const TSelf& it) { std::addressof(*it); }
    {
        return std::addressof(**this);
    }

    constexpr decltype(auto) operator[](difference_type n) noexcept(noexcept(std::invoke(Mapper, *(Iter + n))))
        requires requires(TMapper& mapper, TIterator& it) { std::invoke(mapper, *(it + n)); }
    {
        return std::invoke(Mapper, *(Iter + n));
    }

    constexpr decltype(auto) operator[](difference_type n) const noexcept(noexcept(std::invoke(Mapper, *(Iter + n))))
        requires requires(const TMapper& mapper, const TIterator& it) { std::invoke(mapper, *(it + n)); }
    {
        return std::invoke(Mapper, *(Iter + n));
    }

    constexpr TSelf& operator+=(difference_type n) noexcept(noexcept(Iter += n))
        requires requires(TIterator it) { it += n; }
    {
        Iter += n;
        return *this;
    }

    constexpr TSelf& operator-=(difference_type n) noexcept(noexcept(Iter -= n))
        requires requires(TIterator it) { it -= n; }
    {
        Iter -= n;
        return *this;
    }

    constexpr TSelf operator+(difference_type n) const noexcept(noexcept(TSelf(Iter + n, Mapper)))
        requires requires(TIterator it) { it + n; }
    {
        return TSelf(Iter + n, Mapper);
    }

    constexpr TSelf operator-(difference_type n) const noexcept(noexcept(TSelf(Iter - n, Mapper)))
        requires requires(TIterator it) { it - n; }
    {
        return TSelf(Iter - n, Mapper);
    }

    friend constexpr TSelf operator+(difference_type n, const TSelf& iterator) noexcept(noexcept(iterator + n))
        requires requires(const TIterator& it) { it + n; }
    {
        return iterator + n;
    }

    constexpr difference_type operator-(const TSelf& other) const
        noexcept(noexcept(*this != other) && noexcept(Iter - other.Iter) &&
                 (!std::unsigned_integral<TSourceDifference> || !requires(const TIterator& it) { static_cast<bool>(it < it); } || requires(const TIterator& it) { { static_cast<bool>(it < it) } noexcept; }))
        requires requires(const TIterator& it) { it - it; }
    {
        if (!(*this != other)) {
            return 0;
        }
        if constexpr (std::unsigned_integral<TSourceDifference> &&
                      requires(const TIterator& it) { static_cast<bool>(it < it); }) {
            if (Iter < other.Iter) {
                return -static_cast<difference_type>((other.Iter - Iter) - 1) - 1;
            }
        }
        return static_cast<difference_type>(Iter - other.Iter);
    }

    // Only the source position participates in comparisons, not the mapper's state.
    constexpr bool operator==(const TSelf& other) const noexcept(noexcept(static_cast<bool>(Iter == other.Iter)))
        requires requires(const TIterator& it) { static_cast<bool>(it == it); }
    {
        return static_cast<bool>(Iter == other.Iter);
    }

    constexpr bool operator!=(const TSelf& other) const noexcept(noexcept(static_cast<bool>(Iter != other.Iter)))
        requires requires(const TIterator& it) { static_cast<bool>(it != it); }
    {
        return static_cast<bool>(Iter != other.Iter);
    }

    constexpr auto operator<=>(const TSelf& other) const
        noexcept(noexcept(std::compare_weak_order_fallback(Iter, other.Iter)))
        requires requires(const TIterator& it) { std::compare_weak_order_fallback(it, it); }
    {
        return std::compare_weak_order_fallback(Iter, other.Iter);
    }

private:
    TIterator Iter{};
    Y_NO_UNIQUE_ADDRESS TMapper Mapper{};
};

namespace std {
    template <class TIterator, class TMapper>
    inline constexpr bool disable_sized_sentinel_for<TMappedIterator<TIterator, TMapper>, TMappedIterator<TIterator, TMapper>> =
        disable_sized_sentinel_for<remove_cv_t<TIterator>, remove_cv_t<TIterator>>;
} // namespace std

// Owns rvalues and borrows lvalues. Iterators borrow the mapper; when it is owned,
// their lifetime is tied to this range.
// Const range access is shallow: it preserves access to mutable elements and a mutable mapper.
template <class TContainer, class TMapper>
class TMappedRange {
private:
    using TContainerStorage = TAutoEmbedOrPtrPolicy<TContainer>;
    using TMapperStorage = TAutoEmbedOrPtrPolicy<TMapper>;
    using TMapperReference = NIteratorPrivate::TMapperReference<std::remove_reference_t<TMapper>>;
    using TInternalIterator = decltype(std::begin(std::declval<TContainer&>()));

public:
    using iterator = TMappedIterator<TInternalIterator, TMapperReference>;
    using const_iterator = iterator;
    using value_type = typename iterator::value_type;
    using reference = typename iterator::reference;
    using const_reference = reference;
    using difference_type = std::iter_difference_t<iterator>;
    using size_type = std::size_t;

    TMappedRange(TContainer&& container, TMapper&& mapper)
        : Container(std::forward<TContainer>(container))
        , Mapper(std::forward<TMapper>(mapper))
    {
    }

    iterator begin() const {
        return {std::begin(*Container.Ptr()), {Mapper.Ptr()}};
    }

    iterator end() const {
        return {std::end(*Container.Ptr()), {Mapper.Ptr()}};
    }

    bool empty() const {
        return !(begin() != end());
    }

    size_type size() const
        requires(!std::disable_sized_sentinel_for<TInternalIterator, TInternalIterator> && requires(const TInternalIterator& it) { it - it; })
    {
        return end() - begin();
    }

    decltype(auto) operator[](size_type at) const
        requires requires(const iterator& it, const TMappedRange& range) { *(it + difference_type{}); range.size(); }
    {
        Y_ASSERT(at < size());
        return *(begin() + static_cast<difference_type>(at));
    }

private:
    mutable TContainerStorage Container;
    Y_NO_UNIQUE_ADDRESS mutable TMapperStorage Mapper;
};

template <class TContainer, class TMapper>
using TInputMappedRange = TMappedRange<TContainer, TMapper>;

template <class TContainer, class TMapper>
using TRandomAccessMappedRange = TMappedRange<TContainer, TMapper>;

template <class TIterator, class TMapper>
constexpr TMappedIterator<TIterator, TMapper> MakeMappedIterator(TIterator iter, TMapper mapper) {
    return {std::move(iter), std::move(mapper)};
}

// Each iterator owns a copy of mapper and does not depend on an enclosing view.
template <class TIterator, class TMapper>
auto MakeMappedRange(TIterator begin, TIterator end, TMapper mapper) {
    using TMapped = TMappedIterator<TIterator, TMapper>;
    if constexpr (std::input_or_output_iterator<TMapped> && std::sentinel_for<TMapped, TMapped>) {
        return NIteratorPrivate::TSubrange<TMapped>(MakeMappedIterator(begin, mapper), MakeMappedIterator(end, mapper));
    } else {
        // The legacy range also supports iterators that do not model standard input/sentinel concepts.
        return MakeIteratorRange(MakeMappedIterator(begin, mapper), MakeMappedIterator(end, mapper));
    }
}

template <class TContainer, class TMapper>
auto MakeMappedRange(TContainer&& container, TMapper&& mapper) {
    return TMappedRange<TContainer, TMapper>(std::forward<TContainer>(container), std::forward<TMapper>(mapper));
}

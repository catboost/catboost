#include <library/cpp/testing/gtest/gtest.h>

#include <library/cpp/yt/memory/type_erasure.h>

#include <array>
#include <memory>

namespace NYT {
namespace {

////////////////////////////////////////////////////////////////////////////////

struct TTestCpo1
    : public NMpl::TTagInvokeCpoBase<TTestCpo1>
{ };

inline constexpr TTestCpo1 TestCpo = {};

struct TCustomized
{
    int Value = 42;

    friend int TagInvoke(NMpl::TTagInvokeTag<TestCpo>, const TCustomized& this_)
    {
        return this_.Value + 1;
    }
};

struct TOtherCustomized
{
    friend int TagInvoke(NMpl::TTagInvokeTag<TestCpo>, const TOtherCustomized&)
    {
        return 0;
    }
};

////////////////////////////////////////////////////////////////////////////////

// 2 CPOs won't trigger static vtable.
static_assert(
    sizeof(
        TAnyRef<
            TOverload<
                TestCpo,
                void(TErasedThis&)>,
            TOverload<
                TestCpo,
                void(TErasedThis&&)>>)
    == 3 * sizeof(intptr_t));

// 3 CPOs trigger static vtable.
static_assert(
    sizeof(
        TAnyRef<
            TOverload<
                TestCpo,
                void(TErasedThis&)>,
            TOverload<
                TestCpo,
                void(TErasedThis&&)>,
            TOverload<
                TestCpo,
                void(TErasedThis, int)>>)
    == 2 * sizeof(intptr_t));

////////////////////////////////////////////////////////////////////////////////

TEST(TAnyRefTest, JustWorks)
{
    using TAnyRef = TAnyRef<TOverload<TestCpo, int(const TErasedThis&)>>;
    TCustomized concrete{.Value = 42};

    TAnyRef any{concrete};
    EXPECT_EQ(TestCpo(any), 43);

    auto copy = any;
    EXPECT_EQ(TestCpo(copy), 43);

    auto movedOut = std::move(any);
    EXPECT_EQ(TestCpo(movedOut), 43);
}

TEST(TAnyRefTest, EmptyRef)
{
    TCustomized concrete{.Value = 11};

    TAnyRef<> any{concrete};

    static_assert(!std::invocable<NMpl::TTagInvokeTag<TestCpo>, decltype(any)>);
    const auto& conc = any.AnyCast<TCustomized>();
    EXPECT_EQ(conc.Value, 11);
}

////////////////////////////////////////////////////////////////////////////////

struct TNoCopy
{
    TNoCopy() = default;

    TNoCopy(const TNoCopy&) = delete;

    TNoCopy(TNoCopy&&) noexcept
    { }

    TNoCopy& operator=(TNoCopy&&) noexcept
    {
        return *this;
    }

    int Val = 123;
};

static_assert(std::movable<TNoCopy>);

struct TCustomized2
{
    int Value = 1;
    static inline int DtorCount = 0;

    TCustomized2() = default;

    TCustomized2(const TCustomized2&)
    { }

    TCustomized2& operator=(const TCustomized2&)
    {
        return *this;
    }

    TCustomized2(TCustomized2&& other) noexcept
        : Value(other.Value)
    {
        other.Value = -1;
    }

    TCustomized2& operator=(TCustomized2&& other) noexcept
    {
        if (this == &other) {
            return *this;
        }

        Value = std::exchange(other.Value, -1);
        return *this;
    }

    ~TCustomized2()
    {
        ++DtorCount;
    }

    friend const TNoCopy& TagInvoke(NMpl::TTagInvokeTag<TestCpo>, TCustomized2&)
    {
        static TNoCopy noCp;
        noCp.Val = 11;
        return noCp;
    }

    friend int TagInvoke(NMpl::TTagInvokeTag<TestCpo>, TCustomized2&& this_)
    {
        auto v = std::move(this_);

        return 1212;
    }

    friend int TagInvoke(NMpl::TTagInvokeTag<TestCpo>, TCustomized2&, int)
    {
        return 42;
    }
};

static_assert(std::copyable<TCustomized2>);

////////////////////////////////////////////////////////////////////////////////

TEST(TAnyRefTest, CvRefCorrectness)
{
    using TAnyRef = TAnyRef<
        TOverload<TestCpo, const TNoCopy&(TErasedThis&)>,
        TOverload<TestCpo, int(TErasedThis&&)>>;

    TCustomized2 cust = {};

    cust.DtorCount = 0;
    EXPECT_EQ(cust.Value, 1);

    {
        TAnyRef ref{cust};

        EXPECT_EQ(TestCpo(ref).Val, 11);
    }

    EXPECT_EQ(cust.DtorCount, 0);
    EXPECT_EQ(cust.Value, 1);

    {
        TAnyRef ref(cust);

        EXPECT_EQ(TestCpo(std::move(ref)), 1212);
    }

    EXPECT_EQ(cust.DtorCount, 1);
    EXPECT_EQ(cust.Value, -1);

    cust.Value = 1;
    TAnyRef any{cust};
    {
        TAnyRef copy{any};
        TAnyRef movedOut{std::move(any)};
        EXPECT_EQ(TestCpo(copy).Val, 11);
        EXPECT_EQ(TestCpo(movedOut).Val, 11);
    }

    EXPECT_EQ(cust.DtorCount, 1);
    EXPECT_EQ(cust.Value, 1);
}

TEST(TAnyRefTest, StaticVTableForAnyRef)
{
    using TAnyRef = TAnyRef<
        TOverload<TestCpo, const TNoCopy&(TErasedThis&)>,
        TOverload<TestCpo, int(TErasedThis&&)>,
        TOverload<TestCpo, int(TErasedThis&, int)>
    >;

    TCustomized2 cst = {};
    cst.Value = 1111;
    cst.DtorCount = 0;

    TAnyRef any{cst};
    {
        TAnyRef copy{any};
        TAnyRef movedOut{std::move(any)};
        EXPECT_EQ(TestCpo(copy).Val, 11);
        EXPECT_EQ(TestCpo(movedOut).Val, 11);
    }
    EXPECT_EQ(cst.Value, 1111);
    EXPECT_EQ(cst.DtorCount, 0);
}

////////////////////////////////////////////////////////////////////////////////

struct TLargeOwningValue
{
    std::shared_ptr<int> Lifetime;
    std::array<i64, 4> Padding{};
    int Value = 42;
};

////////////////////////////////////////////////////////////////////////////////

TEST(TAnyObjectTest, JustWorks)
{
    TCustomized concrete{.Value = 42};

    TAnyObject<TOverload<TestCpo, int(const TErasedThis&)>> any{concrete};
    EXPECT_EQ(TestCpo(any), 43);

    auto copy = any;
    EXPECT_EQ(TestCpo(copy), 43);

    auto movedOut = std::move(any);
    EXPECT_EQ(TestCpo(movedOut), 43);
}

TEST(TAnyObjectTest, EmptyAny)
{
    TCustomized concrete{.Value = 11};

    TAnyObject<> any{concrete};

    static_assert(!std::invocable<NMpl::TTagInvokeTag<TestCpo>, decltype(any)>);
    const auto& conc = any.AnyCast<TCustomized>();
    EXPECT_EQ(conc.Value, 11);
}

TEST(TAnyObjectTest, Holds)
{
    using TAnyObject = TAnyObject<TOverload<TestCpo, int(const TErasedThis&)>>;

    TAnyObject any{TCustomized{.Value = 42}};
    EXPECT_TRUE(any.Holds<TCustomized>());
    EXPECT_FALSE(any.Holds<TOtherCustomized>());

    TAnyObject other{TOtherCustomized{}};
    EXPECT_TRUE(other.Holds<TOtherCustomized>());
    EXPECT_FALSE(other.Holds<TCustomized>());

    TAnyObject empty;
    EXPECT_FALSE(empty.Holds<TCustomized>());
}

TEST(TAnyObjectTest, CvRefCorrectness)
{
    using TAnyObject = TAnyObject<
        TOverload<TestCpo, const TNoCopy&(TErasedThis&)>,
        TOverload<TestCpo, int(TErasedThis&&)>>;

    TCustomized2 cust = {};

    cust.DtorCount = 0;
    EXPECT_EQ(cust.Value, 1);

    {
        TAnyObject any{cust};

        EXPECT_EQ(TestCpo(any).Val, 11);
    }

    // Any object itself.
    EXPECT_EQ(cust.DtorCount, 1);
    EXPECT_EQ(cust.Value, 1);

    {
        TAnyObject any(cust);

        EXPECT_EQ(TestCpo(std::move(any)), 1212);
    }

    // Second any object + moved out object.
    EXPECT_EQ(cust.DtorCount, 3);
    EXPECT_EQ(cust.Value, 1);

    TAnyObject any{cust};
    {
        TAnyObject copy{any};
        TAnyObject movedOut{std::move(any)};
        EXPECT_EQ(TestCpo(copy).Val, 11);
        EXPECT_EQ(TestCpo(movedOut).Val, 11);
    }

    // NB(arkady-e1ppa): Moved out any should be
    // actually empty thus moving out both moves object out
    // and destroys the moved out object.
    EXPECT_EQ(cust.DtorCount, 6);
    EXPECT_THROW(any.AnyCast<TCustomized2>(), NDetail::TBadAnyCast);
}

TEST(TAnyObjectTest, StaticVTableForAnyRef)
{
    using TAnyObject = TAnyObject<
        TOverload<TestCpo, const TNoCopy&(TErasedThis&)>,
        TOverload<TestCpo, int(TErasedThis&&)>,
        TOverload<TestCpo, int(TErasedThis&, int)>
    >;

    TCustomized2 cst = {};
    cst.Value = 1111;
    cst.DtorCount = 0;

    TAnyObject any{cst};
    {
        TAnyObject copy{any};
        TAnyObject movedOut{std::move(any)};
        EXPECT_EQ(TestCpo(copy).Val, 11);
        EXPECT_EQ(TestCpo(movedOut).Val, 11);
    }
    EXPECT_EQ(cst.Value, 1111);
    // NB(arkady-e1ppa): See comment in previous test.
    EXPECT_EQ(cst.DtorCount, 3);
    EXPECT_FALSE(any.IsValid());
}

////////////////////////////////////////////////////////////////////////////////

TEST(TAnyObjectTest, AnyMoveOnly)
{
    TAnyUnique<> any{std::in_place_type<TNoCopy>};
}

TEST(TAnyObjectTest, LargeMoveConstructionKeepsValueAlive)
{
    std::weak_ptr<int> lifetime;
    {
        TAnyObject<> source(TLargeOwningValue{.Lifetime = std::make_shared<int>(42)});
        lifetime = source.AnyCast<TLargeOwningValue>().Lifetime;

        auto target = std::move(source);

        EXPECT_FALSE(source.IsValid());
        ASSERT_FALSE(lifetime.expired());
        EXPECT_EQ(target.AnyCast<TLargeOwningValue>().Value, 42);
    }
    EXPECT_TRUE(lifetime.expired());
}

TEST(TAnyObjectTest, LargeMoveAssignmentReleasesOldValue)
{
    std::weak_ptr<int> lifetime;
    std::weak_ptr<int> oldLifetime;
    {
        TAnyObject<> source(TLargeOwningValue{.Lifetime = std::make_shared<int>(42)});
        TAnyObject<> target(TLargeOwningValue{.Lifetime = std::make_shared<int>(17), .Value = 17});
        lifetime = source.AnyCast<TLargeOwningValue>().Lifetime;
        oldLifetime = target.AnyCast<TLargeOwningValue>().Lifetime;

        target = std::move(source);

        EXPECT_FALSE(source.IsValid());
        EXPECT_TRUE(oldLifetime.expired());
        ASSERT_FALSE(lifetime.expired());
        EXPECT_EQ(target.AnyCast<TLargeOwningValue>().Value, 42);
    }
    EXPECT_TRUE(lifetime.expired());
}

TEST(TAnyObjectTest, LargeCopyKeepsIndependentValue)
{
    std::weak_ptr<int> lifetime;
    {
        TAnyObject<> source(TLargeOwningValue{.Lifetime = std::make_shared<int>(42)});
        lifetime = source.AnyCast<TLargeOwningValue>().Lifetime;

        auto copy = source;
        copy.AnyCast<TLargeOwningValue>().Value = 17;
        EXPECT_EQ(source.AnyCast<TLargeOwningValue>().Value, 42);
        EXPECT_EQ(copy.AnyCast<TLargeOwningValue>().Value, 17);

        source = TAnyObject<>();
        ASSERT_FALSE(lifetime.expired());
        EXPECT_EQ(copy.AnyCast<TLargeOwningValue>().Value, 17);
    }
    EXPECT_TRUE(lifetime.expired());
}

////////////////////////////////////////////////////////////////////////////////

} // namespace
} // namespace NYT

#include <library/cpp/testing/unittest/registar.h>
#include <catboost/private/libs/algo_helpers/error_functions.h>

static void CalcDersAtTarget(const TVector<double>& approx, double target, TVector<double>* der, THessianInfo* der2) {
    const TVector<double> alpha = {0.25, 0.5, 0.75};
    const double delta = 0.001;

    TMultiQuantileError derCalcer(alpha, delta, /*isExpApprox*/false);

    const float weight = 1.0f;

    derCalcer.CalcDersMulti(approx, target, weight, der, der2);

    UNIT_ASSERT_DOUBLES_EQUAL(der2->Data[0], 0.0, 1e-6);
    UNIT_ASSERT_DOUBLES_EQUAL(der2->Data[1], 0.0, 1e-6);
    UNIT_ASSERT_DOUBLES_EQUAL(der2->Data[2], 0.0, 1e-6);
}

Y_UNIT_TEST_SUITE(MultiQuantileDerivativesTest) {
    Y_UNIT_TEST(MultiQuantileDerivativesTest) {
        const TVector<double> approx = {0, 1, 2};
        TVector<double> der(approx.size());
        THessianInfo der2(approx.size(), EHessianType::Diagonal);

        CalcDersAtTarget(approx, 0, &der, &der2);

        UNIT_ASSERT_DOUBLES_EQUAL(der[0], +0.00, 1e-6);
        UNIT_ASSERT_DOUBLES_EQUAL(der[1], -0.50, 1e-6);
        UNIT_ASSERT_DOUBLES_EQUAL(der[2], -0.25, 1e-6);

        CalcDersAtTarget(approx, 0.5, &der, &der2);

        UNIT_ASSERT_DOUBLES_EQUAL(der[0], +0.25, 1e-6);
        UNIT_ASSERT_DOUBLES_EQUAL(der[1], -0.50, 1e-6);
        UNIT_ASSERT_DOUBLES_EQUAL(der[2], -0.25, 1e-6);

        CalcDersAtTarget(approx, 1.5, &der, &der2);

        UNIT_ASSERT_DOUBLES_EQUAL(der[0], +0.25, 1e-6);
        UNIT_ASSERT_DOUBLES_EQUAL(der[1], +0.50, 1e-6);
        UNIT_ASSERT_DOUBLES_EQUAL(der[2], -0.25, 1e-6);
    }
}

Y_UNIT_TEST_SUITE(RMSPEDerivativesTest) {
    Y_UNIT_TEST(SmallTargetsAreClippedLikeInMetric) {
        const TVector<double> approx = {1, 1, 1, 1, 1, 0, 0};
        const TVector<float> target = {0, 0.5, -0.5, 2, -2, 0.5, 1};
        TVector<TDers> ders(approx.size());

        TRMSPEError(/*isExpApprox*/false).CalcDersRange(
            /*start*/0,
            /*count*/approx.size(),
            /*calcThirdDer*/false,
            approx.data(),
            /*approxDeltas*/nullptr,
            target.data(),
            /*weights*/nullptr,
            ders.data());

        const TVector<double> expectedDer1 = {-1, -0.5, -1.5, 0.25, -0.75, 0.5, 1};
        const TVector<double> expectedDer2 = {-1, -1, -1, -0.25, -0.25, -1, -1};
        for (size_t i = 0; i < approx.size(); ++i) {
            UNIT_ASSERT_DOUBLES_EQUAL(ders[i].Der1, expectedDer1[i], 1e-6);
            UNIT_ASSERT_DOUBLES_EQUAL(ders[i].Der2, expectedDer2[i], 1e-6);
        }
    }
}

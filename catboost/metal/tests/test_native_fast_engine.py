"""Acceptance checks for the fast Metal training engine (catboost/metal/train_lib/fast_train.cpp).

Run with CATBOOST_NATIVE_METAL_TESTS=1 and the rebuilt extension on PYTHONPATH.
The fast engine is selected automatically for eligible configurations; models it
trains carry metal_engine=fast in their metadata. CPU training is used here only
as the numerical reference.
"""

import json
import os
import tempfile
import platform

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier, CatBoostRegressor, Pool


pytestmark = pytest.mark.skipif(
    not any(os.environ.get(name) == "1" for name in ("CATBOOST_NATIVE_METAL_TESTS", "CATBOOST_METAL_NATIVE_TESTS"))
    or platform.system() != "Darwin" or platform.machine() != "arm64",
    reason="Requires the rebuilt native Metal CatBoost extension",
)


ROWS, TRAIN = 12000, 9000


def _numeric():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(ROWS, 6)).astype(np.float32)
    y = x[:, 0] * 2 + np.sin(x[:, 1] * 2) + (x[:, 2] > 0) * x[:, 3] + rng.standard_t(3, size=ROWS) * .4
    return x, y


def _categorical():
    rng = np.random.default_rng(1)
    numeric = rng.normal(size=(ROWS, 3)).astype(np.float32)
    cats = np.stack([rng.integers(0, card, size=ROWS) for card in (2, 4, 30, 700, 5000)], axis=1)
    effect = [rng.normal(size=card) for card in (2, 4, 30, 700, 5000)]
    y = numeric[:, 0] + sum(effect[i][cats[:, i]] for i in range(5)) * .7
    y = y + effect[2][cats[:, 2]] * (cats[:, 1] == 1) + rng.normal(size=ROWS) * .3
    import pandas as pd
    frame = pd.DataFrame(numeric, columns=["n0", "n1", "n2"])
    for i in range(5):
        frame[f"c{i}"] = cats[:, i].astype(str)
    return frame, y, [f"c{i}" for i in range(5)]


def _params(task, **extra):
    result = dict(task_type=task, iterations=60, depth=6, learning_rate=.15, random_seed=1,
                  border_count=128, bootstrap_type="No", random_strength=0, score_function="L2",
                  verbose=False, allow_writing_files=False)
    if task == "CPU":
        result["thread_count"] = 4
    result.update(extra)
    return result


def _fit(cls, task, x, y, cat_features=None, weight=None, baseline=None, **extra):
    train = Pool(x[:TRAIN], y[:TRAIN], cat_features=cat_features,
                 weight=None if weight is None else weight[:TRAIN],
                 baseline=None if baseline is None else baseline[:TRAIN])
    test = Pool(x[TRAIN:], y[TRAIN:], cat_features=cat_features,
                weight=None if weight is None else weight[TRAIN:],
                baseline=None if baseline is None else baseline[TRAIN:])
    model = cls(**_params(task, **extra))
    model.fit(train, eval_set=test, use_best_model=False)
    return model, test


def _final(model):
    curves = model.get_evals_result()["validation"]
    return next(iter(curves.values()))[-1]


def _is_fast(model):
    return model.get_metadata().get("metal_engine") == "fast"


def _check_applied(model, test):
    """The evaluation cursor kept during training equals applying the exported model."""
    raw = np.asarray(model.get_test_eval()).ravel()
    # Prediction on a pool with a baseline already includes it.
    applied = model.predict(test, prediction_type="RawFormulaVal")
    np.testing.assert_allclose(raw, applied, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("extra,target", [
    ({}, "y"),
    ({"depth": 1}, "y"),
    ({"depth": 10}, "y"),
    ({"border_count": 254}, "y"),
    ({"l2_leaf_reg": 10}, "y"),
    ({"leaf_estimation_method": "Gradient"}, "y"),
    ({"leaf_estimation_iterations": 3, "leaf_estimation_backtracking": "No"}, "y"),
    ({"loss_function": "MAE"}, "y"),
    ({"loss_function": "Quantile:alpha=0.8"}, "y"),
    ({"loss_function": "LogCosh"}, "y"),
    ({"loss_function": "Huber:delta=0.5", "leaf_estimation_iterations": 1}, "y"),
    ({"loss_function": "Expectile:alpha=0.3"}, "y"),
    ({"loss_function": "MAPE"}, "positive"),
    ({"loss_function": "Poisson"}, "count"),
    ({"loss_function": "Tweedie:variance_power=1.5"}, "positive"),
])
def test_deterministic_numeric_training_matches_cpu(extra, target):
    x, y = _numeric()
    if target == "positive":
        y = np.exp(y / 3)
    elif target == "count":
        y = np.round(np.exp(y / 3) * 3)
    metal, test = _fit(CatBoostRegressor, "GPU", x, y, **extra)
    cpu, _ = _fit(CatBoostRegressor, "CPU", x, y, **extra)
    assert _is_fast(metal)
    assert _final(metal) == pytest.approx(_final(cpu), rel=2e-3, abs=1e-5)
    _check_applied(metal, test)


@pytest.mark.parametrize("loss", ["Logloss", "CrossEntropy"])
def test_binary_classification_matches_cpu(loss):
    x, y = _numeric()
    label = (y > np.median(y)).astype(np.float32)
    extra = dict(loss_function=loss, leaf_estimation_iterations=1)
    metal, test = _fit(CatBoostClassifier, "GPU", x, label, **extra)
    cpu, _ = _fit(CatBoostClassifier, "CPU", x, label, **extra)
    assert _is_fast(metal)
    assert _final(metal) == pytest.approx(_final(cpu), rel=2e-3)
    np.testing.assert_allclose(metal.predict_proba(test)[:, 1], cpu.predict_proba(test)[:, 1], atol=5e-3)


def test_weights_and_baseline_match_cpu():
    x, y = _numeric()
    weight = np.random.default_rng(2).uniform(.2, 3, size=ROWS).astype(np.float32)
    baseline = x[:, 0].astype(np.float64) * 1.5
    for kwargs in (dict(weight=weight), dict(baseline=baseline), dict(weight=weight, baseline=baseline)):
        metal, test = _fit(CatBoostRegressor, "GPU", x, y, **kwargs)
        cpu, _ = _fit(CatBoostRegressor, "CPU", x, y, **kwargs)
        assert _is_fast(metal)
        assert _final(metal) == pytest.approx(_final(cpu), rel=2e-3)
        _check_applied(metal, test)


@pytest.mark.parametrize("extra", [
    {"bootstrap_type": "Bayesian"},
    {"bootstrap_type": "Bayesian", "bagging_temperature": .3},
    {"bootstrap_type": "Bernoulli", "subsample": .6},
    {"bootstrap_type": "Poisson", "subsample": .6},
    {"bootstrap_type": "MVS", "subsample": .5},
    {"random_strength": 5, "score_function": "Cosine"},
    {"score_function": "Cosine"},
])
def test_randomized_training_stays_close_to_cpu(extra):
    x, y = _numeric()
    cpu_extra = dict(extra)
    if cpu_extra.get("bootstrap_type") == "Poisson":
        cpu_extra["bootstrap_type"] = "Bernoulli"   # Poisson sampling exists only on GPU
    metal, test = _fit(CatBoostRegressor, "GPU", x, y, **extra)
    cpu, _ = _fit(CatBoostRegressor, "CPU", x, y, **cpu_extra)
    assert _is_fast(metal)
    assert _final(metal) <= _final(cpu) * 1.03
    _check_applied(metal, test)


@pytest.mark.parametrize("extra", [
    {"max_ctr_complexity": 1},
    {"max_ctr_complexity": 2},
    {"max_ctr_complexity": 4, "depth": 8},
    {"one_hot_max_size": 2},
    {"one_hot_max_size": 32},
    {"has_time": True},
    {"ctr_target_border_count": 4},
    {"simple_ctr": ["Buckets", "FeatureFreq"], "combinations_ctr": ["FeatureFreq", "Borders"],
     "ctr_target_border_count": 3},
    {"counter_calc_method": "Full"},
    {"bootstrap_type": "Bayesian", "random_strength": 1, "score_function": "Cosine"},
])
def test_categorical_training(extra, tmp_path):
    x, y, cats = _categorical()
    metal, test = _fit(CatBoostRegressor, "GPU", x, y, cat_features=cats, **extra)
    assert _is_fast(metal)
    # CPU has no FeatureFreq CTRs and no global target border count.
    cpu_extra = {key: value for key, value in extra.items()
                 if key not in ("simple_ctr", "combinations_ctr", "ctr_target_border_count")}
    cpu, _ = _fit(CatBoostRegressor, "CPU", x, y, cat_features=cats, **cpu_extra)
    # Permutations and CTR quantization differ between engines, so the quality is
    # compared statistically instead of numerically.
    assert _final(metal) <= _final(cpu) * 1.06
    if extra.get("counter_calc_method") != "Full":
        # As with CUDA, Full frequency statistics see the evaluation rows during
        # training while the exported tables hold learn rows only.
        _check_applied(metal, test)
    expected = metal.predict(test)
    for model_format in ("cbm", "json"):
        path = tmp_path / f"fast.{model_format}"
        metal.save_model(str(path), format=model_format)
        restored = CatBoostRegressor().load_model(str(path), format=model_format)
        np.testing.assert_allclose(restored.predict(test), expected, atol=1e-5, rtol=1e-5)


def test_ctr_borders_follow_the_value_range(tmp_path):
    """Like CUDA, CTR borders divide the range of the CTR values, not 0..1, and a
    simple CTR keeps one grid for the whole model."""
    import json
    x, y, cats = _categorical()
    metal, _ = _fit(CatBoostRegressor, "GPU", x, y, cat_features=cats, max_ctr_complexity=2, iterations=80)
    assert _is_fast(metal)
    path = tmp_path / "model.json"
    metal.save_model(str(path), format="json")
    ctrs = [ctr for ctr in json.load(open(path))["features_info"]["ctrs"] if ctr["ctr_type"] == "Borders"]
    assert ctrs
    borders = np.concatenate([ctr["borders"] for ctr in ctrs])
    assert np.all((borders > 0) & (borders < 1))
    # A fixed grid would put every border on a multiple of 1/16.
    assert np.mean(np.abs(borders * 16 - np.round(borders * 16)) > 1e-3) > 0.5
    for ctr in ctrs:
        if len(ctr["elements"]) == 1 and len(ctr["borders"]) > 2:
            values = np.sort(np.asarray(ctr["borders"], dtype=np.float64))
            steps = np.diff(values)
            # All borders of a simple CTR sit on one uniform grid of 16 divisions.
            assert any(np.allclose(steps * k / steps.min(), np.round(steps * k / steps.min()), atol=0.02)
                       for k in range(1, 16)), ctr["borders"]


def test_categorical_classification_and_staged_prediction():
    x, y, cats = _categorical()
    label = (y > np.median(y)).astype(int)
    metal, test = _fit(CatBoostClassifier, "GPU", x, label, cat_features=cats, eval_metric="AUC",
                       custom_metric=["Logloss", "Accuracy"])
    cpu, _ = _fit(CatBoostClassifier, "CPU", x, label, cat_features=cats, eval_metric="AUC")
    assert _is_fast(metal)
    curves = metal.get_evals_result()["validation"]
    assert {"AUC", "Logloss", "Accuracy"} <= set(curves)
    assert curves["AUC"][-1] >= cpu.get_evals_result()["validation"]["AUC"][-1] - .01
    staged = list(metal.staged_predict(test, prediction_type="RawFormulaVal", eval_period=20))
    np.testing.assert_allclose(staged[-1], metal.predict(test, prediction_type="RawFormulaVal"), atol=1e-6)
    assert metal.get_feature_importance(type="PredictionValuesChange").shape == (x.shape[1],)


def test_early_stopping_and_best_model():
    x, y, cats = _categorical()
    train = Pool(x[:TRAIN], y[:TRAIN], cat_features=cats)
    test = Pool(x[TRAIN:], y[TRAIN:], cat_features=cats)
    model = CatBoostRegressor(**_params("GPU", iterations=400, learning_rate=.5, early_stopping_rounds=10))
    model.fit(train, eval_set=test)
    assert _is_fast(model)
    curve = model.get_evals_result()["validation"]["RMSE"]
    assert len(curve) < 400
    assert model.get_best_iteration() == int(np.argmin(curve))
    assert model.tree_count_ == model.get_best_iteration() + 1
    prediction = model.predict(test)
    assert np.sqrt(np.mean((prediction - y[TRAIN:]) ** 2)) == pytest.approx(min(curve), rel=1e-4)


def test_training_without_eval_set_and_reproducibility():
    x, y, cats = _categorical()
    train = Pool(x[:TRAIN], y[:TRAIN], cat_features=cats)
    options = _params("GPU", bootstrap_type="Bayesian", random_strength=1, score_function="Cosine")
    first = CatBoostRegressor(**options).fit(train)
    second = CatBoostRegressor(**options).fit(train)
    assert _is_fast(first)
    np.testing.assert_array_equal(first.predict(train), second.predict(train))
    other = CatBoostRegressor(**{**options, "random_seed": 7}).fit(train)
    assert np.abs(other.predict(train) - first.predict(train)).max() > 0


@pytest.mark.parametrize("depth", [9, 13])
def test_leaf_tiled_deep_levels_are_identical(depth, monkeypatch):
    """Levels with more leaves than histogram slots run in tiles without changing results."""
    x, y, cats = _categorical()
    options = dict(cat_features=cats, depth=depth, iterations=8)
    reference, test = _fit(CatBoostRegressor, "GPU", x, y, **options)
    monkeypatch.setenv("CATBOOST_METAL_FAST_MAX_SLOTS", "8")
    tiled, _ = _fit(CatBoostRegressor, "GPU", x, y, **options)
    assert _is_fast(reference) and _is_fast(tiled)
    np.testing.assert_allclose(tiled.predict(test), reference.predict(test), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("extra", [
    {"grow_policy": "Lossguide", "max_leaves": 20000},
    {"grow_policy": "Depthwise"},
    {"boosting_type": "Ordered"},
    {"score_function": "NewtonL2"},
])
def test_ineligible_options_fall_back_to_the_general_engine(extra):
    x, y = _numeric()
    model, test = _fit(CatBoostRegressor, "GPU", x, y, iterations=10, **{"score_function": "Cosine", **extra})
    assert not _is_fast(model)
    assert model.get_metadata()["metal_backend"] == "METAL"
    assert np.isfinite(model.predict(test)).all()


def test_engine_can_be_forced_to_legacy(monkeypatch):
    x, y = _numeric()
    monkeypatch.setenv("CATBOOST_METAL_ENGINE", "legacy")
    model, _ = _fit(CatBoostRegressor, "GPU", x, y, iterations=10)
    assert not _is_fast(model)


def _text_problem():
    rng = np.random.default_rng(3)
    rows = 6000
    vocabulary = np.array([f"w{i}" for i in range(400)])
    weight = rng.normal(size=400) * (rng.random(400) < .3)
    lengths = rng.integers(4, 14, size=rows)
    ids = rng.integers(0, 400, size=int(lengths.sum()))
    ends = np.cumsum(lengths)
    starts = ends - lengths
    score = np.add.reduceat(weight[ids], starts)
    words = vocabulary[ids]
    import pandas as pd
    frame = pd.DataFrame(rng.normal(size=(rows, 3)).astype(np.float32), columns=["n0", "n1", "n2"])
    category = rng.integers(0, 12, size=rows)
    frame["c0"] = [f"v{value}" for value in category]
    frame["t0"] = [" ".join(words[a:b]) for a, b in zip(starts, ends)]
    logit = score + frame["n0"].to_numpy() + rng.normal(size=12)[category] * .5 + rng.normal(size=rows) * .5
    return frame, (logit > np.median(logit)).astype(int)


@pytest.mark.parametrize("extra", [
    {},
    {"feature_calcers": ["NaiveBayes", "BM25"]},
    {"feature_calcers": ["BoW"]},
    {"bootstrap_type": "Bayesian", "random_strength": 1, "score_function": "Cosine", "max_ctr_complexity": 2},
])
def test_text_features_with_numeric_and_categorical(extra, tmp_path):
    x, y = _text_problem()
    split = 4500
    pools = [Pool(x[a:b], y[a:b], cat_features=["c0"], text_features=["t0"]) for a, b in ((0, split), (split, len(y)))]
    models = {}
    for task in ("GPU", "CPU"):
        models[task] = CatBoostClassifier(**_params(task, **extra)).fit(pools[0], eval_set=pools[1], use_best_model=False)
    metal, cpu = models["GPU"], models["CPU"]
    assert _is_fast(metal)
    assert _final(metal) <= _final(cpu) * 1.08
    # The text column must matter: a model without it is clearly worse.
    blind = CatBoostClassifier(**_params("GPU", **{k: v for k, v in extra.items() if k != "feature_calcers"})).fit(
        Pool(x[:split].drop(columns=["t0"]), y[:split], cat_features=["c0"]),
        eval_set=Pool(x[split:].drop(columns=["t0"]), y[split:], cat_features=["c0"]), use_best_model=False)
    assert _final(metal) < _final(blind) * .97
    raw = np.asarray(metal.get_test_eval()).ravel()
    applied = metal.predict(pools[1], prediction_type="RawFormulaVal")
    np.testing.assert_allclose(raw, applied, atol=2e-4, rtol=2e-4)
    path = tmp_path / "text.cbm"
    metal.save_model(str(path))
    restored = CatBoostClassifier().load_model(str(path))
    np.testing.assert_allclose(restored.predict(pools[1], prediction_type="RawFormulaVal"), applied, atol=1e-6)


def test_embedding_features():
    rng = np.random.default_rng(4)
    rows, split = 4000, 3000
    label = rng.integers(0, 2, size=rows)
    centers = rng.normal(size=(2, 8))
    embedding = centers[label] * .6 + rng.normal(size=(rows, 8))
    import pandas as pd
    frame = pd.DataFrame({"n0": rng.normal(size=rows).astype(np.float32)})
    frame["e0"] = [row.astype(np.float32) for row in embedding]
    pools = [Pool(frame[a:b], label[a:b], embedding_features=["e0"]) for a, b in ((0, split), (split, rows))]
    metal = CatBoostClassifier(**_params("GPU")).fit(pools[0], eval_set=pools[1], use_best_model=False)
    cpu = CatBoostClassifier(**_params("CPU")).fit(pools[0], eval_set=pools[1], use_best_model=False)
    assert _is_fast(metal)
    assert _final(metal) <= _final(cpu) * 1.08
    assert _final(metal) < .62
    raw = np.asarray(metal.get_test_eval()).ravel()
    np.testing.assert_allclose(raw, metal.predict(pools[1], prediction_type="RawFormulaVal"), atol=2e-4, rtol=2e-4)


def test_dominant_weight_does_not_erase_the_other_rows():
    """Weights (and gradients) reach the GPU as integers scaled to the largest value;
    rows far below it must still count in the split search."""
    x, y = _numeric()
    weight = np.ones(ROWS, dtype=np.float32)
    weight[7] = 5e5
    metal, test = _fit(CatBoostRegressor, "GPU", x, y, weight=weight)
    cpu, _ = _fit(CatBoostRegressor, "CPU", x, y, weight=weight)
    # A weight range beyond the fast engine's integers trains on the general engine.
    assert not _is_fast(metal)
    assert _final(metal) <= _final(cpu) * 1.1
    _check_applied(metal, test)


def test_simple_ctrs_that_differ_only_in_denominator_or_border_count():
    x, y, cats = _categorical()
    simple = ["Borders:Prior=0.5/1:CtrBorderCount=15", "Borders:Prior=0.5/8:CtrBorderCount=40",
              "Borders:Prior=0.5/1:CtrBorderCount=40"]
    metal, test = _fit(CatBoostRegressor, "GPU", x, y, cat_features=cats, simple_ctr=simple,
                       max_ctr_complexity=1, model_size_reg=0)
    cpu, _ = _fit(CatBoostRegressor, "CPU", x, y, cat_features=cats, max_ctr_complexity=1)
    assert _is_fast(metal)
    assert _final(metal) <= _final(cpu) * 1.15
    _check_applied(metal, test)


def test_combination_of_two_very_high_cardinality_features():
    """The product of the two cardinalities exceeds 32 bits."""
    import pandas as pd
    rng = np.random.default_rng(9)
    rows, split = 150000, 140000
    a = (rng.zipf(1.15, size=rows) - 1) % 70000
    b = (rng.zipf(1.15, size=rows) - 1) % 70000
    y = rng.normal(size=(60, 60))[np.minimum(a, 59), np.minimum(b, 59)] + rng.normal(size=rows) * .1
    frame = pd.DataFrame({"a": a.astype(str), "b": b.astype(str)})
    pools = [Pool(frame[lo:hi], y[lo:hi], cat_features=["a", "b"]) for lo, hi in ((0, split), (split, rows))]
    params = _params("GPU", max_ctr_complexity=2, iterations=40, model_size_reg=0)
    metal = CatBoostRegressor(**params).fit(pools[0], eval_set=pools[1], use_best_model=False)
    assert _is_fast(metal)
    assert int(metal.get_metadata().get("metal_tree_ctr_features", "0")) > 0
    assert _final(metal) < np.std(y) * .8
    _check_applied(metal, pools[1])


def test_blocks_split_across_buffers_train_identically(monkeypatch):
    x, y, cats = _categorical()
    rng = np.random.default_rng(3)
    for i in range(20):
        x[f"m{i}"] = rng.normal(size=ROWS).astype(np.float32)
    whole, test = _fit(CatBoostRegressor, "GPU", x, y, cat_features=cats, one_hot_max_size=4)
    monkeypatch.setenv("CATBOOST_METAL_FAST_MAX_BLOCK_BYTES", str(ROWS * 4 * 2))
    split, _ = _fit(CatBoostRegressor, "GPU", x, y, cat_features=cats, one_hot_max_size=4)
    assert _is_fast(whole) and _is_fast(split)
    np.testing.assert_allclose(split.predict(test), whole.predict(test), rtol=1e-6, atol=1e-6)


def test_meta_l2_uses_the_general_engine():
    from catboost import CatBoost
    x, y = _numeric()
    model = CatBoost(_params("GPU", loss_function="RMSE", meta_l2_exponent=0.5, meta_l2_frequency=1.0))
    model.fit(Pool(x[:TRAIN], y[:TRAIN]))
    assert not _is_fast(model)
    assert _is_fast(CatBoost(_params("GPU", loss_function="RMSE")).fit(Pool(x[:TRAIN], y[:TRAIN])))


# --- trees grown leaf by leaf (grow_policy=Lossguide) -------------------------------------

LOSSGUIDE = dict(grow_policy="Lossguide", max_leaves=24, depth=8, min_data_in_leaf=20)


@pytest.mark.parametrize("extra", [
    {},
    {"max_leaves": 2},
    {"max_leaves": 200, "depth": 12, "min_data_in_leaf": 1},
    {"depth": 3, "max_leaves": 64},
    {"min_data_in_leaf": 500},
    {"l2_leaf_reg": 10},
    {"score_function": "NewtonL2"},
    {"loss_function": "MAE", "score_function": "NewtonL2"},
    {"loss_function": "Quantile:alpha=0.8"},
    {"loss_function": "Huber:delta=0.5", "leaf_estimation_iterations": 1},
    {"leaf_estimation_method": "Gradient"},
])
def test_lossguide_numeric_matches_cpu(extra):
    x, y = _numeric()
    options = {**LOSSGUIDE, **extra}
    metal, test = _fit(CatBoostRegressor, "GPU", x, y, **options)
    # The CPU trainer has no Newton scores; for these losses they equal the plain ones.
    cpu, _ = _fit(CatBoostRegressor, "CPU", x, y, **dict(options, score_function="L2"))
    assert _is_fast(metal)
    assert _final(metal) == pytest.approx(_final(cpu), rel=2e-2)
    _check_applied(metal, test)
    assert metal.get_all_params()["grow_policy"] == "Lossguide"


def test_lossguide_tree_shape_respects_its_limits(tmp_path):
    x, y = _numeric()
    model, test = _fit(CatBoostRegressor, "GPU", x, y, iterations=5, grow_policy="Lossguide",
                       max_leaves=17, depth=4, min_data_in_leaf=50)
    assert _is_fast(model)
    path = tmp_path / "model.json"
    model.save_model(str(path), format="json")
    import json
    trees = json.load(open(path))["trees"]
    assert len(trees) == 5

    def walk(node, depth):
        if "value" in node:
            return 1, depth, [node["weight"]]
        left, right = walk(node["left"], depth + 1), walk(node["right"], depth + 1)
        return left[0] + right[0], max(left[1], right[1]), left[2] + right[2]

    for tree in trees:
        leaves, depth, weights = walk(tree, 0)
        assert 2 <= leaves <= 17 and depth <= 4
        assert sum(weights) == pytest.approx(TRAIN)
    # A reloaded model predicts the same.
    reloaded = CatBoostRegressor().load_model(str(path), format="json")
    np.testing.assert_allclose(reloaded.predict(test), model.predict(test), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("cls,loss,score", [
    (CatBoostClassifier, "Logloss", "NewtonL2"),
    (CatBoostClassifier, "Logloss", "NewtonCosine"),
    (CatBoostClassifier, "Logloss", "Cosine"),
    (CatBoostRegressor, "Poisson", "NewtonL2"),
])
def test_lossguide_newton_scores(cls, loss, score):
    x, y = _numeric()
    y = (y > np.median(y)).astype(int) if cls is CatBoostClassifier else np.round(np.exp(y / 3) * 3)
    options = dict(LOSSGUIDE, loss_function=loss, score_function=score)
    metal, test = _fit(cls, "GPU", x, y, **options)
    # The CPU trainer has no Newton scores; its closest relative is the reference.
    cpu, _ = _fit(cls, "CPU", x, y, **dict(options, score_function="L2"))
    assert _is_fast(metal)
    assert _final(metal) == pytest.approx(_final(cpu), rel=5e-2)
    _check_applied(metal, test)


def test_lossguide_gpu_and_host_histograms_agree(monkeypatch):
    """Large leaves are histogrammed on the GPU and small ones on the host."""
    x, y, cats = _categorical()
    options = dict(LOSSGUIDE, cat_features=cats, iterations=10, max_leaves=40)
    mixed, test = _fit(CatBoostRegressor, "GPU", x, y, **options)
    monkeypatch.setenv("CATBOOST_METAL_FAST_GREEDY_GPU_WORK", "0")
    gpu, _ = _fit(CatBoostRegressor, "GPU", x, y, **options)
    monkeypatch.setenv("CATBOOST_METAL_FAST_GREEDY_GPU_WORK", str(1 << 60))
    host, _ = _fit(CatBoostRegressor, "GPU", x, y, **options)
    assert _is_fast(mixed) and _is_fast(gpu) and _is_fast(host)
    np.testing.assert_allclose(gpu.predict(test), host.predict(test), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(mixed.predict(test), host.predict(test), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("extra", [
    {},
    {"one_hot_max_size": 4},
    {"max_ctr_complexity": 4},
    {"bootstrap_type": "Bernoulli", "subsample": .7},
    {"bootstrap_type": "Bayesian"},
    {"bootstrap_type": "MVS", "subsample": .6},
    {"model_size_reg": 2.0},
])
def test_lossguide_categorical_training(extra, tmp_path):
    x, y, cats = _categorical()
    options = dict(LOSSGUIDE, cat_features=cats, max_leaves=48, **extra)
    metal, test = _fit(CatBoostRegressor, "GPU", x, y, **options)
    cpu, _ = _fit(CatBoostRegressor, "CPU", x, y, **{k: v for k, v in options.items() if k != "max_ctr_complexity"})
    assert _is_fast(metal)
    assert _final(metal) < _final(cpu) * 1.15
    _check_applied(metal, test)
    path = tmp_path / "model.cbm"
    metal.save_model(str(path))
    reloaded = CatBoostRegressor().load_model(str(path))
    np.testing.assert_allclose(reloaded.predict(test), metal.predict(test), rtol=1e-6, atol=1e-6)


def test_lossguide_weights_baseline_and_no_eval_set():
    x, y = _numeric()
    rng = np.random.default_rng(5)
    weight = rng.uniform(.2, 3, size=ROWS)
    baseline = x[:, 0] * 1.5
    metal, test = _fit(CatBoostRegressor, "GPU", x, y, weight=weight, baseline=baseline, **LOSSGUIDE)
    cpu, _ = _fit(CatBoostRegressor, "CPU", x, y, weight=weight, baseline=baseline, **LOSSGUIDE)
    assert _is_fast(metal)
    assert _final(metal) == pytest.approx(_final(cpu), rel=2e-2)
    _check_applied(metal, test)
    alone = CatBoostRegressor(**_params("GPU", **LOSSGUIDE)).fit(x[:TRAIN], y[:TRAIN])
    again = CatBoostRegressor(**_params("GPU", **LOSSGUIDE)).fit(x[:TRAIN], y[:TRAIN])
    assert _is_fast(alone)
    np.testing.assert_array_equal(alone.predict(x[TRAIN:]), again.predict(x[TRAIN:]))


def test_lossguide_with_text_features():
    x, y = _text_problem()
    split = 4500
    pools = [Pool(x[a:b], y[a:b], cat_features=["c0"], text_features=["t0"]) for a, b in ((0, split), (split, len(y)))]
    models = {}
    for task in ("GPU", "CPU"):
        models[task] = CatBoostClassifier(**_params(task, **LOSSGUIDE)).fit(pools[0], eval_set=pools[1], use_best_model=False)
    assert _is_fast(models["GPU"])
    assert _final(models["GPU"]) <= _final(models["CPU"]) * 1.08
    raw = np.asarray(models["GPU"].get_test_eval()).ravel()
    applied = models["GPU"].predict(pools[1], prediction_type="RawFormulaVal")
    np.testing.assert_allclose(raw, applied, atol=2e-4, rtol=2e-4)


# --- numeric features with more than 255 borders -----------------------------------------

@pytest.mark.parametrize("extra", [{}, LOSSGUIDE])
def test_more_than_255_borders_per_feature(extra):
    x, y = _numeric()
    metal, test = _fit(CatBoostRegressor, "GPU", x, y, border_count=1000, **extra)
    cpu, _ = _fit(CatBoostRegressor, "CPU", x, y, border_count=1000, **extra)
    assert _is_fast(metal)
    assert _final(metal) == pytest.approx(_final(cpu), rel=2e-2 if extra else 2e-3)
    _check_applied(metal, test)
    # Splits come from the whole border range, not only its first 255 values.
    import json, tempfile
    with tempfile.TemporaryDirectory() as folder:
        metal.save_model(folder + "/m.json", format="json")
        model = json.load(open(folder + "/m.json"))
        quantized = Pool(x[:TRAIN], y[:TRAIN])
        quantized.quantize(border_count=1000)
        quantized.save_quantization_borders(folder + "/borders.tsv")
        grid = {}
        for line in open(folder + "/borders.tsv"):
            feature, border = line.split()[:2]
            grid.setdefault(int(feature), []).append(float(border))
    assert max(len(borders) for borders in grid.values()) > 255
    beyond = 0
    for index, feature in enumerate(model["features_info"]["float_features"]):
        borders = np.asarray(sorted(grid[index]))
        for border in feature["borders"]:
            position = int(np.argmin(np.abs(borders - border)))
            assert borders[position] == pytest.approx(border, rel=1e-6, abs=1e-7)
            beyond += position >= 255
    assert beyond > 10


def _two_bin_problem(columns, density, seed=17):
    """Numeric features that only take the values 0 and 1 (stored one bit each)
    beside ordinary numeric and one two-category feature."""
    rng = np.random.default_rng(seed)
    rows = 6000
    binary = (rng.random(size=(rows, columns)) < density).astype(np.float32)
    dense = rng.normal(size=(rows, 3)).astype(np.float32)
    weights = rng.normal(size=columns) * (rng.random(columns) < .1)
    y = binary @ weights + dense[:, 0] + .5 * dense[:, 1] * binary[:, 0] + rng.normal(size=rows) * .1
    frame = pd.DataFrame(np.hstack([binary, dense]), columns=[f"b{i}" for i in range(columns)] + ["d0", "d1", "d2"])
    frame["flag"] = np.where(binary[:, 1] > 0, "yes", "no")
    split = 4800
    return (Pool(frame[:split], y[:split], cat_features=["flag"]), Pool(frame[split:], y[split:], cat_features=["flag"]))


@pytest.mark.parametrize("columns,density,extra", [
    (5, .5, {}),
    (40, .3, {}),
    (300, .04, {}),                       # more than one 256-feature word group
    (300, .04, {"depth": 9}),             # leaf-tiled deep levels
    (70, .1, {"grow_policy": "Lossguide", "max_leaves": 31}),
    (70, .1, {"bootstrap_type": "Bernoulli", "subsample": .7}),
    (33, .97, {}),                        # mostly set bits
], ids=lambda value: str(value).replace(" ", ""))
def test_two_bin_columns_match_cpu(columns, density, extra):
    """Two-bin columns are packed one bit per value and only their set bits are
    added to the histograms (bin 0 is the leaf total minus bin 1). The trained
    model must match CPU training on the same data as closely as byte columns do."""
    train, test = _two_bin_problem(columns, density)
    settings = dict(iterations=40, depth=6, learning_rate=.15, random_seed=1, verbose=False, allow_writing_files=False,
                    random_strength=0, bootstrap_type="No", one_hot_max_size=4, border_count=32)
    settings.update(extra)
    gpu = CatBoostRegressor(task_type="GPU", **settings).fit(train, eval_set=test, use_best_model=False)
    cpu = CatBoostRegressor(task_type="CPU", thread_count=4, **settings).fit(train, eval_set=test, use_best_model=False)
    assert _is_fast(gpu)
    _check_applied(gpu, test)
    if "subsample" in extra or "grow_policy" in extra:
        assert _final(gpu) < _final(cpu) * 1.1 + 1e-3
    else:
        np.testing.assert_allclose(_final(gpu), _final(cpu), rtol=2e-3, atol=2e-4)
    again = CatBoostRegressor(task_type="GPU", **settings).fit(train, eval_set=test, use_best_model=False)
    np.testing.assert_array_equal(np.asarray(gpu.get_test_eval()), np.asarray(again.get_test_eval()))


def _dominant_row_problem(rows, heavy):
    """One row outweighs all the others together; a perfect feature sits among noise."""
    signal = np.r_[0.0, np.tile([-1.0, 1.0], rows // 2)]
    x = np.c_[np.random.default_rng(8).normal(size=(rows, 8)), signal]
    return Pool(x, signal, weight=[float(heavy)] + [1.0] * (rows - 1)), Pool(x[1:], signal[1:])


@pytest.mark.parametrize("rows,heavy", [(511, 262144), (511, 300000), (2047, 1e8), (511, 1000)])
def test_one_dominant_sample_weight_keeps_the_split(rows, heavy):
    """Weights are 17-bit integers on the fast engine. A row that outweighs the
    others by more than that used to round every other weight to zero and lose
    a perfect split; such data now trains on the general engine, and within the
    range small weights are rounded without bias."""
    train, test = _dominant_row_problem(rows, heavy)
    settings = dict(iterations=4, depth=2, random_strength=0, l2_leaf_reg=0, learning_rate=1, bootstrap_type="No",
                    boosting_type="Plain", border_count=32, verbose=False, allow_writing_files=False)
    gpu = CatBoostRegressor(task_type="GPU", **settings).fit(train, eval_set=test, use_best_model=False)
    assert _is_fast(gpu) == (heavy <= 1000)
    assert _final(gpu) < 1e-3
    _check_applied(gpu, test)


def test_one_outlying_target_does_not_hide_the_other_gradients():
    """Gradients are quantized against the largest one. Rows far below it are
    rounded up or down at random in proportion, so their sums stay unbiased."""
    rng = np.random.default_rng(3)
    rows = 4000
    x = rng.normal(size=(rows, 6)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.float64) + .05 * rng.normal(size=rows)
    y[0] = 300.0
    train, test = Pool(x[:3000], y[:3000]), Pool(x[3000:], y[3000:])
    settings = dict(iterations=30, depth=4, random_strength=0, learning_rate=.3, bootstrap_type="No",
                    boosting_type="Plain", border_count=32, verbose=False, allow_writing_files=False, random_seed=2)
    gpu = CatBoostRegressor(task_type="GPU", **settings).fit(train, eval_set=test, use_best_model=False)
    assert _is_fast(gpu)
    cpu = CatBoostRegressor(task_type="CPU", thread_count=4, **settings).fit(train, eval_set=test, use_best_model=False)
    # Both have to separate the two groups of ordinary rows although the
    # outlier's gradient is hundreds of times theirs.
    truth = x[3000:, 0] > 0
    gaps = [np.median(model.predict(test)[truth]) - np.median(model.predict(test)[~truth]) for model in (gpu, cpu)]
    assert gaps[1] > .5
    assert gaps[0] > .8 * gaps[1]
    _check_applied(gpu, test)


@pytest.mark.parametrize("binary_first", [False, True])
def test_equal_scores_go_to_the_first_feature_whatever_its_bit_width(binary_first):
    """A two-valued and a three-valued feature that separate the training rows
    equally well: the one that comes first in the data wins, although
    two-valued columns are stored in their own one-bit blocks."""
    binary = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.float32)
    ternary = np.array([0, 1, 2, 2, 0, 1, 2, 2], dtype=np.float32)
    y = binary.astype(np.float64)
    x = np.c_[binary, ternary] if binary_first else np.c_[ternary, binary]
    settings = dict(iterations=1, depth=1, random_strength=0, l2_leaf_reg=0, learning_rate=1, bootstrap_type="No",
                    boosting_type="Plain", border_count=32, verbose=False, allow_writing_files=False,
                    score_function="L2", min_data_in_leaf=1)
    model = CatBoostRegressor(task_type="GPU", **settings).fit(Pool(x, y))
    assert _is_fast(model)
    # CPU can choose a different tied feature. Inspect the split directly.
    assert model.get_borders()[0] == [0.5 if binary_first else 1.5]
    assert not model.get_borders()[1]


def test_score_noise_is_shared_across_wide_float_slices():
    # Every variation has the same unique perfect partition in each feature.
    # Extra borders must not shift the random draw of the second feature.
    rows = np.tile(np.arange(1024), 2)
    y = (rows >= 512).astype(float)
    for seed in (0, 1, 5, 8):
        choices = []
        for bins in (2, 4, 32, 1024):
            x = np.c_[rows // (1024 // bins), y]
            model = CatBoostRegressor(task_type="GPU", iterations=1, depth=1, random_seed=seed,
                                      learning_rate=1, l2_leaf_reg=0, bootstrap_type="No",
                                      random_strength=1, score_function="Cosine", boosting_type="Plain",
                                      allow_writing_files=False, border_count=1024, verbose=False).fit(x, y)
            assert _is_fast(model)
            np.testing.assert_allclose(model.predict(x), y, atol=1e-6)
            choices.append(bool(model.get_borders()[1]))
        assert len(set(choices)) == 1


@pytest.mark.parametrize("outliers", [False, True], ids=["mixed_weights", "opposing_targets"])
def test_subquantum_rows_keep_the_signal(outliers):
    # The ordinary rows can be separated perfectly. The remaining rows
    # have zero mean at x=0 and must not obscure either side of the split.
    count = 32 if outliers else 100
    signal = np.tile([-1., 1.], count // 2)
    feature = np.r_[signal, np.zeros(2 if outliers else count + 1)]
    x = np.c_[np.random.default_rng(8).normal(size=(len(feature), 8)), feature]
    y = feature.copy()
    weights = np.ones(len(feature))
    if outliers:
        x[-1] = x[-2]
        y[-2:] = [-1e6, 1e6]
    else:
        # The middle weights bring the coarse average just above 8 quanta.
        weights[count:-1] = 16384
        weights[-1] = 2**27
    train = Pool(x, y, weight=weights)
    test = Pool(x[:count], signal)
    model = CatBoostRegressor(task_type="GPU", iterations=1, depth=2, learning_rate=1,
                              random_strength=0, l2_leaf_reg=0, bootstrap_type="No",
                              boost_from_average=False, boosting_type="Plain", border_count=32,
                              verbose=False, allow_writing_files=False).fit(train, eval_set=test)
    np.testing.assert_allclose(model.predict(test), signal, atol=1e-6)
    assert not _is_fast(model)
    _check_applied(model, test)


def test_overlapping_gpu_levels_with_ctr_generation_does_not_change_the_model(monkeypatch):
    """The next level's histograms are submitted while the CPU fills new CTR
    columns. The trained model must be exactly the one of the serial order."""
    rng = np.random.default_rng(21)
    rows = 20000
    frame = pd.DataFrame({f"c{i}": rng.integers(0, 4 + 3 * i, size=rows).astype(str) for i in range(10)})
    for i in range(4):
        frame[f"n{i}"] = rng.normal(size=rows).astype(np.float32)
    y = ((frame.c0 == frame.c1).astype(float) + (frame.c2.astype(int) % 3 == 1) * frame.n0 + .3 * frame.n1
         + .1 * rng.normal(size=rows))
    cats = [f"c{i}" for i in range(10)]
    train, test = Pool(frame[:16000], y[:16000], cat_features=cats), Pool(frame[16000:], y[16000:], cat_features=cats)
    settings = dict(task_type="GPU", iterations=25, depth=8, learning_rate=.2, max_ctr_complexity=4, random_seed=5,
                    verbose=False, allow_writing_files=False)
    results = []
    for overlap in ("0", "1", "1", "0"):
        monkeypatch.setenv("CATBOOST_METAL_FAST_OVERLAP", overlap)
        model = CatBoostRegressor(**settings).fit(train, eval_set=test, use_best_model=False)
        assert _is_fast(model)
        results.append(np.asarray(model.predict(test)))
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model.json")
        model.save_model(path, format="json")
        with open(path) as source:
            exported = json.load(source)
    used = [len(ctr["elements"]) for ctr in exported["features_info"].get("ctrs", [])]
    assert max(used, default=0) >= 2, "the case must generate CTR combinations"
    for other in results[1:]:
        np.testing.assert_array_equal(results[0], other)

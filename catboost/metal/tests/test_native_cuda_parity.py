"""Configurations the CUDA trainer accepts that the Metal general engine must train too.

Each case below was a difference found by running one option matrix on both
backends: Metal either refused the configuration or trained a degenerate model.
CPU training is the numerical reference. This file runs on the general engine
(see conftest.py).
"""

import os
import platform

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoost, CatBoostRanker, CatBoostRegressor, Pool


pytestmark = pytest.mark.skipif(
    not any(os.environ.get(name) == "1" for name in ("CATBOOST_NATIVE_METAL_TESTS", "CATBOOST_METAL_NATIVE_TESTS"))
    or platform.system() != "Darwin" or platform.machine() != "arm64",
    reason="Requires the rebuilt native Metal CatBoost extension",
)

ROWS, TRAIN = 8000, 6000


def _data(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(ROWS, 6)).astype(np.float32)
    y = x[:, 0] * 2 + np.sin(x[:, 1] * 2) + (x[:, 2] > 0) * x[:, 3] + rng.normal(size=ROWS) * .4
    return x, y


def _params(task, **extra):
    result = dict(task_type=task, iterations=40, depth=5, learning_rate=.15, random_seed=1,
                  verbose=False, allow_writing_files=False)
    if task == "CPU":
        result["thread_count"] = 4
    result.update(extra)
    return result


def _final(model):
    curves = model.get_evals_result()["validation"]
    return next(iter(curves.values()))[-1]


def _fit(task, train, test, **extra):
    model = CatBoost(_params(task, **extra))
    model.fit(train, eval_set=test, use_best_model=False)
    return model


def _check_applied(model, test):
    raw = np.asarray(model.get_test_eval())
    applied = np.asarray(model.predict(test, prediction_type="RawFormulaVal"))
    if raw.ndim == 2 and raw.shape[0] > 1:
        raw = raw.T                                  # training keeps [dimension][row]
        applied = applied[:, :raw.shape[1]]
    np.testing.assert_allclose(raw.reshape(applied.shape), applied, atol=2e-4, rtol=2e-4)


def test_rmse_with_uncertainty_starts_from_the_optimal_constant():
    """A target far from zero used to start at (0, 0) and never recover."""
    x, y = _data()
    y = y * 30 + 5000
    train, test = Pool(x[:TRAIN], y[:TRAIN]), Pool(x[TRAIN:], y[TRAIN:])
    metal = _fit("GPU", train, test, loss_function="RMSEWithUncertainty")
    cpu = _fit("CPU", train, test, loss_function="RMSEWithUncertainty")
    assert metal.get_metadata()["metal_backend"] == "METAL"
    assert _final(metal) == pytest.approx(_final(cpu), abs=0.25)
    mean, variance = np.asarray(metal.predict(test, prediction_type="RMSEWithUncertainty")).T[:2]
    assert abs(np.mean(mean) - np.mean(y)) < 10
    assert np.all(variance > 0)


@pytest.mark.parametrize("loss,target", [
    ("MAE", "y"),
    ("Quantile:alpha=0.3", "y"),
    ("MAPE", "positive"),
    ("LogLinQuantile:alpha=0.5", "positive"),
])
@pytest.mark.parametrize("policy", ["Lossguide", "Depthwise"])
def test_greedy_trees_for_losses_without_curvature(loss, target, policy):
    """The default Newton split score has no weights for these losses; trees used to be constant."""
    x, y = _data()
    if target == "positive":
        y = np.exp(y / 3)
    train, test = Pool(x[:TRAIN], y[:TRAIN]), Pool(x[TRAIN:], y[TRAIN:])
    extra = dict(loss_function=loss, grow_policy=policy, max_leaves=16) if policy == "Lossguide" \
        else dict(loss_function=loss, grow_policy=policy)
    metal = _fit("GPU", train, test, **extra)
    cpu = _fit("CPU", train, test, **extra)
    assert metal.get_metadata().get("metal_engine") != "fast"
    assert np.std(metal.predict(test)) > 0.1 * np.std(cpu.predict(test))

    def best(model):
        # Plain gradient steps overshoot on these losses, so curves are not monotone.
        return min(next(iter(model.get_evals_result()["validation"].values())))

    assert best(metal) == pytest.approx(best(cpu), rel=0.12)


def _ranking(graded):
    rng = np.random.default_rng(4)
    rows, group = 6000, 12
    x = rng.normal(size=(rows, 5)).astype(np.float32)
    score = x[:, 0] + .5 * x[:, 1] + rng.normal(size=rows) * .5
    if graded:
        y = np.searchsorted(np.quantile(score, [.5, .75, .9, .97]), score).astype(np.float32)   # 0..4
    else:
        y = (score > np.quantile(score, .7)).astype(np.float32)
    groups = np.arange(rows) // group
    split = 4800
    return (Pool(x[:split], y[:split], group_id=groups[:split]),
            Pool(x[split:], y[split:], group_id=groups[split:]))


@pytest.mark.parametrize("loss", ["YetiRank", "YetiRankPairwise"])
def test_yetirank_with_graded_relevance(loss):
    """Relevance labels outside [0, 1] are ordinary ranking targets (CUDA evaluates NDCG for them)."""
    train, test = _ranking(graded=True)
    metal = _fit("GPU", train, test, loss_function=loss, eval_metric="NDCG")
    cpu = _fit("CPU", train, test, loss_function=loss, eval_metric="NDCG")
    assert _final(metal) > 0.8
    assert _final(metal) == pytest.approx(_final(cpu), abs=0.03)


@pytest.mark.parametrize("mode", ["Classic", "NDCG", "MRR", "DCG"])
def test_yetirank_modes_train_like_cuda(mode):
    """CUDA accepts every YetiRank mode and trains the classic objective."""
    train, test = _ranking(graded=False)
    plain = _fit("GPU", train, test, loss_function="YetiRank", eval_metric="NDCG")
    model = _fit("GPU", train, test, loss_function="YetiRank:mode=" + mode, eval_metric="NDCG")
    assert _final(model) == pytest.approx(_final(plain), abs=1e-6)


@pytest.mark.parametrize("option", [{"gpu_ram_part": 0.5}, {"pinned_memory_size": "1gb"}, {"gpu_ram_part": 0.9, "used_ram_limit": "8gb"}])
def test_cuda_memory_options_are_accepted(option):
    x, y = _data()
    train, test = Pool(x[:TRAIN], y[:TRAIN]), Pool(x[TRAIN:], y[TRAIN:])
    plain = _fit("GPU", train, test, loss_function="RMSE")
    tuned = _fit("GPU", train, test, loss_function="RMSE", **option)
    np.testing.assert_array_equal(tuned.predict(test), plain.predict(test))


@pytest.mark.parametrize("loss", ["MultiRMSE", "MultiLogloss", "MultiCrossEntropy"])
def test_multi_target_objectives_with_categorical_features(loss):
    """CTRs of multi-target objectives use the first target column, as on CUDA."""
    rng = np.random.default_rng(6)
    numeric = rng.normal(size=(ROWS, 3)).astype(np.float32)
    cats = np.stack([rng.integers(0, card, size=ROWS) for card in (3, 40, 600)], axis=1)
    effect = [rng.normal(size=card) for card in (3, 40, 600)]
    base = numeric[:, 0] + sum(effect[i][cats[:, i]] for i in range(3))
    targets = np.stack([base + rng.normal(size=ROWS) * .3, base * .5 + numeric[:, 1] + rng.normal(size=ROWS) * .3], axis=1)
    if loss != "MultiRMSE":
        targets = (targets > np.median(targets, axis=0)).astype(np.float32)
    frame = pd.DataFrame(numeric, columns=["n0", "n1", "n2"])
    for i in range(3):
        frame[f"c{i}"] = cats[:, i].astype(str)
    names = ["c0", "c1", "c2"]
    train = Pool(frame[:TRAIN], targets[:TRAIN], cat_features=names)
    test = Pool(frame[TRAIN:], targets[TRAIN:], cat_features=names)
    metal = _fit("GPU", train, test, loss_function=loss)
    cpu = _fit("CPU", train, test, loss_function=loss)
    assert _final(metal) == pytest.approx(_final(cpu), rel=0.1)
    # The categorical columns carry most of the signal.
    blind = _fit("GPU", Pool(frame[:TRAIN][["n0", "n1", "n2"]], targets[:TRAIN]),
                 Pool(frame[TRAIN:][["n0", "n1", "n2"]], targets[TRAIN:]), loss_function=loss)
    assert _final(metal) < _final(blind) * .9
    raw = np.asarray(metal.get_test_eval())
    applied = np.asarray(metal.predict(test, prediction_type="RawFormulaVal"))
    np.testing.assert_allclose(raw.T if raw.shape != applied.shape else raw, applied, atol=2e-4, rtol=2e-4)


def _categorical_problem(targets=1, classes=0):
    rng = np.random.default_rng(8)
    numeric = rng.normal(size=(ROWS, 3)).astype(np.float32)
    cats = np.stack([rng.integers(0, card, size=ROWS) for card in (4, 30)], axis=1)
    effect = [rng.normal(size=card) for card in (4, 30)]
    base = numeric[:, 0] + effect[0][cats[:, 0]] + effect[1][cats[:, 1]]
    if classes:
        target = np.digitize(base, np.quantile(base, np.linspace(0, 1, classes + 1)[1:-1]))
    elif targets > 1:
        target = np.stack([base + rng.normal(size=ROWS) * .2, numeric[:, 1] - base], axis=1)
    else:
        target = base + rng.normal(size=ROWS) * .2
    frame = pd.DataFrame(numeric, columns=["n0", "n1", "n2"])
    frame["c0"] = cats[:, 0].astype(str)
    frame["c1"] = cats[:, 1].astype(str)
    return (Pool(frame[:TRAIN], target[:TRAIN], cat_features=["c0", "c1"]),
            Pool(frame[TRAIN:], target[TRAIN:], cat_features=["c0", "c1"]))


@pytest.mark.parametrize("extra", [
    dict(loss_function="MultiClass", max_ctr_complexity=4),
    dict(loss_function="MultiRMSE", max_ctr_complexity=2),
    dict(loss_function="MultiRMSE", data_partition="FeatureParallel"),
    dict(loss_function="RMSE", grow_policy="Depthwise", max_ctr_complexity=4),
    dict(loss_function="RMSE", grow_policy="Lossguide", max_ctr_complexity=3),
])
def test_settings_cuda_ignores_are_ignored_too(extra):
    """CUDA builds feature combinations only for symmetric scalar trees and
    trains multi-dimensional objectives doc-parallel; elsewhere these settings
    change nothing there, and must not make Metal fail."""
    loss = extra["loss_function"]
    train, test = _categorical_problem(targets=2 if loss == "MultiRMSE" else 1, classes=4 if loss == "MultiClass" else 0)
    plain = {key: value for key, value in extra.items() if key not in ("max_ctr_complexity", "data_partition")}
    with_setting = _fit("GPU", train, test, **extra)
    without = _fit("GPU", train, test, **dict(plain, max_ctr_complexity=1))
    np.testing.assert_allclose(np.asarray(with_setting.get_test_eval()), np.asarray(without.get_test_eval()),
                               rtol=1e-5, atol=1e-5)


def test_yetirank_pairwise_with_mvs_trains_without_sampling():
    """CUDA's YetiRankPairwise has no MVS sampling and trains on every pair."""
    train, test = _ranking(graded=False)
    mvs = CatBoostRanker(**_params("GPU", loss_function="YetiRankPairwise", bootstrap_type="MVS", subsample=0.6)).fit(train, eval_set=test)
    none = CatBoostRanker(**_params("GPU", loss_function="YetiRankPairwise", bootstrap_type="No")).fit(train, eval_set=test)
    np.testing.assert_allclose(np.asarray(mvs.get_test_eval()), np.asarray(none.get_test_eval()), rtol=1e-5, atol=1e-5)


_PAIRWISE_SCRIPT = """
import json, sys, numpy as np
from catboost import CatBoostRanker, Pool
rng = np.random.default_rng(11)
rows, group = 3000, 10
x = rng.normal(size=(rows, 6)).astype(np.float32)
x[:, 5] = rng.integers(0, 3, size=rows)
score = x[:, 0] + .5 * x[:, 1] + (x[:, 5] == 1) + rng.normal(size=rows) * .5
y = (score > np.quantile(score, .6)).astype(np.float32)
groups = np.arange(rows) // group
train = Pool(x[:2400], y[:2400], group_id=groups[:2400]); test = Pool(x[2400:], y[2400:], group_id=groups[2400:])
extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
cats = extra.pop("cat_features", None)
if cats:
    import pandas as pd
    frame = pd.DataFrame(x); frame[5] = frame[5].astype(int).astype(str)
    train = Pool(frame[:2400], y[:2400], group_id=groups[:2400], cat_features=cats)
    test = Pool(frame[2400:], y[2400:], group_id=groups[2400:], cat_features=cats)
settings = dict(task_type="GPU", loss_function=sys.argv[1], iterations=12, depth=int(sys.argv[2]), border_count=32,
                bootstrap_type="No", random_seed=3, verbose=0, allow_writing_files=False)
settings.update(extra)
model = CatBoostRanker(**settings).fit(train, eval_set=test)
print(json.dumps(np.asarray(model.get_test_eval()).ravel().tolist()))
"""


@pytest.mark.parametrize("loss,depth", [("PairLogitPairwise", 6), ("PairLogitPairwise", 2), ("YetiRankPairwise", 5)])
def test_direct_pairwise_candidate_reduction_matches_the_sorted_tiles(loss, depth):
    """The per-level edge sort and the original per-tile key sort add the same
    edges to the same cells, so the trained models agree."""
    import json
    import subprocess
    import sys

    def run(sorted_tiles):
        env = dict(os.environ, CATBOOST_METAL_PAIRWISE_SORTED_TILES="1" if sorted_tiles else "0")
        out = subprocess.run([sys.executable, "-c", _PAIRWISE_SCRIPT, loss, str(depth)], env=env, capture_output=True,
                             text=True, timeout=600)
        assert out.returncode == 0, out.stderr[-2000:]
        return np.asarray(json.loads(out.stdout.strip().splitlines()[-1]))

    direct, reference = run(False), run(True)
    assert np.isfinite(direct).all() and np.ptp(direct) > 0
    np.testing.assert_allclose(direct, reference, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("loss,depth,extra", [
    ("PairLogitPairwise", 6, {}),
    ("PairLogitPairwise", 8, {"border_count": 254, "iterations": 4}),
    ("PairLogitPairwise", 5, {"border_count": 700, "iterations": 6}),
    ("PairLogitPairwise", 5, {"leaf_estimation_method": "Gradient", "score_function": "L2"}),
    ("PairLogitPairwise", 5, {"cat_features": [5], "one_hot_max_size": 8}),
    ("PairLogitPairwise", 5, {"cat_features": [5], "one_hot_max_size": 2}),
    ("PairLogitPairwise", 5, {"bootstrap_type": "Bernoulli", "subsample": 0.7}),
    ("YetiRankPairwise", 5, {}),
    ("YetiRankPairwise", 6, {"border_count": 254, "iterations": 6}),
    ("YetiRankPairwise", 4, {"cat_features": [5], "one_hot_max_size": 8}),
], ids=lambda value: value if isinstance(value, str) else str(value).replace(" ", ""))
def test_pairwise_histogram_search_matches_the_direct_reduction(loss, depth, extra):
    """Split candidates are read from per-column pair histograms (every pair is
    visited once per feature column instead of once per candidate). The sums
    are the same edges in the same cells, so the models must agree with the
    per-candidate reduction: numeric and one-hot splits, both score kinds,
    sampled pairs, generated pairs with negative gradients, deep levels, and
    features sliced into several 255-border columns."""
    import json
    import subprocess
    import sys

    def run(histograms):
        env = dict(os.environ, CATBOOST_METAL_PAIRWISE_HISTOGRAMS="1" if histograms else "0")
        out = subprocess.run([sys.executable, "-c", _PAIRWISE_SCRIPT, loss, str(depth), json.dumps(extra)], env=env,
                             capture_output=True, text=True, timeout=900)
        assert out.returncode == 0, out.stderr[-2000:]
        return np.asarray(json.loads(out.stdout.strip().splitlines()[-1]))

    histogram, direct = run(True), run(False)
    assert np.isfinite(histogram).all() and np.ptp(histogram) > 0
    np.testing.assert_allclose(histogram, direct, rtol=2e-4, atol=2e-4)
    np.testing.assert_array_equal(histogram, run(True))      # and it is reproducible


@pytest.mark.parametrize("loss", ["PairLogitPairwise", "YetiRankPairwise"])
def test_long_full_matrix_pairwise_training_completes(loss):
    """Mirrored Hessian cells are assembled in one fixed order. Summed in
    opposite orders they could differ in the last bit, and the solver's exact
    symmetry check then stopped training after a hundred or more trees."""
    train, test = _ranking(graded=False)
    model = CatBoostRanker(**_params("GPU", loss_function=loss, iterations=220, depth=6, learning_rate=0.1,
                                     use_best_model=False)).fit(train, eval_set=test)
    assert model.tree_count_ == 220
    raw = np.asarray(model.predict(test))
    assert np.isfinite(raw).all() and raw.std() > 0.1


def _grouped_categorical_problem(binary):
    rng = np.random.default_rng(21)
    rows, group, split = 3600, 12, 2880
    numeric = rng.normal(size=(rows, 3)).astype(np.float32)
    cats = np.stack([rng.integers(0, card, size=rows) for card in (5, 40)], axis=1)
    effect = [rng.normal(size=card) for card in (5, 40)]
    score = numeric[:, 0] + effect[0][cats[:, 0]] + effect[1][cats[:, 1]] + rng.normal(size=rows) * .3
    target = (score > np.quantile(score, .6)).astype(np.float32) if binary else score.astype(np.float32)
    frame = pd.DataFrame(numeric, columns=["n0", "n1", "n2"])
    frame["c0"] = cats[:, 0].astype(str)
    frame["c1"] = cats[:, 1].astype(str)
    groups = np.arange(rows) // group
    return (Pool(frame[:split], target[:split], group_id=groups[:split], cat_features=["c0", "c1"]),
            Pool(frame[split:], target[split:], group_id=groups[split:], cat_features=["c0", "c1"]))


def _ctr_projection_sizes(model, tmp_path):
    import json
    path = str(tmp_path / "model.json")
    model.save_model(path, format="json")
    with open(path) as source:
        info = json.load(source).get("features_info", {})
    return sorted({len(ctr["elements"]) for ctr in info.get("ctrs", [])})


@pytest.mark.parametrize("loss", ["PairLogitPairwise", "YetiRankPairwise", "QueryCrossEntropy"])
def test_full_matrix_pairwise_objectives_use_simple_ctrs_like_cuda(loss, tmp_path):
    """Measured on CUDA (RTX 3080, CatBoost 1.2.5): these objectives train
    doc-parallel and their models hold single-feature CTRs whatever
    max_ctr_complexity says. Metal must accept the setting and do the same."""
    train, test = _grouped_categorical_problem(binary=loss != "PairLogitPairwise")
    extra = dict(loss_function=loss, one_hot_max_size=2, depth=4, iterations=20)
    combined = _fit("GPU", train, test, max_ctr_complexity=4, **extra)
    simple = _fit("GPU", train, test, max_ctr_complexity=1, **extra)
    np.testing.assert_allclose(np.asarray(combined.get_test_eval()), np.asarray(simple.get_test_eval()),
                               rtol=1e-5, atol=1e-5)
    assert _ctr_projection_sizes(combined, tmp_path) == [1]
    _check_applied(combined, test)


def _wide_numeric_problem(kind):
    """A target that needs fine thresholds: 255 borders cannot resolve it."""
    rng = np.random.default_rng(33)
    rows, split = 6000, 4800
    x = rng.uniform(size=(rows, 4)).astype(np.float32)
    fine = np.sin(x[:, 0] * 400) + .5 * np.sign(np.sin(x[:, 1] * 900))
    base = fine + .3 * x[:, 2]
    options = {}
    if kind == "multiclass":
        y = np.digitize(base, np.quantile(base, [.25, .5, .75]))
    elif kind == "multi":
        y = np.stack([base, x[:, 3] - base], axis=1)
    elif kind == "binary":
        y = (base > np.median(base)).astype(np.float32)
    else:
        y = base
    if kind in ("group", "binary"):
        options["group_id"] = np.arange(rows) // 12
    def pool(rows_slice):
        return Pool(x[rows_slice], y[rows_slice],
                    **{key: value[rows_slice] for key, value in options.items()})
    return pool(slice(0, split)), pool(slice(split, rows))


WIDE_BORDER_CASES = [
    ("RMSE", "scalar", {}),
    ("RMSE", "scalar", {"boosting_type": "Ordered"}),
    ("RMSE", "scalar", {"grow_policy": "Depthwise"}),
    ("RMSE", "scalar", {"grow_policy": "Lossguide", "max_leaves": 24}),
    ("MAE", "scalar", {}),
    ("Logloss", "binary_plain", {}),
    ("MultiClass", "multiclass", {}),
    ("MultiClass", "multiclass", {"grow_policy": "Lossguide", "max_leaves": 16}),
    ("MultiRMSE", "multi", {}),
    ("RMSEWithUncertainty", "scalar", {}),
    ("QueryRMSE", "group", {}),
    ("YetiRank", "group", {}),
    ("PairLogit", "binary", {}),
    ("QuerySoftMax", "binary", {}),
    ("PairLogitPairwise", "group", {"iterations": 12, "depth": 4}),
    ("YetiRankPairwise", "group", {"iterations": 12, "depth": 4}),
    ("QueryCrossEntropy", "binary", {"iterations": 12, "depth": 4}),
]


@pytest.mark.parametrize("loss,kind,extra", WIDE_BORDER_CASES,
                         ids=[loss + "".join("-" + str(value) for value in extra.values()) for loss, _, extra in WIDE_BORDER_CASES])
def test_general_engine_trains_with_more_than_255_borders(loss, kind, extra):
    """CUDA slices a numeric feature with more than 255 borders into byte-wide
    columns. The general engine does the same, uses the fine borders, and its
    saved model reproduces the values computed during training."""
    data_kind = "binary" if kind == "binary_plain" else kind
    train, test = _wide_numeric_problem(data_kind)
    if kind == "binary_plain":
        train, test = (Pool(pool.get_features(), pool.get_label()) for pool in (train, test))
    wide = _fit("GPU", train, test, loss_function=loss, border_count=1024, **extra)
    assert wide.tree_count_ == extra.get("iterations", 40)
    assert np.all(np.isfinite(np.asarray(wide.get_test_eval())))
    _check_applied(wide, test)
    borders = max(len(feature["borders"]) for feature in _float_features(wide) if feature.get("borders"))
    assert borders <= 1024


def _float_features(model):
    import json, tempfile
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model.json")
        model.save_model(path, format="json")
        with open(path) as source:
            return json.load(source)["features_info"]["float_features"]


@pytest.mark.parametrize("extra", [{}, {"boosting_type": "Ordered"}, {"grow_policy": "Depthwise"},
                                   {"grow_policy": "Lossguide", "max_leaves": 31}],
                         ids=["plain", "ordered", "depthwise", "lossguide"])
def test_general_engine_wide_borders_use_every_slice(extra):
    """A target with one sharp step per quarter of the value range: the model
    must place splits in every 255-border slice of the feature, on borders a
    254-border grid does not have, and fit about as well as CPU."""
    rng = np.random.default_rng(12)
    rows, split = 8000, 6400
    x = rng.uniform(size=(rows, 3)).astype(np.float32)
    steps = np.array([.1234, .3771, .6213, .8789], dtype=np.float32)
    y = (x[:, :1] > steps).sum(axis=1) * 2.0 + .2 * x[:, 1] + rng.normal(size=rows) * .05
    train, test = Pool(x[:split], y[:split]), Pool(x[split:], y[split:])
    settings = dict(loss_function="RMSE", iterations=60, depth=5, border_count=1024, **extra)
    model = _fit("GPU", train, test, **settings)
    _check_applied(model, test)
    used = np.asarray(_float_features(model)[0]["borders"])
    for step in steps:
        assert np.abs(used - step).min() < 2.5e-3, (step, used)
    cpu = _final(_fit("CPU", train, test, **settings))
    assert _final(model) < max(cpu * 1.25, cpu + .02)


def test_general_engine_wide_borders_with_ctr_combinations_and_continuation():
    """Feature combinations that include a split on a wide numeric feature, and
    continuing from a model trained with wide borders."""
    rng = np.random.default_rng(5)
    rows, split = 5000, 4000
    numeric = rng.uniform(size=(rows, 2)).astype(np.float32)
    cats = rng.integers(0, 25, size=(rows, 2))
    effect = rng.normal(size=25)
    y = np.sin(numeric[:, 0] * 300) * effect[cats[:, 0]] + .3 * effect[cats[:, 1]] + rng.normal(size=rows) * .1
    frame = pd.DataFrame(numeric, columns=["n0", "n1"])
    frame["c0"] = cats[:, 0].astype(str)
    frame["c1"] = cats[:, 1].astype(str)
    train = Pool(frame[:split], y[:split], cat_features=["c0", "c1"])
    test = Pool(frame[split:], y[split:], cat_features=["c0", "c1"])
    settings = dict(loss_function="RMSE", border_count=600, max_ctr_complexity=3, one_hot_max_size=2)
    first = _fit("GPU", train, test, **settings)
    _check_applied(first, test)
    cpu = _final(_fit("CPU", train, test, **settings))
    assert _final(first) < cpu * 1.15
    more = CatBoost(_params("GPU", iterations=15, **settings))
    more.fit(train, eval_set=test, init_model=first, use_best_model=False)
    assert more.tree_count_ == first.tree_count_ + 15
    assert _final(more) <= _final(first) + 1e-6
    np.testing.assert_allclose(np.asarray(more.get_test_eval()).ravel(),
                               np.asarray(more.predict(test)).ravel(), atol=3e-4, rtol=3e-4)


@pytest.mark.parametrize("engine,boosting", [("legacy", "Ordered"), ("legacy", "Plain"), ("auto", "Plain")])
def test_wide_borders_with_text_features(engine, boosting, monkeypatch):
    """Text estimators take the model-apply path that also has to read
    numeric columns wider than a byte; the text features themselves keep at
    most 255 borders. Both engines."""
    if engine == "auto":
        monkeypatch.delenv("CATBOOST_METAL_ENGINE", raising=False)
    rng = np.random.default_rng(9)
    rows, split = 3000, 2400
    numeric = rng.uniform(size=(rows, 2)).astype(np.float32)
    words = np.array(["red", "green", "blue", "round", "square", "small", "large", "old"])
    picks = rng.integers(0, len(words), size=(rows, 4))
    text = [" ".join(words[row]) for row in picks]
    y = ((np.sin(numeric[:, 0] * 300) + (picks == 0).any(axis=1) + rng.normal(size=rows) * .3) > .6).astype(int)
    frame = pd.DataFrame(numeric, columns=["n0", "n1"])
    frame["t"] = text
    train = Pool(frame[:split], y[:split], text_features=["t"])
    test = Pool(frame[split:], y[split:], text_features=["t"])
    model = _fit("GPU", train, test, loss_function="Logloss", border_count=700, boosting_type=boosting)
    if engine == "auto":
        assert model.get_metadata().get("metal_engine") == "fast"
    assert np.all(np.isfinite(np.asarray(model.get_test_eval())))
    _check_applied(model, test)

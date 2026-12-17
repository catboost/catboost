# CatBoost on Apple Metal

This work-in-progress backend translates CatBoost's CUDA algorithms to Apple
Metal. Tree training and numeric/categorical tree evaluation run on the Apple
GPU. Shared CatBoost code handles data preparation, feature estimators, metrics,
and standard model files.

There are two entry points:

- **Native CatBoost:** build this fork, then use ordinary `CatBoostRegressor`,
  `CatBoostClassifier`, `Pool`, and `task_type="GPU"`. Darwin ARM64 registers
  the GPU trainer as Metal. The CLI and Python extensions share the backend.
- **Standalone adapter:** `CatBoostMetalRegressor`,
  `CatBoostMetalClassifier`, and `CatBoostMetalRanker` retain their direct runtime
  paths and route newly exposed FeatureParallel/compound and training-option
  configurations through the native Metal adapter. Those new routes require
  this fork's rebuilt package. The frontend has a narrower data/API surface
  than native CatBoost.

Installing an upstream CatBoost wheel alone does not install this Metal port.
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) tracks tested capabilities,
remaining CUDA gaps, and native versus standalone evidence. **Card 7 is complete
and its coherent release acceptance passed.** Installed checkpoint:
`20260914T052913Z`; 14,551 full tests plus 16 subtests, 6,187 alternate tests,
2,606 installed tests, 348 CLI configurations, 203 preinstall and 203 installed
smoke configurations, 350 exact preceding snapshot recoveries, and 143 C++
checks. These selections overlap and must not be summed.

Native `model-based-eval` now runs supported Plain/DocParallel feature experiments
from prefixes of a compatible baseline snapshot. It writes metric histories and
retains per-permutation prefix state. See
[MODEL_BASED_EVAL_PORT.md](MODEL_BASED_EVAL_PORT.md) for scope, commands and the
remaining numerical/RNG limits.

The preceding card 4 checkpoint `20260914T025201Z` added shared cross-validation,
text/embedding training, registered Simple leaves, fixed splits, RSM, automatic
CTR priors, feature weights, Full counters, normalization/ridge/Meta-L2 and
Langevin. Its historical evidence remains in
[API_OPTIONS_PORT.md](API_OPTIONS_PORT.md); card 3 training-mode evidence is
preserved in [TRAINING_MODES_PORT.md](TRAINING_MODES_PORT.md).

## Run the standalone adapter

Use an Apple Silicon Mac, Python 3.12, and the Xcode Command Line Tools. From
the repository root:

```sh
python3.12 -m venv catboost/metal/.venv
source catboost/metal/.venv/bin/activate
python -m pip install -r catboost/metal/requirements.txt
export PYTHONPATH="$PWD/catboost/metal/python"
```

```python
import numpy as np
from catboost_metal import CatBoostMetalRegressor

rng = np.random.default_rng(42)
X = rng.normal(size=(4096, 6)).astype(np.float32)
y = (2 * X[:, 0] - X[:, 1] + X[:, 2] ** 2).astype(np.float32)
model = CatBoostMetalRegressor(
    iterations=100, depth=4, learning_rate=0.1,
    bootstrap_type="Bernoulli", subsample=0.8,
    random_seed=42, nan_mode="Min",
)
model.fit(X[:3072], y[:3072], eval_set=(X[3072:], y[3072:]),
          early_stopping_rounds=15, use_best_model=True)
print(model.predict(X[:5], task_type="METAL"))
model.save_model("metal_model.cbm")
model.save_model("metal_model.json", format="json")
```

The adapter compiles Objective-C++ with `xcrun clang++` and embedded shaders
through the Metal API. It does not require the offline `metal` compiler.
Quantization and model loading use the installed CatBoost package; training
never falls back to its CPU trainer. Prediction defaults to the standard CPU
evaluator; choose `task_type="METAL"` or `"GPU"` for Metal tree evaluation.
Plain FeatureParallel and compound CTRs use the native fork instead of the
direct session path, as do newly enabled explicit symmetric scalar/vector/diagonal-query
Simple, fixed splits, full-matrix RSM, ridge/Meta-L2/Langevin,
Full counters and the 256-value one-hot boundary. They retain native Pool
preparation, original feature identities and snapshot handling.

Classification supports Logloss, soft-target CrossEntropy, MultiClass,
MultiClassOneVsAll, MultiLogloss, and MultiCrossEntropy. Vector regression
supports MultiRMSE and RMSEWithUncertainty. Scalar objectives also include RMSE, Poisson, Huber,
Expectile, Lq, Tweedie, LogLinQuantile, Quantile, MAE, and MAPE, with their
objective-specific parameters and estimation restrictions. Newton/Gradient
leaf estimation and No/AnyImprovement/Armijo backtracking are implemented;
Quantile/MAE/MAPE also support Exact estimation. Symmetric training supports
depths through 16. Inputs include observation/class weights, numeric NaNs,
one-hot categories, and simple CTRs. Native Pool preparation exposes the
widest categorical and prequantized-data support.

Scalar and the registered query/ranking objectives support
`boosting_type="Ordered"`; Plain training supports `grow_policy="Depthwise"`,
`"Lossguide"`, or `"Region"`.
Lossguide growth is bounded by `max_leaves`; Region grows a chain with at most
`depth + 1` leaves. Eleven CUDA-registered scalar objectives support these
policies, with all seven structure scores, No/Bayesian/Bernoulli/Poisson
sampling, score noise, and the applicable leaf estimators/backtracking.

`CatBoostMetalRanker` supports QueryRMSE, QuerySoftMax, supplied-pair
PairLogit/PairLogitPairwise, QueryCrossEntropy, classic YetiRank and
YetiRankPairwise. QueryRMSE, QuerySoftMax, PairLogit and classic YetiRank also
support Ordered training and Plain Depthwise/Lossguide/Region. These routes
retain their objective-specific numeric, one-hot and simple CTR surface, with
PFound evaluation and saved target RNG for classic YetiRank. Full-matrix
PairLogitPairwise, QueryCrossEntropy and YetiRankPairwise remain symmetric Plain
DocParallel. See [TRAINING_MODES_PORT.md](TRAINING_MODES_PORT.md). Pass contiguous
`group_id` values to `fit`; PairLogit additionally
accepts `pairs` and `pairs_weight`. NDCG, MAP, and PFound can select the best
iteration and drive early stopping, with the CUDA query-weight conventions
documented in [RANKING_METRICS.md](RANKING_METRICS.md). Native
`CatBoostRanker(task_type="GPU", loss_function="PairLogitPairwise")` now supports
numeric full-matrix search and leaves, depths through eight, edge sampling,
backtracking and snapshots. The standalone ranker supports that same numeric
trainer with supplied pairs and original document weights; see
[PAIRWISE_MATRIX_PORT.md](PAIRWISE_MATRIX_PORT.md). Native and standalone
QueryCrossEntropy now use a full query matrix, Newton leaves, whole-query
No/Bernoulli sampling and scaled GPU metrics. Queries are limited to 256 rows
and depth to eight. See [QUERY_CROSS_ENTROPY_PORT.md](QUERY_CROSS_ENTROPY_PORT.md). See [QUERYWISE_PORT.md](QUERYWISE_PORT.md) and
[PAIRWISE_PORT.md](PAIRWISE_PORT.md) for exact weighting and sampling semantics.

Snapshots preserve raw predictions, absolute random iteration, and applicable
bootstrap/permutation state. CUDA and Metal support MVS for the scalar path;
multiclass supports No/Bayesian/Bernoulli/Poisson. Use
`fit(..., save_snapshot=True, snapshot_file="training.snapshot")`;
a later estimator with the same data/options and a larger total `iterations`
resumes that checkpoint.

The shared native copy path preserves stored evaluation predictions through
`CatBoost.copy()`, the standalone `to_catboost()` result and pickle round trips.
Returned evaluation values are independent copies. This fixes lost evaluation
state discovered by Full-counter and YetiRank frontend checks; stored online
values are retained instead of being recomputed from final model tables.

## Build native CatBoost with Metal

`HAVE_METAL` defaults ON for Darwin ARM64; `HAVE_METAL=OFF` disables it.
Xcode/Clang and the macOS SDK are required. Existing Conan dependencies are
fetched by the build. Metal execution requires macOS 13 or newer, although the
wheel retains the project's macOS 11 tag for its CPU functionality.

This reproduces the locally verified build flow. Start from the repository
root with the Python environment activated:

```sh
python -m pip install 'cmake>=3.24,<4.0' ninja 'conan>=2.4.1,<3.0' \
  'cython~=3.0.10' 'numpy<3.0' setuptools wheel
export CATBOOST_METAL_BUILD_ROOT="$PWD/catboost/metal/.build/native"
python build/build_native.py \
  --build-root-dir "$CATBOOST_METAL_BUILD_ROOT" \
  --targets catboost,_catboost \
  --parallel-build-jobs 4 \
  --cmake-extra-args="-DPython3_ROOT_DIR=$VIRTUAL_ENV,-DUSE_INTERNAL_CYTHON=OFF"
```

Package the built extension:

```sh
cd catboost/python-package
python setup.py build \
  --build-base "$CATBOOST_METAL_BUILD_ROOT/wheel-build" --no-widget \
  --prebuilt-extensions-build-root-dir "$CATBOOST_METAL_BUILD_ROOT" \
  bdist_wheel --no-widget \
  --prebuilt-extensions-build-root-dir "$CATBOOST_METAL_BUILD_ROOT" \
  --dist-dir "$CATBOOST_METAL_BUILD_ROOT/dist" \
  --bdist-dir "$CATBOOST_METAL_BUILD_ROOT/wheel-install" \
  --plat-name macosx_11_0_arm64
```

Install the resulting fork wheel in the environment that will run native
CatBoost. It contains the runtime and embedded shaders; a host compiler is not
needed when using that wheel.

```python
from catboost import CatBoostRegressor, Pool

model = CatBoostRegressor(
    task_type="GPU", iterations=100, depth=4,
    boosting_type="Plain", data_partition="DocParallel",
    bootstrap_type="No", random_strength=0,
    leaf_estimation_backtracking="No", verbose=False,
)
model.fit(Pool(X, y))
assert model.get_metadata()["metal_backend"] == "METAL"
```

The native factory uses the existing GPU task type, not a third METAL enum.
Native integration and standalone options are tested separately. Native symmetric
training also accepts supported `Combination` losses and custom per-object GPU
objectives through `calc_ders_range_metal()`. The
[custom shader interface](docs/custom_objectives.md) defines the weighted
value/gradient/curvature contract and supplies an example. Combination and custom
objectives remain native interfaces; the standalone loss parsers do not expose
them. The standalone frontend does expose registered Plain FeatureParallel and
dynamic compound CTR modes through the native adapter.

Native `cv(..., params={"task_type": "GPU", ...})` supports ordinary metrics-only
cross-validation and returned fold models through the shared CV controls.
Native Pools also support shared text/embedding estimators; see
[estimated_features.md](docs/estimated_features.md). Raw text/embedding GPU
prediction remains rejected like CUDA, while ordinary CPU model application
uses the exported calcers without CPU training. Prequantized prediction and
initial-model continuation for those processing collections remain restricted.

With this checkout's adapter and native Metal extension, pass `text_features`
to the standalone estimator or its `fit` method, or supply a typed `Pool`.
For example, use `CatBoostMetalRegressor(text_features=[2])` when the third
column contains text. Native text-processing options apply. Save text models
as CBM and use ordinary prediction to apply their calcers.

## Validation and examples

From the repository root with the standalone package on `PYTHONPATH`:

```sh
python -m pytest catboost/metal/tests
python catboost/metal/examples/train_regression.py
python catboost/metal/examples/train_datasets.py
```

Native acceptance tests opt in so an unrelated installed wheel cannot be
mistaken for this fork:

```sh
CATBOOST_NATIVE_METAL_TESTS=1 python -m pytest \
  catboost/metal/tests/test_native_api.py \
  catboost/metal/tests/test_native_multiclass.py \
  catboost/metal/tests/test_native_categorical_pool.py \
  catboost/metal/tests/test_native_evaluator.py
```

That environment must contain the rebuilt native wheel, or its isolated
package must be first on `PYTHONPATH`. Default standalone runs skip native-only
checks. Examples save models, source provenance, and measurements under
ignored `.build/` directories. No NVIDIA execution or M1/M2/M4 hardware
comparison has been performed.

## Fast engine

Plain training with a one-dimensional per-object objective, with symmetric or
Lossguide trees, is handled by a second engine (`train_lib/fast_train.cpp`,
`native/metal_fast.mm`) built for large datasets with many categorical features
on unified memory. It is selected automatically; every other configuration
uses the general engine described below, so no option stops working. If the
fast engine cannot hold a dataset (memory, row count) it hands the run to the
general engine before training starts.

The GPU builds histograms from row-major packed feature words (4 or 8 bits per
feature) in shared buffers, reduces them, derives siblings by subtraction and
scores every candidate. The host CPU computes derivatives with CatBoost's own
calcers, ordered CTR statistics for tree-CTR combinations, bootstrap weights,
stable partitions, leaf values and metrics. Models are exported through the
same converter as CUDA training, so they apply, save and load like any other
CatBoost model. Split noise (`random_strength`) follows CUDA: one draw per
feature per level, with the Cosine score.

Covered: RMSE, Logloss, CrossEntropy, MAE, Quantile, MAPE, LogCosh, Huber,
Expectile, Lq, Poisson, Tweedie and other one-dimensional per-object losses;
numeric, one-hot and CTR categorical features (Borders, Buckets, FeatureFreq)
up to any `max_ctr_complexity`; text and embedding features (through
CatBoost's feature estimators, computed on the CPU); object weights, a
one-dimensional baseline, evaluation sets, early stopping and custom metrics;
bootstrap No, Bayesian, Bernoulli, Poisson and MVS; Newton, Gradient and Exact
leaves with several estimation iterations and backtracking; Cosine and L2
scores; depth 1 to 16. Deep trees keep a bounded number of histogram slots and
run their last levels in tiles of leaves, which changes memory use but not
results. Numeric features may have more than 255 borders: like CUDA, such a
feature is stored as several byte columns of up to 255 borders each. Columns
with two bins (bag-of-words tokens of text features, binary features) are
stored one bit per value, and only their set bits are added to the
histograms. With CTR feature combinations, the next level's histograms of the
existing columns run on the GPU while the CPU fills the new CTR columns, and
each new block of columns is submitted as soon as it is filled
(`CATBOOST_METAL_FAST_OVERLAP=0` runs the two one after the other; the model
is the same either way).

The fast engine scales gradients and weights separately to a maximum magnitude
of 2^17. Below 128 units it uses seeded stochastic rounding. At or above that
threshold it rounds to nearest. The general engine takes over when more than
1% of positive input weights fall below one unit, or when more than 1% fall
below 128 units and those weights average less than eight units. For RMSE it
also takes over if a majority of nonzero initial weighted residuals fall below
one unit. These checks precede sampling and later boosting iterations.
Extreme ranges can still reduce accuracy on either engine.

For equal split scores and per-feature score noise, the fast engine uses
column order before bit packing. Numeric columns (including slices of wide
features) come first, followed by offline estimated and one-hot columns,
then online estimated columns and generated CTRs. Wide float slices share
one score noise draw. This can differ from raw
input order across feature types and from CPU tie-breaking.

`grow_policy="Lossguide"` (up to 16384 leaves) grows each tree leaf by leaf:
the leaf with the best split is split next, the histogram of the smaller child
is built (on the GPU for large leaves, on the host for small ones) and its
sibling is the parent minus that child. The split search runs on the host in
double precision. NewtonL2 and NewtonCosine scores are supported here (the
second derivative replaces the row weight; for MAE, Quantile, MAPE and
LogLinQuantile, which have no curvature, they equal L2 and Cosine). As on
CUDA, leaf-wise trees use simple CTRs only (no feature combinations), a leaf
is split only while it holds more than `min_data_in_leaf` rows, and split-score
noise has no effect.

Split scores are accumulated with compensated sums on the GPU and combined in
double on the host, and gradients and weights are quantized with randomized
rounding when their typical value is small relative to the largest one, so
heavy-tailed gradients and very uneven object weights keep their influence.

Categorical details follow the CUDA trainer: CTR borders are spread over the
range of the CTR values (exact range for simple CTRs, sampled range for
combinations) rather than over 0..1; `model_size_reg` weights CTR scores by
the size of the table they would add, with CUDA's doc-parallel rules when
there are no combinations and its feature-parallel rules otherwise; and
`counter_calc_method="Full"` counts evaluation rows during training. One known
difference: FeatureFreq counts rows and ignores object weights.

Not covered, and therefore trained by the general engine: Ordered boosting,
Depthwise and Region trees, multiclass and multi-target objectives, ranking
and pairwise objectives, grouped data, NewtonL2 and NewtonCosine scores with
symmetric trees, Armijo backtracking, Langevin, meta-L2 regularization, feature
penalties, initial models, snapshots, and CTR combinations with
`data_partition="DocParallel"`.

With deterministic options (`bootstrap_type="No"`, `random_strength=0`, equal
`border_count`) numeric training reproduces CPU and CUDA metric curves. With
categorical features the permutations and CTR quantization differ, so quality
is statistically equivalent rather than identical.

Environment variables:

| Variable | Effect |
| --- | --- |
| `CATBOOST_METAL_ENGINE=legacy` | Always use the general engine. |
| `CATBOOST_METAL_FAST_PROFILE=1` | Print a per-phase profile, or the reason the fast engine was not used, to stderr. |
| `CATBOOST_METAL_FAST_GPU_PROFILE=1` | Also split GPU time into full histograms, child histograms and scoring (slower). |
| `CATBOOST_METAL_FAST_MAX_SLOTS=N` | Cap histogram slots (testing the tiled deep levels). |
| `CATBOOST_METAL_FAST_BLOCK_WORDS=N` | Packed words per tree-CTR block (default 4). |
| `CATBOOST_METAL_FAST_MAX_BLOCK_BYTES=N` | Cap the bytes of one feature block buffer (testing blocks split across buffers). |
| `CATBOOST_METAL_FAST_GREEDY_GPU_WORK=N` | Rows x features from which a Lossguide leaf is histogrammed on the GPU (default 400000; 0 = always GPU). |

Models trained by this engine carry `metal_engine=fast` in their metadata.
`tests/test_native_fast_engine.py` holds its acceptance checks and
`tests/test_native_cuda_parity.py` the configurations that CUDA trains and the
general engine once refused or trained badly. The other test
files are white-box checks of the general engine, so `tests/conftest.py` pins
them to it; `CATBOOST_METAL_TEST_ENGINE=auto` runs them with automatic routing
(tests that compare a general-engine run bit for bit with a plain run then
differ by design).

## Differences from CUDA training

Found by running one option matrix (31 datasets, every supported loss, tree
structure and a sweep of options, about 2,800 runs) on Metal, on CUDA
(CatBoost 1.2.5, RTX 3080) and on the CPU:

- Accepted like CUDA: every `YetiRank` mode (CUDA trains the classic objective
  for all of them, and so does Metal, with a warning); YetiRank and
  YetiRankPairwise relevance labels outside [0, 1]; `gpu_ram_part` and
  `pinned_memory_size` (ignored: Metal uses unified memory); multi-target
  objectives with categorical features (CTRs use the first target column);
  more than 255 borders per numeric feature on both engines (each such
  feature becomes several byte columns of up to 255 borders, as on CUDA; text
  and embedding features keep at most 255 borders each, where CUDA can stop
  with "too many borders").
- RMSEWithUncertainty starts from the optimal constant (mean, half the log
  variance) as CPU and CUDA do, and Depthwise/Lossguide/Region trees for MAE,
  Quantile, MAPE and LogLinQuantile use the L2/Cosine score (the Newton scores
  have no weights for these losses and produced constant trees).
- Metal trains some configurations that CUDA 1.2.5 rejects or crashes on:
  Depthwise/Lossguide/Region trees for MAE, MAPE, Quantile and LogLinQuantile,
  Region trees for multi-dimensional objectives, and LogCosh.
- Ignored like CUDA, with a warning: `max_ctr_complexity` above 1 for
  multi-dimensional objectives, for Depthwise/Lossguide/Region trees and for
  PairLogitPairwise, YetiRankPairwise and QueryCrossEntropy (CUDA builds
  feature combinations only for symmetric scalar trees; models it trains for
  these objectives hold single-feature CTRs whatever the setting, checked on
  CatBoost 1.2.5 with an RTX 3080), and `data_partition="FeatureParallel"` for
  multi-dimensional objectives. The CPU trainer does build combinations in
  these cases.
- Defaults that differ: with categorical features the general engine keeps
  `max_ctr_complexity=1` unless it is set, while the fast engine uses CatBoost's
  default of 4.
- PairLogitPairwise and YetiRankPairwise read their split candidates from
  per-column pair histograms: every pair is added once per feature column
  (exact integer sums, so results do not depend on thread order), and all
  candidates of the column come from prefix sums. On a 34058-row ranking test
  set, 40 trees of depth 6 with the default 32 borders take 1.5 s for either
  objective (RTX 3080: 2.2 s and 3.3 s). With `border_count=1024` they take
  about 21 s against 3.2 s and 4.0 s on the RTX 3080: the per-candidate matrix
  solve remains. `CATBOOST_METAL_PAIRWISE_HISTOGRAMS=0` restores the
  per-candidate reduction (same models, 4 to 8 times slower), and
  `CATBOOST_METAL_PAIRWISE_SORTED_TILES=1` the original per-tile sort. The
  histograms use a scratch buffer of 64 MiB, at most 384 MiB; a feature
  column that needs more at a deep level falls back to the per-candidate
  reduction for that level.
- Much slower than CUDA: QueryCrossEntropy, whose candidates are still reduced
  one by one. On a 34058-row ranking test set, 40 trees of depth 6 take about
  58 s against 2.6 to 2.9 s on the RTX 3080 (about 20 times).
- Also slower than CUDA and the CPU: Ordered boosting combined with CTR
  feature combinations (`max_ctr_complexity` above 1), which rebuilds its
  permutation histories on every appended combination.
- Not supported: more than one GPU device. YetiRankPairwise with MVS trains
  without sampling, as on CUDA.

Lossguide and Region trees on the general engine (multiclass, multi-target,
ranking objectives) build histograms only for the two leaves of the latest
split and keep every other leaf's best split; with split-score noise
(`random_strength` and a Cosine score) all leaves are still rebuilt each round.

### Categorical interactions: GPU training against CPU training

GPU training, on CUDA and on Metal alike, is not the same algorithm as CPU
training for categorical features (different CTR types and a different
ordering scheme), and on some data CPU training is clearly better. On
synthetic data whose target depends on the parity of two categorical
features (4097 rows, 12 categorical features of 11 values, 35 trees of depth
6, `max_ctr_complexity=3`, six datasets), the mean validation RMSE was 0.357
for CPU training, 0.602 for CUDA on an RTX 3080, 0.607 for the Metal fast
engine and 0.542 for the Metal general engine. The gap to CPU stayed with
`model_size_reg=0`, `random_strength=0`, no bootstrap, and 150 trees (0.155
against 0.266). Metal follows CUDA here; when a model depends on such
interactions, compare with CPU training.

## Measured speed

Seconds per boosting iteration (marginal, from a short and a long run) on an
Apple M6 with 32 GB, against CatBoost 1.2.5 on an RTX 3080 and against the
same Mac's CPU. Holdout metrics agree between the three within the usual
GPU-versus-CPU differences.

Plain boosting, symmetric trees (fast engine):

| Data | Metal | RTX 3080 | Mac CPU |
| --- | ---: | ---: | ---: |
| 900k rows x 50 numeric, depth 6 | 0.015 | 0.009 | 0.013 |
| 900k rows x 50 numeric, depth 10 | 0.024 | 0.021 | 0.054 |
| 450k rows, 24 features with categorical, depth 8, CTR combinations | 0.070 | 0.086 | 0.129 |
| same, `max_ctr_complexity=1` | 0.016 | 0.027 | 0.031 |
| 180k rows with text features, depth 6 | 0.013 | 0.066 | 0.011 |
| 165k rows x 199 features (119 categorical), depth 12, CTR complexity 4 | 0.233 | 0.372 | 0.468 |
| 825k rows x 199 features (119 categorical), depth 12, CTR complexity 4 | 0.96 | 0.69 | 2.47 |

Other modes, 270k rows, 60 iterations (fast engine for Lossguide and Logloss,
general engine for the rest):

| Mode | Metal | RTX 3080 |
| --- | ---: | ---: |
| Lossguide, numeric | 0.013 | 0.183 |
| Lossguide, categorical | 0.023 | 0.267 |
| Depthwise, numeric | 0.015 | 0.011 |
| Depthwise, categorical | 0.081 | 0.026 |
| Ordered boosting, numeric | 0.071 | 0.051 |
| Ordered boosting, categorical | 0.094 | 0.057 |
| MultiClass, numeric | 0.069 | 0.017 |
| MultiClass, categorical | 0.332 | 0.035 |
| MultiRMSE / RMSEWithUncertainty | 0.033 | 0.014 |
| YetiRank, numeric | 0.007 | 0.001 |
| YetiRank, categorical | 0.033 | 0.013 |
| PairLogit | 0.137 | 0.013 |
| QuerySoftMax | 0.170 | 0.062 |

The general engine is correct for these modes but is not tuned to the level
of the fast engine: multiclass, PairLogit and categorical Depthwise training
are several times slower per iteration than on an RTX 3080.

## Architecture and limits

Persistent sessions retain GPU buffers across trees. Stable incremental row
partitions feed banked threadgroup histograms; smaller-child computation and
sibling subtraction reuse parent statistics. GPU reductions select split
winners. Compensated partition/leaf and prediction sums improve accuracy,
while mixed-precision CUDA parity remains unproven for close scores.

The integrated native source supports Plain DocParallel symmetric trees through
depth 16, twelve scalar losses, six vector families and all seven connected
grouped objectives. Symmetric Plain and Ordered FeatureParallel support scalar
losses, QueryRMSE, QuerySoftMax, PairLogit, classic YetiRank, Combination and
custom per-object shaders. Numeric/one-hot/simple CTR Depthwise, Lossguide and
Region cover the CUDA-registered scalar/vector/query objectives, now including
classic YetiRank. In the development source, the scalar training workspace and
native input preparation use half the device's recommended working set, with a
1 GiB fallback when Metal supplies no recommendation. Each allocation must
also fit the device's maximum buffer length. Other trainers retain their own
limits. Plain FeatureParallel stores new dynamic CTR columns in packed segments
for each permutation. Capacity therefore depends on the encoded columns, their
bin counts and the number of histories. The existing 512 MiB output limit,
2²⁴-row bound still applies; a numeric feature with more than 255 borders
occupies one byte column per 255 borders.

Native and standalone Ordered retain complete prefix cursors and whole-group
histories for the supported scalar/query/ranking objectives. Public
Ordered+Exact remains rejected like CUDA. Registered native Simple paths include
scalar/query, all six symmetric vector families and greedy trainers; classic
YetiRank retains its required Newton method. DocParallel exports sampled weak
statistics, while FeatureParallel performs one Gradient leaf step. The scalar
and greedy templates have distinct empty/signed-weight rules. Explicit Simple
also activates native routing for the standalone symmetric scalar/vector and
registered diagonal-query paths. Existing full-matrix Simple, implicit or
explicit, keeps its direct runtime unless another new option selects native
routing; existing defaults and snapshots are preserved. See
[API_OPTIONS_PORT.md](API_OPTIONS_PORT.md) for these distinctions and
[TRAINING_MODES_PORT.md](TRAINING_MODES_PORT.md) for preceding training-mode scope.

Native symmetric Plain/Ordered FeatureParallel connects compound CTRs to the
registered scalar/query/ranking objectives and Combination/custom targets, with
Sample/Group histories, retained P1/P4 grids, exact snapshots and standard model
tables. Set `max_ctr_complexity=2` or `3`; see
[COMPOUND_CTR_PORT.md](COMPOUND_CTR_PORT.md) for the categorical machinery and its
preceding checkpoint, and [TRAINING_MODES_PORT.md](TRAINING_MODES_PORT.md) for
the preceding objective coverage. The standalone frontend now exposes the
registered Plain/Ordered FeatureParallel categorical routes through native
training. Full-matrix, vector and greedy training retain their partition
boundaries and do not use that compound scheduler.

Normalization, ridge and Meta-L2 follow their separate source consumers;
accepting an option in a source no-op mode does not add another algorithm.
Explicit Langevin is connected for registered scalar/query/vector training,
with shared host event seeds and bounded snapshot replay. Full-matrix objectives
reject Langevin even at zero temperature. Positive temperature alone does not
activate it. Metal preserves its published Plain/complexity-one defaults and
implicit Simple default for YetiRankPairwise; automatic-prior initialization and
dynamic CTR feature-weight aliasing have documented corrections.

[Numerical agreement](../../Kanban/05-numerical-agreement.md) remains deferred,
as does [scale/performance validation](../../Kanban/06-scale-and-performance.md)
given the available 18 GB M3 Pro and missing comparison hardware. CUDA device
RNG, tied split behavior and complete memory accounting remain unresolved.

The separate [model-based feature analysis command](MODEL_BASED_EVAL_PORT.md)
restarts Metal's random-state helpers for each experiment; CUDA retains a shared
generator across experiments. Vector prefixes replay rounded float32 leaf
increments, which can differ from live fused updates and change tied CTR
choices. Both limitations remain in card 5. Full CUDA feature, numerical and
performance parity is not established.
The [source map](CUDA_PORT.md) explains correspondence and precision differences;
[BOOTSTRAP_PORT.md](BOOTSTRAP_PORT.md) records sampling semantics.
[PORT_REVIEW.md](PORT_REVIEW.md) preserves the earlier dated review; use
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) for current status.

## Historical feature and optimization reports

The following reports preserve earlier accepted milestones. Their release
counts and installation statements apply to the named checkpoint; current
source scope and accepted release evidence are described above.

Native and standalone greedy training accept one-hot categories for all
eleven registered scalar losses; see [GREEDY_ONE_HOT_PORT.md](GREEDY_ONE_HOT_PORT.md).
All seven connected grouped objectives accept native simple CTR P4, including
YetiRankPairwise; its explicit Metal dataset streams remain distinct from
complete CUDA GPU random-buffer consumption.

Native greedy training now accepts all four simple CTR types with P1/P4
dataset cursors and exact snapshots; see [GREEDY_CTR_PORT.md](GREEDY_CTR_PORT.md).
Standalone scalar greedy estimators also accept Borders/FeatureFreq CTRs.

Standalone greedy estimators now accept Borders/FeatureFreq CTRs with P1–P64
and complete snapshot recovery; see [STANDALONE_GREEDY_CTR_PORT.md](STANDALONE_GREEDY_CTR_PORT.md).

Native `task_type="GPU"` now supports MultiClass, MultiClassOneVsAll and
RMSEWithUncertainty with Depthwise/Lossguide/Region, including categories and
exact recovery. Standalone estimators now support these same three vector greedy
objectives, numeric/one-hot/CTR inputs, GPU evaluation and all-permutation
optimizer snapshots. See [VECTOR_GREEDY_PORT.md](VECTOR_GREEDY_PORT.md).

Host validation allocation overhead has been removed while retaining input and
overflow checks. Measured evaluator and native fit results are recorded in
[VALIDATION_FASTPATH.md](VALIDATION_FASTPATH.md); both extensions and all CLI
acceptance paths have been rebuilt and verified.

Scalar Ordered simple CTR training is connected through native and standalone APIs.
[ORDERED_CTR_PORT.md](ORDERED_CTR_PORT.md) records per-history feature banks,
Sample/Group histories, static FeatureParallel penalties and exact recovery.

QueryRMSE/QuerySoftMax now also support Depthwise, Lossguide and Region in
native and standalone APIs. [GREEDY_QUERY_PORT.md](GREEDY_QUERY_PORT.md)
records whole-query projection, CTR dataset cursors and exact recovery.

Greedy PairLogit now supports Depthwise, Lossguide and Region through native
CatBoost and standalone Metal APIs. Native one-hot/simple CTR permutations,
unlabeled supplied-pair Pools, metrics, model readers and exact snapshot
continuation are accepted. [GREEDY_PAIRLOGIT_PORT.md](GREEDY_PAIRLOGIT_PORT.md)
records the installed release, numerical fix and full validation evidence.

Classic YetiRank now joins those greedy policies in both interfaces, and
QueryRMSE/QuerySoftMax/PairLogit/YetiRank connect Ordered query histories and
native Plain FeatureParallel training. Native Combination and custom shaders
retain baselines, initial models, callbacks, metrics, exact snapshots and ordinary
CBM/JSON export. [TRAINING_MODES_PORT.md](TRAINING_MODES_PORT.md) records the
accepted matrix and the explicit corrections to pinned CUDA source defects.

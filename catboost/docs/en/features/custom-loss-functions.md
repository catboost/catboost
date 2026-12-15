# User-defined metrics

A custom Python object can be set as a value for the training metric.

{% include [feature-importance-classes-params-can-be-used-for-train](../_includes/work_src/reusage-common-phrases/classes-params-can-be-used-for-train.md) %}

**{{ features__table__title__python__class }}**
- [CatBoost](../concepts/python-reference_catboost.md)
- [CatBoostClassifier](../concepts/python-reference_catboostclassifier.md)
- [CatBoostRegressor](../concepts/python-reference_catboostregressor.md)


**{{ features__table__title__python__parameters }}**

`--loss-function`

**{{ features__table__title__python__description }}**

A custom python object can be set as the value of this parameter (see an [example](../concepts/python-usages-examples.md)).

## Command-line binary

The command-line binary does not load custom objectives or metrics from Python objects. To use a custom implementation with the CLI:

1. Implement the metric in `TUserDefinedPerObjectMetric` or `TUserDefinedQuerywiseMetric`, or the objective in `TUserDefinedPerObjectError` or `TUserDefinedQuerywiseError`.
2. Rebuild the CatBoost CLI binary with those changes.
3. Set `eval_metric` or `loss_function` to `UserPerObjMetric` or `UserQuerywiseMetric`, depending on the implementation.

See the [custom metric tutorial](https://github.com/catboost/tutorials/blob/master/custom_loss/custom_metric_tutorial.md) for example implementations.

The Python API can pass custom objective and metric objects directly without rebuilding the binary.


{% include [python-reference_catboost_predict](python-reference_catboost_predict.md) %}

## Ranking within groups

`CatBoostRanker.predict` returns one raw score per input row. You can score rows from multiple groups in one call. Prediction only uses feature values, including when the input is a `Pool`. Keep the group IDs in input order and sort each group by decreasing score to obtain its ranking.

In this example, `model` is a trained `CatBoostRanker`, `X` contains the feature rows, and `group_ids` contains one group ID per row of `X`.

```python
scores = model.predict(X)
ranked_indices_by_group = {}
for index, group_id in enumerate(group_ids):
    ranked_indices_by_group.setdefault(group_id, []).append(index)

for indices in ranked_indices_by_group.values():
    indices.sort(key=lambda index: scores[index], reverse=True)
```

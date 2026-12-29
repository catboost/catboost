import numpy as np
import pytest

from catboost import Pool


@pytest.mark.parametrize("labels", [
    [0.25, 0.5, 1.25, 2.5],
    [0, 1, 0, 1],
    ["a", "b", "a", "b"],
])
def test_quantized_pool_resource_labels(tmp_path, labels):
    pool = Pool(np.array([[0.0], [1.0], [2.0], [3.0]]), label=labels)
    pool.quantize()
    path = tmp_path / "pool.quantized"
    pool.save(str(path))
    restored = Pool("quantized://" + str(path))
    np.testing.assert_equal(restored.get_label(), pool.get_label())

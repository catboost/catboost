
Predictions for the given dataset.

The return value type depends on the number of input objects:

- Single object — The returned value depends on the specified value of the `prediction_type` parameter:
    - {{ prediction-type--RawFormulaVal }} — A scalar for a model with one raw score per object. For multiclass classification, a one-dimensional {{ python-type__np_ndarray }} with one raw score per class, in `classes_` order.

    - {{ prediction-type--Class }} — Class label.

    - {{ prediction-type--Probability }} — One-dimensional {{ python-type__np_ndarray }} with the probability for every class.

- Multiple objects — The returned value depends on the specified value of the `prediction_type` parameter:
    - {{ prediction-type--RawFormulaVal }} — A one-dimensional {{ python-type__np_ndarray }} for a model with one raw score per object. For multiclass classification, a two-dimensional {{ python-type__np_ndarray }} of shape `(number_of_objects, number_of_classes)`, even for a one-row batch. The columns follow `classes_` order.

    - {{ prediction-type--Class }} — One-dimensional {{ python-type__np_ndarray }} of class label (one for each object).

    - {{ prediction-type--Probability }} — Two-dimensional {{ python-type__np_ndarray }} of shape `(number_of_objects, number_of_classes)` with the probability for every class for each object.


|Parameter|Possible types| Description|Default value|
|---------|--------------|------------|-------------|
|onnx_graph_name| {{ python-type--string }}| The `name` property of [onnx Graph](https://github.com/onnx/onnx/blob/master/docs/IR.md#graphs) that represents the {{ product }} model application.|Not set|
|onnx_domain| {{ python-type--string }}| The `domain` component of [onnx Model](https://github.com/onnx/onnx/blob/master/docs/IR.md#models).| Not set|
|onnx_model_version|{{ data-type__Integer }}| The `model_version` component of [onnx Model](https://github.com/onnx/onnx/blob/master/docs/IR.md#models).| Not set|
|onnx_doc_string| {{ python-type--string }}| The `doc_string` component of [onnx Model](https://github.com/onnx/onnx/blob/master/docs/IR.md#models).| Not set|
|onnx_use_tree_ensemble| Boolean | Export symmetric numeric models for scalar regression or binary classification with the `ai.onnx.ml` opset 5 `TreeEnsemble` operator. Requires a runtime that implements this operator.| False |

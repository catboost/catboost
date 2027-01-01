#include "onnx_helpers.h"

#include <catboost/libs/model/model_build_helper.h>
#include <catboost/libs/cat_feature/cat_feature.h>
#include <catboost/libs/helpers/exception.h>
#include <catboost/private/libs/labels/helpers.h>
#include <catboost/private/libs/options/enum_helpers.h>
#include <catboost/private/libs/options/json_helper.h>
#include <catboost/private/libs/options/loss_description.h>
#include <catboost/private/libs/options/class_label_options.h>

#include <library/cpp/svnversion/svnversion.h>

#include <contrib/libs/onnx/onnx/common/constants.h>
#include <google/protobuf/repeated_field.h>

#include <util/generic/array_ref.h>
#include <util/generic/hash_set.h>
#include <util/generic/mapfindptr.h>
#include <util/generic/string.h>
#include <util/generic/vector.h>
#include <util/generic/utility.h>
#include <util/generic/xrange.h>
#include <util/generic/ymath.h>
#include <util/string/cast.h>
#include <util/string/join.h>
#include <util/system/compiler.h>
#include <util/system/yassert.h>

#include <cmath>
#include <initializer_list>
#include <limits>
#include <numeric>


using ENanValueTreatment = TFloatFeature::ENanValueTreatment;
using EType = NCB::NOnnx::TOnnxNode::EType;
using TModeNode = NCB::NOnnx::TOnnxNode::TTreeNodeBehaviorToOnnxTreeNodeMode;

const TString TModeNode::BRANCH_LEQ = "BRANCH_LEQ";
const TString TModeNode::BRANCH_LT = "BRANCH_LT";
const TString TModeNode::BRANCH_GTE = "BRANCH_GTE";
const TString TModeNode::BRANCH_GT = "BRANCH_GT";
const TString TModeNode::BRANCH_EQ = "BRANCH_EQ";
const TString TModeNode::BRANCH_NEQ = "BRANCH_NEQ";
const TString TModeNode::LEAF = "LEAF";

void NCB::NOnnx::InitMetadata(
    const TFullModel& model,
    const NJson::TJsonValue& userParameters,
    onnx::ModelProto* onnxModel,
    bool useTreeEnsemble) {

    onnxModel->set_ir_version(useTreeEnsemble ? 10 : 3);

    onnx::OperatorSetIdProto* opset = onnxModel->add_opset_import();
    opset->set_domain(onnx::AI_ONNX_ML_DOMAIN);
    opset->set_version(useTreeEnsemble ? 5 : 2);

    if (useTreeEnsemble || !model.ModelTrees->GetOneHotFeatures().empty()) {
        // Standard-domain operators handle numeric outputs and categorical input concatenation.
        auto* standardOpset = onnxModel->add_opset_import();
        standardOpset->set_domain("");
        standardOpset->set_version(useTreeEnsemble ? 11 : 7);
    }

    onnxModel->set_producer_name("CatBoost");
    onnxModel->set_producer_version(PROGRAM_VERSION);

    if (userParameters.Has("onnx_domain")) {
        onnxModel->set_domain(userParameters["onnx_domain"].GetStringSafe());
    }
    if (userParameters.Has("onnx_model_version")) {
        onnxModel->set_model_version(userParameters["onnx_model_version"].GetIntegerSafe());
    }
    if (userParameters.Has("onnx_doc_string")) {
        onnxModel->set_doc_string(userParameters["onnx_doc_string"].GetStringSafe());
    }

    for (const auto& [key, value] : model.ModelInfo) {
        CB_ENSURE_INTERNAL(
            key != "cat_features",
            "model metadata contains 'cat_features' key, but it is reserved for categorical features indices"
        );

        onnx::StringStringEntryProto* metadata_prop = onnxModel->add_metadata_props();
        metadata_prop->set_key(key);
        metadata_prop->set_value(value);
    }

    // If categorical features are present save cat_features to metadata_props as well
    if (!model.ModelTrees->GetCatFeatures().empty()) {
        TVector<int> catFeaturesIndices;
        for (const auto& catFeature : model.ModelTrees->GetCatFeatures()) {
            catFeaturesIndices.push_back(catFeature.Position.FlatIndex);
        }

        onnx::StringStringEntryProto* catFeaturesProp = onnxModel->add_metadata_props();
        catFeaturesProp->set_key("cat_features");
        catFeaturesProp->set_value(JoinSeq(",", catFeaturesIndices));
    }
}


static bool IsClassifierModel(const TFullModel& model) {
    if (model.ModelTrees->GetDimensionsCount() > 1) { // multiclass
        return true;
    }

    if (const auto* modelInfoParams = MapFindPtr(model.ModelInfo, "params")) {
        NJson::TJsonValue paramsJson = ReadTJsonValue(*modelInfoParams);

        if (paramsJson.Has("loss_function")) {
            NCatboostOptions::TLossDescription modelLossDescription;
            modelLossDescription.Load(paramsJson["loss_function"]);

            if (IsClassificationObjective(modelLossDescription.LossFunction)) {
                return true;
            }
        }
    }

    return false;
}


/*
 * TLabelContainer is either TVector<TJsonValue> or TJsonArray
 * call with non-empty classLabels only
 * only one of classLabelsInt64 or classLabelsString returned nonempty
 */
template <class TLabelContainer>
static void GetClassLabelsImpl(
    const TLabelContainer& classLabels,
    TVector<i64>* classLabelsInt64,
    TVector<TString>* classLabelsString) {

    CB_ENSURE(!classLabels.empty(), "Class labels are missing");

    classLabelsInt64->clear();
    classLabelsString->clear();

    switch (classLabels.begin()->GetType()) {
        case NJson::JSON_INTEGER:
            classLabelsInt64->reserve(classLabels.size());
            for (const NJson::TJsonValue& classLabel : classLabels) {
                classLabelsInt64->push_back(classLabel.GetInteger());
            }
            break;
        case NJson::JSON_DOUBLE:
            CB_ENSURE(false, "ONNX format does not support floating-point labels");
        case NJson::JSON_STRING:
            classLabelsString->reserve(classLabels.size());
            for (const NJson::TJsonValue& classLabel : classLabels) {
                classLabelsString->push_back(NCB::ClassLabelToString(classLabel));
            }
            break;
        default:
            CB_ENSURE(false, "Unexpected label type");
    }
}

// only one of classLabelsInt64 or classLabelsString returned nonempty
static void GetClassLabels(
    const TFullModel& model,
    TVector<i64>* classLabelsInt64,
    TVector<TString>* classLabelsString) {

    classLabelsInt64->clear();
    classLabelsString->clear();

    const TVector<NJson::TJsonValue> classLabels = model.GetModelClassLabels();
    if (!classLabels.empty()) {
        GetClassLabelsImpl(classLabels, classLabelsInt64, classLabelsString);
    }
}


static void InitValueInfo(
    const TString& name,
    google::protobuf::int32 elemType,
    TMaybe<google::protobuf::int64> secondDim,
    onnx::ValueInfoProto* valueInfo) {

    valueInfo->set_name(name);

    onnx::TypeProto* featuresType = valueInfo->mutable_type();
    onnx::TypeProto_Tensor* tensorType = featuresType->mutable_tensor_type();
    tensorType->set_elem_type(elemType);
    onnx::TensorShapeProto* tensorShape = tensorType->mutable_shape();
    tensorShape->add_dim()->set_dim_param("N");
    if (secondDim) {
        tensorShape->add_dim()->set_dim_value(*secondDim);
    }
}


inline void SetAttributeValue(float f, onnx::AttributeProto* attribute) {
    attribute->set_type(onnx::AttributeProto_AttributeType_FLOAT);
    attribute->set_f(f);
}

inline void SetAttributeValue(google::protobuf::int64 i, onnx::AttributeProto* attribute) {
    attribute->set_type(onnx::AttributeProto_AttributeType_INT);
    attribute->set_i(i);
}

inline void SetAttributeValue(const TString& s, onnx::AttributeProto* attribute) {
    attribute->set_type(onnx::AttributeProto_AttributeType_STRING);
    attribute->set_s(s);
}

inline void SetAttributeValue(TConstArrayRef<google::protobuf::int64> ints, onnx::AttributeProto* attribute) {
    attribute->set_type(onnx::AttributeProto_AttributeType_INTS);
    for (auto i : ints) {
        attribute->add_ints(i);
    }
}

inline void SetAttributeValue(TConstArrayRef<TString> strings, onnx::AttributeProto* attribute) {
    attribute->set_type(onnx::AttributeProto_AttributeType_STRINGS);
    for (const auto& s : strings) {
        attribute->add_strings(s);
    }
}

inline void SetAttributeValue(TConstArrayRef<float> floats, onnx::AttributeProto* attribute) {
    attribute->set_type(onnx::AttributeProto_AttributeType_FLOATS);
    for (auto f : floats) {
        attribute->add_floats(f);
    }
}


template <class T>
static void AddAttribute(
    const TString& name,
    const T& value,
    onnx::NodeProto* node) {

    onnx::AttributeProto* attribute = node->add_attribute();
    attribute->set_name(name);
    SetAttributeValue(value, attribute);
}


static void AddClassLabelsAttribute(
    const TVector<i64>& classLabelsInt64,
    const TVector<TString>& classLabelsString,
    onnx::NodeProto* node) {

    if (!classLabelsInt64.empty()) {
        AddAttribute("classlabels_int64s", classLabelsInt64, node);
    } else {
        AddAttribute("classlabels_strings", classLabelsString, node);
    }
}

static void InitProbabilitiesOutput(
    const TString& name,
    google::protobuf::int32 mapKeysType,
    onnx::ValueInfoProto* output) {

    output->set_name(name);

    onnx::TypeProto* featuresType = output->mutable_type();
    onnx::TypeProto_Sequence* sequenceType = featuresType->mutable_sequence_type();
    onnx::TypeProto* sequenceElementType = sequenceType->mutable_elem_type();

    onnx::TypeProto_Map* mapElement = sequenceElementType->mutable_map_type();
    mapElement->set_key_type(mapKeysType);
    mapElement->mutable_value_type()->mutable_tensor_type()->set_elem_type(onnx::TensorProto_DataType_FLOAT);
}


struct TTreesAttributes {
    // TreeEnsembleClassifier only
    onnx::AttributeProto* class_ids;
    onnx::AttributeProto* class_nodeids;
    onnx::AttributeProto* class_treeids;
    onnx::AttributeProto* class_weights;

    // TreeEnsembleRegressor only
    onnx::AttributeProto* target_ids;
    onnx::AttributeProto* target_nodeids;
    onnx::AttributeProto* target_treeids;
    onnx::AttributeProto* target_weights;

    onnx::AttributeProto* base_values;  // can be nullptr if model has no bias.
    onnx::AttributeProto* nodes_falsenodeids;
    onnx::AttributeProto* nodes_featureids;
    onnx::AttributeProto* nodes_hitrates;
    onnx::AttributeProto* nodes_missing_value_tracks_true;
    onnx::AttributeProto* nodes_modes;
    onnx::AttributeProto* nodes_nodeids;
    onnx::AttributeProto* nodes_treeids;
    onnx::AttributeProto* nodes_truenodeids;
    onnx::AttributeProto* nodes_values;

public:
    TTreesAttributes(
        bool isClassifierModel,
        bool hasBias,
        google::protobuf::RepeatedPtrField<onnx::AttributeProto>* treesNodeAttributes) {

#define GET_ATTR(attr, attr_type_suffix) \
        attr = treesNodeAttributes->Add(); \
        attr->set_name(#attr); \
        attr->set_type(onnx::AttributeProto_AttributeType_##attr_type_suffix);

        if (isClassifierModel) {
            GET_ATTR(class_ids, INTS);
            GET_ATTR(class_nodeids, INTS);
            GET_ATTR(class_treeids, INTS);
            GET_ATTR(class_weights, FLOATS);

            target_ids = nullptr;
            target_nodeids = nullptr;
            target_treeids = nullptr;
            target_weights = nullptr;
        } else {
            class_ids = nullptr;
            class_nodeids = nullptr;
            class_treeids = nullptr;
            class_weights = nullptr;

            GET_ATTR(target_ids, INTS);
            GET_ATTR(target_nodeids, INTS);
            GET_ATTR(target_treeids, INTS);
            GET_ATTR(target_weights, FLOATS);
        }

        if (hasBias) {
            GET_ATTR(base_values, FLOATS);
        }
        GET_ATTR(nodes_falsenodeids, INTS);
        GET_ATTR(nodes_featureids, INTS);
        GET_ATTR(nodes_hitrates, FLOATS);
        GET_ATTR(nodes_missing_value_tracks_true, INTS);
        GET_ATTR(nodes_modes, STRINGS);
        GET_ATTR(nodes_nodeids, INTS);
        GET_ATTR(nodes_treeids, INTS);
        GET_ATTR(nodes_truenodeids, INTS);
        GET_ATTR(nodes_values, FLOATS);

#undef GET_ATTR
    }

    TTreesAttributes(
        const bool isClassifierModel,
        google::protobuf::RepeatedPtrField<onnx::AttributeProto>& attributes) {

#define SET_ATTR(attr, new_attr) \
        if (new_attr.name() == #attr) { \
            attr = &new_attr; \
        }

        if (isClassifierModel) {
            target_ids = nullptr;
            target_nodeids = nullptr;
            target_treeids = nullptr;
            target_weights = nullptr;
        } else {
            class_ids = nullptr;
            class_nodeids = nullptr;
            class_treeids = nullptr;
            class_weights = nullptr;
        }
        base_values = nullptr;

        for (auto& attribute : attributes) {
            if (isClassifierModel) {
                SET_ATTR(class_ids, attribute);
                SET_ATTR(class_nodeids, attribute);
                SET_ATTR(class_treeids, attribute);
                SET_ATTR(class_weights, attribute);
            } else {
                SET_ATTR(target_ids, attribute);
                SET_ATTR(target_nodeids, attribute);
                SET_ATTR(target_treeids, attribute);
                SET_ATTR(target_weights, attribute);
            }

            SET_ATTR(base_values, attribute);
            SET_ATTR(nodes_falsenodeids, attribute);
            SET_ATTR(nodes_featureids, attribute);
            SET_ATTR(nodes_hitrates, attribute);
            SET_ATTR(nodes_missing_value_tracks_true, attribute);
            SET_ATTR(nodes_modes, attribute);
            SET_ATTR(nodes_nodeids, attribute);
            SET_ATTR(nodes_treeids, attribute);
            SET_ATTR(nodes_truenodeids, attribute);
            SET_ATTR(nodes_values, attribute);
        }
#undef SET_ATTR
    }
};


/*
 * Categorical features in ONNX-ML export.
 *
 * ONNX-ML TreeEnsemble* operators accept a single float tensor as input, so categorical features are
 * handled in the same way as in PMML export:
 *  - each categorical feature used in one-hot splits gets its own string input;
 *  - a LabelEncoder node maps its string values to indices in TOneHotFeature::Values (as floats),
 *    values not seen during training are mapped to -1 so they do not match any split;
 *  - a Concat node joins the numerical features tensor and the encoded categorical features
 *    (numerical features first), its output is the input of the TreeEnsemble* node.
 *
 * Feature indices in TreeEnsemble* nodes are:
 *  - index among float features for float features (the "num_features" input contains only float features
 *    in this case);
 *  - (float features count + position among exported categorical features) for categorical features.
 *
 * Models without one-hot features keep the original layout: the single "features" input has
 * GetFlatFeatureVectorExpectedSize() columns and float features are addressed by their flat indices.
 */

struct TOnnxFeaturesLayout {
    struct TFloatInput {
        int Index;  // flat index in ONNX model
        bool MissingValueTracksTrue;
    };

    struct TCatInput {
        int Index;  // flat index in ONNX model
        THashMap<int, ui32> ValuesToIdx; // hashed value -> index in TOneHotFeature::Values
    };

    TString TreesInputName;

    // Per-type indices can have gaps after DropUnusedFeatures().
    THashMap<int, TFloatInput> FloatInputs;     // [floatFeatureIdx]
    THashMap<int, TCatInput> CatInputs;         // [catFeatureIdx]
};


static TString GetCatFeatureInputName(const TCatFeature& catFeature) {
    if (catFeature.FeatureId) {
        return catFeature.FeatureId;
    }
    return "cat_feature_" + ToString(catFeature.Position.FlatIndex);
}


static TOnnxFeaturesLayout InitInputs(
    const TModelTrees& trees,
    const THashMap<ui32, TString>* catFeaturesHashToString,
    onnx::GraphProto* onnxGraph) {

    TOnnxFeaturesLayout layout;
    const bool hasOneHotFeatures = !trees.GetOneHotFeatures().empty();
    int floatInputIndex = 0;
    for (const auto& floatFeature : trees.GetFloatFeatures()) {
        layout.FloatInputs.emplace(floatFeature.Position.Index, TOnnxFeaturesLayout::TFloatInput{
            hasOneHotFeatures ? floatInputIndex++ : floatFeature.Position.FlatIndex,
            floatFeature.NanValueTreatment == TFloatFeature::ENanValueTreatment::AsTrue
        });
    }

    if (!hasOneHotFeatures) {
        InitValueInfo(
            "features",
            onnx::TensorProto_DataType_FLOAT,
            trees.GetFlatFeatureVectorExpectedSize(),
            onnxGraph->add_input());
        layout.TreesInputName = "features";

        return layout;
    }

    CB_ENSURE(
        catFeaturesHashToString,
        "Categorical features hash to string mapping is required for ONNX-ML export of models with"
        " categorical features (pass the training dataset to the export function)"
    );

    const int floatFeaturesCount = (int)trees.GetFloatFeatures().size();

    TVector<TString> concatInputs;
    if (floatFeaturesCount > 0) {
        InitValueInfo(
            "num_features",
            onnx::TensorProto_DataType_FLOAT,
            floatFeaturesCount,
            onnxGraph->add_input());
        concatInputs.push_back("num_features");
    }

    THashSet<TString> usedNames = {
        "num_features", "trees_input", "label", "probability_tensor", "probabilities", "predictions"
    };

    THashMap<int, const TCatFeature*> catFeaturesByIndex;
    for (const auto& catFeature : trees.GetCatFeatures()) {
        catFeaturesByIndex.emplace(catFeature.Position.Index, &catFeature);
    }

    // maximum integer that can be represented as float w/o loss
    constexpr size_t MAX_EXACT_FLOAT_INT = size_t(1) << std::numeric_limits<float>::digits;

    int exportedCatFeaturesCount = 0;
    for (const auto& oneHotFeature : trees.GetOneHotFeatures()) {
        const int catFeatureIdx = oneHotFeature.CatFeatureIndex;
        const auto& catFeature = *catFeaturesByIndex.at(catFeatureIdx);

        const TString inputName = GetCatFeatureInputName(catFeature);
        const TString encodedName = inputName + "_encoded";
        for (const auto& name : {inputName, encodedName}) {
            CB_ENSURE(
                usedNames.insert(name).second,
                "Cannot export model to ONNX-ML: feature name \"" << name << "\" is not unique"
            );
        }

        CB_ENSURE(
            oneHotFeature.Values.size() < MAX_EXACT_FLOAT_INT,
            "Cannot export model to ONNX-ML: categorical feature \"" << inputName << "\" has too many unique"
            " values to be represented as 32 bit float in LabedEncoder node values_floats"
        );

        InitValueInfo(
            inputName,
            onnx::TensorProto_DataType_STRING,
            /*secondDim*/ 1,
            onnxGraph->add_input());

        TVector<TString> keysStrings;
        TVector<float> valuesFloats;
        keysStrings.reserve(oneHotFeature.Values.size());
        valuesFloats.reserve(oneHotFeature.Values.size());
        auto& catInput = layout.CatInputs[catFeatureIdx];
        catInput.Index = floatFeaturesCount + exportedCatFeaturesCount;
        for (auto i : xrange(oneHotFeature.Values.size())) {
            const int hashedValue = oneHotFeature.Values[i];
            const TString* stringValue = catFeaturesHashToString->FindPtr((ui32)hashedValue);
            CB_ENSURE(
                stringValue,
                "Cannot find string value for categorical feature \"" << inputName << "\" hash "
                << (ui32)hashedValue << ", the dataset passed to the export must contain all categorical"
                " values used by the model"
            );
            keysStrings.push_back(*stringValue);
            valuesFloats.push_back((float)i);
            catInput.ValuesToIdx.emplace(hashedValue, (ui32)i);
        }

        onnx::NodeProto* labelEncoderNode = onnxGraph->add_node();
        labelEncoderNode->set_domain(onnx::AI_ONNX_ML_DOMAIN);
        labelEncoderNode->set_op_type("LabelEncoder");
        labelEncoderNode->add_input(inputName);
        labelEncoderNode->add_output(encodedName);
        AddAttribute("keys_strings", keysStrings, labelEncoderNode);
        AddAttribute("values_floats", valuesFloats, labelEncoderNode);
        AddAttribute("default_float", -1.0f, labelEncoderNode);

        concatInputs.push_back(encodedName);
        ++exportedCatFeaturesCount;
    }

    layout.TreesInputName = "trees_input";
    // ONNX requires nodes to be in topological order: encoders must precede Concat.
    onnx::NodeProto* concatNode = onnxGraph->add_node();
    concatNode->set_op_type("Concat");
    AddAttribute("axis", i64(1), concatNode);
    for (const auto& input : concatInputs) {
        concatNode->add_input(input);
    }
    concatNode->add_output(layout.TreesInputName);

    return layout;
}


static const TModelSplit& GetSplitAtLevel(const TModelTrees& trees, size_t treeIdx, int level) {
    const auto& data = *trees.GetModelTreeData();
    const auto offset = data.GetTreeStartOffsets()[treeIdx] + data.GetTreeSizes()[treeIdx] - 1 - level;
    return trees.GetBinFeatures()[data.GetTreeSplits()[offset]];
}

static void AddTree(
    const TModelTrees& trees,
    i64 treeIdx,
    bool isClassifierModel,
    const TOnnxFeaturesLayout& layout,
    TTreesAttributes* treesAttributes) {

    i64 nodeIdx = 0;

    // Process splits
    for (auto depth : xrange(trees.GetModelTreeData()->GetTreeSizes()[treeIdx])) {
        const auto& split = GetSplitAtLevel(trees, treeIdx, depth);

        int splitFeatureIdx = 0;
        TString nodeMode;
        i64 missingValueTracksTrue = 0;
        float splitValue = 0.0f;

        if (split.Type == ESplitType::FloatFeature) {
            const auto& floatInput = layout.FloatInputs.at(split.FloatFeature.FloatFeature);
            splitFeatureIdx = floatInput.Index;
            nodeMode = TModeNode::BRANCH_GT;
            if (floatInput.MissingValueTracksTrue) {
                missingValueTracksTrue = 1;
            }
            splitValue = split.FloatFeature.Split;
        } else if (split.Type == ESplitType::OneHotFeature) {
            const auto& catInput = layout.CatInputs.at(split.OneHotFeature.CatFeatureIdx);
            splitFeatureIdx = catInput.Index;
            nodeMode = TModeNode::BRANCH_EQ;
            splitValue = (float)catInput.ValuesToIdx.at(split.OneHotFeature.Value);
        } else {
            CB_ENSURE(
                false,
                "ONNX-ML format export supports only float features and one-hot encoded categorical features"
                " splits. Set one_hot_max_size parameter to a value greater than the maximum number of unique"
                " categorical feature values to make all categorical features one-hot encoded"
            );
        }

        i64 endNodeIdx = 2*nodeIdx + 1;
        for (; nodeIdx < endNodeIdx; ++nodeIdx) {
            treesAttributes->nodes_treeids->add_ints(treeIdx);
            treesAttributes->nodes_nodeids->add_ints(nodeIdx);

            treesAttributes->nodes_modes->add_strings(nodeMode);

            treesAttributes->nodes_featureids->add_ints((i64)splitFeatureIdx);
            treesAttributes->nodes_values->add_floats(splitValue);
            treesAttributes->nodes_falsenodeids->add_ints(2*nodeIdx + 1);
            treesAttributes->nodes_truenodeids->add_ints(2*nodeIdx + 2);
            treesAttributes->nodes_missing_value_tracks_true->add_ints(missingValueTracksTrue);
            treesAttributes->nodes_hitrates->add_floats(1.0f);
        }
    }

    // Process leafs
    auto applyData = trees.GetApplyData();
    const double* leafValue = trees.GetModelTreeData()->GetLeafValues().begin() + applyData->TreeFirstLeafOffsets[treeIdx];

    for (i64 endNodeIdx = 2*nodeIdx + 1; nodeIdx < endNodeIdx; ++nodeIdx) {
        treesAttributes->nodes_treeids->add_ints(treeIdx);
        treesAttributes->nodes_nodeids->add_ints(nodeIdx);

        treesAttributes->nodes_modes->add_strings(TModeNode::LEAF);

        // add dummy values because nodes_* must have equal length
        treesAttributes->nodes_featureids->add_ints(0);
        treesAttributes->nodes_values->add_floats(0.0f);
        treesAttributes->nodes_falsenodeids->add_ints(0);
        treesAttributes->nodes_truenodeids->add_ints(0);
        treesAttributes->nodes_missing_value_tracks_true->add_ints(0);
        treesAttributes->nodes_hitrates->add_floats(1.0f);


        if (isClassifierModel) {
            if (trees.GetDimensionsCount() > 1) {
                for (auto approxIdx : xrange(trees.GetDimensionsCount())) {
                    treesAttributes->class_treeids->add_ints(treeIdx);
                    treesAttributes->class_nodeids->add_ints(nodeIdx);

                    treesAttributes->class_ids->add_ints(approxIdx);
                    treesAttributes->class_weights->add_floats((float)*leafValue);
                    ++leafValue;
                }
            } else {
                treesAttributes->class_treeids->add_ints(treeIdx);
                treesAttributes->class_nodeids->add_ints(nodeIdx);
                treesAttributes->class_ids->add_ints(0);
                treesAttributes->class_weights->add_floats(-(float)*leafValue);

                treesAttributes->class_treeids->add_ints(treeIdx);
                treesAttributes->class_nodeids->add_ints(nodeIdx);
                treesAttributes->class_ids->add_ints(1);
                treesAttributes->class_weights->add_floats((float)*leafValue);

                ++leafValue;
            }
        } else {
            Y_ASSERT(trees.GetDimensionsCount() == 1);

            treesAttributes->target_treeids->add_ints(treeIdx);
            treesAttributes->target_nodeids->add_ints(nodeIdx);

            treesAttributes->target_ids->add_ints(0);
            treesAttributes->target_weights->add_floats((float)*leafValue);
            ++leafValue;
        }
    }
}


// Opset 5 numbers interior nodes and leaves separately across the whole ensemble.
static void WriteNumericTreeEnsemble(
    const TModelTrees& trees,
    const TOnnxFeaturesLayout& layout,
    onnx::NodeProto* node) {

    auto addInts = [node](const char* name) {
        auto* attr = node->add_attribute();
        attr->set_name(name);
        attr->set_type(onnx::AttributeProto_AttributeType_INTS);
        return attr->mutable_ints();
    };
    auto addTensor = [node](const char* name, onnx::TensorProto_DataType type) {
        auto* attr = node->add_attribute();
        attr->set_name(name);
        attr->set_type(onnx::AttributeProto_AttributeType_TENSOR);
        attr->mutable_t()->set_data_type(type);
        return attr->mutable_t();
    };

    AddAttribute("n_targets", i64(1), node);
    auto* roots = addInts("tree_roots");
    auto* features = addInts("nodes_featureids");
    auto* missing = addInts("nodes_missing_value_tracks_true");
    auto* falseNodes = addInts("nodes_falsenodeids");
    auto* trueNodes = addInts("nodes_truenodeids");
    auto* falseLeaves = addInts("nodes_falseleafs");
    auto* trueLeaves = addInts("nodes_trueleafs");
    auto* targets = addInts("leaf_targetids");
    auto* modes = addTensor("nodes_modes", onnx::TensorProto_DataType_UINT8);
    auto* borders = addTensor("nodes_splits", onnx::TensorProto_DataType_DOUBLE);
    auto* weights = addTensor("leaf_weights", onnx::TensorProto_DataType_DOUBLE);

    const auto* data = trees.GetModelTreeData().Get();
    for (auto treeIdx : xrange(trees.GetTreeCount())) {
        const int depth = data->GetTreeSizes()[treeIdx];
        const i64 leafCount = i64(1) << depth;
        const i64 firstNode = features->size();
        const i64 firstLeaf = targets->size();
        roots->Add(firstNode);

        // A depth-zero tree has one root whose two branches reference its only leaf.
        for (int level = 0; level < Max(1, depth); ++level) {
            int feature = 0;
            double border = 0.0;
            bool nanGoesRight = false;
            if (depth) {
                const auto& split = GetSplitAtLevel(trees, treeIdx, level);
                CB_ENSURE(split.Type == ESplitType::FloatFeature, "TreeEnsemble export requires numeric splits");
                const auto& input = layout.FloatInputs.at(split.FloatFeature.FloatFeature);
                feature = input.Index;
                border = split.FloatFeature.Split;
                nanGoesRight = input.MissingValueTracksTrue;
            }
            const i64 levelWidth = i64(1) << level;
            const bool childrenAreLeaves = level + 1 >= depth;
            const i64 firstChild = childrenAreLeaves ? firstLeaf : firstNode + 2 * levelWidth - 1;
            for (i64 offset : xrange(levelWidth)) {
                features->Add(feature);
                borders->add_double_data(border);
                modes->add_int32_data(3); // BRANCH_GT
                missing->Add(nanGoesRight);
                falseLeaves->Add(childrenAreLeaves);
                trueLeaves->Add(childrenAreLeaves);
                const i64 left = firstChild + 2 * offset;
                falseNodes->Add(left);
                trueNodes->Add(depth ? left + 1 : left);
            }
        }

        const auto firstValue = trees.GetApplyData()->TreeFirstLeafOffsets[treeIdx];
        for (i64 leaf : xrange(leafCount)) {
            targets->Add(0);
            weights->add_double_data(data->GetLeafValues()[firstValue + leaf]);
        }
    }
    modes->add_dims(features->size());
    borders->add_dims(features->size());
    weights->add_dims(targets->size());
}

static onnx::NodeProto* AddGraphNode(
    onnx::GraphProto* graph,
    const char* op,
    std::initializer_list<const char*> inputs,
    const char* output) {

    auto* node = graph->add_node();
    node->set_op_type(op);
    for (const char* input : inputs) {
        node->add_input(input);
    }
    node->add_output(output);
    return node;
}

static void AddDoubleScalar(onnx::GraphProto* graph, const char* name, double value) {
    auto* scalar = graph->add_initializer();
    scalar->set_name(name);
    scalar->set_data_type(onnx::TensorProto_DataType_DOUBLE);
    scalar->add_double_data(value);
}

static void AddBinaryOutputs(const TFullModel& model, const char* margin, onnx::GraphProto* graph) {
    const auto labels = model.GetModelClassLabels();
    CB_ENSURE(labels.size() == 2, "TreeEnsemble binary classification requires two labels");
    TVector<i64> intLabels;
    TVector<TString> stringLabels;
    if (labels.front().GetType() == NJson::JSON_BOOLEAN) {
        for (const auto& label : labels) {
            intLabels.push_back(label.GetBooleanSafe());
        }
    } else {
        GetClassLabelsImpl(labels, &intLabels, &stringLabels);
    }
    const auto labelType = stringLabels.empty() ? onnx::TensorProto_DataType_INT64 : onnx::TensorProto_DataType_STRING;
    auto* classLabels = graph->add_initializer();
    classLabels->set_name("class_labels");
    classLabels->set_data_type(labelType);
    classLabels->add_dims(2);
    for (auto value : intLabels) {
        classLabels->add_int64_data(value);
    }
    for (const auto& value : stringLabels) {
        classLabels->add_string_data(value);
    }

    AddDoubleScalar(graph, "logit_threshold", model.GetBinClassLogitThreshold());
    AddGraphNode(graph, "Greater", {margin, "logit_threshold"}, "positive");
    AddAttribute("to", i64(onnx::TensorProto_DataType_INT64),
        AddGraphNode(graph, "Cast", {"positive"}, "class_column"));
    AddAttribute("axes", TVector<i64>{1}, AddGraphNode(graph, "Squeeze", {"class_column"}, "class_index"));
    AddGraphNode(graph, "Gather", {"class_labels", "class_index"}, "label");
    InitValueInfo("label", labelType, Nothing(), graph->add_output());

    AddGraphNode(graph, "Sigmoid", {margin}, "prob_one");
    AddDoubleScalar(graph, "one", 1.0);
    AddGraphNode(graph, "Sub", {"one", "prob_one"}, "prob_zero");
    AddAttribute("axis", i64(1), AddGraphNode(graph, "Concat", {"prob_zero", "prob_one"}, "probabilities_double"));
    AddAttribute("to", i64(onnx::TensorProto_DataType_FLOAT),
        AddGraphNode(graph, "Cast", {"probabilities_double"}, "probability_tensor"));
    auto* zip = AddGraphNode(graph, "ZipMap", {"probability_tensor"}, "probabilities");
    zip->set_domain(onnx::AI_ONNX_ML_DOMAIN);
    AddClassLabelsAttribute(intLabels, stringLabels, zip);
    InitProbabilitiesOutput("probabilities", labelType, graph->add_output());
}

static void ConvertNumericTreeEnsemble(const TFullModel& model, onnx::GraphProto* graph) {
    const auto& trees = *model.ModelTrees;
    const TString loss = model.GetLossFunctionName();
    const bool classifier = !loss.empty() && IsClassificationObjective(loss) &&
        IsBinaryClassCompatibleMetric(ParseLossType(loss));
    CB_ENSURE(model.IsOblivious() && !model.HasCategoricalFeatures() && trees.GetDimensionsCount() == 1 &&
        (loss.empty() || classifier || IsRegressionObjective(loss)),
        "TreeEnsemble export supports symmetric numeric models for scalar regression or binary classification");

    const auto layout = InitInputs(trees, nullptr, graph);
    // CatBoost accumulates its leaf values and applies the classification threshold in double precision.
    AddAttribute("to", i64(onnx::TensorProto_DataType_DOUBLE),
        AddGraphNode(graph, "Cast", {"features"}, "features_double"));
    auto* ensemble = AddGraphNode(graph, "TreeEnsemble", {"features_double"}, "tree_sum");
    ensemble->set_domain(onnx::AI_ONNX_ML_DOMAIN);
    WriteNumericTreeEnsemble(trees, layout, ensemble);

    const auto& scaleAndBias = model.GetScaleAndBias();
    const char* margin = "tree_sum";
    if (scaleAndBias.Scale != 1.0) {
        AddDoubleScalar(graph, "scale", scaleAndBias.Scale);
        AddGraphNode(graph, "Mul", {margin, "scale"}, "scaled_sum");
        margin = "scaled_sum";
    }
    if (!scaleAndBias.IsZeroBias()) {
        AddDoubleScalar(graph, "bias", scaleAndBias.GetOneDimensionalBias());
        AddGraphNode(graph, "Add", {margin, "bias"}, "margin");
        margin = "margin";
    }

    if (classifier) {
        AddBinaryOutputs(model, margin, graph);
    } else {
        AddAttribute("to", i64(onnx::TensorProto_DataType_FLOAT),
            AddGraphNode(graph, "Cast", {margin}, "predictions"));
        InitValueInfo("predictions", onnx::TensorProto_DataType_FLOAT, 1, graph->add_output());
    }
}

void NCB::NOnnx::ConvertTreeToOnnxGraph(
    const TFullModel& model,
    const TMaybe<TString>& onnxGraphName,
    onnx::GraphProto* onnxGraph,
    const THashMap<ui32, TString>* catFeaturesHashToString,
    bool useTreeEnsemble) {

    onnxGraph->set_name(onnxGraphName.GetOrElse("CatBoostModel"));
    if (useTreeEnsemble) {
        ConvertNumericTreeEnsemble(model, onnxGraph);
        return;
    }
    const bool isClassifierModel = IsClassifierModel(model);

    const TModelTrees& trees = *model.ModelTrees;

    const TOnnxFeaturesLayout layout = InitInputs(trees, catFeaturesHashToString, onnxGraph);

    onnx::NodeProto* treesNode = onnxGraph->add_node();
    treesNode->set_domain(onnx::AI_ONNX_ML_DOMAIN);

    treesNode->add_input(layout.TreesInputName);
    if (isClassifierModel) {
        treesNode->set_op_type("TreeEnsembleClassifier");

        TVector<i64> classLabelsInt64;
        TVector<TString> classLabelsString;
        GetClassLabels(model, &classLabelsInt64, &classLabelsString);

        AddClassLabelsAttribute(classLabelsInt64, classLabelsString, treesNode);
        AddAttribute(
            "post_transform",
            trees.GetDimensionsCount() == 1 ? "LOGISTIC" : "SOFTMAX",
            treesNode
        );

        InitValueInfo(
            "label",
            classLabelsString.empty() ? onnx::TensorProto_DataType_INT64 : onnx::TensorProto_DataType_STRING,
            /*secondDim*/ Nothing(),
            onnxGraph->add_output()
        );
        treesNode->add_output("label");

        InitValueInfo(
            "probability_tensor",
            onnx::TensorProto_DataType_FLOAT,
            trees.GetDimensionsCount() == 1 ? 2 : trees.GetDimensionsCount(),
            onnxGraph->add_value_info()
        );
        treesNode->add_output("probability_tensor");


        onnx::NodeProto* zipMapNode = onnxGraph->add_node();
        zipMapNode->set_domain(onnx::AI_ONNX_ML_DOMAIN);
        zipMapNode->set_op_type("ZipMap");

        zipMapNode->add_input("probability_tensor");

        InitProbabilitiesOutput(
            "probabilities",
            classLabelsString.empty() ? onnx::TensorProto_DataType_INT64 : onnx::TensorProto_DataType_STRING,
            onnxGraph->add_output());

        zipMapNode->add_output("probabilities");

        AddClassLabelsAttribute(classLabelsInt64, classLabelsString, zipMapNode);
    } else {
        treesNode->set_op_type("TreeEnsembleRegressor");

        AddAttribute("post_transform", "NONE", treesNode);
        AddAttribute("n_targets", i64(1), treesNode);

        InitValueInfo(
            "predictions",
            onnx::TensorProto_DataType_FLOAT,
            /*secondDim*/ Nothing(),
            onnxGraph->add_output()
        );
        treesNode->add_output("predictions");
    }
    auto scaleAndBias = model.GetScaleAndBias();
    TTreesAttributes treesAttributes(isClassifierModel, !scaleAndBias.IsZeroBias(), treesNode->mutable_attribute());

    if (!scaleAndBias.IsZeroBias()) {
        if (isClassifierModel && (trees.GetDimensionsCount() == 1)) {
            const float bias = float(scaleAndBias.GetOneDimensionalBias());
            treesAttributes.base_values->add_floats(-bias);
            treesAttributes.base_values->add_floats(bias);
        } else {
            auto bias = scaleAndBias.GetBiasRef();
            size_t biasSize = bias.size();
            CB_ENSURE_INTERNAL(
                biasSize == trees.GetDimensionsCount(),
            "Inappropriate dimension of bias, should be " << trees.GetDimensionsCount() << " or 0, found " << biasSize);
            for (auto b : bias) {
                treesAttributes.base_values->add_floats(b);
            }
        }
    }
    for (auto treeIdx : xrange(trees.GetTreeCount())) {
        AddTree(trees, treeIdx, isClassifierModel, layout, &treesAttributes);
    }
}


static void ConfigureMetaInfo(const onnx::ModelProto& onnxModel, TFullModel* fullModel) {
    THashMap<TString, TString> modelInfo;

    for (int idx = 0; idx < onnxModel.metadata_props_size(); ++idx) {
        auto& property = onnxModel.metadata_props(idx);
        TString key, value;
        CB_ENSURE(property.has_key(), "Missing key in value info");
        key = property.key();
        if (property.has_value()) {
            value = property.value();
        }
        modelInfo[key] = value;
    }

    fullModel->ModelInfo = std::move(modelInfo);
}


struct TOnnxCatFeatureInputInfo {
    TString Name;
    THashMap<int, TString> EncodedValueToString; // from LabelEncoder attributes
};

// Description of the TreeEnsemble* node input tensor
struct TOnnxTreesInputInfo {
    // number of columns in the tree ensemble input
    int FeaturesCount = 0;

    // column index -> info about categorical feature preprocessed with LabelEncoder
    THashMap<int, TOnnxCatFeatureInputInfo> CatFeatureInputs;
};


static int GetSecondDim(const onnx::ValueInfoProto& valueInfo) {
    const auto& shape = valueInfo.type().tensor_type().shape();
    CB_ENSURE(
        shape.dim_size() == 2,
        "Dimension of input \"" << valueInfo.name() << "\" must have format [N, featuresCount]"
    );
    CB_ENSURE(shape.dim(1).has_dim_value(), "Second dimension of input \"" << valueInfo.name() << "\" is unknown");
    CB_ENSURE(
        shape.dim(1).dim_value() >= 0 && shape.dim(1).dim_value() <= Max<int>(),
        "Invalid feature count for input \"" << valueInfo.name() << "\""
    );
    return (int)shape.dim(1).dim_value();
}


static const onnx::NodeProto* FindTreesNode(const onnx::GraphProto& onnxGraph) {
    for (const auto& node : onnxGraph.node()) {
        if ((node.op_type() == "TreeEnsembleClassifier") || (node.op_type() == "TreeEnsembleRegressor")) {
            return &node;
        }
    }
    ythrow TCatBoostException() << "TreeEnsembleClassifier or TreeEnsembleRegressor node not found in ONNX graph";
}


static int GetIntegerCatFeatureValue(float value) {
    CB_ENSURE(
        std::isfinite(value) && value == std::floor(value) &&
        (double)value >= Min<int>() && (double)value <= Max<int>(),
        "Categorical feature value must be an integer in the int32 range, got " << value
    );
    return (int)value;
}


static THashMap<int, TString> GetLabelEncoderMapping(const onnx::NodeProto& labelEncoderNode) {
    const onnx::AttributeProto* keysStrings = nullptr;
    const onnx::AttributeProto* valuesFloats = nullptr;
    float defaultValue = -0.0f; // LabelEncoder's default_float default in ai.onnx.ml opset 2
    for (const auto& attribute : labelEncoderNode.attribute()) {
        if (attribute.name() == "keys_strings") {
            keysStrings = &attribute;
        } else if (attribute.name() == "values_floats") {
            valuesFloats = &attribute;
        } else if (attribute.name() == "default_float") {
            defaultValue = attribute.f();
        }
    }
    CB_ENSURE(
        keysStrings && valuesFloats,
        "Only LabelEncoder nodes with keys_strings and values_floats attributes are supported"
    );
    CB_ENSURE(
        keysStrings->strings_size() == valuesFloats->floats_size(),
        "LabelEncoder keys_strings and values_floats must have the same size"
    );
    CB_ENSURE(!std::isnan(defaultValue), "LabelEncoder default_float must not be NaN");

    THashMap<int, TString> result;
    THashSet<TString> keys;
    for (auto i : xrange(keysStrings->strings_size())) {
        const int value = GetIntegerCatFeatureValue(valuesFloats->floats(i));
        CB_ENSURE(
            valuesFloats->floats(i) != defaultValue,
            "LabelEncoder default_float must differ from all encoded values"
        );
        CB_ENSURE(keys.insert(keysStrings->strings(i)).second, "LabelEncoder keys_strings must be unique");
        CB_ENSURE(
            result.emplace(value, keysStrings->strings(i)).second,
            "LabelEncoder values_floats must be unique"
        );
    }
    return result;
}


/*
 * Supported inputs of the TreeEnsemble* node:
 *  - a graph input (float tensor with all features);
 *  - an output of a Concat node whose inputs are graph inputs or outputs of LabelEncoder nodes applied
 *    to graph inputs (this is how CatBoost exports models with categorical features);
 */
static TOnnxTreesInputInfo GetTreesInputInfo(const onnx::GraphProto& onnxGraph, const TString& treesInputName) {
    THashMap<TString, const onnx::ValueInfoProto*> graphInputs;
    for (const auto& input : onnxGraph.input()) {
        graphInputs[input.name()] = &input;
    }
    THashMap<TString, const onnx::NodeProto*> outputToNode;
    for (const auto& node : onnxGraph.node()) {
        for (const auto& output : node.output()) {
            outputToNode[output] = &node;
        }
    }

    TOnnxTreesInputInfo result;

    if (const auto* graphInput = graphInputs.Value(treesInputName, nullptr)) {
        result.FeaturesCount = GetSecondDim(*graphInput);
        return result;
    }

    const onnx::NodeProto* concatNode = outputToNode.Value(treesInputName, nullptr);
    CB_ENSURE(
        concatNode && concatNode->op_type() == "Concat" && concatNode->domain().empty(),
        "Unsupported preprocessing of TreeEnsemble input \"" << treesInputName << "\""
    );

    bool concatenatesFeatures = false;
    for (const auto& attribute : concatNode->attribute()) {
        if (attribute.name() == "axis") {
            concatenatesFeatures = attribute.i() == 1 || attribute.i() == -1;
        }
    }
    CB_ENSURE(concatenatesFeatures, "Concat must concatenate input columns (axis 1 or -1)");

    for (const auto& concatInputName : concatNode->input()) {
        if (const auto* graphInput = graphInputs.Value(concatInputName, nullptr)) {
            const int featureCount = GetSecondDim(*graphInput);
            CB_ENSURE(
                featureCount <= Max<int>() - result.FeaturesCount,
                "Too many features in Concat inputs"
            );
            result.FeaturesCount += featureCount;
            continue;
        }

        const onnx::NodeProto* labelEncoderNode = outputToNode.Value(concatInputName, nullptr);
        CB_ENSURE(
            labelEncoderNode && (labelEncoderNode->op_type() == "LabelEncoder"),
            "Inputs of Concat node must be either graph inputs or outputs of LabelEncoder nodes"
        );
        CB_ENSURE(labelEncoderNode->input_size() == 1, "LabelEncoder node must have a single input");
        const auto* labelEncoderInput = graphInputs.Value(labelEncoderNode->input(0), nullptr);
        CB_ENSURE(labelEncoderInput, "Input of LabelEncoder node must be a graph input");
        CB_ENSURE(
            GetSecondDim(*labelEncoderInput) == 1,
            "Input of LabelEncoder node must have a single column"
        );

        auto& catFeatureInput = result.CatFeatureInputs[result.FeaturesCount];
        catFeatureInput.Name = labelEncoderInput->name();
        catFeatureInput.EncodedValueToString = GetLabelEncoderMapping(*labelEncoderNode);
        CB_ENSURE(result.FeaturesCount < Max<int>(), "Too many features in Concat inputs");
        ++result.FeaturesCount;
    }

    return result;
}


static bool IsCatFeatureNodeMode(const TString& nodeMode) {
    return (nodeMode == TModeNode::BRANCH_EQ) || (nodeMode == TModeNode::BRANCH_NEQ);
}

static bool IsFloatFeatureNodeMode(const TString& nodeMode) {
    return (nodeMode == TModeNode::BRANCH_LEQ) || (nodeMode == TModeNode::BRANCH_LT) ||
        (nodeMode == TModeNode::BRANCH_GTE) || (nodeMode == TModeNode::BRANCH_GT);
}


/*
 * Features preprocessed with LabelEncoder are categorical and may only be used in BRANCH_EQ/BRANCH_NEQ
 * nodes. Other features are numerical and may only be used in ordered comparisons.
 * All columns of the input tensor are added to the features (even if unused in the model) to preserve
 * the input layout.
 */
static void PrepareFeatures(
    const TTreesAttributes& treesAttributes,
    const TOnnxTreesInputInfo& treesInputInfo,
    TVector<TFloatFeature>* floatFeatures,
    TVector<TCatFeature>* catFeatures,
    TVector<int>* flatFeatureIndexToPerTypeIndex
) {
    const int featuresCount = treesInputInfo.FeaturesCount;
    THashSet<int> catFeatureFlatIndices;
    THashSet<int> floatFeatureFlatIndices;
    for (const auto& catFeatureInput : treesInputInfo.CatFeatureInputs) {
        catFeatureFlatIndices.insert(catFeatureInput.first);
    }

    for (auto idx : xrange(treesAttributes.nodes_modes->strings_size())) {
        const TString& nodeMode = treesAttributes.nodes_modes->strings(idx);
        if (nodeMode == TModeNode::LEAF) {
            continue;
        }
        const auto flatFeatureIdx = treesAttributes.nodes_featureids->ints(idx);
        CB_ENSURE(
            flatFeatureIdx >= 0 && flatFeatureIdx < featuresCount,
            "ONNX node feature index " << flatFeatureIdx << " is outside the input tensor"
        );
        if (IsCatFeatureNodeMode(nodeMode)) {
            CB_ENSURE(
                !floatFeatureFlatIndices.contains(flatFeatureIdx),
                "ONNX feature # " << flatFeatureIdx << " cannot be used in both categorical and numerical splits"
            );
            catFeatureFlatIndices.insert(flatFeatureIdx);
        } else {
            CB_ENSURE(IsFloatFeatureNodeMode(nodeMode), "Undefined mode of node " << nodeMode);
            CB_ENSURE(
                !catFeatureFlatIndices.contains(flatFeatureIdx),
                "ONNX feature # " << flatFeatureIdx << " cannot be used in both categorical and numerical splits"
            );
            floatFeatureFlatIndices.insert(flatFeatureIdx);
        }
    }

    floatFeatures->clear();
    catFeatures->clear();
    flatFeatureIndexToPerTypeIndex->assign(featuresCount, -1);

    for (auto flatFeatureIdx : xrange(featuresCount)) {
        if (catFeatureFlatIndices.contains(flatFeatureIdx)) {
            TCatFeature catFeature;
            catFeature.Position = TFeaturePosition((int)catFeatures->size(), flatFeatureIdx);
            CB_ENSURE(
                treesInputInfo.CatFeatureInputs.contains(flatFeatureIdx),
                "Categorical feature # " << flatFeatureIdx << " must have a LabelEncoder input"
            );
            catFeature.FeatureId = treesInputInfo.CatFeatureInputs.at(flatFeatureIdx).Name;
            (*flatFeatureIndexToPerTypeIndex)[flatFeatureIdx] = catFeature.Position.Index;
            catFeatures->push_back(std::move(catFeature));
        } else {
            TFloatFeature floatFeature;
            floatFeature.Position = TFeaturePosition((int)floatFeatures->size(), flatFeatureIdx);
            (*flatFeatureIndexToPerTypeIndex)[flatFeatureIdx] = floatFeature.Position.Index;
            floatFeatures->push_back(std::move(floatFeature));
        }
    }
}


static int GetCatFeatureValue(
    const TOnnxTreesInputInfo& treesInputInfo,
    int flatFeatureIdx,
    float onnxValue
) {
    const int encodedValue = GetIntegerCatFeatureValue(onnxValue);

    const auto& catFeatureInput = treesInputInfo.CatFeatureInputs.at(flatFeatureIdx);
    const TString* mappedValue = catFeatureInput.EncodedValueToString.FindPtr(encodedValue);
    CB_ENSURE(
        mappedValue,
        "Categorical feature " << flatFeatureIdx << " split value " << encodedValue
        << " is not found in LabelEncoder mapping"
    );
    return CalcCatFeatureHash(*mappedValue);
}


static void PrepareTrees(
    const TTreesAttributes& treesAttributes,
    const bool isClassifierModel,
    const TOnnxTreesInputInfo& treesInputInfo,
    TVector<THashMap<int, NCB::NOnnx::TOnnxNode>>* trees,
    int* approxDimension,
    TVector<TFloatFeature>* floatFeatures, /* for adding nanModes and borders */
    TVector<TCatFeature>* catFeatures
) {
    TVector<int> flatFeatureIndexToPerTypeIndex;
    PrepareFeatures(treesAttributes, treesInputInfo, floatFeatures, catFeatures, &flatFeatureIndexToPerTypeIndex);

    TVector<TSet<float>> floatFeatureBorders(floatFeatures->size());
    //consider all nodes
    for (auto idx = 0; idx < treesAttributes.nodes_treeids->ints_size() ;++idx) {
        NCB::NOnnx::TOnnxNode node;
        const size_t treeId = treesAttributes.nodes_treeids->ints(idx);
        const int nodeId = treesAttributes.nodes_nodeids->ints(idx);
        node.FalseNodeId = treesAttributes.nodes_falsenodeids->ints(idx);
        node.TrueNodeId = treesAttributes.nodes_truenodeids->ints(idx);

        const TString nodeMode = treesAttributes.nodes_modes->strings(idx);

        if (nodeMode == TModeNode::LEAF) {
            node.Type = EType::Leaf;
        } else {
            node.Type = EType::Inner;

            const int flatFeatureIdx = treesAttributes.nodes_featureids->ints(idx);
            const int perTypeFeatureIdx = flatFeatureIndexToPerTypeIndex.at(flatFeatureIdx);

            TModelSplit split;
            if (IsCatFeatureNodeMode(nodeMode)) {
                if (nodeMode == TModeNode::BRANCH_NEQ) {
                    std::swap(node.TrueNodeId, node.FalseNodeId);
                }

                split.Type = ESplitType::OneHotFeature;
                split.OneHotFeature.CatFeatureIdx = perTypeFeatureIdx;
                split.OneHotFeature.Value = GetCatFeatureValue(
                    treesInputInfo,
                    flatFeatureIdx,
                    treesAttributes.nodes_values->floats(idx)
                );
            } else {
                if (nodeMode == TModeNode::BRANCH_LEQ || nodeMode == TModeNode::BRANCH_LT) {
                    std::swap(node.TrueNodeId, node.FalseNodeId);
                } else {
                    CB_ENSURE(nodeMode == TModeNode::BRANCH_GTE || nodeMode == TModeNode::BRANCH_GT, "Undefined mode of node " << nodeMode);
                }

                split.Type = ESplitType::FloatFeature;
                split.FloatFeature.FloatFeature = perTypeFeatureIdx;
                split.FloatFeature.Split = treesAttributes.nodes_values->floats(idx);

                //update floatFeatures
                if (treesAttributes.nodes_missing_value_tracks_true->ints(idx) == 1) {
                    (*floatFeatures)[split.FloatFeature.FloatFeature].NanValueTreatment =
                    ENanValueTreatment::AsTrue;
                }
                floatFeatureBorders[split.FloatFeature.FloatFeature].insert(split.FloatFeature.Split);
            }

            node.SplitCondition = split;
        }

        //add node to tree
        if (treeId >= trees->size()) {
            trees->resize(treeId + 1);
        }
        (*trees)[treeId][nodeId] = node;
    }

    //to set borders to floatfeatures
    for (auto floatFeatureIdx : xrange(floatFeatures->size())) {
        (*floatFeatures)[floatFeatureIdx].Borders.assign(
            floatFeatureBorders[floatFeatureIdx].begin(),
            floatFeatureBorders[floatFeatureIdx].end());
    }

    //consider leaves
    auto treatLeafNode = [trees](
        onnx::AttributeProto* treeIds,
        onnx::AttributeProto* nodeIds,
        onnx::AttributeProto* values
    ) {
        for (auto idx = 0 ; idx < treeIds->ints_size(); ++idx) {
            const size_t treeId = treeIds->ints(idx);
            const int nodeId = nodeIds->ints(idx);
            const double value = values->floats(idx);
            CB_ENSURE(treeId < trees->size(), "Invalid class_nodeId " << treeId);
            (*trees)[treeId][nodeId].Values.emplace_back(value);
        }
    };
    if (isClassifierModel) {
        treatLeafNode(treesAttributes.class_treeids, treesAttributes.class_nodeids, treesAttributes.class_weights);
        //setup approxDimension
        const auto anyIdxNodeIdLeaf = treesAttributes.class_nodeids->ints(0);
        *approxDimension = static_cast<int>((*trees)[0][anyIdxNodeIdLeaf].Values.size());
    } else {
        treatLeafNode(treesAttributes.target_treeids, treesAttributes.target_nodeids, treesAttributes.target_weights);
    }
}


static THolder<TNonSymmetricTreeNode> BuildNonSymmetricTree(
    const THashMap<int, NCB::NOnnx::TOnnxNode>& tree,
    const int nodeId
) {
    THolder<TNonSymmetricTreeNode> head = MakeHolder<TNonSymmetricTreeNode>();
    const auto node = tree.at(nodeId);

    switch (node.Type) {
        case EType::Leaf: {
            if (node.Values.size() == 1) {
                head->Value = node.Values[0];
            } else {
                head->Value = node.Values;
            }
            return head;
        }
        case EType::Inner: {
            head->Value = TNonSymmetricTreeNode::TEmptyValue();
            head->SplitCondition = node.SplitCondition;
            CB_ENSURE(tree.contains(node.FalseNodeId), "unexpected false node id");
            CB_ENSURE(tree.contains(node.TrueNodeId), "unexpected true node id");
            head->Left = BuildNonSymmetricTree(tree, node.FalseNodeId);
            head->Right = BuildNonSymmetricTree(tree, node.TrueNodeId);
            return head;
        }
        default:
            CB_ENSURE(false, "Unexpected ONNX node type");
    }
}


static void ConfigureSymmetricTrees(const onnx::GraphProto& onnxGraph, TFullModel* fullModel) {
    const onnx::NodeProto* treesNode = FindTreesNode(onnxGraph);
    const bool isClassifierModel = (treesNode->op_type() == "TreeEnsembleClassifier");

    auto attributes = treesNode->attribute();
    TTreesAttributes treesAttributes(isClassifierModel, attributes);

    CB_ENSURE(treesNode->input_size() == 1, "TreeEnsemble node must have a single input");
    const TOnnxTreesInputInfo treesInputInfo = GetTreesInputInfo(onnxGraph, treesNode->input(0));

    TVector<TFloatFeature> floatFeatures;
    TVector<TCatFeature> catFeatures;
    TVector<THashMap<int, NCB::NOnnx::TOnnxNode>> trees;
    int approxDimension = 1;
    PrepareTrees(
        treesAttributes,
        isClassifierModel,
        treesInputInfo,
        &trees,
        &approxDimension,
        &floatFeatures,
        &catFeatures
    );

    TNonSymmetricTreeModelBuilder treeBuilder(floatFeatures, catFeatures, {}, {}, approxDimension);

    for (const auto& tree : trees) {
        treeBuilder.AddTree(BuildNonSymmetricTree(tree, 0));
    }

    treeBuilder.Build(fullModel->ModelTrees.GetMutable());
    if (treesAttributes.base_values != nullptr) {
        TVector<double> bias;
        for (size_t idx: xrange(treesAttributes.base_values->floats_size())) {
            bias.push_back(treesAttributes.base_values->floats(idx));
        }
        fullModel->SetScaleAndBias({1., bias});
    }

    fullModel->UpdateDynamicData();
}



void NCB::NOnnx::ConvertOnnxToCatboostModel(const onnx::ModelProto& onnxModel, TFullModel* fullModel) {
    //InitMetaData
    ConfigureMetaInfo(onnxModel, fullModel);

    const onnx::GraphProto& onnxGraph = onnxModel.graph();
    ConfigureSymmetricTrees(onnxGraph, fullModel);
}

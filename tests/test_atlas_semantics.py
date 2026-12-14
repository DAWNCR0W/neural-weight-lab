from collections import Counter
import unicodedata

import pytest

from neural_weight_lab.atlas_semantics import match, parse_coordinate, presets


TENSORS = [
    "model.embed_tokens.weight",
    "model.layers.3.mlp.up_proj.weight",
    "model.layers.3.mlp.down_proj.weight",
    "model.layers.3.self_attn.q_proj.weight",
    "model.layers.3.self_attn.q_proj.bias",
    "model.layers.3.input_layernorm.weight",
    "model.layers.8.mlp.up_proj.weight",
    "lm_head.weight",
]


def groups_for(query, examples):
    rows, tensors = match(query, examples, TENSORS)
    return [examples[i]["group"] for i in rows], tensors


def test_presets_are_editable_and_use_unique_prompts():
    quick, broad, repeated = presets(False)
    assert len(quick["examples"]) == 4
    assert len(broad["examples"]) == 25
    assert Counter(row["group"] for row in repeated["examples"]) == {
        group: 4 for group in ("Addition", "Capitals", "English grammar", "Korean grammar",
                               "Korean politeness", "Korean casual speech", "Ordering", "Python")
    }
    for preset in (quick, broad, repeated, *presets(True)):
        rows = preset["examples"]
        prompts = {" ".join(unicodedata.normalize("NFKC", row["prompt"]).casefold().split()) for row in rows}
        assert len(prompts) == len(rows)
        assert all(set(row) == {"group", "prompt", "target"} and row["target"] for row in rows)
    quick["examples"][0]["target"] = "custom"
    assert presets(False)[0]["examples"][0]["target"] == " 25"


@pytest.mark.parametrize("query", [
    "Which weights most influence Korean honorifics?",
    "Find the largest effects on polite speech in Korean.",
    "\ud55c\uad6d\uc5b4 \uc874\ub313\ub9d0 \uc0dd\uc131\uc5d0 \uac00\uc7a5 \ud070 \uc601\ud5a5\uc744 \uc8fc\ub294 \uac00\uc911\uce58\ub97c \ucc3e\uc544\uc918",
])
def test_natural_language_honorifics_stay_specific(query):
    groups, tensors = groups_for(query, presets(False)[1]["examples"])
    assert groups == ["Korean politeness"]
    assert tensors == TENSORS


def test_casual_and_polite_korean_stay_distinct():
    groups, _ = groups_for("\ud55c\uad6d\uc5b4 \ubc18\ub9d0", presets(False)[1]["examples"])
    assert groups == ["Korean casual speech"]
    repeated = presets(False)[2]["examples"]
    assert groups_for("\ud55c\uad6d\uc5b4 \ubc18\ub9d0", repeated)[0] == ["Korean casual speech"] * 4
    assert groups_for("\ud55c\uad6d\uc5b4 \uc874\ub313\ub9d0 \uac00\uc911\uce58", repeated)[0] == ["Korean politeness"] * 4


def test_search_can_combine_topics_with_layers_and_projection_names():
    examples = presets(False)[1]["examples"]
    assert groups_for("Python in layer 3 MLP up_proj", examples) == (["Python"], [TENSORS[1]])
    assert groups_for("show me math weights in layers 3, 8", examples) == (
        ["Addition", "Subtraction", "Multiplication", "Comparison"], TENSORS[1:7]
    )
    assert groups_for("\ud30c\uc774\uc36c 8\ubc88 \ub808\uc774\uc5b4", examples) == (["Python"], [TENSORS[6]])
    assert groups_for("what matters for SQL in model.layers.3.self_attn", examples) == (
        ["SQL"], TENSORS[3:5]
    )
    assert groups_for("capital city tensor:absent.weight", examples) == (["Capitals"], [])
    assert groups_for("layer normalization", examples)[1] == [TENSORS[5]]
    assert groups_for("layer 3 norm weights", examples)[1] == [TENSORS[5]]
    assert groups_for("3\ubc88 \ub808\uc774\uc5b4 \uc815\uaddc\ud654 \uac00\uc911\uce58", examples)[1] == [TENSORS[5]]
    assert groups_for("layer 3 biases", examples)[1] == [TENSORS[4]]
    assert groups_for("layer 3 \ud3b8\ud5a5", examples)[1] == [TENSORS[4]]
    assert groups_for("embedding parameters", examples)[1] == [TENSORS[0]]
    assert groups_for("\uc784\ubca0\ub529 \uac00\uc911\uce58", examples)[1] == [TENSORS[0]]
    assert groups_for("output head", examples)[1] == [TENSORS[0], TENSORS[7]]


def test_filter_prompt_target_and_labels_or_match_evidence_text():
    examples = presets(False)[0]["examples"]
    assert groups_for('behavior:capitals prompt:"city of japan" target:tokyo', examples)[0] == ["Capitals"]
    assert groups_for('math "17 and 8"', examples)[0] == ["Addition"]
    assert groups_for("Tokyo", examples)[0] == ["Capitals"]
    assert groups_for("which weights affect Tokyo?", examples)[0] == ["Capitals"]
    assert groups_for("unrecognized", examples)[0] == []
    assert match("", examples, TENSORS) == (list(range(len(examples))), TENSORS)
    assert groups_for("Find arithmetic", presets(True)[0]["examples"])[0] == ["Arithmetic", "Arithmetic"]
    assert groups_for("Find math", presets(True)[0]["examples"])[0] == ["Arithmetic", "Arithmetic"]


def test_exact_coordinates_require_complete_valid_syntax():
    examples = presets(False)[0]["examples"]
    query = "model.layers.3.mlp.up_proj.weight [ 8, 19 ]"
    assert parse_coordinate(query) == {"tensor": TENSORS[1], "indices": [8, 19]}
    assert match(query, examples, TENSORS) == (list(range(len(examples))), [TENSORS[1]])
    assert parse_coordinate("scalar[]") == {"tensor": "scalar", "indices": []}
    assert parse_coordinate(TENSORS[1] + "\uff3b\uff18,\uff11\uff19\uff3d") == parse_coordinate(query)
    assert parse_coordinate("model.weight[-1, 3]") is None
    assert parse_coordinate("model.weight[1, 3] output") is None
    assert parse_coordinate("model.weight[" + 300 * "1" + "]") is None

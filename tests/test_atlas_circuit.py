from pathlib import Path

import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from neural_weight_lab.atlas_circuit import describe, layer_of, neighbors
from neural_weight_lab.tensors import TensorWorkspace

LAYER = "model.layers.27"
MLP = f"{LAYER}.mlp"
ATTENTION = f"{LAYER}.self_attn"


def _write_checkpoint(directory: Path, config, shapes, *, demo=False):
    filename = "nwl_model.json" if demo else "config.json"
    (directory / filename).write_text(json.dumps(config), encoding="utf-8")
    save_file({name: np.zeros(shape, dtype=np.float32) for name, shape in shapes.items()},
              directory / "model.safetensors")
    return TensorWorkspace(directory)


@pytest.fixture
def qwen(tmp_path):
    config = {
        "model_type": "qwen2", "hidden_size": 8, "num_attention_heads": 4,
        "num_key_value_heads": 2, "tie_word_embeddings": True,
    }
    with _write_checkpoint(tmp_path, config, {
        "model.embed_tokens.weight": (20, 8),
        f"{MLP}.up_proj.weight": (10, 8), f"{MLP}.gate_proj.weight": (10, 8),
        f"{MLP}.down_proj.weight": (8, 10), f"{LAYER}.input_layernorm.weight": (8,),
        f"{ATTENTION}.q_proj.weight": (8, 8), f"{ATTENTION}.k_proj.weight": (4, 8),
        f"{ATTENTION}.v_proj.weight": (4, 8), f"{ATTENTION}.o_proj.weight": (8, 8),
        f"{ATTENTION}.k_proj.bias": (4,), f"{ATTENTION}.q_norm.weight": (2,),
    }) as workspace:
        yield workspace


def test_qwen_residual_channel_differs_from_mlp_neuron(qwen):
    up = describe(qwen, f"{MLP}.up_proj.weight", [9, 3])
    down = describe(qwen, f"{MLP}.down_proj.weight", [3, 2])
    assert up["layer"] == down["layer"] == 27
    assert up["residual_channel"] == down["residual_channel"] == 3
    assert [up["neuron"], down["neuron"]] == [9, 2]
    assert up["component"] == "mlp_up" and down["component"] == "mlp_down"
    assert layer_of("transformer.h.8.mlp.c_fc.weight") == 8
    assert layer_of("model.embed_tokens.weight") is None
    with pytest.raises(ValueError, match="outside"):
        describe(qwen, f"{MLP}.up_proj.weight", [10, 0])


def test_qwen_attention_groups_and_token_roles(qwen):
    query = describe(qwen, f"{ATTENTION}.q_proj.weight", [7, 3])
    bias = describe(qwen, f"{ATTENTION}.k_proj.bias", [3])
    output = describe(qwen, f"{ATTENTION}.o_proj.weight", [3, 7])
    assert query["head"] == output["head"] == 3
    assert query["residual_channel"] == output["residual_channel"] == 3
    assert query["head_kind"] == "query"
    assert query["head_channel"] == bias["head_channel"] == 1
    assert bias["head"] == 1 and bias["head_kind"] == "key_value"
    assert bias["query_heads"] == [2, 3] and bias["query_head_count"] == 2
    assert bias["residual_channel"] is None
    tied = describe(qwen, "model.embed_tokens.weight", [4, 6])
    assert tied["component"] == "tied" and tied["token_id"] == 4 and tied["residual_channel"] == 6
    norm = describe(qwen, f"{LAYER}.input_layernorm.weight", [6])
    assert norm["role"] == "Normalization" and norm["residual_channel"] == 6
    q_norm = describe(qwen, f"{ATTENTION}.q_norm.weight", [1])
    assert q_norm["head_channel"] == 1 and q_norm["residual_channel"] is None


def test_related_reads_exact_mlp_neuron_slices(qwen):
    calls = []

    def read_slice(tensor, axis, index):
        calls.append((tensor, axis, index))
        return np.array([0, -10 if axis == 1 else 1, 2, 0, 0, 0, 0, 0], dtype=np.float32)

    related = neighbors(qwen, f"{MLP}.up_proj.weight", [9, 3], read_slice)
    assert calls == [(f"{MLP}.gate_proj.weight", 0, 9), (f"{MLP}.down_proj.weight", 1, 9)]
    assert [(row["tensor"], row["indices"], row["score"]) for row in related] == [
        (f"{MLP}.down_proj.weight", [1, 9], -10.0),
        (f"{MLP}.gate_proj.weight", [9, 2], 2.0),
    ]
    related = neighbors(qwen, f"{MLP}.up_proj.weight", [9, 3], lambda *_: None)
    assert related == []


def test_value_to_output_neighborhood_uses_query_heads_in_group(qwen):
    calls = []

    def read_slice(tensor, axis, index):
        calls.append((tensor, axis, index))
        return np.array([0, 1, -2, np.nan, 0, 0, 0, 0], dtype=np.float32)

    related = neighbors(qwen, f"{ATTENTION}.v_proj.weight", [3, 0], read_slice)
    output = f"{ATTENTION}.o_proj.weight"
    assert calls == [(output, 1, 5), (output, 1, 7)]
    assert [row["indices"] for row in related] == [[2, 5], [2, 7]]
    assert all(row["score"] == -2.0 for row in related)


def test_gpt2_fused_and_transposed_axes(tmp_path):
    attention = "transformer.h.1.attn"
    mlp = "transformer.h.1.mlp"
    with _write_checkpoint(tmp_path, {"model_type": "gpt2", "n_embd": 4, "n_head": 2}, {
        f"{attention}.c_attn.weight": (4, 12), f"{attention}.c_attn.bias": (12,),
        f"{attention}.c_proj.weight": (4, 4), f"{mlp}.c_fc.weight": (4, 12),
        f"{mlp}.c_proj.weight": (12, 4), "transformer.wpe.weight": (7, 4),
    }) as workspace:
        query = describe(workspace, f"{attention}.c_attn.weight", [1, 3])
        value = describe(workspace, f"{attention}.c_attn.bias", [11])
        assert query["component"] == "query" and value["component"] == "value"
        assert query["head"] == value["head"] == 1
        assert value["head_channel"] == 1
        assert describe(workspace, f"{mlp}.c_fc.weight", [1, 11])["neuron"] == 11
        assert describe(workspace, "transformer.wpe.weight", [6, 2])["position_index"] == 6
        related = neighbors(workspace, f"{attention}.c_attn.weight", [1, 3],
                            lambda *_: np.arange(4, dtype=np.float32))
        assert [(row["tensor"], row["indices"]) for row in related] == [
            (f"{attention}.c_attn.weight", [3, 7])
        ]


def test_demo_token_and_neuron(tmp_path):
    with _write_checkpoint(tmp_path, {
        "format": "nwl-char-mlp-v1", "vocabulary": ["<pad>", "<bos>", "<unk>", "<eos>", "a"],
    }, {"head.weight": (5, 3), "embed.weight": (5, 2), "mlp.weight": (3, 6)}, demo=True) as workspace:
        head = describe(workspace, "head.weight", [4, 2])
        assert head["token_id"] == 4 and head["token"] == "a" and head["neuron"] == 2
        related = neighbors(workspace, "head.weight", [4, 2],
                            lambda tensor, *_: np.arange(6 if tensor == "mlp.weight" else 2, dtype=np.float32))
        assert [(row["tensor"], row["indices"]) for row in related] == [
            ("mlp.weight", [2, 5]), ("embed.weight", [4, 1]),
        ]

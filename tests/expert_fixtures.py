"""Authored checkpoint metadata and real weights for picker tests, not inference."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file


def write_expert_checkpoint(path, family="mixtral", *, layers=2, experts=2, dense_layers=(), sparse_step=1,
                            fused=False, sharded=False, dtype=np.float32):
    """Write tiny expert branches with deterministic nonzero values and config.

    These are structural/edit fixtures. They intentionally omit attention and
    tokenizer data; separate native Transformers tests check complete models.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    hidden, intermediate, shared_width = 4, 6, 8
    config = {"model_type": family, "hidden_size": hidden, "intermediate_size": intermediate,
              "num_hidden_layers": layers, "num_attention_heads": 2, "num_key_value_heads": 1,
              "vocab_size": 12, "max_position_embeddings": 64}
    if family == "mixtral":
        config.update(num_local_experts=experts, num_experts_per_tok=1)
    elif family in {"qwen2_moe", "qwen3_moe", "qwen3_next"}:
        config.update(num_experts=experts, num_experts_per_tok=1, moe_intermediate_size=intermediate,
                      decoder_sparse_step=sparse_step, mlp_only_layers=list(dense_layers))
        if family in {"qwen2_moe", "qwen3_next"}:
            config["shared_expert_intermediate_size"] = shared_width
    elif family != "llama":
        raise ValueError("Unknown authored expert fixture family")
    tensors = {}

    def add(name, shape):
        values = np.arange(1, 1 + int(np.prod(shape)), dtype=np.float32).reshape(shape)
        tensors[name] = (values + len(tensors)).astype(dtype)

    for layer in range(layers):
        prefix = f"model.layers.{layer}." + ("block_sparse_moe" if family == "mixtral" else "mlp")
        routed = (family == "mixtral" or (family in {"qwen2_moe", "qwen3_moe", "qwen3_next"} and experts
                                         and layer not in dense_layers and (layer + 1) % sparse_step == 0))
        projections = (("w1", [intermediate, hidden]), ("w3", [intermediate, hidden]), ("w2", [hidden, intermediate]))
        if family != "mixtral":
            projections = (("gate_proj", [intermediate, hidden]), ("up_proj", [intermediate, hidden]),
                           ("down_proj", [hidden, intermediate]))
        if not routed:
            for name, shape in projections:
                add(prefix + "." + name + ".weight", shape)
            continue
        add(prefix + ".gate.weight", [experts, hidden])
        if fused:
            add(prefix + ".experts.gate_up_proj", [experts, 2 * intermediate, hidden])
            add(prefix + ".experts.down_proj", [experts, hidden, intermediate])
        else:
            for expert in range(experts):
                for name, shape in projections:
                    add(f"{prefix}.experts.{expert}.{name}.weight", shape)
        if family in {"qwen2_moe", "qwen3_next"}:
            add(prefix + ".shared_expert_gate.weight", [1, hidden])
            for name, shape in (("gate_proj", [shared_width, hidden]), ("up_proj", [shared_width, hidden]),
                                ("down_proj", [hidden, shared_width])):
                add(prefix + ".shared_expert." + name + ".weight", shape)
    if sharded:
        assignments = {}
        for index in range(2):
            name = f"model-{index + 1:05d}-of-00002.safetensors"
            subset = {key: tensors[key] for key in sorted(tensors)[index::2]}
            save_file(subset, str(path / name))
            assignments.update({key: name for key in subset})
        index = {"metadata": {"total_size": sum(array.nbytes for array in tensors.values())}, "weight_map": assignments}
        (path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    else:
        save_file(tensors, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return path

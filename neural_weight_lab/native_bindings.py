"""Bind native Transformers 5 parameters to the original SafeTensors names.

Loaded lazily after execution preflight. Native forwards use packed expert
weights, while many checkpoints still store one matrix per projection. Expose
those matrices as disjoint leaf parameters so edits, gradients and atlas scans
refer to the same storage and coordinates as the file.
"""
from __future__ import annotations

import re

import torch
from torch.nn.utils import parametrize


_SPLIT_FAMILIES = {
    "deepseek_v2", "deepseek_v3", "flex_olmo", "glm4_moe", "jamba", "mixtral",
    "olmoe", "qwen2_moe", "qwen3_moe", "qwen3_next", "qwen3_5_moe_text", "qwen4_moe_text",
}
_GRANITE = {"granitemoe", "granitemoehybrid", "granitemoeshared"}
_GRANITE_RENAMES = {
    "input_linear.weight": "experts.gate_up_proj",
    "output_linear.weight": "experts.down_proj",
    "router.layer.weight": "router.weight",
}
_SPLIT_NAME = re.compile(
    r"^(model\.layers\.\d+\.(?:mlp|block_sparse_moe|feed_forward)\.experts)\."
    r"\d+\.(?:w[123]|gate_proj|up_proj|down_proj)\.weight$"
)


class _Joined(torch.autograd.Function):
    """The packed view already exists. Split its gradient in file order."""

    @staticmethod
    def forward(ctx, packed, *matrices):
        ctx.count = len(matrices)
        return packed.view_as(packed)

    @staticmethod
    def backward(ctx, gradient):
        return (None, *gradient.reshape(ctx.count, -1, gradient.shape[-1]).unbind())


class _ExpertMatrices(torch.nn.Module):
    def __init__(self, parts):
        super().__init__()
        self.parts = parts

    def right_inverse(self, weight):
        # Registration is done once on the final device. A gate/up projection
        # has two adjacent matrices *per expert*, in gate, up order.
        if weight.ndim != 3 or not weight.is_contiguous() or weight.shape[1] % self.parts:
            raise ValueError("Unsupported native expert parameter layout")
        self.packed = weight.detach()
        return self.packed.view(weight.shape[0] * self.parts, -1, weight.shape[-1]).unbind()

    def forward(self, *matrices):
        if not torch.is_grad_enabled():
            return self.packed
        return _Joined.apply(self.packed, *matrices)


def _bind_split(model, stored, prefix, family):
    mixtral = family == "mixtral"
    path = prefix.replace(".block_sparse_moe.", ".mlp.") if mixtral else prefix
    if not re.fullmatch(r"model\.layers\.\d+\.(?:mlp|feed_forward)\.experts", path):
        raise ValueError(f"Unrecognized expert layout for {prefix}")
    module = model.get_submodule(path)
    gate, up, down = ("w1", "w3", "w2") if mixtral else ("gate_proj", "up_proj", "down_proj")
    aliases = {}
    for attr, projections in (("gate_up_proj", (gate, up)), ("down_proj", (down,))):
        weight = module.get_parameter(attr)
        names = [f"{prefix}.{i}.{projection}.weight"
                 for i in range(weight.shape[0]) for projection in projections]
        if any(name not in stored for name in names) or f"{path}.{attr}" in stored:
            raise ValueError(f"Missing or conflicting expert projections in {prefix}")
        parametrize.register_parametrization(module, attr, _ExpertMatrices(len(projections)))
        leaves = module.parametrizations[attr]
        for i, name in enumerate(names):
            leaf = getattr(leaves, f"original{i}")
            expected = weight.view(len(names), -1, weight.shape[-1])[i]
            if (list(leaf.shape) != stored[name]["shape"] or leaf.data_ptr() != expected.data_ptr()
                    or leaf.stride() != expected.stride()):
                raise ValueError(f"Cannot bind expert projection {name} to its native storage")
            aliases[name] = f"{path}.parametrizations.{attr}.original{i}"
    return aliases


def _exaone_key(name):
    # Legacy EXAONE checkpoints are loaded by the installed Llama class.
    for previous, current in (
        ("transformer.wte.", "model.embed_tokens."), ("transformer.ln_f.", "model.norm."),
        ("transformer.h.", "model.layers."), (".attn.attention.", ".self_attn."),
        (".self_attn.out_proj.", ".self_attn.o_proj."), (".ln_1.", ".input_layernorm."),
        (".ln_2.", ".post_attention_layernorm."), (".mlp.c_fc_0.", ".mlp.gate_proj."),
        (".mlp.c_fc_1.", ".mlp.up_proj."), (".mlp.c_proj.", ".mlp.down_proj."),
    ):
        name = name.replace(previous, current)
    return name


def bind_native(model, stored):
    """Return an explicit, one-to-one map. The runtime checks complete coverage."""
    family = model.config.model_type
    module = {"qwen3_5_moe_text": "qwen3_5_moe", "qwen4_moe_text": "qwen4_moe",
              "exaone": "llama"}.get(family, family)
    if type(model).__module__ != f"transformers.models.{module}.modeling_{module}":
        return {}
    if family == "gpt_neox" and "embed_out.weight" in stored:
        return {"embed_out.weight": "lm_head.weight"}
    if family == "exaone":
        return {name: _exaone_key(name) for name in stored if name.startswith("transformer.")}
    if family == "lfm3":
        return {name: name.replace(".self_attn.gate_proj.", ".self_attn.g_proj.") for name in stored
                if ".self_attn.gate_proj." in name}
    aliases = {}
    if family in _GRANITE:
        for name in stored:
            prefix, _, tail = name.partition(".block_sparse_moe.")
            if tail in _GRANITE_RENAMES:
                aliases[name] = f"{prefix}.block_sparse_moe.{_GRANITE_RENAMES[tail]}"
    if family in _SPLIT_FAMILIES:
        groups = {match[1] for name in stored if (match := _SPLIT_NAME.fullmatch(name))}
        for prefix in sorted(groups):
            try:
                aliases.update(_bind_split(model, stored, prefix, family))
            except AttributeError as exc:
                raise ValueError(f"No matching native expert module for {prefix}") from exc
        if family == "mixtral":
            for name in stored:
                if name.endswith(".block_sparse_moe.gate.weight"):
                    aliases[name] = name.replace(".block_sparse_moe.", ".mlp.")
    return aliases

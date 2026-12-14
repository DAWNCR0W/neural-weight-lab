"""Architecture-specific weight labels and bounded structural follow-ups."""
from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice

import numpy as np

from .compatibility import read_config

_LAYER = re.compile(r"(?:^|\.)(?:layers|layer|blocks|block|h)\.(\d+)(?:\.|$)")
_SPLIT_FAMILIES = {
    "gemma", "gemma2", "gemma3_text", "llama", "mistral", "mixtral",
    "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "opt",
}
_SPLIT_ATTENTION = {"q_proj": "query", "k_proj": "key", "v_proj": "value", "o_proj": "output",
                    "out_proj": "output"}
_MLP_COMPONENTS = {
    "up_proj": ("up", 0), "gate_proj": ("gate", 0), "down_proj": ("down", 1),
    "w1": ("gate", 0), "w2": ("down", 1), "w3": ("up", 0),
    "fc1": ("up", 0), "fc2": ("down", 1),
}
_ATTENTION_LABELS = {
    "query": "Attention query", "key": "Attention key",
    "value": "Attention value", "output": "Attention output",
}
_MAX_SLICE_VALUES = 65_536
_MAX_SLICES = 12
_MAX_TOKENIZER_BYTES = 32 * 1_048_576


def layer_of(tensor: str) -> int | None:
    match = _LAYER.search(tensor)
    return int(match[1]) if match else None


def _config(workspace):
    source = workspace.source
    directory = source if source.is_dir() else source.parent
    for filename in ("nwl_model.json", "config.json"):
        path = directory / filename
        if path.is_file():
            try:
                return read_config(path)
            except (OSError, ValueError):
                return {}
    return {}


@lru_cache(maxsize=1)
def _load_tokenizer(path, signature):
    # The local serialized tokenizer is optional metadata and uses no model
    # classes or network access. The signature invalidates a replaced asset.
    from tokenizers import Tokenizer

    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        if _signature(info) != signature or not stat.S_ISREG(info.st_mode):
            return None
        data = stream.read(_MAX_TOKENIZER_BYTES + 1)
        if len(data) > _MAX_TOKENIZER_BYTES or _signature(os.fstat(stream.fileno())) != signature:
            return None
    return Tokenizer.from_buffer(data)


def _signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _token_text(workspace, token_id):
    source = workspace.source
    path = (source if source.is_dir() else source.parent) / "tokenizer.json"
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_TOKENIZER_BYTES:
            return None
        tokenizer = _load_tokenizer(path, _signature(info))
        if tokenizer is not None and tokenizer.id_to_token(token_id) is not None:
            return tokenizer.decode([token_id], skip_special_tokens=False)[:256]
    except Exception:
        # Missing or unreadable optional metadata leaves the numeric token ID usable.
        return None
    return None


def _positive(value):
    return value if type(value) is int and value > 0 else None


@dataclass(frozen=True)
class _Attention:
    component: str
    key: str
    projection_axis: int
    heads: int
    kv_heads: int
    head_dim: int
    channel: int

    @property
    def head(self):
        return self.channel // self.head_dim

    @property
    def local_dimension(self):
        return self.channel % self.head_dim

    @property
    def query_heads(self):
        if self.component in {"key", "value"}:
            group_size = self.heads // self.kv_heads
            return range(self.head * group_size, (self.head + 1) * group_size)
        return range(self.head, self.head + 1)


class _Circuit:
    def __init__(self, workspace, tensor, indices):
        self.workspace = workspace
        self.config = _config(workspace)
        family = self.config.get("model_type")
        self.family = family if isinstance(family, str) else None
        self.demo = self.config.get("format") == "nwl-char-mlp-v1"
        self.shapes = {item["name"]: item["shape"] for item in workspace.list_tensors()}
        self.tensor = tensor
        self.indices = indices
        shape = self.shapes.get(tensor)
        if shape is None:
            raise KeyError(tensor)
        if len(indices) != len(shape) or any(type(i) is not int or not 0 <= i < s for i, s in zip(indices, shape)):
            raise ValueError("Coordinate is outside the stored tensor.")
        self.shape = shape
        self.module, _, self.field = tensor.rpartition(".")
        self.prefix, _, self.child = self.module.rpartition(".")
        if not self.prefix:
            self.child = self.module
        self.attention = self._attention()
        self.mlp = self._mlp()

    def _attention(self):
        if not self._projection():
            return None
        heads = _positive(self.config.get("num_attention_heads", self.config.get("n_head")))
        hidden = _positive(self.config.get("hidden_size", self.config.get("n_embd")))
        if not heads or not hidden:
            return None
        kv_heads = _positive(self.config.get("num_key_value_heads", heads))
        head_dim = _positive(self.config.get("head_dim", hidden // heads))
        if not kv_heads or heads % kv_heads or not head_dim:
            return None
        if self.family == "gpt2" and self.prefix.endswith(".attn"):
            axis = 1 if self.field == "weight" else 0
            if self.child == "c_attn" and axis < len(self.shape) and self.shape[axis] == heads * head_dim * 3:
                component, channel = divmod(self.indices[axis], heads * head_dim)
                return _Attention(("query", "key", "value")[component], "fused", axis,
                                  heads, heads, head_dim, channel)
            if self.child == "c_proj" and len(self.shape) == 2 and self.shape[0] == heads * head_dim:
                return _Attention("output", self.child, 0, heads, heads, head_dim, self.indices[0])
            return None
        component = _SPLIT_ATTENTION.get(self.child)
        if self.family not in _SPLIT_FAMILIES or not self.prefix.endswith(".self_attn") or component is None:
            return None
        axis = 1 if component == "output" else 0
        expected_heads = kv_heads if component in {"key", "value"} else heads
        if axis >= len(self.shape) or self.shape[axis] != expected_heads * head_dim:
            return None
        return _Attention(component, self.child, axis, heads, kv_heads, head_dim, self.indices[axis])

    def _mlp(self):
        if not self._projection():
            return None
        roles = None
        if self.demo and self.module == "mlp":
            roles = {"mlp": ("up", 0)}
        elif self.family == "gpt2" and self.prefix.endswith(".mlp"):
            roles = {"c_fc": ("up", 1), "c_proj": ("down", 0)}
        elif self.family == "opt":
            roles = {"fc1": ("up", 0), "fc2": ("down", 1)}
        elif self.family in _SPLIT_FAMILIES and re.search(r"\.(?:mlp|experts\.\d+|shared_expert)$", self.prefix):
            roles = _MLP_COMPONENTS
        if roles is None or self.child not in roles:
            return None
        component, axis = roles[self.child]
        if self.field == "bias":
            axis = None if component == "down" else 0
        return component, axis, roles

    def _projection(self):
        return (self.field == "weight" and len(self.shape) == 2) or (
            self.field == "bias" and len(self.shape) == 1
        )

    def _token_table(self):
        if not self._projection():
            return None
        if self.demo:
            if self.tensor == "embed.weight":
                return "input", "head.weight"
            if self.tensor in {"head.weight", "head.bias"}:
                return "output", "embed.weight"
            return None
        tied = self.config.get("tie_word_embeddings", self.family in {"gpt2", "opt"}) is True
        if self.tensor in {"model.embed_tokens.weight", "transformer.wte.weight", "model.decoder.embed_tokens.weight",
                           "gpt_neox.embed_in.weight", "transformer.word_embeddings.weight"}:
            return ("tied" if tied else "input"), "lm_head.weight"
        if self.tensor in {"lm_head.weight", "lm_head.bias", "embed_out.weight", "embed_out.bias"}:
            input_name = next((name for name in (
                "model.embed_tokens.weight", "transformer.wte.weight", "model.decoder.embed_tokens.weight",
                "gpt_neox.embed_in.weight", "transformer.word_embeddings.weight",
            ) if name in self.shapes), None)
            return ("tied" if tied and self.field == "weight" else "output"), input_name
        return None

    def _details(self):
        role = "Tensor bias" if self.field == "bias" else "Tensor weight"
        result = {
            "role": role, "layer": layer_of(self.tensor), "head": None, "head_kind": None,
            "query_heads": [], "query_head_count": None, "neuron": None, "token_id": None, "token": None,
            "residual_channel": None, "head_channel": None, "component": None, "notes": [],
        }
        if not self.indices:
            return result
        token = self._token_table()
        if token:
            connection, _ = token
            result.update(role={"input": "Input token embedding", "output": "Output token score",
                                "tied": "Tied input embedding and output token score"}[connection],
                          token_id=self.indices[0], component=connection)
            if len(self.indices) == 2:
                if self.demo and connection == "input":
                    result["embedding_channel"] = self.indices[1]
                elif not self.demo:
                    hidden = self.config.get("hidden_size", self.config.get("n_embd"))
                    channel = "residual_channel" if hidden == self.shape[1] else "embedding_channel"
                    result[channel] = self.indices[1]
            if self.demo:
                vocabulary = self.config.get("vocabulary", [])
                if isinstance(vocabulary, list) and self.indices[0] < len(vocabulary):
                    token_text = vocabulary[self.indices[0]]
                    result["token"] = token_text if isinstance(token_text, str) else None
                if connection == "output" and len(self.indices) == 2:
                    result["neuron"] = self.indices[1]
            else:
                result["token"] = _token_text(self.workspace, self.indices[0])
            return result
        if self.tensor.endswith((".wpe.weight", ".embed_positions.weight")) and len(self.indices) == 2:
            result.update(role="Position embedding", component="position", position_index=self.indices[0],
                          residual_channel=self.indices[1])
            return result
        if self.attention:
            attn = self.attention
            result.update(role=_ATTENTION_LABELS[attn.component] + (" bias" if self.field == "bias" else " weight"),
                          component=attn.component, head=attn.head, head_channel=attn.local_dimension,
                          head_kind="key_value" if attn.component in {"key", "value"} else "query",
                          query_heads=list(islice(attn.query_heads, 64)), query_head_count=len(attn.query_heads))
            if len(self.indices) == 2:
                result["residual_channel"] = self.indices[1 - attn.projection_axis]
            if attn.component in {"key", "value"}:
                result["notes"].append(f"This key/value group serves {len(attn.query_heads)} query heads.")
            return result
        if self.mlp:
            component, axis, _ = self.mlp
            result.update(role=f"MLP {component} projection {self.field}", component=f"mlp_{component}",
                          neuron=self.indices[axis] if axis is not None else None)
            if not self.demo:
                if axis is not None and len(self.indices) == 2:
                    result["residual_channel"] = self.indices[1 - axis]
                elif axis is None and self.field == "bias":
                    result["residual_channel"] = self.indices[0]
            return result
        if len(self.indices) == 1 and re.search(r"(?:norm\d*|\.ln_\w+)\.(?:weight|bias)$", self.tensor):
            head_local = self.child in {"q_norm", "k_norm"}
            result.update(role="Attention head normalization" if head_local else "Normalization",
                          component="normalization")
            result["head_channel" if head_local else "residual_channel"] = self.indices[0]
        return result

    def _mlp_slices(self):
        if self.demo:
            if self.tensor.startswith("head.") and len(self.indices) == 2:
                return [("mlp.weight", 0, self.indices[1], "Produces the hidden neuron read by this token row")]
            if self.mlp:
                axis = self.mlp[1]
                return [("head.weight", 1, self.indices[axis], "Reads the same hidden neuron")]
        if not self.mlp or self.mlp[1] is None:
            return []
        component, axis, roles = self.mlp
        return [
            (f"{self.prefix}.{child}.weight", sibling_axis, self.indices[axis], "Same MLP neuron")
            for child, (sibling_component, sibling_axis) in roles.items() if sibling_component != component
        ]

    def _attention_slices(self):
        if not self.attention:
            return []
        attn = self.attention
        component = attn.component
        local = attn.local_dimension
        dim = attn.head_dim
        head = attn.head
        if attn.key == "fused" or (self.family == "gpt2" and attn.key == "c_proj"):
            input_name = f"{self.prefix}.c_attn.weight"
            output_name = f"{self.prefix}.c_proj.weight"
            if component in {"query", "key"}:
                counterpart = attn.channel + (attn.heads * dim if component == "query" else 0)
                other = "key" if component == "query" else "query"
                return [(input_name, 1, counterpart, f"Matching {other} component in this attention head")]
            if component == "value":
                return [(output_name, 0, attn.channel, "Reads the matching attention value channel")]
            return [(input_name, 1, 2 * attn.heads * dim + attn.channel,
                     "Supplies the matching attention value channel")]
        group_size = attn.heads // attn.kv_heads
        group_channel = (head // group_size * dim + local) if component in {"query", "output"} else attn.channel
        output = "out_proj" if self.family == "opt" else "o_proj"
        if component == "query":
            return [(f"{self.prefix}.k_proj.weight", 0, group_channel,
                     "Matching key component in the key/value group")]
        if component == "key":
            return [(f"{self.prefix}.q_proj.weight", 0, h * dim + local,
                     f"Matching query component in head {h}") for h in islice(attn.query_heads, _MAX_SLICES)]
        if component == "value":
            return [(f"{self.prefix}.{output}.weight", 1, h * dim + local,
                     f"Reads the matching value channel in query head {h}") for h in islice(attn.query_heads, _MAX_SLICES)]
        return [(f"{self.prefix}.v_proj.weight", 0, group_channel,
                 "Supplies the matching attention value channel")]

    def _embedding_slices(self):
        connection = self._token_table()
        if not connection or connection[0] == "tied" or not connection[1]:
            return []
        if len(self.indices) != 2:
            return []
        return [(connection[1], 0, self.indices[0], "Same token ID in the other token table")]

    def _norm_slices(self):
        if len(self.indices) != 1 or self.family not in _SPLIT_FAMILIES:
            return []
        channel = self.indices[0]
        if self.child == "input_layernorm":
            return [(f"{self.prefix}.self_attn.{part}_proj.weight", 1, channel,
                     "Reads this normalized residual channel") for part in ("q", "k", "v")]
        if self.child in {"post_attention_layernorm", "pre_feedforward_layernorm"}:
            # Gemma 2/3 apply post-attention normalization before the residual add.
            if self.child == "post_attention_layernorm" and self.family in {"gemma2", "gemma3_text"}:
                return []
            return [(f"{self.prefix}.mlp.{part}_proj.weight", 1, channel,
                     "Reads this normalized residual channel") for part in ("gate", "up")]
        return []

    def related(self, read_slice):
        rows = self._mlp_slices() + self._attention_slices() + self._embedding_slices() + self._norm_slices()
        results = []
        reads = 0
        for tensor, axis, index, relation in rows:
            shape = self.shapes.get(tensor)
            if shape is None or len(shape) != 2 or not 0 <= index < shape[axis]:
                continue
            size = shape[1 - axis]
            if not 0 < size <= _MAX_SLICE_VALUES or reads >= _MAX_SLICES:
                continue
            reads += 1
            try:
                data = read_slice(tensor, axis, index)
            except (KeyError, FileNotFoundError):
                continue
            if data is None:
                continue
            values = np.asarray(data)
            if values.shape != (size,) or not np.issubdtype(values.dtype, np.floating):
                raise ValueError("Expected a one-dimensional signed score slice matching the stored tensor.")
            magnitude = np.where(np.isfinite(values), np.abs(values), -np.inf)
            if tensor == self.tensor and len(self.indices) == 2 and self.indices[axis] == index:
                magnitude[self.indices[1 - axis]] = -np.inf
            candidate = int(magnitude.argmax())
            if not np.isfinite(magnitude[candidate]):
                continue
            indices = [index, candidate] if axis == 0 else [candidate, index]
            results.append({"tensor": tensor, "indices": indices, "score": float(values[candidate]),
                            "relation": relation})
        return sorted(results, key=lambda item: (-abs(item["score"]), item["tensor"], item["indices"]))


def describe(workspace, tensor: str, indices: list[int]) -> dict:
    """Describe a weight's stored role. The reported connections follow native architecture layout."""
    return _Circuit(workspace, tensor, indices)._details()


def neighbors(workspace, tensor: str, indices: list[int], read_slice) -> list[dict]:
    """Return the strongest-scoring coordinates on related rows or columns.

    The caller supplies a slice of signed estimates from one analysis. An
    available connection describes architecture, and its score describes that
    coordinate alone. Its joint or mediated effect requires a separate test.
    """
    return _Circuit(workspace, tensor, indices).related(read_slice)

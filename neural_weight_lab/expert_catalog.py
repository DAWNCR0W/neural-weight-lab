"""Conservative expert navigation from checkpoint names, shapes and config only.

The separate projections match native Mixtral, Qwen2-MoE,
Qwen3-MoE, Qwen3-Next and the Qwen3.5/4 MoE text decoders. Catalog support describes storage, not execution,
token routing, expert meanings or model quality. No weight values are read.
"""
from __future__ import annotations

import hashlib
import os
import re
import stat

from .compatibility import MAX_CONFIG_BYTES
from .tensors import EDITABLE_DTYPES, _json, _stat_signature


SCHEMA = "nwl-expert-catalog-v1"
SUPPORTED_FAMILIES = {"mixtral", "qwen2_moe", "qwen3_moe", "qwen3_next", "qwen3_5_moe_text", "qwen4_moe_text"}
SHARED_FAMILIES = {"qwen2_moe", "qwen3_next", "qwen3_5_moe_text", "qwen4_moe_text"}
DENSE_FAMILIES = {"gpt2", "llama", "qwen2", "qwen3", "gemma2", "opt", "gpt_neox", "phi3"}
MAX_CATALOG_COMPONENTS = 131_072
MAX_CATALOG_TENSORS = 200_000
COUNT_FIELDS = ("loaded_layer", "model_layer_count", "layer_count", "routed_expert_count", "shared_expert_count", "component_count")
EXPERT_MARKER = re.compile(r"(?:^|[._])(?:experts?|shared_experts?|moe|router|exps)(?:[._]|$)", re.I)
LAYER_BRANCH = re.compile(r"^model\.layers\.(0|[1-9][0-9]*)\.(block_sparse_moe|mlp)\.(.+)$")
SEPARATE_EXPERT = re.compile(r"\.experts\.(0|[1-9][0-9]*)\.(?:w1|w2|w3|gate_proj|up_proj|down_proj)\.weight$")


class _CatalogProblem(ValueError):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code = status, code


class _InvalidLayer(ValueError):
    """A well-formed layer selection must identify an actual catalogued layer."""


def _problem(status, code, message):
    raise _CatalogProblem(status, code, message)


def _configuration(runtime):
    present = [name for name in ("config.json", "nwl_model.json")
               if name in runtime._metadata or (runtime.directory / name).exists()
               or (runtime.directory / name).is_symlink()]
    if not present:
        _problem("unavailable", "missing_configuration", "Open a complete checkpoint with config.json to identify its expert layout.")
    if len(present) != 1:
        _problem("ambiguous", "multiple_configurations", "Both native and demo model configurations are present. Open one complete checkpoint.")
    name = present[0]
    path = runtime.directory / name
    info = path.stat(follow_symlinks=False)
    expected = runtime._metadata.get(name)
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_CONFIG_BYTES:
        _problem("unavailable", "invalid_configuration", "Model configuration must be a regular local JSON file no larger than 1 MiB.")
    if expected is None or _stat_signature(info) != expected:
        _problem("unavailable", "configuration_changed", "Model configuration changed after opening. Reopen the checkpoint before selecting experts.")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if _stat_signature(os.fstat(stream.fileno())) != expected:
            _problem("unavailable", "configuration_changed", "Model configuration changed before reading. Reopen the checkpoint.")
        raw = stream.read(MAX_CONFIG_BYTES + 1)
        after = os.fstat(stream.fileno())
    if (len(raw) != info.st_size or len(raw) > MAX_CONFIG_BYTES or _stat_signature(after) != expected
            or _stat_signature(path.stat(follow_symlinks=False)) != expected):
        _problem("unavailable", "configuration_changed", "Model configuration changed while reading. Reopen the checkpoint.")
    config = _json(raw)
    if not isinstance(config, dict):
        _problem("ambiguous", "invalid_configuration", "Model configuration must contain a JSON object.")
    return name, config, hashlib.sha256(raw).digest()


def _integer(config, key, *, minimum=1, maximum=2**31 - 1, default=None):
    value = config.get(key, default)
    if type(value) is not int or not minimum <= value <= maximum:
        _problem("ambiguous", "invalid_configuration", f"Expert layout requires a valid integer {key} in config.json.")
    return value


def _component(meta, identifier, label):
    shape = list(meta["shape"])
    return {"id": identifier, "label": label, "tensor": meta["name"], "shape": shape,
            "matrix_shape": list(shape), "dtype": meta["dtype"], "editable": meta["dtype"] in EDITABLE_DTYPES,
            "slice": None, "row": 0, "col": 0}


def _router(meta):
    return {"tensor": meta["name"], "shape": list(meta["shape"]), "dtype": meta["dtype"]}


def _layout(config, model_type, metadata, related, selected_layer):
    if config.get("quantization_config") is not None or config.get("compression_config") is not None:
        _problem("unsupported", "quantized_layout", "Packed or quantized expert layouts are not supported by this expert picker. Use tensor inspection.")
    if config.get("auto_map"):
        _problem("unsupported", "custom_layout", "Custom model code can change expert layout. This picker supports native checkpoint layouts only.")
    layer_count = _integer(config, "num_hidden_layers", maximum=4096)
    hidden = _integer(config, "hidden_size")
    count_key = "num_local_experts" if model_type == "mixtral" else "num_experts"
    if model_type == "qwen3_moe" and "num_local_experts" in config:
        # Transformers 5 serializes this alias even when num_experts was supplied.
        count_key = "num_local_experts"
        if "num_experts" in config and _integer(config, "num_experts", minimum=0) != config[count_key]:
            _problem("ambiguous", "invalid_configuration", "The expert counts in config.json disagree.")
    count = _integer(config, count_key, minimum=1 if model_type == "mixtral" else 0, maximum=65_536)
    if model_type == "mixtral":
        layers, block = list(range(layer_count)), "block_sparse_moe"
        intermediate = _integer(config, "intermediate_size")
        projections = (("gate", "Gate projection", "w1"), ("up", "Up projection", "w3"), ("down", "Down projection", "w2"))
    else:
        step = _integer(config, "decoder_sparse_step", maximum=4096, default=1)
        dense = config.get("mlp_only_layers", [])
        dense = [] if dense is None else dense
        if (not isinstance(dense, list) or len(dense) > layer_count
                or any(type(index) is not int or not 0 <= index < layer_count for index in dense)
                or len(set(dense)) != len(dense)):
            _problem("ambiguous", "invalid_configuration", "mlp_only_layers must list distinct valid layer indices.")
        dense = set(dense)
        layers = [index for index in range(layer_count) if count and index not in dense and (index + 1) % step == 0]
        block = "mlp"
        intermediate = _integer(config, "moe_intermediate_size") if layers else None
        projections = (("gate", "Gate projection", "gate_proj"), ("up", "Up projection", "up_proj"),
                       ("down", "Down projection", "down_proj"))
    shared = model_type in SHARED_FAMILIES
    if len(layers) * (count + int(shared)) * 3 > MAX_CATALOG_COMPONENTS:
        _problem("unsupported", "catalog_limit", "This checkpoint exceeds the bounded expert catalog. Use the tensor browser to inspect it.")
    shared_width = _integer(config, "shared_expert_intermediate_size") if shared and layers else None
    expected = {}
    for layer in layers:
        prefix = f"model.layers.{layer}.{block}"
        expected[prefix + ".gate.weight"] = [count, hidden]
        for expert in range(count):
            for identifier, _label, projection in projections:
                expected[f"{prefix}.experts.{expert}.{projection}.weight"] = ([hidden, intermediate] if identifier == "down"
                                                                           else [intermediate, hidden])
        if shared:
            expected[prefix + ".shared_expert_gate.weight"] = [1, hidden]
            for identifier, _label, projection in projections:
                expected[f"{prefix}.shared_expert.{projection}.weight"] = ([hidden, shared_width] if identifier == "down"
                                                                         else [shared_width, hidden])
    layer_set = set(layers)
    for name in metadata:
        match = LAYER_BRANCH.fullmatch(name)
        if match and (match[2] == "block_sparse_moe" or match[3].startswith("gate.")
                      or (int(match[1]) in layer_set and match[2] == block)):
            related.add(name)
    if any(".experts." in name and SEPARATE_EXPERT.search(name) is None for name in related):
        _problem("unsupported", "fused_or_unknown_layout", "Expert weights are fused, stacked, packed, or use an unrecognized layout. No expert slice is guessed.")
    if set(expected) != related:
        missing = len(set(expected) - related)
        extra = len(related - set(expected))
        _problem("ambiguous", "incomplete_or_conflicting_layout", f"Config and expert tensors disagree ({missing} missing, {extra} unexpected). Open a complete native checkpoint.")
    for name, shape in expected.items():
        meta = metadata[name]
        if meta["shape"] != shape:
            _problem("ambiguous", "shape_mismatch", "An expert or router tensor shape disagrees with config.json. No flattened expert slice is guessed.")
        if meta["dtype"] not in EDITABLE_DTYPES:
            _problem("unsupported", "non_floating_experts", "Expert navigation requires unpacked floating-point projection and router weights. Use tensor inspection for this storage format.")
    if selected_layer is not None and selected_layer not in layer_set:
        raise _InvalidLayer("The selected layer has no identified MoE experts in this checkpoint.")
    loaded = selected_layer if selected_layer is not None else layers[0] if layers else None
    result = []
    for layer in layers:
        summary = {"index": layer, "label": f"Layer {layer}", "routed_count": count,
                   "shared_count": int(shared), "component_count": (count + int(shared)) * 3,
                   "experts": [], "router": None, "shared_gate": None}
        result.append(summary)
        if layer != loaded:
            continue
        prefix = f"model.layers.{layer}.{block}"
        experts = []
        for expert in range(count):
            experts.append({"id": f"routed:{expert}", "index": expert, "kind": "routed", "label": f"Expert {expert}",
                            "components": [_component(metadata[f"{prefix}.experts.{expert}.{projection}.weight"], identifier, label)
                                           for identifier, label, projection in projections]})
        if shared:
            experts.append({"id": "shared", "index": None, "kind": "shared", "label": "Shared expert",
                            "components": [_component(metadata[f"{prefix}.shared_expert.{projection}.weight"], identifier, label)
                                           for identifier, label, projection in projections]})
        summary.update(experts=experts, router=_router(metadata[prefix + ".gate.weight"]),
                       shared_gate=_router(metadata[prefix + ".shared_expert_gate.weight"]) if shared else None)
    return {"layers": result, "loaded_layer": loaded, "model_layer_count": layer_count, "layer_count": len(layers),
            "routed_expert_count": count * len(layers), "shared_expert_count": int(shared) * len(layers),
            "component_count": (count + int(shared)) * len(layers) * 3}


def inspect_expert_catalog(runtime, layer=None):
    """Return a fail-closed catalog without importing models or reading weights."""
    if layer is not None and (type(layer) is not int or not 0 <= layer < 4096):
        raise _InvalidLayer("Expert layer must be an integer from 0 through 4095.")
    result = {"schema": SCHEMA, "status": "unavailable", "model_type": None, "layout": None,
              "revision": runtime.workspace.revision, "metadata_only": True, "layers": [], "issues": [], "message": "",
              **{field: None for field in COUNT_FIELDS},
              "counts_scope": "Counts include every identified MoE layer. Components count gate, up and down projection matrices; routers and shared output gates are separate.",
              "scope": "Layer and expert indices are zero-based checkpoint identifiers. Projection labels describe architecture, not abilities. Selection identifies one tensor; edits affect only the explicitly selected cell or window."}
    try:
        runtime.workspace._ensure_unchanged()
        metadata = runtime._tensor_meta
        if len(metadata) > MAX_CATALOG_TENSORS or any(len(name) > 1024 for name in metadata):
            _problem("unsupported", "catalog_limit", "Checkpoint metadata exceeds the bounded expert catalog. Use tensor inspection.")
        config_name, config, config_identity = _configuration(runtime)
        model_type = "tiny-char-mlp" if config_name == "nwl_model.json" else config.get("model_type")
        if not isinstance(model_type, str):
            _problem("ambiguous", "missing_model_type", "config.json must declare a model_type before experts can be identified.")
        result["model_type"] = model_type
        related = {name for name in metadata if EXPERT_MARKER.search(name)}
        if config_name == "nwl_model.json" and config.get("format") != "nwl-char-mlp-v1":
            _problem("unsupported", "unknown_demo_layout", "This demo model layout is not recognized by the expert picker.")
        if model_type in DENSE_FAMILIES or model_type == "tiny-char-mlp":
            declared_experts = any(config.get(key) not in (None, 0) for key in
                                   ("num_experts", "num_local_experts", "n_routed_experts", "n_shared_experts"))
            if related or declared_experts:
                _problem("ambiguous", "dense_expert_conflict", "The dense model type conflicts with expert metadata. Use the tensor browser until the checkpoint layout is clarified.")
            if layer is not None:
                raise _InvalidLayer("This dense model has no MoE layer to select.")
            result.update(status="no_experts", message="This is a dense model with no MoE experts. Select a weight tensor to inspect or edit it.")
            configured_layers = config.get("num_hidden_layers")
            result.update(model_layer_count=configured_layers if type(configured_layers) is int and configured_layers > 0 else None,
                          layer_count=0, routed_expert_count=0, shared_expert_count=0, component_count=0)
        elif model_type not in SUPPORTED_FAMILIES:
            _problem("unsupported", "unsupported_family", "This model has no supported expert layout. Choose a weight in the tensor browser.")
        else:
            details = _layout(config, model_type, metadata, related, layer)
            result.update(details)
            if details["layers"]:
                result.update(status="supported", layout="separate_expert_projections",
                              message="Select a layer, expert, and projection. Expert numbers do not identify named abilities.")
            else:
                result.update(status="no_experts", message="This configuration uses dense MLP layers and contains no routed experts.")
        runtime.workspace._ensure_unchanged()
        final_name, _final_config, final_identity = _configuration(runtime)
        if final_name != config_name or final_identity != config_identity:
            _problem("unavailable", "configuration_changed", "Model configuration changed while identifying experts. Reopen the checkpoint.")
    except _InvalidLayer:
        raise
    except _CatalogProblem as exc:
        result.update(status=exc.status, layers=[], layout=None, message=str(exc), issues=[{"code": exc.code, "message": str(exc)}])
        result.update({field: None for field in COUNT_FIELDS})
    except (OSError, ValueError, RecursionError) as exc:
        message = f"Expert metadata is unavailable: {exc}"
        result.update(status="unavailable", layers=[], layout=None, message=message,
                      issues=[{"code": "invalid_metadata", "message": message}])
        result.update({field: None for field in COUNT_FIELDS})
    return result

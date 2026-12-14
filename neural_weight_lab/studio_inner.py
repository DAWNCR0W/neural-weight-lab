"""Find and replay a bounded set of internal MLP weight interventions."""
from __future__ import annotations

from collections import Counter
import math
import re

import numpy as np

from .atlas_gradient import _bindings
from .influence_discovery import _assert_safe_to_trace
from .influence_probe import _display_token, _forward
from .prompting import _preserve_rng
from .runtime import _torch

_MAX_INPUT_TOKENS = 256
_SHORTLIST = 8
_MAX_CANDIDATES = 5
_CHUNK_ELEMENTS = 524_288
# These names and layer output conventions are known for the native classes.
# Sparse experts, fused and transposed weights need their own selection path.
_MLP_WRITES = {
    "gemma", "gemma2", "gemma3_text", "llama", "mistral", "qwen2", "qwen3",
}
_LAYER_WRITE = re.compile(r"^(?:.*\.)?layers\.(\d+)\.mlp\.down_proj$")


def _layer_modules(runtime):
    torch = _torch()
    if runtime._backend == "torch-demo":
        return {0: runtime.model.mlp}
    family = getattr(getattr(runtime.model, "config", None), "model_type", None)
    if family not in _MLP_WRITES:
        return {}
    return {
        int(match[1]): module
        for name, module in runtime.model.named_modules()
        if (match := _LAYER_WRITE.fullmatch(name)) and type(module) is torch.nn.Linear
    }


def _layer_bindings(runtime):
    modules = _layer_modules(runtime)
    if not modules:
        return {}
    bindings, _skipped = _bindings(runtime)
    names = {
        id(binding.parameters[0]): binding.row["tensor"]
        for binding in bindings if len(binding.parameters) == 1
    }
    counts = Counter(id(value) for _, value in runtime.model.named_parameters(remove_duplicate=False))
    stored = Counter(id(runtime._params[name]) for name in runtime._tensor_meta if name in runtime._params)
    result = {}
    for layer, module in modules.items():
        parameter_id = id(module.weight)
        if parameter_id in names and counts[parameter_id] == stored[parameter_id] == 1:
            result[layer] = module, names[parameter_id]
    return result


def available_inner_layers(runtime):
    """Return supported dense MLP layers on the already loaded runtime."""
    if runtime.model is None or runtime._loaded_revision != runtime.revision:
        return []
    return sorted(_layer_bindings(runtime))


def _strong_connections(torch, weight, activations, *, last_position_only, preference):
    """Choose at most one strong connection per input channel, with stable ties."""
    inputs = activations.detach()
    dtype = torch.float64 if inputs.dtype == torch.float64 else torch.float32
    if last_position_only:
        amplitude = inputs[-1, :].abs()
        position = np.full(inputs.shape[-1], len(inputs) - 1, dtype=np.int64)
    else:
        amplitude, positions = inputs.abs().max(dim=0)
        position = positions.cpu().numpy()
    if not torch.isfinite(amplitude).all():
        raise ValueError("The selected MLP produced non-finite activations.")

    width = weight.shape[1]
    step = max(1, _CHUNK_ELEMENTS // weight.shape[0])
    best_rows = []
    scores = []
    # Take one winner for each column, so one active neuron cannot occupy
    # all eight slots by having many large outgoing weights.
    for start in range(0, width, step):
        stop = min(start + step, width)
        columns = weight[:, start:stop].detach().to(dtype=dtype)
        magnitudes = columns.abs()
        if preference is not None:
            magnitudes.mul_(preference.to(dtype=dtype)[:, None])
        magnitudes, rows = magnitudes.max(dim=0)
        products = magnitudes * amplitude[start:stop]
        if not torch.isfinite(products).all():
            raise ValueError("The selected MLP produced non-finite contributions.")
        scores.extend(products.cpu().tolist())
        best_rows.extend(rows.cpu().tolist())

    order = sorted(range(width), key=lambda column: (-scores[column], column))
    picked = [column for column in order[:_SHORTLIST] if scores[column] > 0]
    return [(best_rows[column], column, int(position[column])) for column in picked]


def _probability(logits, target_id):
    log_probability = -float(np.logaddexp.reduce(logits - logits[target_id]))
    if not math.isfinite(log_probability):
        raise ValueError("The selected intervention produced a non-finite score.")
    return math.exp(log_probability), log_probability


def _output_preference(runtime, logits, target_id, output_width, *, last_position_only):
    """Weight shortlist rows by their alignment with the next-token contest."""
    if not last_position_only:
        return None
    model, norm = runtime.model, None
    if runtime._backend == "torch-demo":
        head = model.head
    elif getattr(model.config, "model_type", None) in {"qwen2", "qwen3"}:
        head, norm = model.get_output_embeddings(), model.model.norm.weight
    else:
        return None
    if head.weight.shape != (len(logits), output_width):
        return None
    competitors = logits.copy()
    competitors[target_id] = -np.inf
    other = int(competitors.argmax())
    rows = head.weight.detach()
    torch = _torch()
    dtype = torch.float64 if rows.dtype == torch.float64 else torch.float32
    difference = rows[target_id].to(dtype) - rows[other].to(dtype)
    if norm is not None:
        difference = difference * norm.detach().to(dtype)
    difference = difference.abs()
    if torch.isfinite(difference).all() and difference.max().item() > 0:
        return difference / difference.max()
    return None


def discover_inner(runtime, trace, target_id, layer=None):
    """Replay one scalar set to zero per shortlisted connection.

    The caller serializes model access. The ranking applies to the next token
    in the first recorded prompt. Each trial starts from the active weights.
    """
    if (trace.runtime is not runtime or trace.revision != runtime.revision
            or trace.model is not runtime.model or runtime._loaded_revision != runtime.revision):
        raise ValueError("The model changed. Inspect the prompt again before finding internal weights.")
    runtime.workspace._ensure_unchanged()
    runtime._check_provenance()
    if type(target_id) is not int or not 0 <= target_id < len(trace.logits[0]):
        raise ValueError("Choose a valid next token before finding internal weights.")
    ids = trace.token_ids[0]
    if not 1 <= len(ids) <= _MAX_INPUT_TOKENS:
        raise ValueError(f"Internal weight search supports a primary prompt of up to {_MAX_INPUT_TOKENS} tokens.")
    bindings = _layer_bindings(runtime)
    layers = sorted(bindings)
    if not layers:
        raise ValueError("Internal search requires an independently stored dense MLP projection. "
                         "Choose a coordinate to test an individual weight on this model.")
    if layer is None:
        layer = layers[-1]
    if type(layer) is not int or layer not in bindings:
        raise ValueError("Choose a supported MLP layer.")
    module, name = bindings[layer]
    torch = _torch()
    _assert_safe_to_trace(runtime, torch)
    runtime._preflight_resources(name, analysis="inference")
    parameter = module.weight
    forward = _forward(runtime, torch)
    spec = runtime.workspace._spec(name)
    samples = []
    model_layers = getattr(getattr(runtime.model, "config", None), "num_hidden_layers", None)
    last_only = (runtime._backend == "torch-demo"
                 or type(model_layers) is int and layer == model_layers - 1)

    def record(_module, args, _output):
        samples.append(args[0].detach())

    def logits():
        return forward(ids, 1, None)[0].cpu().to(torch.float64).numpy()

    candidates = []
    with _preserve_rng(), torch.no_grad(), torch.autocast(device_type=runtime._device.type, enabled=False):
        handle = module.register_forward_hook(record)
        try:
            baseline = logits()
        finally:
            handle.remove()
        if len(samples) != 1 or tuple(samples[0].shape) != (1, len(ids), parameter.shape[1]):
            raise ValueError("The selected MLP does not expose one input activation per prompt token.")
        before_probability, before_log_probability = _probability(baseline, target_id)
        activations = samples[0][0]
        preference = _output_preference(runtime, baseline, target_id, parameter.shape[0],
                                        last_position_only=last_only)
        shortlist = _strong_connections(torch, parameter, activations, last_position_only=last_only,
                                       preference=preference)

        for row, column, position in shortlist:
            index = row, column
            activation = float(activations[position, column].item())
            value = float(parameter[index].item())
            stored_value = runtime.workspace._current(spec, runtime.workspace._flat(spec, list(index)))
            with runtime._temporary_sparse(parameter, [index], [0.0]):
                after = logits()
            after_probability, after_log_probability = _probability(after, target_id)
            candidates.append({
                "tensor": name, "indices": list(index), "value": stored_value,
                "runtime_value": value, "activation": activation, "position": position,
                "position_token_id": ids[position], "position_token": _display_token(runtime, ids[position]),
                "contribution": activation * value, "suggested_value": 0.0,
                "method": "full_model_replay",
                "before_probability": before_probability, "after_probability": after_probability,
                "before_log_probability": before_log_probability, "after_log_probability": after_log_probability,
                "delta_log_probability": after_log_probability - before_log_probability,
                "before_top_id": int(np.argmax(baseline)), "after_top_id": int(np.argmax(after)),
            })

    runtime.workspace._ensure_unchanged()
    runtime._check_provenance()
    candidates.sort(key=lambda candidate: (-abs(candidate["delta_log_probability"]), candidate["indices"]))
    return {
        "layer": layer, "available_layers": layers, "tensor": name, "tested": len(shortlist),
        "target_id": target_id, "method": "full_model_replay", "candidates": candidates[:_MAX_CANDIDATES],
        "selection": ("Shortlists up to eight strong activation × weight connections in one dense MLP, "
                      "using a different input channel for each trial. "
                      + ("Prioritizes channels aligned with the selected token and its leading competitor. "
                         if preference is not None else "")
                      + "Each score measures a separate model replay after setting that weight to zero "
                      "on the primary prompt."),
    }

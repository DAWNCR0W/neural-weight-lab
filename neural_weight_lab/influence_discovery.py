"""Find candidate weights using bounded projection-gradient calculations."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re

from .runtime import _torch

_CHUNK_ELEMENTS = 262_144
_MODULE_LIMIT = 128
_MAX_EXAMPLE_TOKENS = 256
_MAX_EXAMPLES = 16
_METHOD = "peak_absolute_weight_times_gradient"
_ATTENTION_FAMILIES = {
    "gemma", "gemma2", "gemma3_text", "llama", "mistral", "mixtral", "qwen2",
    "qwen2_moe", "qwen3", "qwen3_moe",
}
_LAYER = re.compile(r"(?:^|\.)(?:layers|layer|blocks|block|h)\.(\d+)(?:\.|$)")


@dataclass
class Projection:
    name: str
    module_name: str
    module: object
    transposed: bool
    layer: int | None

    @property
    def shape(self):
        shape = tuple(self.module.weight.shape)
        return shape[::-1] if self.transposed else shape


def _projections(runtime, scope):
    torch = _torch()
    model = runtime.model
    sources = {}
    for name in runtime._tensor_meta:
        parameter = runtime._params.get(name)
        if parameter is not None:
            sources.setdefault(id(parameter), []).append(name)
    uses = Counter(id(parameter) for _, parameter in model.named_parameters(remove_duplicate=False))
    found = []
    skipped = {}
    for module_name, module in model.named_modules():
        transposed = (type(module).__module__ == "transformers.pytorch_utils"
                      and type(module).__name__ == "Conv1D")
        if not (type(module) is torch.nn.Linear or transposed):
            continue
        parameter = module.weight
        for name in sources.get(id(parameter), []):
            if uses[id(parameter)] != 1 or len(sources[id(parameter)]) != 1:
                skipped[name] = "shared_parameter"
            elif parameter.ndim != 2 or not parameter.is_floating_point() or not parameter.numel():
                skipped[name] = "unsupported_projection_storage"
            else:
                match = _LAYER.search(module_name)
                found.append(Projection(name, module_name, module, transposed, int(match[1]) if match else None))

    known = {projection.name: projection for projection in found}
    if scope:
        if scope in known:
            found = [known[scope]]
        elif scope in runtime._tensor_meta:
            raise ValueError("This stored tensor is not an independent native Linear or Conv1D weight. "
                             "Use Inspect weight for a coordinate experiment, or choose another search scope.")
        else:
            prefix = scope.removesuffix(".") + "."
            found = [projection for projection in found if projection.name.startswith(prefix)]
            if not found:
                raise ValueError("No eligible projection matches this tensor name or prefix.")
    if not found:
        raise ValueError("No independent native Linear or Conv1D weights are available for candidate search. "
                         "Open an executable dense model or use Inspect weight for a coordinate experiment.")
    excluded = len(runtime._tensor_meta) - len(known) - len(skipped)
    return sorted(found, key=lambda item: item.name), {
        "outside_projection_scope": excluded,
        **Counter(skipped.values()),
    }, len(known)


def _attention_layout(model, projection):
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) not in _ATTENTION_FAMILIES:
        return None
    attention, _, child = projection.module_name.rpartition(".")
    if not attention.endswith(".self_attn"):
        return None
    if child not in {"q_proj", "k_proj", "v_proj", "o_proj"}:
        return None
    heads = getattr(config, "num_attention_heads", None)
    hidden = getattr(config, "hidden_size", None)
    if type(heads) is not int or heads < 1 or type(hidden) is not int:
        return None
    head_dim = getattr(config, "head_dim", None) or hidden // heads
    count = getattr(config, "num_key_value_heads", heads) if child in {"k_proj", "v_proj"} else heads
    axis = "input" if child == "o_proj" else "output"
    width = projection.shape[1 if axis == "input" else 0]
    if type(count) is int and count > 0 and type(head_dim) is int and head_dim > 0 and count * head_dim == width:
        return axis, count, head_dim
    return None


def _mlp_neuron_axis(model, projection):
    module = projection.module_name
    if module == "mlp" and model.__class__.__name__ == "TinyCharMLP":
        return "output"
    parent, _, child = module.rpartition(".")
    family = getattr(getattr(model, "config", None), "model_type", None)
    if family in _ATTENTION_FAMILIES and (".mlp" in parent or ".block_sparse_moe.experts." in parent):
        if child in {"gate_proj", "up_proj", "w1", "w3"}:
            return "output"
        if child in {"down_proj", "w2"}:
            return "input"
    if family == "gpt2" and parent.endswith(".mlp"):
        return {"c_fc": "output", "c_proj": "input"}.get(child)
    if family == "opt":
        return {"fc1": "output", "fc2": "input"}.get(child)
    if family == "gpt_neox" and parent.endswith(".mlp"):
        return {"dense_h_to_4h": "output", "dense_4h_to_h": "input"}.get(child)
    return None


def _as_matrix(value):
    return value.detach().reshape(-1, value.shape[-1])


def _chunk_top(torch, saliency, row, col, k, *, transposed):
    """Select exact top coordinates with stable storage-index ties."""
    matrix = saliency.T if transposed else saliency
    flat = matrix.flatten()
    count = min(k, flat.numel())
    values, indices = torch.topk(flat, count, sorted=True)
    threshold = values[-1]
    # topk's tie order varies by device. Return the earliest threshold ties
    # without sorting the entire slab or synchronizing with the host.
    higher = values > threshold
    order = torch.arange(flat.numel(), device=flat.device)
    _, earliest = torch.topk(torch.where(flat == threshold, -order, -flat.numel()), count)
    slots = torch.arange(count, device=flat.device)
    selected = torch.where(higher, indices, earliest[(slots - higher.sum()).clamp_min(0)])
    ix = torch.div(selected, matrix.shape[1], rounding_mode="floor")
    iy = selected.remainder(matrix.shape[1])
    offsets = (col, row) if transposed else (row, col)
    return flat[selected], torch.stack((ix + offsets[0], iy + offsets[1]), dim=1)


def _measure(torch, model, projection, traces, example, top_k, check_cancel):
    rows, cols = projection.shape
    weight = projection.module.weight.detach()
    weight = weight.T if projection.transposed else weight
    # FP32 arithmetic for reduced-precision weights bounds the scratch space and
    # avoids over/underflow from multiplying individual low-precision entries.
    dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    matrices = [(x.to(dtype=dtype), grad.to(dtype=dtype)) for x, grad in traces]
    output_totals = torch.zeros(rows, device=weight.device, dtype=dtype)
    attention = _attention_layout(model, projection)
    neuron_axis = _mlp_neuron_axis(model, projection)
    need_input_totals = neuron_axis == "input" or (attention and attention[0] == "input")
    input_totals = torch.zeros(cols, device=weight.device, dtype=dtype) if need_input_totals else None
    column_step = min(cols, _CHUNK_ELEMENTS)
    row_step = max(1, _CHUNK_ELEMENTS // column_step)
    scores, indices = [], []
    for row in range(0, rows, row_step):
        for col in range(0, cols, column_step):
            check_cancel()
            rs = slice(row, min(row + row_step, rows))
            cs = slice(col, min(col + column_step, cols))
            gradient = None
            for inputs, outputs in matrices:
                contribution = outputs[:, rs].T @ inputs[:, cs]
                if gradient is None:
                    gradient = contribution
                else:
                    gradient.add_(contribution)
            saliency = gradient.mul_(weight[rs, cs]).abs_()
            output_totals[rs].add_(saliency.sum(dim=1))
            if input_totals is not None:
                input_totals[cs].add_(saliency.sum(dim=0))
            values, locations = _chunk_top(torch, saliency, row, col, top_k, transposed=projection.transposed)
            scores.append(values)
            indices.append(locations)

    axis_value, axis_index = output_totals.max(dim=0)
    average = output_totals.mean().item() / cols
    if not math.isfinite(average):
        raise ValueError(f"Candidate saliency contains a non-finite value in {projection.name}.")
    result = {
        "tensor": projection.name, "module": projection.module_name, "layer": projection.layer,
        "score": average, "parameters": rows * cols, "example_index": example,
        "axis": {"kind": "output_channel", "index": axis_index.item(), "score": axis_value.item() / cols,
                 "example_index": example},
    }
    if attention:
        axis, heads, width = attention
        totals = input_totals if input_totals is not None else output_totals
        head_scores = totals.reshape(heads, width).mean(dim=1) / (rows if axis == "input" else cols)
        value, index = head_scores.max(dim=0)
        result["attention_head"] = {"axis": axis, "index": index.item(), "score": value.item(),
                                    "example_index": example}
    if neuron_axis == "output":
        result["mlp_neuron"] = {"axis": "output", "index": result["axis"]["index"], "score": result["axis"]["score"],
                               "example_index": example}
    elif neuron_axis == "input":
        value, index = input_totals.max(dim=0)
        result["mlp_neuron"] = {"axis": "input", "index": index.item(), "score": value.item() / rows,
                               "example_index": example}
    winners = sorted(zip(torch.cat(scores).cpu().tolist(), torch.cat(indices).cpu().tolist()),
                     key=lambda item: (-item[0], item[1]))[:top_k]
    candidates = [{
        "tensor": projection.name, "module": projection.module_name, "layer": projection.layer,
        "indices": location, "score": value, "example_index": example,
    } for value, location in winners if value > 0]
    return result, candidates


def _summarize_layers(projections, per_example, retained):
    eligible = Counter()
    for projection in projections:
        if projection.layer is not None:
            eligible[projection.layer] += 1
    by_layer = {}
    for module in per_example:
        if module["layer"] is not None:
            by_layer.setdefault(module["layer"], []).append(module)
    for layer, observed in by_layer.items():
        coordinates = sum(row["parameters"] for row in observed)
        score = math.fsum(row["score"] * (row["parameters"] / coordinates) for row in observed)
        best = min(observed, key=lambda row: (-row["score"], row["tensor"]))
        if layer not in retained or score > retained[layer]["score"]:
            retained[layer] = {
                "layer": layer, "score": score, "example_index": best["example_index"],
                "observed_tensors": len(observed), "eligible_tensors": eligible[layer],
                "observed_coordinates": coordinates, "strongest_tensor": best["tensor"],
            }


def _assert_safe_to_trace(runtime, torch):
    runtime._assert_probe_hooks_absent()
    from torch.nn.modules import module as global_hooks
    if global_hooks._global_backward_hooks or global_hooks._global_backward_pre_hooks:
        raise ValueError("Candidate search requires no global backward hooks.")
    if any(module.training or module._backward_hooks or module._backward_pre_hooks
           for module in runtime.model.modules()):
        raise ValueError("Candidate search requires evaluation mode and no existing module backward hooks.")
    if torch.is_inference_mode_enabled():
        raise ValueError("Run candidate search outside Torch inference mode.")


def discover(runtime, examples, *, scope="", top_k=6, cancel_check=None, progress=None):
    """Rank supported stored projection weights by peak absolute weight × gradient.

    The caller owns the runtime lock and must synchronize the active revision
    before calling. Only the embedding output requires a gradient. Temporary
    output hooks record activation gradients and detached projection inputs.
    Weight-gradient slabs are calculated and discarded one at a time using
    dW = dY.T @ X. No parameter or optimizer gradient is materialized.
    """
    torch = _torch()
    if type(top_k) is not int or not 1 <= top_k <= 32:
        raise ValueError("Choose between 1 and 32 candidate weights.")
    if not isinstance(scope, str) or len(scope.strip()) > 2048:
        raise ValueError("Use a tensor name, a tensor prefix, or an empty search scope.")
    examples = runtime._validate_examples(examples)
    if len(examples) > _MAX_EXAMPLES:
        raise ValueError(f"Use up to {_MAX_EXAMPLES} discovery examples.")
    if runtime.model is None or runtime._loaded_revision != runtime.revision:
        raise ValueError("Load the current model revision before candidate search.")
    model = runtime.model
    _assert_safe_to_trace(runtime, torch)
    for example in examples:
        prompt_tokens = max(1, len(runtime._encode(example["prompt"])))
        target_tokens = len(runtime._encode(example["target"]))
        if not target_tokens:
            raise ValueError("Each discovery target must encode to at least one token.")
        if prompt_tokens + target_tokens > _MAX_EXAMPLE_TOKENS:
            raise ValueError(f"Each discovery prompt and target may use up to {_MAX_EXAMPLE_TOKENS} tokens.")
    scope = scope.strip()
    projections, skipped, eligible = _projections(runtime, scope)
    embedding = (model.embed if runtime._backend == "torch-demo" else model.get_input_embeddings())
    if not isinstance(embedding, torch.nn.Module):
        raise ValueError("This architecture does not expose an input embedding module for candidate search.")
    def check():
        runtime._cancel(cancel_check)

    handles = []
    anchors = []
    traces = {}
    flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    retained = {}
    layers = {}
    observed_counts = Counter()
    candidates = []
    untraced_examples = 0
    total_projections = len(examples) * len(projections)
    completed = 0

    def seed(_module, _args, output):
        if not isinstance(output, torch.Tensor) or not output.is_floating_point():
            raise ValueError("Candidate search requires a floating-point input embedding output.")
        if not output.requires_grad:
            output.requires_grad_(True)
        anchors.append(output)

    def hook(projection):
        def capture(_module, args, kwargs, output):
            if not isinstance(output, torch.Tensor) or not output.requires_grad:
                return
            x = args[0] if args else next(iter(kwargs.values()), None)
            if not isinstance(x, torch.Tensor):
                raise ValueError(f"Cannot observe projection input for {projection.name}.")
            inputs = _as_matrix(x)

            def collect(gradient):
                traces.setdefault(projection.name, []).append((inputs, _as_matrix(gradient)))

            output.register_hook(collect)
        return capture

    try:
        if progress is not None:
            progress(0, total_projections)
        for parameter, _ in flags:
            parameter.requires_grad_(False)
        handles.append(embedding.register_forward_hook(seed))
        for projection in projections:
            handles.append(projection.module.register_forward_hook(hook(projection), with_kwargs=True))
        with torch.enable_grad(), torch.autocast(device_type=runtime._device.type, enabled=False):
            for number, example in enumerate(examples):
                check()
                anchors.clear()
                traces.clear()
                score, _ = runtime._score(example["prompt"], example["target"])
                if anchors and score.requires_grad:
                    torch.autograd.grad(score, tuple(anchors), allow_unused=True)
                del score
                anchors.clear()
                if not traces:
                    untraced_examples += 1
                with torch.no_grad():
                    per_example = []
                    for projection in projections:
                        check()
                        completed += 1
                        if projection.name in traces:
                            summary, shortlist = _measure(torch, model, projection, traces.pop(projection.name),
                                                          number, top_k, check)
                            per_example.append(summary)
                            observed_counts[projection.name] += 1
                            previous = retained.get(projection.name, summary)
                            best = dict(summary if summary["score"] > previous["score"] else previous)
                            for key in ("axis", "attention_head", "mlp_neuron"):
                                if key in summary:
                                    best[key] = max((previous[key], summary[key]), key=lambda row: row["score"])
                            retained[projection.name] = best
                            by_coordinate = {(row["tensor"], tuple(row["indices"])): row for row in candidates}
                            for row in shortlist:
                                key = row["tensor"], tuple(row["indices"])
                                if key not in by_coordinate or row["score"] > by_coordinate[key]["score"]:
                                    by_coordinate[key] = row
                            candidates = sorted(by_coordinate.values(),
                                                key=lambda row: (-row["score"], row["tensor"], row["indices"]))[:top_k]
                        if progress is not None and (completed % 8 == 0 or completed == total_projections):
                            progress(completed, total_projections)
                    _summarize_layers(projections, per_example, layers)
    except (MemoryError, torch.OutOfMemoryError) as exc:
        raise ValueError("Candidate search ran out of memory. Shorten the examples or use a "
                         "smaller model or a device with more memory.") from exc
    finally:
        for handle in handles:
            handle.remove()
        for parameter, flag in flags:
            parameter.requires_grad_(flag)
        anchors.clear()
        traces.clear()

    check()
    modules = sorted(retained.values(), key=lambda row: (-row["score"], row["tensor"]))
    for row in modules:
        row["examples_observed"] = observed_counts[row["tensor"]]
    coordinates = {p.name: math.prod(p.shape) for p in projections}
    return {
        "candidates": candidates, "modules": modules[:_MODULE_LIMIT],
        "layers": sorted(layers.values(), key=lambda row: (-row["score"], row["layer"]))[:_MODULE_LIMIT],
        "coverage": {
            "method": _METHOD,
            "ranking": "Maximum absolute weight-times-score-gradient over observed discovery examples.",
            "module_ranking": "Maximum per-example mean absolute weight-times-score-gradient.",
            "layer_ranking": "Maximum per-example coordinate-weighted mean over observed layer projections.",
            "requested_scope": scope, "examples": len(examples),
            "checkpoint_tensors": len(runtime._tensor_meta), "checkpoint_eligible_tensors": eligible,
            "eligible_tensors": len(projections), "observed_tensors": len(modules),
            "unobserved_tensors": len(projections) - len(modules),
            "eligible_coordinates": sum(coordinates.values()),
            "observed_coordinates": sum(coordinates[name] for name in observed_counts),
            "observed_coordinate_examples": sum(coordinates[name] * count for name, count in observed_counts.items()),
            "examples_without_gradients": untraced_examples, "retained_modules": min(len(modules), _MODULE_LIMIT),
            "skipped_reasons": skipped,
            "limits": {"projection_scratch_elements": _CHUNK_ELEMENTS, "example_tokens": _MAX_EXAMPLE_TOKENS,
                       "examples": _MAX_EXAMPLES, "reported_modules": _MODULE_LIMIT},
        },
    }

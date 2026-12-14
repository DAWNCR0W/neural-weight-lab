"""Stream signed first-order zeroing scores for executable checkpoint scalars."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from threading import Lock

import numpy as np

from .influence_discovery import _assert_safe_to_trace
from .influence_probe import _encode_examples, _forward
from .prompting import _preserve_rng
from .runtime import _NonFiniteScoreError, _torch

CHUNK_ELEMENTS = 1_048_576
MAX_TOKENS = 256


@dataclass
class _Binding:
    row: dict
    parameters: tuple


def _storage_key(parameter):
    # A storage view can have several Python Parameter objects. Collapse only
    # views that address the same coordinates with the same logical ordering.
    return (parameter.untyped_storage().data_ptr(), parameter.device, parameter.dtype,
            parameter.storage_offset(), tuple(parameter.shape),
            tuple(0 if size == 1 else stride for size, stride in zip(parameter.shape, parameter.stride())))


def _overlapping_views(keys):
    intervals = defaultdict(list)
    for key, parameter in keys.items():
        pointer, device, _dtype, offset, shape, stride = key
        size = parameter.element_size()
        end = offset + sum((length - 1) * step for length, step in zip(shape, stride)) + 1
        intervals[(pointer, device)].append((offset * size, end * size, key))
    overlapping = set()
    for views in intervals.values():
        end = -1
        last = None
        for start, stop, key in sorted(views, key=lambda row: (row[0], row[1])):
            if start < end:
                overlapping.update((last, key))
            if stop > end:
                end, last = stop, key
    return overlapping


def _bindings(runtime):
    if runtime.model is None or runtime._loaded_revision != runtime.revision:
        raise ValueError("Load the current model revision before scanning its weights.")
    torch = _torch()
    by_storage = defaultdict(dict)
    storage_parameters = {}
    for name, parameter in runtime._params.items():
        if parameter.layout == torch.strided and parameter.numel() and not parameter.is_meta:
            key = _storage_key(parameter)
            by_storage[key][name] = parameter
            storage_parameters[key] = parameter

    overlapping = _overlapping_views(storage_parameters)
    source_names = defaultdict(list)
    skipped = []
    for name, meta in sorted(runtime._tensor_meta.items()):
        row = {"tensor": name, "shape": list(meta["shape"]), "count": int(meta["count"])}
        parameter = runtime._params.get(name)
        if parameter is None:
            reason = "not_an_executable_parameter"
        elif not meta["editable"] or not parameter.is_floating_point():
            reason = "nonfloating_or_read_only"
        elif not parameter.numel():
            reason = "empty_parameter"
        elif (parameter.layout != torch.strided or parameter.is_meta or not parameter.is_leaf
              or parameter.device != runtime._device):
            reason = "unsupported_parameter_layout"
        elif _storage_key(parameter) in overlapping:
            reason = "overlapping_parameter_views"
        else:
            source_names[_storage_key(parameter)].append(row)
            continue
        skipped.append({**row, "reason": reason})

    selected = []
    for key, rows in source_names.items():
        canonical = rows[0]
        parameters_by_name = by_storage[key]
        unique_parameters = tuple({id(parameter): parameter for parameter in parameters_by_name.values()}.values())
        selected.append(_Binding({**canonical, "aliases": sorted(set(parameters_by_name) - {canonical["tensor"]})},
                                 unique_parameters))
    return selected, skipped


def layout(runtime):
    """Return stable, canonical stored tensors and explicitly skipped tensors."""
    selected, skipped = _bindings(runtime)
    return [binding.row for binding in selected], skipped


def _read_chunk(runtime, value, start, count):
    if value.is_contiguous():
        return value.view(-1).narrow(0, start, count)
    return value[runtime._flat_indices(value, start, count)]


def _emit_binding(runtime, torch, binding, gradients, emit, check_cancel):
    name = binding.row["tensor"]
    parameter = binding.parameters[0].detach()
    scores_dtype = torch.float64 if parameter.dtype == torch.float64 else torch.float32
    for start in range(0, parameter.numel(), CHUNK_ELEMENTS):
        check_cancel()
        count = min(CHUNK_ELEMENTS, parameter.numel() - start)
        combined = None
        for gradient in gradients:
            if gradient is None:
                continue
            gradient_chunk = _read_chunk(runtime, gradient, start, count)
            if combined is None:
                combined = gradient_chunk.to(dtype=scores_dtype, copy=True)
            else:
                combined.add_(gradient_chunk)
        values = _read_chunk(runtime, parameter, start, count).to(dtype=scores_dtype)
        combined.mul_(values).neg_()
        output = np.ascontiguousarray(combined.float().cpu().numpy(), dtype=np.float32)
        if not np.isfinite(output).all():
            raise _NonFiniteScoreError(f"Non-finite weight sensitivity in {name}; inspect the active weights or execution precision.")
        emit(name, start, output)


def measure(runtime, example, emit, cancel_check=None):
    """Emit -weight * d(score)/d(weight) for one prepared prompt and target.

    Scores use execution weights and gradient precision, with FP32 products
    (FP64 products for FP64 models) followed by FP32 export. Hooks stream
    completed leaf gradients and release them before autograd visits the
    remaining leaves. Autograd may run the writer callback on a worker thread.
    The caller must serialize model access and discard partial output on errors.
    """
    torch = _torch()
    runtime._cancel(cancel_check)
    selected, _ = _bindings(runtime)
    if not selected:
        raise ValueError("There are no editable floating checkpoint parameters to scan.")
    _assert_safe_to_trace(runtime, torch)
    parameters = list(runtime.model.parameters())
    if any(parameter.grad is not None or parameter._backward_hooks
           or getattr(parameter, "_post_accumulate_grad_hooks", None)
           for parameter in parameters):
        raise ValueError("Weight scanning needs a model without existing parameter gradients or gradient hooks.")

    largest = max(selected, key=lambda binding: binding.row["count"] * binding.parameters[0].element_size())
    runtime._preflight_resources(largest.row["tensor"], analysis="gradient")
    (prompt, target), = _encode_examples(runtime, [example], generation_tokens=0)
    limit = min(MAX_TOKENS, runtime._context_limit())
    if len(prompt) + len(target) > limit:
        raise ValueError(f"Weight scanning supports up to {limit} prompt and target tokens per example.")

    flags = [(parameter, parameter.requires_grad) for parameter in parameters]
    revision = runtime.revision
    selected_ids = {id(parameter) for binding in selected for parameter in binding.parameters}
    observed = set()
    pending = {}
    handles = []
    writer_lock = Lock()

    def check():
        runtime._cancel(cancel_check)

    def publish(binding, gradients):
        _emit_binding(runtime, torch, binding, gradients, emit, check)
        observed.add(binding.row["tensor"])

    def leaf_hook(binding):
        def after_accumulation(parameter):
            with writer_lock, torch.no_grad():
                try:
                    check()
                    gradient = parameter.grad.detach()
                    if gradient.is_sparse:
                        gradient = gradient.to_dense()
                    if len(binding.parameters) == 1:
                        publish(binding, (gradient,))
                    else:
                        # Distinct autograd leaves can share one storage view.
                        # Sum their contributions before exposing its score.
                        collected = pending.setdefault(binding.row["tensor"], {})
                        collected[id(parameter)] = gradient
                        if len(collected) == len(binding.parameters):
                            publish(binding, tuple(collected.values()))
                            del pending[binding.row["tensor"]]
                finally:
                    parameter.grad = None
        return after_accumulation

    try:
        for parameter, _flag in flags:
            parameter.requires_grad_(id(parameter) in selected_ids)
        for binding in selected:
            hook = leaf_hook(binding)
            for parameter in binding.parameters:
                handles.append(parameter.register_post_accumulate_grad_hook(hook))
        with _preserve_rng(), torch.enable_grad(), torch.autocast(device_type=runtime._device.type, enabled=False):
            logits = _forward(runtime, torch)(prompt + target[:-1], len(target), cancel_check)
            expected = torch.tensor(target, dtype=torch.long, device=runtime._device)
            score = logits.log_softmax(dim=-1).gather(-1, expected[:, None]).mean()
            baseline = score.detach().item()
            if not np.isfinite(baseline):
                raise _NonFiniteScoreError("The model produced a non-finite target score.")
            if score.requires_grad:
                score.backward()
        with torch.no_grad():
            for binding in selected:
                remaining = pending.pop(binding.row["tensor"], {})
                if remaining:
                    publish(binding, tuple(remaining.values()))
    except (MemoryError, torch.OutOfMemoryError) as exc:
        raise ValueError("Weight scanning ran out of memory. Use a device with more memory, a smaller model, "
                         "or fewer prompt and target tokens.") from exc
    finally:
        for handle in handles:
            handle.remove()
        for parameter, flag in flags:
            parameter.grad = None
            parameter.requires_grad_(flag)
        pending.clear()

    check()
    if runtime.revision != revision:
        raise ValueError("Workspace revision changed while scanning the weights.")
    runtime._check_provenance()
    runtime.workspace._ensure_unchanged()
    return {
        "score": baseline,
        "target_tokens": len(target),
        "gradient_dtype": str(largest.parameters[0].dtype).removeprefix("torch."),
        "unused": [binding.row["tensor"] for binding in selected if binding.row["tensor"] not in observed],
        "observed_tensors": len(observed),
        "observed_coordinates": sum(binding.row["count"]
                                    for binding in selected if binding.row["tensor"] in observed),
    }

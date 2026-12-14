"""Stream a signed second-order Taylor approximation of individual scalar edits.

A Rademacher probe z estimates a Hessian diagonal as z * (H @ z). Taking
the Hessian-vector products inside disjoint parameter blocks has the same
expected diagonal while limiting gradient and probe storage. Repeated
backward passes cannot capture finite perturbations across nonlinear regimes.
"""
from __future__ import annotations

import math

import numpy as np

from .atlas_gradient import CHUNK_ELEMENTS, MAX_TOKENS, _bindings, _read_chunk
from .influence_discovery import _assert_safe_to_trace
from .influence_probe import _encode_examples, _forward
from .prompting import _preserve_rng
from .runtime import _NonFiniteScoreError, _torch

MAX_PROBES = 32
MAX_SEED = (1 << 63) - 1
BLOCK_BYTES = 256 * 1024**2
# First gradient, direction, Hessian-vector product, diagonal accumulator
# and staging. The saved backward graph and model activations cost extra.
BLOCK_BUFFER_FACTOR = 6


def _block_groups(bindings):
    block = []
    used = 0
    for binding in bindings:
        size = sum(parameter.numel() * parameter.element_size() for parameter in binding.parameters)
        if block and used + size > BLOCK_BYTES:
            yield block, used
            block = []
            used = 0
        block.append(binding)
        used += size
    if block:
        yield block, used


def _check_resources(runtime, max_block_bytes):
    estimate = runtime._preflight_resources()
    budget = estimate["budget_bytes"]
    if budget is not None and estimate["estimated_known_bytes"] + max_block_bytes > budget:
        raise ValueError(
            f"Curvature needs approximately {max_block_bytes:,} extra bytes for known derivative buffers, "
            "exceeding NWL_MEMORY_BUDGET_MB. Use a smaller model or adjust the budget and leave room for activations."
        )
    cuda = estimate["cuda"]
    if cuda is not None:
        reusable = max(0, cuda["reserved_bytes"] - cuda["allocated_bytes"])
        if max_block_bytes > cuda["free_bytes"] + reusable:
            raise ValueError(
                "Curvature derivative buffers exceed available CUDA memory. Use a device with more free memory "
                "and leave room for activations or use the gradient method."
            )


def _hutchinson(runtime, torch, block, parameters, gradient, probes, generator, check):
    outputs = tuple(index for index, value in enumerate(gradient) if value is not None and value.requires_grad)
    if not outputs:
        return {}
    block_positions = []
    offset = 0
    for binding in block:
        indices = range(offset, offset + len(binding.parameters))
        if any(gradient[index] is not None for index in indices):
            block_positions.append((binding, indices))
        offset = indices.stop
    output_tensors = tuple(gradient[index] for index in outputs)
    diagonal = {}
    for probe in range(probes):
        check()
        directions = {}
        for binding, indices in block_positions:
            check()
            template = binding.parameters[0]
            # Physical aliases must receive the same perturbation so that the
            # diagonal includes mixed derivatives between their autograd leaves.
            direction = torch.empty(template.shape, dtype=template.dtype, device=template.device)
            direction.bernoulli_(0.5, generator=generator).mul_(2).sub_(1)
            for index in indices:
                directions[index] = direction
        hvp = torch.autograd.grad(
            output_tensors, parameters, grad_outputs=tuple(directions[index] for index in outputs),
            allow_unused=True, retain_graph=probe + 1 < probes,
        )
        with torch.no_grad():
            for binding, indices in block_positions:
                check()
                name = binding.row["tensor"]
                count = binding.row["count"]
                reference = binding.parameters[0]
                values = diagonal.get(name)
                if values is None:
                    values = diagonal[name] = torch.zeros(count, dtype=reference.dtype, device=reference.device)
                vector = directions[indices.start].view(-1)
                for index in indices:
                    derivative = hvp[index]
                    if derivative is None:
                        continue
                    if derivative.is_sparse:
                        derivative = derivative.to_dense()
                    for start in range(0, count, CHUNK_ELEMENTS):
                        check()
                        length = min(CHUNK_ELEMENTS, count - start)
                        values.narrow(0, start, length).addcmul_(
                            _read_chunk(runtime, derivative, start, length),
                            vector.narrow(0, start, length),
                            value=1 / probes,
                        )
                    del derivative
                del values, vector
        del hvp, directions, direction
    return diagonal


def _measure_block(runtime, torch, block, score, emit, probes, generator, check):
    parameters = tuple(parameter for binding in block for parameter in binding.parameters)
    target_score = score()
    baseline = target_score.detach().item()
    if not math.isfinite(baseline):
        raise _NonFiniteScoreError("The model produced a non-finite target score.")
    if not target_score.requires_grad:
        return baseline, set()
    gradients = torch.autograd.grad(target_score, parameters, create_graph=True, allow_unused=True)
    gradients = tuple(value.to_dense() if value is not None and value.is_sparse else value
                      for value in gradients)
    diagonal = _hutchinson(runtime, torch, block, parameters, gradients, probes, generator, check)
    observed = set()
    offset = 0
    with torch.no_grad():
        for binding in block:
            parameter = binding.parameters[0].detach()
            end = offset + len(binding.parameters)
            derivatives = tuple(value for value in gradients[offset:end] if value is not None)
            offset = end
            if not derivatives:
                continue
            name = binding.row["tensor"]
            curvature = diagonal.get(name)
            for start in range(0, parameter.numel(), CHUNK_ELEMENTS):
                check()
                length = min(CHUNK_ELEMENTS, parameter.numel() - start)
                weights = _read_chunk(runtime, parameter, start, length)
                scores = _read_chunk(runtime, derivatives[0], start, length).clone()
                for derivative in derivatives[1:]:
                    scores.add_(_read_chunk(runtime, derivative, start, length))
                scores.mul_(weights).neg_()
                if curvature is not None:
                    scores.addcmul_(weights.square(), curvature.narrow(0, start, length), value=0.5)
                output = np.ascontiguousarray(scores.float().cpu().numpy(), dtype=np.float32)
                if not np.isfinite(output).all():
                    raise _NonFiniteScoreError(
                        f"Non-finite curvature in {name}. Inspect the active weights and execution precision."
                    )
                emit(name, start, output)
            observed.add(name)
    return baseline, observed


def measure_curvature(runtime, example, emit, cancel_check=None, *, probes=4, seed=0):
    """Emit -weight * gradient + weight² * estimated Hessian diagonal / 2.

    The caller serializes model access and discards partial output on error.
    The algorithm leaves the checkpoint, overlay and runtime parameters intact.
    """
    if type(probes) is not int or not 1 <= probes <= MAX_PROBES:
        raise ValueError(f"Choose between 1 and {MAX_PROBES} Hessian probes.")
    if type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"Choose a Hessian random seed from 0 through {MAX_SEED}.")
    torch = _torch()

    def check():
        runtime._cancel(cancel_check)

    check()
    selected, _ = _bindings(runtime)
    if not selected:
        raise ValueError("There are no editable floating checkpoint parameters to scan.")
    _assert_safe_to_trace(runtime, torch)
    parameters = list(runtime.model.parameters())
    if any(parameter.grad is not None or parameter._backward_hooks
           or getattr(parameter, "_post_accumulate_grad_hooks", None) for parameter in parameters):
        raise ValueError("Curvature needs a model without existing parameter gradients or gradient hooks.")
    if runtime._device.type not in {"cpu", "cuda"}:
        raise ValueError("Curvature currently uses CPU or CUDA. Restart with NWL_DEVICE=cpu or NWL_DEVICE=cuda.")
    if any(parameter.dtype not in {torch.float32, torch.float64}
           for binding in selected for parameter in binding.parameters):
        raise ValueError("Curvature needs FP32 or FP64 execution. Restart with NWL_EXECUTION_DTYPE=reference.")
    (prompt, target), = _encode_examples(runtime, [example], generation_tokens=0)
    limit = min(MAX_TOKENS, runtime._context_limit())
    if len(prompt) + len(target) > limit:
        raise ValueError(f"Weight scanning supports up to {limit} prompt and target tokens per example.")

    from torch.nn.attention import SDPBackend, sdpa_kernel

    blocks = list(_block_groups(selected))
    max_block_bytes = BLOCK_BUFFER_FACTOR * max(size for _, size in blocks)
    _check_resources(runtime, max_block_bytes)
    revision = runtime.revision
    generator = torch.Generator(device=runtime._device).manual_seed(seed)
    flags = [(parameter, parameter.requires_grad) for parameter in parameters]
    observed = set()
    baseline = None
    forward = _forward(runtime, torch)
    expected = torch.tensor(target, dtype=torch.long, device=runtime._device)[:, None]

    def score():
        logits = forward(prompt + target[:-1], len(target), cancel_check)
        return logits.log_softmax(dim=-1).gather(-1, expected).mean()

    try:
        with (_preserve_rng(), torch.enable_grad(), sdpa_kernel(SDPBackend.MATH),
              torch.autocast(device_type=runtime._device.type, enabled=False)):
            for block, _ in blocks:
                check()
                active = {id(parameter) for binding in block for parameter in binding.parameters}
                for parameter, _ in flags:
                    parameter.requires_grad_(id(parameter) in active)
                block_score, measured = _measure_block(runtime, torch, block, score, emit, probes, generator, check)
                if baseline is None:
                    baseline = block_score
                elif not math.isclose(block_score, baseline, rel_tol=1e-6, abs_tol=1e-6):
                    raise ValueError("The model baseline changed between curvature blocks. Use deterministic evaluation.")
                observed.update(measured)
    except (MemoryError, torch.OutOfMemoryError) as exc:
        raise ValueError("Curvature ran out of memory. Use a device with more memory, a smaller model, "
                         "or fewer input tokens.") from exc
    except RuntimeError as exc:
        message = str(exc).lower()
        if "can't allocate memory" in message or "out of memory" in message:
            raise ValueError("Curvature ran out of memory. Use a device with more memory, a smaller model, "
                             "or fewer input tokens.") from exc
        if ("derivative for" in message and "not implemented" in message) or "double backward" in message:
            raise ValueError("A model operator lacks second derivatives on this device. Use the gradient method.") from exc
        raise
    finally:
        for parameter, flag in flags:
            parameter.requires_grad_(flag)

    check()
    if runtime.revision != revision:
        raise ValueError("Workspace revision changed while scanning the weights.")
    runtime._check_provenance()
    runtime.workspace._ensure_unchanged()
    return {
        "score": baseline,
        "target_tokens": len(target),
        "gradient_dtype": str(selected[0].parameters[0].dtype).removeprefix("torch."),
        "unused": [binding.row["tensor"] for binding in selected if binding.row["tensor"] not in observed],
        "observed_tensors": len(observed),
        "observed_coordinates": sum(binding.row["count"]
                                    for binding in selected if binding.row["tensor"] in observed),
        "curvature": {
            "method": "signed_hutchinson_hessian_diagonal_v1",
            "probes": probes,
            "seed": seed,
            "blocks": len(blocks),
            "max_block_coordinates": max(sum(binding.row["count"] for binding in block) for block, _ in blocks),
            "estimated_block_buffer_bytes": max_block_bytes,
            "attention_backend": "sdpa_math",
        },
    }

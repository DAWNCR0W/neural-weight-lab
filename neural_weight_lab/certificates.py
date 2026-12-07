"""Exact rational bounds for a deliberately narrow frozen affine circuit.

This module does not certify a complete floating-point neural network. Its
claim concerns exact-real arithmetic with a measured activation vector held
fixed and independent weight-coordinate intervals in one terminal linear map.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math

import numpy as np

MAX_AFFINE_ELEMENTS = 65_536
MAX_OUTPUTS = 1024
MAX_COORDINATES = 4096


def _cancel(check):
    if check is not None:
        check()


def _approx(value):
    try:
        result = float(value)
    except OverflowError:
        return None
    return result if math.isfinite(result) else None


def certify_affine_box(weights, bias, activation, coordinates, epsilon=0.01, winner=None, cancel_check=None):
    """Prove strict pairwise margins over independent real weight intervals.

    Inputs first become float64 arrays; the claim concerns those converted
    values, not an arbitrary-precision Decimal/integer supplied by a caller.
    Python floats denote their exact binary rational values. All comparisons
    deciding certification use Fraction arithmetic; decimal display values
    are not used in the proof. The box changes only listed weight coordinates.
    """
    w, b, h = (np.asarray(value, dtype=np.float64) for value in (weights, bias, activation))
    if w.ndim != 2 or b.shape != (w.shape[0],) or h.shape != (w.shape[1],):
        raise ValueError("Affine certificate needs matrix weights, matching bias, and one activation vector")
    if not 2 <= w.shape[0] <= MAX_OUTPUTS or w.shape[1] < 1 or w.size > MAX_AFFINE_ELEMENTS:
        raise ValueError(f"Frozen affine certificate is limited to 2..{MAX_OUTPUTS} outputs and {MAX_AFFINE_ELEMENTS} matrix elements")
    if not all(np.isfinite(value).all() for value in (w, b, h)):
        raise ValueError("Affine certificate inputs must be finite")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (float, int)) or not math.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be a finite number between 0 and 1")
    if not isinstance(coordinates, list) or not 1 <= len(coordinates) <= MAX_COORDINATES:
        raise ValueError(f"Select between 1 and {MAX_COORDINATES} weight coordinates")
    checked = []
    for coordinate in coordinates:
        if not isinstance(coordinate, list) or len(coordinate) != 2 or any(type(index) is not int for index in coordinate):
            raise ValueError("Every weight coordinate must contain two integer indices")
        row, column = coordinate
        if not 0 <= row < w.shape[0] or not 0 <= column < w.shape[1]:
            raise ValueError("Weight coordinate is out of range")
        checked.append((row, column))
    if len(set(checked)) != len(checked):
        raise ValueError("Weight coordinates must be unique")
    if winner is not None and (type(winner) is not int or not 0 <= winner < w.shape[0]):
        raise ValueError("winner must be a valid output index")
    _cancel(cancel_check)
    exact_h = [Fraction.from_float(float(value)) for value in h]
    exact_epsilon = Fraction.from_float(float(epsilon))
    logits, row_radii = [], [Fraction(0) for _ in b]
    digest = hashlib.sha256()
    digest.update(json.dumps({"activation": [str(value) for value in exact_h],
                              "bias": [str(Fraction.from_float(float(value))) for value in b]},
                             sort_keys=True, separators=(",", ":")).encode())
    for row, values in enumerate(w):
        _cancel(cancel_check)
        exact_weights = [Fraction.from_float(float(value)) for value in values]
        digest.update(json.dumps([str(value) for value in exact_weights], separators=(",", ":")).encode())
        logits.append(Fraction.from_float(float(b[row])) + sum((value * hidden for value, hidden in zip(exact_weights, exact_h)), Fraction(0)))
    for row, column in checked:
        row_radii[row] += exact_epsilon * abs(exact_h[column])
    exact_winner = max(range(len(logits)), key=lambda index: logits[index])
    chosen = exact_winner if winner is None else winner
    margins = []
    for competitor, logit in enumerate(logits):
        if competitor == chosen:
            continue
        _cancel(cancel_check)
        baseline_margin = logits[chosen] - logit
        worst_drop = row_radii[chosen] + row_radii[competitor]
        lower_bound = baseline_margin - worst_drop
        margins.append({"competitor": competitor, "baseline_margin_exact": str(baseline_margin),
                        "worst_case_drop_exact": str(worst_drop), "lower_bound_exact": str(lower_bound),
                        "lower_bound_approx": _approx(lower_bound), "strictly_positive": lower_bound > 0})
    certified = all(item["strictly_positive"] for item in margins)
    worst = min(margins, key=lambda item: Fraction(item["lower_bound_exact"]))
    _cancel(cancel_check)
    return {"status": "certified" if certified else "unknown", "certified": certified,
            "scope": "exact_real_affine_top1_with_frozen_activation",
            "input_coercion": "Inputs are converted to float64 arrays and then interpreted as exact binary rationals. The claim concerns these converted values.",
            "winner": chosen, "exact_affine_winner": exact_winner,
            "winner_logit_exact": str(logits[chosen]), "epsilon_exact": str(exact_epsilon),
            "epsilon": float(epsilon), "coordinates": [list(value) for value in checked],
            "matrix_shape": list(w.shape), "margin_bounds": margins,
            "minimum_margin_exact": worst["lower_bound_exact"], "minimum_margin_approx": worst["lower_bound_approx"],
            "most_limiting_competitor": worst["competitor"],
            "frozen_activation_exact": [str(value) for value in exact_h], "affine_circuit_sha256": digest.hexdigest(),
            "reason": "Every pairwise exact-real margin stays strictly positive over the specified independent coordinate box." if certified else "At least one pairwise margin is nonpositive at the box bound; strict top-1 stability is not certified.",
            "assumptions": ["The observed hidden activation vector is held exactly fixed.",
                            "Only the listed linear weight coordinates vary independently by at most epsilon in exact real arithmetic.",
                            "Bias and all other weights stay fixed.",
                            "Inference rounding, upstream changes, other inputs, and multi-token generation are outside this claim."],
            "method": "Exact binary-rational affine pairwise-margin bounds, computed with fractions.Fraction; no floating-point arithmetic decides the certificate."}


def certify_frozen_head(runtime, prompt, coordinates, epsilon=0.01, cancel_check=None):
    """Attach the narrow affine claim to the observed terminal demo head.

    General Transformers architectures are intentionally unsupported: a shared
    embedding/output weight may alter the supposedly frozen hidden activation.
    """
    from .runtime import _torch
    if not isinstance(prompt, str) or len(prompt) > 8192:
        raise ValueError("Prompt must be a string of at most 8192 characters")
    _cancel(cancel_check)
    runtime._ensure_model()
    torch = _torch()
    if runtime._backend != "torch-demo":
        raise ValueError("Frozen-head certificates currently support only the untied terminal head of the built-in character demo")
    model = runtime.model
    head = getattr(model, "head", None)
    if type(head) is not torch.nn.Linear or head.bias is None:
        raise ValueError("The demo terminal head must be a Linear module with bias")
    if set(dict(model.named_children())) != {"embed", "mlp", "head"}:
        raise ValueError("The demo architecture was modified; cannot establish the terminal head assumptions")
    if head.weight.numel() > MAX_AFFINE_ELEMENTS or head.out_features > MAX_OUTPUTS:
        raise ValueError("Demo head exceeds the bounded certificate size")
    if any(module._forward_hooks or module._forward_pre_hooks for module in model.modules()):
        raise ValueError("Remove existing forward hooks before certifying the unmodified demo circuit")
    storage = head.weight.untyped_storage().data_ptr()
    tensors = list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers(remove_duplicate=False))
    if any(name != "head.weight" and value.untyped_storage().data_ptr() == storage for name, value in tensors):
        raise ValueError("Terminal head weight shares storage with another parameter/buffer; frozen-activation reasoning is unsupported")
    ids = runtime._encode(prompt) or [runtime._bos()]
    if len(ids) > runtime._context_limit():
        raise ValueError("Prompt exceeds the research token limit")
    captures, outputs, handles = [], [], []

    def capture_input(_module, inputs):
        value = inputs[0]
        if not isinstance(value, torch.Tensor) or value.ndim != 3 or value.shape[0] != 1:
            raise ValueError("Expected one batch of sequence activations at the demo head")
        captures.append(value[0, -1].detach().clone())

    def capture_output(_module, _inputs, output):
        if not isinstance(output, torch.Tensor) or output.ndim != 3 or output.shape[0] != 1:
            raise ValueError("Expected one batch of terminal logits")
        outputs.append(output[0, -1].detach().clone())

    try:
        handles.append(head.register_forward_pre_hook(capture_input))
        handles.append(head.register_forward_hook(capture_output))
        with torch.no_grad():
            logits = runtime._logits(torch.tensor([ids], dtype=torch.long, device=runtime._device))[0, -1]
    finally:
        for handle in handles:
            handle.remove()
    if len(captures) != 1 or len(outputs) != 1 or not torch.equal(logits, outputs[0]):
        raise ValueError("The observed head is not a single terminal affine output; no certificate was produced")
    if not torch.isfinite(logits).all() or not torch.isfinite(captures[0]).all():
        raise ValueError("Non-finite observed activations/logits cannot be certified")
    observed_winner = int(logits.argmax())
    _cancel(cancel_check)
    result = certify_affine_box(head.weight.detach().cpu().double().numpy(), head.bias.detach().cpu().double().numpy(),
                                captures[0].cpu().double().numpy(), coordinates, epsilon=epsilon,
                                winner=observed_winner, cancel_check=cancel_check)
    result.update(revision=runtime.revision, prompt=prompt, tensor="head.weight", module="head", position=len(ids) - 1,
                  observed_greedy_token_id=observed_winner, token=runtime._config["vocabulary"][observed_winner],
                  baseline_agrees_with_float_execution=observed_winner == result["exact_affine_winner"],
                  label="Fixed-activation linear circuit bound", applied=False,
                  interpretation="This is a conditional proof about one exact-real affine map at one frozen observed activation. It is not a proof of floating-point model behavior, other prompts, generated sequences, or preservation of capabilities.")
    return result

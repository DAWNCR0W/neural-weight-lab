"""Check a proposed scalar edit on the current executable model."""
from __future__ import annotations

import math
import re

import numpy as np

from .influence_probe import _display_token, _embedding_weights, _forward
from .prompting import _preserve_rng
from .runtime import _NonFiniteScoreError, _torch
from .studio_readout import _top_indices

MAX_SWEEP_VALUES = 8


_LAYER = re.compile(r"(?:^|\.)(?:layers|h)\.(\d+)(?:\.|$)")
_EXPERT = re.compile(r"(?:^|\.)experts\.(\d+)(?:\.|$)")
_PROJECTIONS = {
    "q_proj": ("attention_query", "Attention query", "Changes one channel of the query used to match keys."),
    "k_proj": ("attention_key", "Attention key", "Changes one channel other positions can match against."),
    "v_proj": ("attention_value", "Attention value", "Changes one channel carried by the attention values."),
    "o_proj": ("attention_output", "Attention output", "Connects one attended channel to a residual channel."),
    "qkv_proj": ("attention_qkv", "Packed attention projection", "Changes one channel in the packed query, key and value projections."),
    "query_key_value": ("attention_qkv", "Packed attention projection", "Changes one channel in the packed query, key and value projections."),
    "gate_proj": ("mlp_gate", "Feed-forward gate", "Changes how strongly an intermediate channel opens for an input."),
    "gate_up_proj": ("mlp_gate_up", "Packed feed-forward gate and input", "Changes a channel in the packed gate and input projections."),
    "up_proj": ("mlp_up", "Feed-forward input", "Connects a residual channel to one intermediate channel."),
    "down_proj": ("mlp_down", "Feed-forward output", "Connects one intermediate channel to a residual channel."),
    "dense_h_to_4h": ("mlp_up", "Feed-forward input", "Connects a residual channel to one intermediate channel."),
    "dense_4h_to_h": ("mlp_down", "Feed-forward output", "Connects one intermediate channel to a residual channel."),
    "fc1": ("mlp_up", "Feed-forward input", "Connects a residual channel to one intermediate channel."),
    "fc2": ("mlp_down", "Feed-forward output", "Connects one intermediate channel to a residual channel."),
    "mlp": ("mlp", "Feed-forward input", "Connects one input-window channel to the character predictor's hidden layer."),
}


def _linear_owner(runtime, parameter, torch):
    owners = [module for module in runtime.model.modules()
              if type(module) is torch.nn.Linear and module.weight is parameter]
    return owners[0] if len(owners) == 1 else None


def _coordinate(runtime, trace, tensor, indices):
    if trace.runtime is not runtime:
        raise ValueError("The experiment belongs to a different model. Capture the prompts again.")
    trace.check()
    workspace = runtime.workspace
    spec = workspace._spec(tensor)
    flat = workspace._flat(spec, indices)
    parameter = runtime._executable_parameter(tensor, gradient_limit=False)
    index = runtime._indices(parameter, list(indices))
    original = workspace._original(spec, flat)
    current = workspace._current(spec, flat)
    runtime_current = float(parameter[index].detach().item())
    if not all(map(math.isfinite, (original, current, runtime_current))):
        raise ValueError("The selected coordinate must contain a finite weight.")
    return spec, parameter, index, original, current, runtime_current


def _mechanism(runtime, tensor, parameter, index, owner):
    name = runtime._checkpoint_name_map.get(tensor, tensor)
    if ".parametrizations." in name:
        # Keep the original expert, layer and projection visible in Studio.
        name = tensor
    layer = _LAYER.search(name)
    expert = _EXPERT.search(name)
    input_weight, output_weight, output_bias = _embedding_weights(runtime)
    token_id = None
    shared_with_input = parameter is input_weight and parameter is output_weight
    details = {"input_channel": None, "output_channel": None}
    component = name.rsplit(".", 2)[-2] if "." in name else ""
    if parameter is output_weight or parameter is output_bias:
        token_id = index[0]
        role = ("output", "Token output", "Changes the score for this token at the output projection.")
        if shared_with_input:
            role = ("tied", "Shared token input and output",
                    "Changes the output score and the input representation whenever the prompt uses this token.")
    elif parameter is input_weight:
        token_id = index[0]
        role = ("input", "Token input", "Changes one channel of this token's input representation.")
    elif component in _PROJECTIONS:
        role = _PROJECTIONS[component]
    elif expert or re.search(r"(?:^|\.)shared_experts?(?:\.|$)", name):
        # Mixtral expert names distinguish the gated MLP projections by structure.
        role = {"w1": _PROJECTIONS["gate_proj"], "w2": _PROJECTIONS["down_proj"],
                "w3": _PROJECTIONS["up_proj"]}.get(
                    component, ("expert", "Expert parameter",
                                "Participates in this expert's computation when the model uses that expert."))
    elif "norm" in component:
        role = ("normalization", "Normalization", "Adjusts a parameter of this channel normalization.")
    elif component in {"gate", "router"} and (".mlp." in name or ".block_sparse_moe." in name):
        role = ("router", "Expert router", "Changes one component of the scores used to select experts.")
    else:
        role = ("parameter", "Model parameter",
                "Run both versions to measure the effect of this coordinate on your examples.")
    if owner is not None:
        details = {"input_channel": index[-1], "output_channel": index[-2]}
    elif index and (parameter is input_weight or parameter is output_weight):
        details["input_channel" if parameter is output_weight else "output_channel"] = index[-1]
    elif parameter is output_bias:
        details["output_channel"] = index[0]
    kind, title, explanation = role
    return {"kind": kind, "title": title, "explanation": explanation,
            "layer": int(layer[1]) if layer else None,
            "channel": index[-1] if index else None,
            "expert": int(expert[1]) if expert else "shared" if "shared_expert" in name else None,
            "token_id": token_id,
            "token": _display_token(runtime, token_id) if token_id is not None else None,
            "shared_with_input": shared_with_input, **details}


def inspect_coordinate(runtime, trace, tensor, indices):
    """Describe a stored scalar and expose observations from a captured output head."""
    spec, parameter, index, original, current, runtime_current = _coordinate(runtime, trace, tensor, indices)
    owner = _linear_owner(runtime, parameter, _torch())
    mechanism = _mechanism(runtime, tensor, parameter, index, owner)
    contexts = []
    if trace.tensor == tensor and len(index) == 2:
        for ids, hidden in zip(trace.token_ids, trace.activations):
            activation = float(hidden[index[1]]) if hidden is not None else None
            contribution = _product(runtime_current, activation)
            contexts.append({"activation": activation, "contribution": contribution,
                             "shared_token_in_prompt": bool(trace.tied and index[0] in ids)})
    return {"tensor": tensor, "indices": list(index), "original": original, "current": current,
            "runtime_current": runtime_current, "dtype": spec.dtype, "mechanism": mechanism,
            "contexts": contexts}


def _product(weight, activation):
    if activation is None:
        return None
    result = weight * activation
    return result if math.isfinite(result) else None


def _probabilities(logits):
    # log1p retains small changes to the winning token even when its reported
    # probability rounds to 1.0 in float64.
    top = int(np.argmax(logits))
    with np.errstate(over="ignore"):
        normalized = logits - logits[top]
    if not np.isfinite(normalized).all():
        raise _NonFiniteScoreError("Logit differences exceed the numeric range for this experiment.")
    masses = np.exp(normalized)
    masses[top] = 0.0
    log_probabilities = normalized - math.log1p(float(masses.sum()))
    if not np.isfinite(log_probabilities).all():
        raise _NonFiniteScoreError("Token log probabilities exceed the numeric range for this experiment.")
    return top, np.exp(log_probabilities), log_probabilities


def _distribution_entry(runtime, token, probabilities, log_probabilities):
    return {"token_id": token, "token": _display_token(runtime, token),
            "probability": float(probabilities[token]), "log_probability": float(log_probabilities[token])}


def _measure_distribution(runtime, logits, target_id, activation, weight):
    top, probabilities, log_probabilities = _probabilities(logits)
    prior_ties = np.count_nonzero(logits[:target_id] == logits[target_id])
    rank = 1 + np.count_nonzero(logits > logits[target_id]) + prior_ties
    target = _distribution_entry(runtime, target_id, probabilities, log_probabilities)
    target["rank"] = int(rank)
    return {"top": _distribution_entry(runtime, top, probabilities, log_probabilities),
            "target": target, "activation": activation, "contribution": _product(weight, activation)}, probabilities


def _forward_context(forward, torch, ids, owner, column):
    observations = []

    def observe(_module, args):
        # The standard dense projection receives [batch, input position, channel].
        # Avoid guessing a position when a routed or packed module reshapes inputs.
        value = args[0] if args else None
        if value is None or value.ndim != 3 or tuple(value.shape[:2]) not in {(1, 1), (1, len(ids))}:
            observations.append(None)
            return
        observations.append(float(value[0, -1, column].detach().item()))

    handle = owner.register_forward_pre_hook(observe) if owner is not None else None
    try:
        logits = forward(list(ids), 1, None)[0].to(device="cpu", dtype=torch.float64).numpy()
    finally:
        if handle is not None:
            handle.remove()
    activation = observations[0] if len(observations) == 1 else None
    if activation is not None and not math.isfinite(activation):
        activation = None
    return logits, activation


def _greedy(runtime, forward, ids, first, limit):
    tokens = [first]
    stop = runtime._eos_ids()
    while len(tokens) < limit and tokens[-1] not in stop:
        tokens.append(int(forward(list(ids) + tokens, 1, None)[0].argmax().item()))
    return {"text": runtime._decode(tokens), "tokens": tokens,
            "stop": "eos" if tokens[-1] in stop else "limit"}


def _change_entry(runtime, token, before, after, change):
    return {"token_id": int(token), "token": _display_token(runtime, int(token)),
            "before": float(before[token]), "after": float(after[token]), "change": float(change[token])}


def _changes(runtime, before, after, limit=5):
    raw = after - before

    def entries(direction):
        signed = raw * direction
        order = _top_indices(signed, limit)
        return [_change_entry(runtime, i, before, after, raw) for i in order if signed[i] > 0]

    return entries(1), entries(-1)


def verify(runtime, trace, tensor, indices, value, target_id, tokens=0):
    """Re-run the current and edited model and restore the original runtime weight."""
    return next(verify_many(runtime, trace, tensor, indices, [value], target_id, tokens))


def verify_many(runtime, trace, tensor, indices, values, target_id, tokens=0):
    """Share a fresh baseline across a bounded sequence of independent edits.

    The caller holds the model lock for each step. Never yield while the model
    is edited, a hook is attached, or thread-local Torch contexts are active.
    """
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= MAX_SWEEP_VALUES:
        raise ValueError(f"Compare between 1 and {MAX_SWEEP_VALUES} values.")
    if type(tokens) is not int or not 0 <= tokens <= 16:
        raise ValueError("Generate between 0 and 16 continuation tokens.")
    spec, parameter, index, _, current, runtime_current = _coordinate(runtime, trace, tensor, indices)
    if type(target_id) is not int or not 0 <= target_id < len(trace.logits[0]):
        raise ValueError("Select a target token in this model's vocabulary.")
    if tokens and len(trace.token_ids[0]) + tokens - 1 > runtime._context_limit():
        raise ValueError("Shorten the first prompt or lower the continuation limit.")
    runtime._preflight_resources(tensor, "directional")
    torch = _torch()
    proposed = []
    for value in values:
        value = runtime.workspace._cast(spec, value)
        runtime_value = float(torch.tensor(value, dtype=parameter.dtype).item())
        if not math.isfinite(runtime_value):
            raise ValueError("The proposed value exceeds the runtime's execution precision.")
        proposed.append((value, runtime_value))
    owner = _linear_owner(runtime, parameter, torch)
    column = index[-1] if owner is not None else None
    forward = _forward(runtime, torch)

    def measure(weight):
        distributions = []
        for ids in trace.token_ids:
            logits, activation = _forward_context(forward, torch, ids, owner, column)
            distributions.append(_measure_distribution(runtime, logits, target_id, activation, weight))
        first = distributions[0][0]["top"]["token_id"]
        continuation = _greedy(runtime, forward, trace.token_ids[0], first, tokens) if tokens else None
        return distributions, continuation

    before = None
    for value, runtime_value in proposed:
        trace.check()
        runtime._assert_probe_hooks_absent()
        if any(module.training for module in runtime.model.modules()):
            raise ValueError("Replay requires the model to be in evaluation mode.")
        try:
            with _preserve_rng(), torch.no_grad(), torch.autocast(device_type=parameter.device.type, enabled=False):
                if before is None:
                    before, old = measure(runtime_current)
                with runtime._temporary_sparse(parameter, [index], [runtime_value]):
                    after, new = measure(runtime_value)
        except (MemoryError, torch.OutOfMemoryError) as exc:
            raise ValueError("Replay ran out of memory. Shorten the prompts or choose a smaller model.") from exc
        trace.check()
        yield _report(runtime, trace, tensor, index, current, value, runtime_current, runtime_value,
                      target_id, before, after, old, new, tokens)
        del after, new


def _report(runtime, trace, tensor, index, current, value, runtime_current, runtime_value,
            target_id, before, after, old, new, tokens):
    contexts = []
    for prompt, (pre, pre_probs), (post, post_probs) in zip(trace.prompts, before, after):
        log_change = post["target"]["log_probability"] - pre["target"]["log_probability"]
        if not math.isfinite(log_change):
            raise _NonFiniteScoreError("The measured effect exceeds the numeric range for this experiment.")
        change = post_probs - pre_probs
        absolute = np.abs(change)
        most_affected = int(np.argmax(absolute))
        contexts.append({"prompt": prompt, "before": pre, "after": post,
                         "target_change": post["target"]["probability"] - pre["target"]["probability"],
                         "target_log_probability_change": log_change,
                         "top_changed": pre["top"]["token_id"] != post["top"]["token_id"],
                         "most_affected": _change_entry(runtime, most_affected, pre_probs, post_probs, change)
                         if absolute[most_affected] > 0.0 else None,
                         "tv_distance": min(1.0, 0.5 * float(absolute.sum()))})
    increases, decreases = _changes(runtime, before[0][1], after[0][1])
    generation = None if old is None else {
        "before": old["text"], "after": new["text"], "before_tokens": old["tokens"], "after_tokens": new["tokens"],
        "before_stop": old["stop"], "after_stop": new["stop"], "max_tokens": tokens,
        "changed": old["text"] != new["text"], "tokens_changed": old["tokens"] != new["tokens"],
    }
    return {"tensor": tensor, "indices": list(index), "current": current, "value": value,
            "runtime_current": runtime_current, "runtime_value": runtime_value, "target_id": target_id,
            "method": "full_model_replay", "contexts": contexts,
            "changed_answers": sum(row["top_changed"] for row in contexts),
            "biggest_increases": increases, "biggest_decreases": decreases,
            "generation": generation}

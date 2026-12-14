"""Forward-only counterfactual measurements for selected scalar weights."""
from __future__ import annotations

import inspect
import math
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations, islice

from .runtime import _NonFiniteScoreError, _torch

MAX_COORDINATES = 16
MAX_PAIRS = 8
MAX_GENERATION_TOKENS = 16
MAX_FORWARDS = 8192
MAX_BASELINE_BYTES = 256 * 1024 * 1024
STEP_FLOOR = 0.001
TOKEN_CHANGES = 4


@dataclass(frozen=True)
class _Coordinate:
    tensor: str
    index: tuple
    parameter: object
    value: float

    def shifted(self, runtime, fraction):
        step = max(abs(self.value), STEP_FLOOR) * fraction
        rounded = runtime._quantized(self.tensor, self.value + step)
        result = _torch().tensor(rounded, dtype=self.parameter.dtype).item()
        if not math.isfinite(result):
            raise ValueError("Requested value overflows the execution dtype")
        return result


def _coordinates(runtime, rows):
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_COORDINATES:
        raise ValueError(f"Select between 1 and {MAX_COORDINATES} scalar coordinates")
    validated, parameters, seen = [], {}, set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("tensor"), str):
            raise ValueError("Each coordinate needs a checkpoint tensor name and indices")
        name = row["tensor"]
        if name not in parameters:
            parameters[name] = runtime._executable_parameter(name, gradient_limit=False)
        parameter = parameters[name]
        index = runtime._indices(parameter, row.get("indices"))
        key = (id(parameter), index)
        if key in seen:
            raise ValueError("Select each executable coordinate only once")
        seen.add(key)
        value = parameter[index].detach().item()
        if not math.isfinite(value):
            raise ValueError("The selected checkpoint value is non-finite")
        validated.append(_Coordinate(name, index, parameter, value))
    for name in parameters:
        count = sum(coord.tensor == name for coord in validated)
        runtime._preflight_resources(name, "directional", min(count, 2))
    return validated


def _embedding_weights(runtime):
    if runtime._backend == "torch-demo":
        return runtime.model.embed.weight, runtime.model.head.weight, runtime.model.head.bias
    torch = _torch()

    def known_module(getter, kind):
        try:
            module = getter()
        except NotImplementedError:
            return None
        return module if isinstance(module, kind) else None

    input_module = known_module(runtime.model.get_input_embeddings, torch.nn.Embedding)
    output_module = known_module(runtime.model.get_output_embeddings, torch.nn.Linear)
    return (
        getattr(input_module, "weight", None),
        getattr(output_module, "weight", None),
        getattr(output_module, "bias", None),
    )


def _token_text(runtime, token_id):
    if runtime._backend == "torch-demo":
        return runtime._config["vocabulary"][token_id]
    if token_id < len(runtime.tokenizer):
        return runtime.tokenizer.decode([token_id], skip_special_tokens=False)
    return None


def _display_token(runtime, token_id):
    text = _token_text(runtime, token_id)
    return f"<token {token_id}>" if text is None else text


def _connection(runtime, coord, embedding_weights):
    if not coord.index:
        return None
    input_weight, output_weight, output_bias = embedding_weights
    parameter = coord.parameter
    if parameter is input_weight and parameter is output_weight:
        role = "tied"
    elif parameter is input_weight:
        role = "input"
    elif parameter is output_weight or parameter is output_bias:
        role = "output"
    else:
        return None
    token_id = coord.index[0]
    return {"role": role, "token_id": token_id, "token": _token_text(runtime, token_id)}


def _encode_examples(runtime, examples, generation_tokens):
    limit = runtime._context_limit()
    encoded = []
    for example in runtime._validate_examples(examples):
        prompt = runtime._encode(example["prompt"]) or [runtime._bos()]
        target = runtime._encode(example["target"])
        if not target:
            raise ValueError("Each target must encode to at least one token")
        if len(prompt) + max(len(target), generation_tokens) > limit:
            raise ValueError(f"An example exceeds the {limit}-token limit; shorten it or reduce generation length")
        encoded.append((prompt, target))
    return encoded


def _forward(runtime, torch):
    # Native Transformers decoders can often skip older vocabulary projections.
    # Older or different implementations fall back to the runtime's normal
    # forward and return the same suffix for scoring.
    supports_keep = (
        runtime._backend == "transformers"
        and "logits_to_keep" in inspect.signature(runtime.model.forward).parameters
    )

    def run(ids, keep, cancel_check):
        runtime._cancel(cancel_check)
        inputs = torch.tensor([ids], dtype=torch.long, device=runtime._device)
        if supports_keep and keep < len(ids):
            logits = runtime.model(
                input_ids=inputs, use_cache=False, return_dict=True,
                output_attentions=False, output_hidden_states=False, logits_to_keep=keep,
            ).logits[0, -keep:, :]
        else:
            logits = runtime._logits(inputs)[0, -keep:, :]
        runtime._cancel(cancel_check)
        if logits.dtype != torch.float64:
            logits = logits.float()
        if not torch.isfinite(logits).all():
            raise _NonFiniteScoreError("A probe produced non-finite logits; inspect the model and the tested values")
        return logits

    return run


def _observe(runtime, forward, torch, prompt, target, generation_tokens, cancel_check, *, precise_score=False):
    logits = forward(prompt + target[:-1], len(target), cancel_check)
    top_id = logits[0].argmax().item()
    if precise_score:
        # A tiny score difference can disappear in the FP32 softmax reduction.
        # Promote only a few vocabulary rows at a time, including on MPS.
        terms = []
        for start in range(0, len(target), 8):
            runtime._cancel(cancel_check)
            block = logits[start:start + 8].to(device="cpu", dtype=torch.float64)
            wanted = torch.tensor(target[start:start + 8], dtype=torch.long)
            terms.extend(block.log_softmax(-1).gather(-1, wanted[:, None]).flatten().tolist())
        score = math.fsum(terms) / len(terms)
        probabilities = (logits[0] - logits[0].max()).softmax(-1).cpu()
    else:
        normalized = logits - logits.amax(dim=-1, keepdim=True)
        targets = torch.tensor(target, dtype=torch.long, device=logits.device)
        selected = normalized.gather(-1, targets[:, None]).squeeze(-1)
        score = (selected - normalized.logsumexp(-1)).mean().item()
        probabilities = normalized[0].softmax(-1).cpu()
        del normalized
    del logits
    if not math.isfinite(score):
        raise _NonFiniteScoreError("A probe produced a non-finite target score")
    completion = None
    if generation_tokens:
        tokens = [top_id]
        eos = runtime._eos_ids()
        while len(tokens) < generation_tokens and tokens[-1] not in eos:
            logits = forward(prompt + tokens, 1, cancel_check)
            tokens.append(logits[0].argmax().item())
        completion = runtime._decode(tokens)
    return {
        "score": score,
        "top": _display_token(runtime, top_id),
        "top_id": top_id,
        "top_probability": probabilities[top_id].item(),
        "target_id": target[0],
        "target_probability": probabilities[target[0]].item(),
        "completion": completion,
    }, probabilities


def _difference(runtime, torch, original, edited, p, q):
    change = q - p
    absolute = change.abs()
    order = min(TOKEN_CHANGES, absolute.numel())
    threshold = absolute.topk(order).values[-1].item()
    indices = torch.nonzero(absolute > threshold).flatten().tolist()
    if threshold:
        ties = torch.nonzero(absolute == threshold).flatten()
        indices += ties[:order - len(indices)].tolist()
    indices.sort(key=lambda token: (-absolute[token].item(), token))
    delta = edited["score"] - original["score"]
    if not math.isfinite(delta):
        raise _NonFiniteScoreError("A probe produced a non-finite target score change")
    return {
        "delta": delta,
        "tv": min(1.0, 0.5 * absolute.sum(dtype=torch.float64).item()),
        "token_changes": [
            {"id": token, "text": _display_token(runtime, token), "before": p[token].item(),
             "after": q[token].item(), "delta": change[token].item()} for token in indices
        ],
    }


def probe(runtime, examples, coordinates, *, fraction=0.1, pairs=1, generation_tokens=0,
          cancel_check=None, progress=None):
    """Measure the current revision with reversible sparse edits and fixed prompts."""
    if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
            or not 0 < fraction <= 1):
        raise ValueError("Probe fraction must be greater than 0 and at most 1")
    if type(pairs) is not int or not 0 <= pairs <= MAX_PAIRS:
        raise ValueError(f"Pair count must be between 0 and {MAX_PAIRS}")
    if type(generation_tokens) is not int or not 0 <= generation_tokens <= MAX_GENERATION_TOKENS:
        raise ValueError(f"Generation length must be between 0 and {MAX_GENERATION_TOKENS} tokens")

    runtime._cancel(cancel_check)
    selected = _coordinates(runtime, coordinates)
    encoded = _encode_examples(runtime, examples, generation_tokens)
    tested_pairs = list(islice(combinations(range(len(selected)), 2), pairs))
    total = 3 * len(selected) + len(tested_pairs)
    planned_forwards = (1 + total) * len(encoded) * max(generation_tokens, 1)
    if planned_forwards > MAX_FORWARDS:
        raise ValueError("Probe exceeds the forward-pass budget; reduce coordinates, examples, pairs, or generation length")
    # Round the entire intervention plan before measuring any baseline.
    shifted_values = [(coord.shifted(runtime, fraction), coord.shifted(runtime, -fraction))
                      for coord in selected]

    torch = _torch()
    forward = _forward(runtime, torch)
    embedding_weights = _embedding_weights(runtime)
    baseline, distributions = [], []
    cumulative_bytes = completed = 0

    def observe(prompt, target):
        return _observe(runtime, forward, torch, prompt, target, generation_tokens, cancel_check)

    def measure(members, values):
        nonlocal completed
        runtime._cancel(cancel_check)
        deltas = [value - coord.value for coord, value in zip(members, values)]
        if not all(math.isfinite(delta) for delta in deltas):
            raise _NonFiniteScoreError("A probe produced a non-finite effective change")
        changed = any(deltas)
        observations = []
        if changed:
            tensors = {}
            for coord, value, delta in zip(members, values, deltas):
                if delta:
                    group = tensors.setdefault(coord.tensor, (coord.parameter, [], []))
                    group[1].append(coord.index)
                    group[2].append(value)
            with ExitStack() as stack:
                for parameter, indices, replacements in tensors.values():
                    stack.enter_context(runtime._temporary_sparse(parameter, indices, replacements))
                for original, distribution, (prompt, target) in zip(baseline, distributions, encoded):
                    edited, edited_distribution = observe(prompt, target)
                    observations.append({
                        **edited, **_difference(runtime, torch, original, edited, distribution, edited_distribution)
                    })
        else:
            observations = [{**item, "delta": 0.0, "tv": 0.0, "token_changes": []} for item in baseline]
        runtime._cancel(cancel_check)
        completed += 1
        if progress is not None:
            progress(completed, total)
        return {"values": values, "deltas": deltas, "changed": changed, "observations": observations}

    with torch.no_grad():
        for prompt, target in encoded:
            observation, distribution = observe(prompt, target)
            cumulative_bytes += distribution.numel() * distribution.element_size()
            if cumulative_bytes > MAX_BASELINE_BYTES:
                raise ValueError("Next-token baselines exceed the probe memory limit; reduce the example count")
            baseline.append(observation)
            distributions.append(distribution)
        weights = [
            {
                "tensor": coord.tensor, "indices": list(coord.index), "value": coord.value,
                "connection": _connection(runtime, coord, embedding_weights),
                "zero": measure([coord], [0.0]), "plus": measure([coord], [plus]),
                "minus": measure([coord], [minus]),
            }
            for coord, (plus, minus) in zip(selected, shifted_values)
        ]
        interactions = []
        for first, second in tested_pairs:
            joint = measure([selected[first], selected[second]], [0.0, 0.0])
            deltas = [math.fsum((together["delta"], -a["delta"], -b["delta"]))
                      for together, a, b in zip(joint["observations"],
                                                weights[first]["zero"]["observations"],
                                                weights[second]["zero"]["observations"])]
            interactions.append({"members": [first, second], "zero": joint, "interaction": deltas})

    runtime._cancel(cancel_check)
    return {
        "baseline": baseline, "weights": weights, "pairs": interactions,
        "method": {
            "fraction": fraction, "minimum_reference_magnitude": STEP_FLOOR,
            "rounding": "checkpoint_dtype_then_execution_dtype",
            "score": "mean_target_token_log_probability",
            "tv": "half_sum_absolute_next_token_probability_difference",
            "target_probability": "first_target_token",
            "generation_tokens": generation_tokens, "forward_pass_upper_bound": planned_forwards,
            "pair_selection": "input_coordinate_order",
            "interaction": "joint_zero_score_delta_minus_sum_of_individual_zero_score_deltas",
        },
    }

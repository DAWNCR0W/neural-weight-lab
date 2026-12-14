"""Replay an atlas example with one or two weights temporarily attenuated."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import combinations

from .atlas_query import _by_name
from .influence import _progress
from .influence_probe import (
    MAX_COORDINATES as PROBE_BATCH,
    _connection,
    _coordinates,
    _difference,
    _embedding_weights,
    _encode_examples,
    _forward,
    _observe,
)
from .prompting import _check_state, _preserve_rng, _token_hash
from .runtime import _torch

MAX_COORDINATES = 128
MAX_FRACTIONS = 16
MAX_COORDINATE_EXAMPLES = 256
MAX_FORWARDS = 2048
MAX_PAIR_COORDINATES = 8
MAX_PAIRS = math.comb(MAX_PAIR_COORDINATES, 2)
DEFAULT_FRACTIONS = (0.01, 0.1, 0.25, 0.5, 0.75, 1.0)


def _validate(scan, coordinates, example_indices, fractions, pairs, epsilon):
    if not isinstance(coordinates, list) or not 1 <= len(coordinates) <= MAX_COORDINATES:
        raise ValueError(f"Select between 1 and {MAX_COORDINATES} scalar coordinates.")
    if (not isinstance(example_indices, list) or not example_indices
            or any(type(index) is not int or index not in scan.completed for index in example_indices)
            or len(set(example_indices)) != len(example_indices)):
        raise ValueError("Select a unique list of completed atlas examples.")
    if (not isinstance(fractions, (list, tuple)) or not 1 <= len(fractions) <= MAX_FRACTIONS
            or any(type(fraction) not in (int, float) or not 0 < fraction <= 1 for fraction in fractions)
            or list(fractions) != sorted(set(fractions)) or fractions[-1] != 1):
        raise ValueError(
            f"Use up to {MAX_FRACTIONS} unique increasing reduction fractions ending at 1 (full removal)."
        )
    if type(pairs) is not bool or (pairs and not 2 <= len(coordinates) <= MAX_PAIR_COORDINATES):
        raise ValueError(f"Use 2 to {MAX_PAIR_COORDINATES} coordinates to measure pairs.")
    if type(epsilon) not in (int, float) or not 0 <= epsilon < math.inf:
        raise ValueError("The neutral threshold must be a finite nonnegative score delta.")
    if len(coordinates) * len(example_indices) > MAX_COORDINATE_EXAMPLES:
        raise ValueError(f"Measure no more than {MAX_COORDINATE_EXAMPLES} coordinate and example combinations.")
    pair_indices = list(combinations(range(len(coordinates)), 2)) if pairs else []
    total = len(example_indices) * (1 + len(coordinates) * len(fractions) + len(pair_indices))
    if total > MAX_FORWARDS:
        raise ValueError(f"Reduce the selection to keep the number of model runs within {MAX_FORWARDS}.")
    return pair_indices, total


def _canonical_coordinates(runtime, scan, coordinates):
    names = _by_name(scan.tensors)
    canonical, seen = [], set()
    for item in coordinates:
        if not isinstance(item, dict) or not isinstance(item.get("tensor"), str):
            raise ValueError("Each coordinate needs a tensor name and indices.")
        spec = names.get(item["tensor"])
        if spec is None:
            raise ValueError("This tensor is outside the atlas coverage.")
        indices = item.get("indices")
        if not isinstance(indices, list) or len(indices) != len(spec["shape"]) or any(
                type(index) is not int or not 0 <= index < size for index, size in zip(indices, spec["shape"])):
            raise ValueError("Weight coordinates are outside this tensor.")
        key = spec["tensor"], tuple(indices)
        if key in seen:
            raise ValueError("Select each executable coordinate only once.")
        canonical.append({"tensor": key[0], "indices": indices})
        seen.add(key)
    return [coord for start in range(0, len(canonical), PROBE_BATCH)
            for coord in _coordinates(runtime, canonical[start:start + PROBE_BATCH])]


def _direction(delta, epsilon):
    if delta > epsilon:
        return "positive"
    if delta < -epsilon:
        return "negative"
    return "neutral"


def _comparison(estimate, measured_direction, epsilon):
    if estimate is None:
        return "not_available"
    prediction = _direction(estimate, epsilon)
    if prediction == measured_direction:
        return "both_zero" if prediction == "neutral" else "match"
    if prediction == "neutral":
        return "atlas_zero"
    if measured_direction == "neutral":
        return "measured_zero"
    return "opposite"


def _segment(start, end):
    return {
        "start_fraction": start["fraction"],
        "end_fraction": end["fraction"],
        "start_delta": start["delta"],
        "end_delta": end["delta"],
        "delta": end["delta"] - start["delta"],
    }


def _summarize_curve(points, epsilon):
    # Neutral points (including the baseline) carry no direction. Report a
    # bracket between the last and next material observations when signs flip.
    reversals = []
    previous_signed, direction = None, "neutral"
    for point in points:
        current = _direction(point["delta"], epsilon)
        if current == "neutral":
            continue
        if previous_signed is not None and current != direction:
            reversals.append(_segment(previous_signed, point))
        previous_signed, direction = point, current
    previous_points = [{"fraction": 0.0, "delta": 0.0}, *points[:-1]]
    largest_step = max((_segment(a, b) for a, b in zip(previous_points, points)),
                       key=lambda step: abs(step["delta"]))
    peak = max(points, key=lambda point: abs(point["delta"]))
    return {"reversals": reversals, "largest_step": largest_step,
            "peak": {"fraction": peak["fraction"], "delta": peak["delta"]}}


def _weights_summary(curves, examples):
    directions = Counter(curve["direction"] for curve in curves)
    comparisons = Counter(curve["comparison"] for curve in curves)
    groups = defaultdict(list)
    for curve, example in zip(curves, examples):
        groups[example["group"]].append(curve)
    behaviors = []
    for group, observed in groups.items():
        counts = Counter(curve["direction"] for curve in observed)
        deltas = [curve["points"][-1]["delta"] for curve in observed]
        behaviors.append({"group": group, "examples": len(observed),
                          "mean_delta": math.fsum(deltas) / len(deltas),
                          "mean_abs_delta": math.fsum(map(abs, deltas)) / len(deltas),
                          **{name: counts[name] for name in ("positive", "negative", "neutral")}})
    return {
        **{name: directions[name] for name in ("positive", "negative", "neutral")},
        "reversed_examples": sum(bool(curve["reversals"]) for curve in curves),
        "comparison_counts": dict(comparisons),
        "behaviors": sorted(behaviors, key=lambda group: (-group["mean_abs_delta"], group["group"])),
    }


def measure_dose(runtime, scan, coordinates, example_indices, fractions=DEFAULT_FRACTIONS, pairs=False,
                 cancel_check=None, *, epsilon=0.0):
    """Measure selected scalar paths for frozen atlas examples, with optional pair zeroing.

    The caller serializes model operations and binds the atlas to this workspace.
    Each score uses the same next-token observations as the influence probe.
    """
    pairs_to_test, total = _validate(scan, coordinates, example_indices, fractions, pairs, epsilon)
    revision = runtime.revision
    runtime._cancel(cancel_check)
    runtime._ensure_model(cancel_check=cancel_check)
    _check_state(runtime, revision, cancel_check)
    runtime._assert_probe_hooks_absent()
    if any(module.training for module in runtime.model.modules()):
        raise ValueError("Direct measurement requires evaluation mode for every model module.")

    torch = _torch()
    selected = _canonical_coordinates(runtime, scan, coordinates)
    encoded = []
    for index in example_indices:
        (prompt, target), = _encode_examples(runtime, [scan.examples[index]], generation_tokens=0)
        frozen = scan.plan["token_manifest"][index]
        # Some tokenizers require a BOS fallback for an empty raw prompt.
        wanted = frozen["input_ids"] or [runtime._bos()]
        if prompt != wanted or _token_hash(target) != frozen["target_token_sha256"]:
            raise ValueError("The runtime tokenizer does not match these atlas examples.")
        encoded.append((prompt, target))

    values = [[torch.tensor(coord.value * (1.0 - fraction), dtype=coord.parameter.dtype).item()
               for fraction in fractions] for coord in selected]
    forward = _forward(runtime, torch)
    embedding = _embedding_weights(runtime)
    examples = []
    weights = [{"tensor": coord.tensor, "indices": list(coord.index), "value": coord.value,
                "connection": _connection(runtime, coord, embedding), "curves": []} for coord in selected]
    interactions = [{"members": list(pair), "observations": []} for pair in pairs_to_test]
    completed = actual_forwards = 0
    _progress(cancel_check, "probing", completed, total)

    def observe(prompt, target):
        nonlocal actual_forwards
        actual_forwards += 1
        observation, distribution = _observe(runtime, forward, torch, prompt, target, 0, cancel_check,
                                             precise_score=True)
        observation.pop("completion")
        return observation, distribution

    def progress():
        nonlocal completed
        completed += 1
        _progress(cancel_check, "probing", completed, total)
        runtime._cancel(cancel_check)

    with _preserve_rng(), torch.no_grad(), torch.autocast(device_type=runtime._device.type, enabled=False):
        for index, (prompt, target) in zip(example_indices, encoded):
            original, distribution = observe(prompt, target)
            examples.append({**scan.examples[index], "example_index": index, "baseline": original})
            progress()

            def measured(replacements):
                edits = [(coord, value) for coord, value in replacements if coord.value != value]
                if not edits:
                    return {**original, "delta": 0.0, "tv": 0.0, "token_changes": []}
                with ExitStack() as stack:
                    for coord, mutation in edits:
                        stack.enter_context(runtime._temporary_sparse(coord.parameter, [coord.index], [mutation]))
                    result, probabilities = observe(prompt, target)
                return {**result, **_difference(runtime, torch, original, result, distribution, probabilities)}

            with scan.reader(index) as reader:
                zero_deltas = []
                for coord, replacements, weight in zip(selected, values, weights):
                    points, seen_values = [], {}
                    method = scan.score_source(index, coord.tensor, list(coord.index))
                    estimate = None if method == "unused" else float(reader.value(coord.tensor, coord.index))
                    if estimate is not None and not math.isfinite(estimate):
                        raise ValueError("The atlas contains a non-finite score.")
                    for fraction, tested in zip(fractions, replacements):
                        if tested not in seen_values:
                            seen_values[tested] = measured([(coord, tested)])
                        effective = 1.0 - (tested / coord.value) if coord.value else None
                        linear = estimate * effective if method == "linear" and effective is not None else None
                        points.append({"fraction": fraction, "effective_fraction": effective,
                                       "tested_value": tested, "changed": tested != coord.value,
                                       "local_linear_delta": linear, **seen_values[tested]})
                        progress()
                    zero_delta = points[-1]["delta"]
                    zero_deltas.append(zero_delta)
                    direction = _direction(zero_delta, epsilon)
                    weight["curves"].append({
                        "example_index": index, "atlas_zero_delta": estimate, "atlas_method": method,
                        "direction": direction, "comparison": _comparison(estimate, direction, epsilon),
                        "points": points, **_summarize_curve(points, epsilon),
                    })
            for (i, j), interaction in zip(pairs_to_test, interactions):
                joint = measured([(selected[i], 0.0), (selected[j], 0.0)])
                first, second = zero_deltas[i], zero_deltas[j]
                joint_delta = joint.pop("delta")
                interaction["observations"].append({
                    "example_index": index, "joint_delta": joint_delta,
                    "individual_deltas": [first, second],
                    "interaction": math.fsum((joint_delta, -first, -second)), **joint,
                })
                progress()
    _check_state(runtime, revision, cancel_check)
    provenance = runtime.provenance()
    execution = {key: provenance[key] for key in ("compute_dtype", "execution_precision", "backend")}
    execution["device"] = runtime._device.type
    for weight in weights:
        weight["summary"] = _weights_summary(weight["curves"], examples)
    return {
        "scan_id": scan.id, "execution": execution, "examples": examples,
        "weights": weights, "pairs": interactions,
        "method": {
            "score": "mean_target_token_log_probability", "atlas_method": scan.mode,
            "score_reduction": "cpu_float64",
            "fractions": list(fractions), "epsilon": epsilon, "rounding": "execution_dtype",
            "pair_selection": "input_coordinate_order", "pair_count_limit": MAX_PAIRS,
            "interaction": "joint_zero_score_delta_minus_sum_of_individual_zero_score_deltas",
            "forward_pass_upper_bound": total, "actual_forwards": actual_forwards,
        },
    }

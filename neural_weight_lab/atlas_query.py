"""Query completed Weight Atlas examples without loading a model."""
from __future__ import annotations

import heapq
import math
from collections import defaultdict

from .atlas_circuit import describe, layer_of, neighbors
from .atlas_semantics import match, parse_coordinate


MAX_HITS = 32
_DIRECTIONS = {"any", "positive", "negative"}


def _layer(tensor):
    layer = layer_of(tensor)
    return "other" if layer is None else str(layer)


def _by_name(tensors):
    names = {row["tensor"]: row for row in tensors}
    for row in tensors:
        for alias in row["aliases"]:
            names.setdefault(alias, row)
    return names


def _indices(flat, shape):
    indices = []
    for width in reversed(shape):
        flat, index = divmod(flat, width)
        indices.append(index)
    return indices[::-1]


def _validate_indices(indices, shape):
    if len(indices) != len(shape) or any(
        type(index) is not int or not 0 <= index < width for index, width in zip(indices, shape)
    ):
        raise ValueError("Weight coordinates are outside this tensor.")


def _directions(direction):
    return ("positive", "negative") if direction == "any" else (direction,)


def _accepts(direction, score):
    return direction == "any" or (direction == "positive" and score > 0) or (direction == "negative" and score < 0)


def _prefer_peak(first, second):
    # Prefer a positive score when magnitudes tie. Result ordering stays stable
    # when completed summaries are read in a different order.
    return max(first, second, key=lambda score: (abs(score), score))


def matrix(scan):
    """Summarize approximate zeroing effects by layer and behavior."""
    layouts = {row["tensor"]: (_layer(row["tensor"]), row["count"]) for row in scan.tensors}
    counts = defaultdict(int)
    for layer, count in layouts.values():
        counts[layer] += count
    examples_per_group = defaultdict(int)
    sums = defaultdict(float)
    peaks = defaultdict(float)
    for index in sorted(scan.completed):
        group = scan.examples[index]["group"]
        examples_per_group[group] += 1
        for summary in scan.summary(index):
            layer, count = layouts[summary["tensor"]]
            key = (layer, group)
            sums[key] += summary["mean_abs"] * count
            peaks[key] = _prefer_peak(peaks[key], summary["peak"])
    return [
        {
            "layer": layer,
            "group": group,
            "mean_abs": sums[layer, group] / (counts[layer] * n_examples),
            "peak": peaks[layer, group],
            "count": counts[layer],
        }
        for layer in sorted(counts, key=lambda key: (key == "other", int(key) if key != "other" else 0))
        for group, n_examples in examples_per_group.items()
    ]


def _rank_key(item):
    (tensor, flat), (score, example_index) = item
    return -abs(score), tensor, flat, example_index


def _hit(tensor, indices, score, example_index):
    return {"tensor": tensor, "indices": indices, "score": score, "example_index": example_index, "layer": _layer(tensor)}


def _search_coordinate(scan, names, coord, selected, layer, direction):
    layout = names.get(coord["tensor"])
    if layout is None:
        return []
    tensor, indices = layout["tensor"], coord["indices"]
    _validate_indices(indices, layout["shape"])
    if layer and layer != _layer(tensor):
        return []
    best = None
    for index in sorted(selected):
        with scan.reader(index) as reader:
            score = float(reader.value(tensor, indices))
        if _accepts(direction, score) and (best is None or abs(score) > abs(best["score"])):
            best = _hit(tensor, indices, score, index)
    return [best] if best is not None else []


def _rank_rows(scan, index, tensors, direction):
    for summary in scan.summary(index):
        tensor = summary["tensor"]
        if tensor not in tensors or summary["unused"]:
            continue
        for sign in _directions(direction):
            for flat, score in summary[sign]:
                yield (tensor, flat), (score, index)


def search(scan, query="", group="", layer="", direction="any", limit=24):
    """Return distinct coordinates ranked by peak signed score magnitude."""
    if type(limit) is not int or not 1 <= limit <= MAX_HITS:
        raise ValueError(f"Search limit must be between 1 and {MAX_HITS}.")
    if direction not in _DIRECTIONS:
        raise ValueError("Choose any, positive or negative estimated effects.")
    names = _by_name(scan.tensors)
    if layer and layer not in {_layer(row["tensor"]) for row in scan.tensors}:
        raise ValueError("Layer is outside this scan.")
    selected = {
        index for index in scan.completed
        if not group or scan.examples[index]["group"] == group
    }
    coord = parse_coordinate(query)
    if coord is not None:
        return _search_coordinate(scan, names, coord, selected, layer, direction)
    indices, matches = match(query, scan.examples, list(names))
    tensors = {
        names[name]["tensor"] for name in matches
        if not layer or _layer(names[name]["tensor"]) == layer
    }
    best = {}
    for index in sorted(selected.intersection(indices)):
        # A global top coordinate must be in the per-example top list for its
        # strongest example. Keep these candidates to bound the working set.
        for key, ranked in heapq.nsmallest(limit, _rank_rows(scan, index, tensors, direction), key=_rank_key):
            previous = best.get(key)
            if previous is None or abs(ranked[0]) > abs(previous[0]):
                best[key] = ranked
    return [
        _hit(tensor, _indices(flat, names[tensor]["shape"]), score, index)
        for (tensor, flat), (score, index) in sorted(best.items(), key=_rank_key)[:limit]
    ]


def browse(scan, query="", group="", layer="", start=0, limit=24):
    """Page through all matching coordinates in deterministic tensor order.

    The offset is relative to the filtered tensors. Read only the requested
    window from each matching example, even for a jump to the final page.
    """
    if type(start) is not int or start < 0 or type(limit) is not int or not 1 <= limit <= 256:
        raise ValueError("Choose a nonnegative offset and between 1 and 256 weights.")
    if parse_coordinate(query) is not None:
        exact = search(scan, query=query, group=group, layer=layer)
        return {"start": start, "total": len(exact), "hits": exact[start:]}
    names = _by_name(scan.tensors)
    indices, matched = match(query, scan.examples, list(names))
    selected = sorted(i for i in scan.completed
                      if i in indices and (not group or scan.examples[i]["group"] == group))
    if not selected:
        return {"start": start, "total": 0, "hits": []}
    wanted = {names[t]["tensor"] for t in matched}
    total, positions = 0, []
    for row in scan.tensors:
        name = row["tensor"]
        if name not in wanted or (layer and _layer(name) != layer):
            continue
        end = total + row["count"]
        for i in range(max(start, total), min(start + limit, end)):
            positions.append((name, _indices(i - total, row["shape"])))
        total = end
    hits = [None] * len(positions)
    if hits:
        for example in selected:
            with scan.reader(example) as reader:
                for i, (tensor, coords) in enumerate(positions):
                    score = reader.value(tensor, coords)
                    if hits[i] is None or abs(score) > abs(hits[i]["score"]):
                        hits[i] = _hit(tensor, coords, score, example)
    return {"start": start, "total": total, "hits": hits}


def _workspace_value(workspace, tensor, indices):
    # Use the existing scalar accessor path, including for rank > 2 and a
    # weight touched by a reversible edit. Avoid materializing an embedding.
    workspace._ensure_unchanged()
    spec = workspace._spec(tensor)
    value = workspace._current(spec, workspace._flat(spec, indices))
    return value if math.isfinite(value) else None


def _interpret(scan, effects):
    """Describe observed direction and consistency without assigning a function."""
    groups = defaultdict(list)
    for effect in effects:
        if not effect["unused"]:
            groups[scan.examples[effect["example_index"]]["group"]].append(effect["score"])
    rows = [{
        "group": label, "observed": len(scores),
        "lower": sum(score < 0 for score in scores), "higher": sum(score > 0 for score in scores),
        "neutral": scores.count(0), "mean_abs": math.fsum(map(abs, scores)) / len(scores),
        "mean": math.fsum(scores) / len(scores),
    } for label, scores in groups.items()]
    rows.sort(key=lambda row: -row["mean_abs"])
    if not rows:
        return rows, "No gradient path reached this tensor on the completed examples."
    main = rows[0]
    if not main["mean_abs"]:
        return rows, "All stored estimates are zero. Larger changes or other inputs may still have an effect."
    label = main["group"]
    if main["observed"] == 1:
        change = "lower" if main["lower"] else "raise"
        return rows, (f"The largest mean absolute estimate is for {label}. Zeroing this weight may "
                      f"{change} the target score on the only observed example in this group.")
    counts = f"{main['lower']} lower, {main['higher']} higher and {main['neutral']} unchanged"
    return rows, (f"The strongest mean absolute estimate is for {label}. "
                  f"Zeroing this weight predicts {counts} target scores across "
                  f"{main['observed']} observed example{'s' if main['observed'] != 1 else ''}.")


def profile(scan, workspace, tensor, indices, example_index=None):
    """Read one scalar's complete example profile and structural connections."""
    names = _by_name(scan.tensors)
    layout = names.get(tensor)
    if layout is None:
        raise ValueError("This tensor is outside the atlas coverage.")
    tensor = layout["tensor"]
    _validate_indices(indices, layout["shape"])
    completed = sorted(scan.completed)
    if not completed:
        raise ValueError("Finish at least one example to inspect weights.")
    if example_index is not None and (type(example_index) is not int or example_index not in completed):
        raise ValueError("This example has no completed scores.")

    effects = []
    for index in completed:
        with scan.reader(index) as reader:
            score = float(reader.value(tensor, indices))
        summary = next(row for row in scan.summary(index) if row["tensor"] == tensor)
        effect = {"example_index": index, "score": score, "unused": summary["unused"]}
        if hasattr(scan, "score_source"):
            effect["source"] = scan.score_source(index, tensor, indices)
        effects.append(effect)
    if example_index is None:
        # An evaluated zero is still stronger evidence than a tensor that
        # did not participate in the example's forward path.
        strongest = max(effects, key=lambda row: (not row["unused"], abs(row["score"])))
        example_index = strongest["example_index"]

    with scan.reader(example_index) as reader:
        def read_slice(name, axis, index):
            if name not in names:
                return None
            return reader.slice(names[name]["tensor"], axis, index)

        related = neighbors(workspace, tensor, indices, read_slice)
    groups, interpretation = _interpret(scan, effects)
    return {
        "groups": groups, "interpretation": interpretation,
        "tensor": tensor,
        "indices": list(indices),
        "example_index": example_index,
        "value": _workspace_value(workspace, tensor, indices),
        "description": describe(workspace, tensor, indices),
        "effects": effects,
        "neighbors": related,
    }

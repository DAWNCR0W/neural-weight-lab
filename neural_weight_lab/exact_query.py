"""Search completed single-weight interventions across partly measured ranges."""
from __future__ import annotations

from collections import Counter, defaultdict
import heapq
from itertools import groupby
import math
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_validator

from .atlas import MAX_ATLAS_EXAMPLES
from .atlas_query import _by_name, _indices, _layer, _validate_indices
from .atlas_roles import (
    RoleSearch, _candidates, _group_name, _INFERRED_CONTROL_MAX, _matching_controls, _natural_terms,
)
from .atlas_semantics import _normalized, match, parse_coordinate
from .exact_store import SOURCES
from .influence import _progress

CHUNK_ELEMENTS = 131_072
_ExampleIndex = Annotated[int, Field(ge=0, lt=MAX_ATLAS_EXAMPLES)]
_SOURCE_CODES = {name: code for code, name in enumerate(SOURCES)}
_SOURCE_FILTERS = {
    "analytic": [_SOURCE_CODES[name] for name in ("head", "tail")],
    "measured": [_SOURCE_CODES[name] for name in ("full", "replay", "batch")],
}


class ExactSearch(RoleSearch):
    scan_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    source: Literal["any", "preferred", "analytic", "measured", "checked", "opposite", "zero"] = "any"
    epsilon: float = Field(default=0, ge=0, allow_inf_nan=False)
    example_indices: list[_ExampleIndex] | None = Field(default=None, min_length=1, max_length=MAX_ATLAS_EXAMPLES)

    @model_validator(mode="after")
    def unique_examples(self):
        if self.example_indices and len(set(self.example_indices)) != len(self.example_indices):
            raise ValueError("Select each example once.")
        return self


def _flat_index(row, indices):
    _validate_indices(indices, row["shape"])
    offset = 0
    for index, width in zip(indices, row["shape"]):
        offset = offset * width + index
    return offset


def _plan(scan, request, availability):
    names = _by_name(scan.tensors)
    address = parse_coordinate(request.query)
    query, control_terms, inferred_direction = ("", [], "any") if address else _natural_terms(request.query)
    selected = sorted(request.example_indices) if request.example_indices is not None else list(range(len(scan.examples)))
    if selected and selected[-1] >= len(scan.examples):
        raise ValueError("Example index outside this scan.")
    examples = [scan.examples[i] for i in selected]
    suggested, matched_names = match(query, examples, list(names))
    scheduled = defaultdict(list)
    for i in selected:
        scheduled[scan.examples[i]["group"]].append(i)

    if request.layer and request.layer not in {_layer(row["tensor"]) for row in scan.tensors}:
        raise ValueError("Layer is outside this scan.")
    needle = _normalized(request.tensor)
    tensors = {names[name]["tensor"] for name in matched_names if not needle or needle in _normalized(name)}
    windows = []
    for row in sorted(scan.tensors, key=lambda item: item["tensor"]):
        name = row["tensor"]
        if name not in tensors or request.layer and request.layer != _layer(name):
            continue
        if address:
            if names.get(address["tensor"]) != row:
                continue
            offset = _flat_index(row, address["indices"])
            windows.append((row, offset, offset + 1))
        else:
            windows.append((row, 0, row["count"]))
    if address and windows:
        row, offset, _ = windows[0]
        name = row["tensor"]
        available = {i for i in selected if i in availability[name]
                     and _uses(_point(scan.store, i, name, offset, request.epsilon), request.source, request.epsilon)}
    else:
        available = set().union(*(availability[row["tensor"]] for row, _, _ in windows))

    preserve = {_group_name(name, scheduled): limit for name, limit in request.preserve.items()}
    inferred = {}
    if control_terms and not preserve:
        inferred = {name: _INFERRED_CONTROL_MAX for name in sorted(_matching_controls(control_terms, examples))}
        preserve = inferred
    if request.targets:
        targets = sorted({_group_name(name, scheduled) for name in request.targets})
    else:
        targets = {examples[i]["group"] for i in suggested}
        if len(suggested) == len(examples) and not preserve:
            # A broad search considers behavior groups with enough reported
            # examples. An explicit target always requires its requested coverage.
            targets = {group for group in targets if len(available.intersection(scheduled[group])) >= request.min_examples}
        targets = sorted(targets - preserve.keys())
    if request.source == "opposite" and not request.targets and len(targets) > 1:
        # A discrepancy in any matching prompt is useful, even when other
        # behaviors agree or have no paired forward for this coordinate.
        merged = [i for name in targets for i in scheduled[name]]
        label = "Matching examples"
        while label in scheduled:
            label += "*"
        scheduled[label] = merged
        targets = [label]
    if set(targets).intersection(preserve):
        raise ValueError("Choose different target and control behaviors.")
    direction = request.direction if "direction" in request.model_fields_set else inferred_direction
    return windows, targets, preserve, inferred, scheduled, direction, bool(address), available


def _coverage_events(store, index, tensor, start, stop, group, source, check):
    codes = _SOURCE_FILTERS.get(source)
    names = [SOURCES[code] for code in codes] if codes else None
    for first, last in store.ranges(
        index, tensor, start, stop, sources=names, checked=source in ("checked", "opposite"), cancel_check=check,
    ):
        check()
        yield first, group, 1
        yield last, group, -1


def _covered_ranges(store, tensor, start, stop, groups, minimums, source, check):
    """Intersect the minimum per-role coverage before reading score blobs."""
    bands = [_coverage_events(store, i, tensor, start, stop, group, source, check)
             for group, examples in groups.items() for i in examples]
    counts = dict.fromkeys(groups, 0)
    previous = start
    for offset, changes in groupby(heapq.merge(*bands, key=lambda event: event[0]), key=lambda event: event[0]):
        check()
        if previous < offset and all(counts[group] >= required for group, required in minimums.items()):
            yield previous, offset
        for _, group, change in changes:
            counts[group] += change
        previous = offset


def _evidence(store, index, name, start, stop, source, epsilon):
    scores, codes = store.read(index, name, start, stop)
    available = (codes != _SOURCE_CODES["pending"]) & np.isfinite(scores)
    if source in _SOURCE_FILTERS:
        allowed_codes = _SOURCE_FILTERS[source]
        available &= np.logical_or.reduce([codes == code for code in allowed_codes])
    elif source == "zero":
        available &= scores == 0
    elif source in ("checked", "opposite", "preferred"):
        verified = store.checks(index, name, start, stop)
        if source != "preferred":
            available.fill(False)
        if verified:
            offsets = np.fromiter((i - start for i in verified), dtype=np.intp, count=len(verified))
            direct = np.fromiter(verified.values(), dtype=np.float64, count=len(verified))
            original = scores[offsets]
            available[offsets] = (codes[offsets] != 0)
            if source == "opposite":
                available[offsets] &= (((original > epsilon) & (direct < -epsilon))
                                       | ((original < -epsilon) & (direct > epsilon)))
            scores[offsets] = direct
    return scores, codes, available


def _group_chunk(store, name, start, stop, examples, source, direction, epsilon):
    shape = stop - start
    signed_sum = np.zeros(shape)
    magnitude_sum = np.zeros(shape)
    peak = np.zeros(shape)
    observed = np.zeros(shape, dtype=np.uint16)
    positive = np.zeros(shape, dtype=np.uint16)
    negative = np.zeros(shape, dtype=np.uint16)
    for i in examples:
        scores, _, available = _evidence(store, i, name, start, stop, source, epsilon)
        values = np.where(available, scores, 0)
        absolute = np.abs(values)
        observed += available
        positive += values > epsilon
        negative += values < -epsilon
        np.maximum(peak, absolute, out=peak)
        significant = absolute > epsilon
        signed_sum += np.where(significant, values, 0)
        magnitude_sum += np.where(significant, absolute, 0)
    divisor = np.maximum(observed, 1)
    if direction == "positive":
        return signed_sum / divisor, positive / divisor, observed, peak
    if direction == "negative":
        return -signed_sum / divisor, negative / divisor, observed, peak
    return magnitude_sum / divisor, np.maximum(positive, negative) / divisor, observed, peak


def _screen(store, tensor, start, stop, groups, preserve, request, direction, include_zero):
    eligible = np.ones(stop - start, dtype=bool)
    passes = eligible.copy()
    ranks = np.full(stop - start, np.inf)
    for group, examples in groups.items():
        strength, stability, observed, peak = _group_chunk(
            store, tensor, start, stop, examples, _group_source(request.source, group, preserve),
            direction, request.epsilon,
        )
        if group in preserve:
            eligible &= observed == len(examples)
            passes &= peak <= preserve[group]
        else:
            eligible &= observed >= request.min_examples
            passes &= (strength >= request.min_effect) & (stability >= request.min_stability)
            if not include_zero or direction != "any":
                passes &= strength > 0
            np.minimum(ranks, strength, out=ranks)
        if not eligible.any():
            break
    ranks[~(eligible & passes)] = -np.inf
    return ranks, int(eligible.sum())


def _direction(score, epsilon):
    if score > epsilon:
        return "positive"
    if score < -epsilon:
        return "negative"
    return "neutral"


def _point(store, i, name, offset, epsilon):
    values, codes = store.read(i, name, offset, offset + 1)
    source = SOURCES[int(codes[0])]
    score = float(values[0]) if source != "pending" else None
    direct = store.checks(i, name, offset, offset + 1).get(offset) if score is not None else None
    return {
        "example_index": i, "source": source, "delta": score, "direct": direct,
        "error": abs(direct - score) if direct is not None and score is not None else None,
        "direction": _direction(score, epsilon) if score is not None else "pending",
    }


def _group_source(source, group, preserve):
    return "checked" if source == "opposite" and group in preserve else source


def _uses(point, source, epsilon=0.):

    if point["source"] == "pending":
        return False
    if source in _SOURCE_FILTERS:
        return _SOURCE_CODES[point["source"]] in _SOURCE_FILTERS[source]
    if source == "zero":
        return point["delta"] == 0
    if source == "opposite":
        return (point["direct"] is not None and
                {point["direction"], _direction(point["direct"], epsilon)} == {"negative", "positive"})
    if source == "checked":
        return point["direct"] is not None
    return True


def _describe(scan, row, offset, rank, groups, preserve, request, direction):
    name = row["tensor"]
    rows = []
    strongest = (-1., 0, 0., "pending")
    checked = 0
    for group, examples in groups.items():
        points = [_point(scan.store, i, name, offset, request.epsilon) for i in examples]
        mode = _group_source(request.source, group, preserve)
        observations = [p for p in points if _uses(p, mode, request.epsilon)]
        checked += sum(p["direct"] is not None for p in observations)
        paired = [mode in ("checked", "opposite", "preferred") and p["direct"] is not None for p in observations]
        values = [p["direct" if use else "delta"] for p, use in zip(observations, paired)]
        positive = sum(v > request.epsilon for v in values)
        negative = sum(v < -request.epsilon for v in values)
        votes = {"positive": positive, "negative": negative, "any": max(positive, negative)}[direction]
        sources = ["full" if use else p["source"] for p, use in zip(observations, paired)]
        rows.append({
            "group": group, "mean": math.fsum(values) / len(values), "mean_abs": math.fsum(map(abs, values)) / len(values),
            "peak_abs": max(map(abs, values)), "stability": votes / len(values), "observed": len(values),
            "scheduled": len(examples), "control": group in preserve, "positive": positive, "negative": negative,
            "neutral": len(values) - positive - negative,
            "score_sources": dict(Counter(sources)),
        })
        if group not in preserve:
            for point, value, source in zip(observations, values, sources):
                if direction == "any" or _direction(value, request.epsilon) == direction:
                    strongest = max(strongest, (abs(value), -point["example_index"], value, source))
    return {
        "tensor": name, "indices": _indices(offset, row["shape"]), "layer": _layer(name),
        "score": strongest[2], "example_index": -strongest[1], "source": strongest[3], "rank": rank,
        "groups": rows, "checked": checked, "observed": sum(r["observed"] for r in rows),
    }


def search_exact(scan, request: ExactSearch, cancel_check=None):
    """Rank by the weakest requested role using available measured evidence."""
    if request.scan_id != scan.id:
        raise ValueError("Search refers to another scan.")
    check = cancel_check or (lambda: None)
    check()
    with scan.store.snapshot():
        availability = defaultdict(set)
        for row in scan.store.stats():
            if ((request.source in _SOURCE_FILTERS and _SOURCE_CODES[row["source"]] not in _SOURCE_FILTERS[request.source])
                    or (request.source in ("checked", "opposite") and not row["checked"])):
                continue
            availability[row["tensor"]].add(row["example"])
        windows, targets, preserve, inferred, scheduled, direction, address, available = _plan(
            scan, request, availability,
        )
        groups = {group: scheduled[group] for group in (*targets, *preserve)}
        minimums = {group: len(examples) if group in preserve else request.min_examples
                    for group, examples in groups.items()}
        total = sum(stop - start for _, start, stop in windows)
        step_total = max(total, 1)
        _progress(cancel_check, "screening", 0, step_total)
        matched = searched = scanned = 0
        candidates = []
        for row, first, stop in windows if targets else ():
            check()
            name = row["tensor"]
            active = {group: [i for i in examples if i in availability[name]] for group, examples in groups.items()}
            if all(len(active[group]) >= required for group, required in minimums.items()):
                for low, high in _covered_ranges(scan.store, name, first, stop, active,
                                                 minimums, request.source, check):
                    for start in range(low, high, CHUNK_ELEMENTS):
                        check()
                        end = min(start + CHUNK_ELEMENTS, high)
                        ranks, covered = _screen(scan.store, name, start, end, active, preserve, request,
                                                 direction, address or request.source == "zero")
                        searched += covered
                        matched += int(np.isfinite(ranks).sum())
                        candidates += [(-float(ranks[i]), name, start + int(i), row)
                                       for i in _candidates(ranks, request.limit)]
                        candidates = sorted(candidates, key=lambda entry: entry[:3])[:request.limit]
                        _progress(cancel_check, "screening", scanned + end - first, total)
            scanned += stop - first
            _progress(cancel_check, "screening", scanned, total)
        check()
        hits = [_describe(scan, row, offset, -rank, groups, preserve, request, direction)
                for rank, _, offset, row in candidates]
    _progress(cancel_check, "completed", step_total, step_total)
    return {
        "id": scan.id, "hits": hits, "searched": searched, "matched": matched, "total": total,
        "targets": targets, "preserve": preserve, "inferred_preserve": inferred, "direction": direction,
        "evidence": {group: {"scheduled": len(examples), "reported": len(available.intersection(examples))}
                     for group, examples in groups.items()},
    }


def profile_exact(scan, tensor: str, indices: list[int], epsilon: float = 0):
    """Report availability and paired checks for one coordinate on every example."""
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Neutral threshold must be finite and nonnegative.")
    row = _by_name(scan.tensors).get(tensor)
    if row is None:
        raise ValueError("Tensor is outside this scan.")
    name = row["tensor"]
    offset = _flat_index(row, indices)
    with scan.store.snapshot():
        observations = [_point(scan.store, i, name, offset, epsilon) for i in range(len(scan.examples))]
    return {
        "id": scan.id, "tensor": name, "indices": indices, "layer": _layer(name),
        "observations": observations,
    }

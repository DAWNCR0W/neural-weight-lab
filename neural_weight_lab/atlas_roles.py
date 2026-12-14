"""Search stored effects across behavior groups with bounded working memory."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
import math
import re
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .atlas_query import _accepts, _by_name, _indices, _layer, _validate_indices
from .atlas_scores import CHUNK_ELEMENTS
from .atlas_semantics import _normalized, match, parse_coordinate
from .influence import _progress

_Direction = Literal["any", "positive", "negative"]
_Label = Annotated[str, Field(min_length=1, max_length=80, pattern=r"\S")]
_Effect = Annotated[float, Field(ge=0, allow_inf_nan=False)]
_INFERRED_CONTROL_MAX = 0.01


class RoleSearch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(default="", max_length=1024)
    targets: list[_Label] = Field(default_factory=list, max_length=128)
    preserve: dict[_Label, _Effect] = Field(default_factory=dict, max_length=128)
    direction: _Direction = "any"
    layer: str = Field(default="", max_length=32)
    tensor: str = Field(default="", max_length=2048)
    min_effect: _Effect = 0.0
    min_stability: float = Field(default=0.0, ge=0, le=1, allow_inf_nan=False)
    min_examples: int = Field(default=1, ge=1, le=128)
    limit: int = Field(default=24, ge=1, le=64)

    @model_validator(mode="after")
    def distinct_groups(self):
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("Select each target behavior once.")
        if set(self.targets).intersection(self.preserve):
            raise ValueError("Choose different target and control behaviors.")
        return self


_ENGLISH_CONTROL = re.compile(
    r"\b(?:while\s+(?:preserving|leaving|keeping)|without\s+(?:affecting|changing|altering)|"
    r"(?:and\s+)?(?:little|minimal|no)\s+(?:effect|impact)\s+on)\s+"
)
_KOREAN_CONTROL = re.compile(
    r"^(?P<target>.+?(?:\uc8fc\uba74\uc11c|\ubbf8\uce58\uba74\uc11c|\ud558\uba74\uc11c|\uc788\uc73c\uba74\uc11c|\uc788\uace0|\uc8fc\uace0|\ubbf8\uce58\uace0))\s+"
    r"(?P<control>.+?)(?:(?:\uc5d0\ub294|\uc740|\ub294|\uc5d0)\s*)?(?:\uc131\ub2a5|\uc815\ud655\ub3c4)?(?:\uc5d0\ub294|\uc740|\ub294|\uc5d0)?\s*"
    r"(?:\uc601\ud5a5(?:\uc774|\uc740|\uc744|\uc744 \uac70\uc758)?\s*(?:\uac70\uc758\s*)?(?:\uc801|\uc791|\uc5c6)|\uc720\uc9c0)"
)
_CONTROL_TERMS = re.compile(r"\s+(?:and|or|\ubc0f|\ub610\ub294|\uadf8\ub9ac\uace0)\s+|(?:\uc640|\uacfc|\ub791|\ud558\uace0)\s+|[,/]")
_ENGLISH_UNCHANGED = re.compile(r"\s+(?:ability|performance|scores?)?\s*(?:unchanged|stable|intact)\b")
_REMOVE = re.compile(
    r"\b(?:removal|removing|zeroed|zeroing|zero out|ablation|ablated)\b|\uc81c\uac70\ud558\uba74|\uc5c6\uc560\uba74|0\uc73c\ub85c\s*\ub9cc\ub4e4\uba74"
)
_DIRECTION_HINTS = (
    ("positive", re.compile(r"\b(?:improv\w*|increas\w*|rais\w*|boost\w*)\b|\uc62c\ub77c\uac00\w*|\ub192\uc544\w*|\ud5a5\uc0c1\w*")),
    ("negative", re.compile(r"\b(?:reduc\w*|decreas\w*|lower\w*|worsen\w*)\b|\ub5a8\uc5b4\w*|\ub0ae\uc544\w*|\uac10\uc18c\w*")),
)
_METRIC_WORDS = re.compile(
    r"\b(?:(?:performance|scores?|accuracy|ability|generation|answer)s?|that|whose|from)\b"
    r"|\uc131\ub2a5(?:\uc740|\uc774|\uc744|\uc5d0)?|\uc815\ud655\ub3c4(?:\ub294|\uac00|\ub97c|\uc5d0)?|\uc815\ub2f5\ub960(?:\uc740|\uc774|\uc744|\uc5d0)?|\uc810\uc218(?:\uac00|\ub294|\ub97c|\uc5d0)?"
)


def _natural_terms(text):
    """Read a small, explicit set of removal and control phrases."""
    query = _normalized(text)
    control = ""
    direction = "any"
    found = _ENGLISH_CONTROL.search(query)
    if found:
        control, query = query[found.end():], query[:found.start()]
        control = _ENGLISH_UNCHANGED.sub("", control)
    else:
        found = _KOREAN_CONTROL.search(query)
        if found:
            control, query = found["control"], found["target"]
            query = re.sub(r"(?:\uc601\ud5a5(?:\uc744)?\s*)?(?:\uc8fc\uba74\uc11c|\ubbf8\uce58\uba74\uc11c|\ud558\uba74\uc11c|\uc788\uc73c\uba74\uc11c|\uc788\uace0|\uc8fc\uace0|\ubbf8\uce58\uace0)$", "", query)
    if _REMOVE.search(query):
        for label, pattern in _DIRECTION_HINTS:
            if pattern.search(query):
                direction = label if direction == "any" else "any"
                query = pattern.sub(" ", query)
        query = _REMOVE.sub(" ", query)
        query = _METRIC_WORDS.sub(" ", query)
    controls = [term.strip() for item in _CONTROL_TERMS.split(control)
                if (term := _METRIC_WORDS.sub(" ", item)).strip()]
    return query.strip(), controls, direction


def _group_name(group, available):
    if group in available:
        return group
    matches = [name for name in available if _normalized(name) == _normalized(group)]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"No unambiguous behavior named {group!r} in this atlas.")


def _matching_controls(terms, examples):
    # Roles describe declared behavior groups. Using group-only matching avoids
    # adding controls based on incidental words that appear in an answer.
    labels = list(dict.fromkeys(e["group"] for e in examples))
    synthetic = [{"group": label, "prompt": "", "target": ""} for label in labels]
    result = set()
    for term in terms:
        indices, _ = match(term, synthetic, [])
        if not indices:
            raise ValueError(f"No control behavior matches {term!r}. Select its group or add examples.")
        result.update(labels[index] for index in indices)
    return result


def _search_plan(scan, request):
    names = _by_name(scan.tensors)
    exact = parse_coordinate(request.query)
    query, control_terms, inferred_direction = ("", [], "any") if exact else _natural_terms(request.query)
    suggested, matched_names = match(query, scan.examples, list(names))
    scheduled = defaultdict(list)
    for index, example in enumerate(scan.examples):
        scheduled[example["group"]].append(index)
    completed = set(scan.completed)
    observed = {name: [i for i in indices if i in completed] for name, indices in scheduled.items()}

    preserve = {_group_name(name, scheduled): value for name, value in request.preserve.items()}
    inferred = {}
    if not preserve and control_terms:
        inferred = {name: _INFERRED_CONTROL_MAX for name in sorted(_matching_controls(control_terms, scan.examples))}
        preserve = inferred
    if request.targets:
        target_names = sorted({_group_name(name, scheduled) for name in request.targets})
    else:
        inferred_targets = {scan.examples[index]["group"] for index in suggested}
        if len(suggested) == len(scan.examples):
            inferred_targets = {name for name in inferred_targets if len(observed[name]) >= request.min_examples}
        target_names = sorted(inferred_targets - preserve.keys())
    direction = request.direction if "direction" in request.model_fields_set else inferred_direction
    if set(target_names).intersection(preserve):
        raise ValueError("Choose different target and control behaviors.")
    for name in preserve:
        if not observed[name] or len(observed[name]) != len(scheduled[name]):
            raise ValueError(f"Complete every example for control behavior {name!r} before using it in a search.")
    if request.targets:
        for name in target_names:
            if len(observed[name]) < request.min_examples:
                raise ValueError(f"Behavior {name!r} has fewer than {request.min_examples} completed examples.")

    if request.layer and request.layer not in {_layer(row["tensor"]) for row in scan.tensors}:
        raise ValueError("Layer is outside this scan.")
    needle = _normalized(request.tensor)
    tensors = {names[name]["tensor"] for name in matched_names
               if not needle or needle in _normalized(name)}
    windows = []
    for row in sorted(scan.tensors, key=lambda item: item["tensor"]):
        name = row["tensor"]
        if name not in tensors or request.layer and request.layer != _layer(name):
            continue
        if exact:
            if names.get(exact["tensor"]) != row:
                continue
            _validate_indices(exact["indices"], row["shape"])
            offset = 0
            for index, size in zip(exact["indices"], row["shape"]):
                offset = offset * size + index
            windows.append((row, offset, offset + 1))
        else:
            windows.append((row, 0, row["count"]))
    return (windows, target_names, preserve, inferred, observed, scheduled, direction)


def _chunk(reader, name, start, stop):
    _, values = next(reader.chunks(name, start=start, stop=stop))
    if not np.isfinite(values).all():
        raise ValueError("Atlas scores include an invalid value. Rebuild the affected scan.")
    return values


def _scores(readers, name, start, stop, indices, direction, count_direction):
    signed = np.zeros(stop - start, dtype=np.float64)
    positive = negative = None
    if direction == "any":
        if count_direction:
            positive = np.zeros(stop - start, dtype=np.uint8)
            negative = np.zeros_like(positive)
        for index in indices:
            values = _chunk(readers[index], name, start, stop)
            signed += np.abs(values)
            if count_direction:
                positive += values > 0
                negative += values < 0
        votes = np.maximum(positive, negative) if count_direction else None
    else:
        if count_direction:
            positive = np.zeros(stop - start, dtype=np.uint8)
        sign = 1 if direction == "positive" else -1
        for index in indices:
            values = _chunk(readers[index], name, start, stop)
            if sign < 0:
                np.negative(values, out=values)
            signed += values
            if count_direction:
                positive += values > 0
        votes = positive
    signed /= len(indices)
    return signed, votes


def _candidates(ranks, limit):
    eligible = np.flatnonzero(np.isfinite(ranks))
    if len(eligible) <= limit:
        return eligible
    strengths = ranks[eligible]
    boundary = len(eligible) - limit
    cutoff = np.partition(strengths, boundary)[boundary]
    above = eligible[strengths > cutoff]
    tied = eligible[strengths == cutoff]
    return np.concatenate((above, tied[:limit - len(above)]))


def _stored_ceiling(ceiling):
    # Keep the comparison exact for every FP32 value, including a score that
    # rounds to the same FP32 representation as a slightly lower ceiling.
    bound = np.float32(min(ceiling, float(np.finfo(np.float32).max)))
    if float(bound) > ceiling:
        bound = np.nextafter(bound, np.float32(0))
    return bound


def _describe_hit(scan, readers, row, index, rank, targets, preserve, tensor_indices, observed, scheduled, direction):
    name = row["tensor"]
    indices = _indices(index, row["shape"])
    rows = []
    strongest = (-1., -1, 0.)
    for group in (*targets, *preserve):
        observed_indices = tensor_indices[group]
        values = [readers[i].value(name, indices) for i in observed_indices]
        mean = math.fsum(values) / len(values)
        mean_abs = math.fsum(map(abs, values)) / len(values)
        positive, negative = sum(v > 0 for v in values), sum(v < 0 for v in values)
        votes = {"positive": positive, "negative": negative, "any": max(positive, negative)}[direction]
        report = {
            "group": group, "mean": mean, "mean_abs": mean_abs, "peak_abs": max(map(abs, values)),
            "positive": positive, "negative": negative, "neutral": len(values) - positive - negative,
            "stability": votes / len(values), "observed": len(values), "completed": len(observed[group]),
            "scheduled": len(scheduled[group]), "control": group in preserve,
        }
        source = getattr(scan, "score_source", None)
        if source is not None:
            report["score_sources"] = dict(Counter(source(i, name, indices) for i in observed_indices))
        rows.append(report)
        if group in targets:
            for i, v in zip(observed_indices, values):
                if _accepts(direction, v):
                    strongest = max(strongest, (abs(v), -i, v))
    return {
        "tensor": name, "indices": indices, "layer": _layer(name), "rank": rank, "groups": rows,
        "score": strongest[2], "example_index": -strongest[1],
    }


def roles(scan, request: RoleSearch, cancel_check=None):
    """Rank all selected coordinates by their weakest target behavior.

    For each target, use mean absolute effect (any direction) or the requested
    signed mean. Neutral observations count against direction stability. A
    control passes only when every planned example finished, used the tensor,
    and has a stored absolute effect at or below its threshold.
    """
    check = cancel_check or (lambda: None)
    check()
    windows, targets, preserve, inferred, observed, scheduled, direction = _search_plan(scan, request)
    groups = (*targets, *preserve)
    selected = sorted({i for name in groups for i in observed[name]})
    ceilings = {name: _stored_ceiling(value) for name, value in preserve.items()}
    candidates = []
    matched = scanned = 0
    total = sum(stop - start for _, start, stop in windows) if targets else 0
    progress_total = max(total, 1)
    _progress(cancel_check, "screening", 0, progress_total)
    if total and all(len(observed[group]) >= request.min_examples for group in targets):
        with ExitStack() as stack:
            readers = {i: stack.enter_context(scan.reader(i).sequential()) for i in selected}
            # The whole-atlas pass does not need the per-example top-k rankings.
            unused = {i: scan.unused(i) if hasattr(scan, "unused") else
                      {row["tensor"] for row in scan.summary(i) if row["unused"]} for i in selected}
            for row, first, then in windows:
                check()
                name = row["tensor"]
                indices = {g: [i for i in observed[g] if name not in unused[i]] for g in groups}
                if (any(len(indices[g]) < request.min_examples for g in targets)
                        or any(len(indices[g]) != len(observed[g]) for g in preserve)):
                    scanned += then - first
                    _progress(cancel_check, "screening", scanned, total)
                    continue
                votes_needed = {
                    group: next(n for n in range(len(indices[group]) + 1)
                                if n / len(indices[group]) >= request.min_stability)
                    for group in targets
                } if request.min_stability else {}
                for start in range(first, then, CHUNK_ELEMENTS):
                    check()
                    stop = min(start + CHUNK_ELEMENTS, then)
                    allowed = np.ones(stop - start, dtype=bool)
                    for group, ceiling in ceilings.items():
                        for i in indices[group]:
                            allowed &= np.abs(_chunk(readers[i], name, start, stop)) <= ceiling
                        if not allowed.any():
                            break
                    if allowed.any():
                        ranks = np.full(stop - start, np.inf, dtype=np.float64)
                        for group in targets:
                            strength, votes = _scores(readers, name, start, stop, indices[group],
                                                      direction, group in votes_needed)
                            allowed &= (strength > 0) & (strength >= request.min_effect)
                            if votes is not None:
                                allowed &= votes >= votes_needed[group]
                            np.minimum(ranks, strength, out=ranks)
                            if not allowed.any():
                                break
                        matched += int(allowed.sum())
                        ranks[~allowed] = -np.inf
                        for local in _candidates(ranks, request.limit):
                            offset = start + int(local)
                            candidates.append((-float(ranks[local]), name, offset, row, indices))
                        candidates = sorted(candidates, key=lambda item: item[:3])[:request.limit]
                    scanned += stop - start
                    _progress(cancel_check, "screening", scanned, total)
            check()
            hits = [_describe_hit(scan, readers, row, offset, -rank, targets, preserve, indices, observed,
                                  scheduled, direction)
                    for rank, _, offset, row, indices in candidates]
    else:
        hits = []
    _progress(cancel_check, "completed", progress_total, progress_total)
    return {
        "hits": hits, "matched": matched, "scanned": scanned, "total": total,
        "targets": targets, "preserve": preserve, "inferred_preserve": inferred, "direction": direction,
        "method": scan.plan["method"], "rank_by": "weakest target behavior",
        "evidence": {group: {"completed": len(observed[group]), "scheduled": len(scheduled[group])}
                     for group in groups},
    }

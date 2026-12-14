"""Bounded, reproducible diagnostic sampling for direct Atlas validation."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import accumulate
import random

from .atlas_query import _indices, _layer
from .influence import _progress


MAX_VALIDATION_SAMPLE = 128
_UNIFORM_CANDIDATES = 1024
_RANKED_GROUPS = 128
_BANDS = ("zero", "small", "medium", "large")


def _family(name, aliases):
    parts = name.lower().split(".")
    if any(segment.startswith(("embed", "wte", "wpe")) for segment in parts):
        return "embedding"
    if any("norm" in segment or segment.startswith("ln_") for segment in parts[:-1]):
        return "normalization"
    if any(segment in {"attn", "attention", "self_attn", "self_attention"} for segment in parts):
        return "attention"
    if any(segment in {"mlp", "ffn", "feed_forward", "fc1", "fc2", "experts", "moe"} for segment in parts):
        return "feedforward"
    if any(segment in {"head", "lm_head", "output_projection"}
           for path in (name, *aliases) for segment in path.lower().split(".")[:-1]):
        return "output"
    return "other"


def _band(peak):
    if peak == 0:
        return "zero"
    if peak < 1e-4:
        return "small"
    return "medium" if peak < 1e-2 else "large"


def _uniform_candidates(structures, rng, cancel):
    ordered = sorted(structures)
    rng.shuffle(ordered)
    ordered = ordered[:_UNIFORM_CANDIDATES]
    sizes = {key: sum(row["count"] for row in structures[key]) for key in ordered}
    remaining = min(_UNIFORM_CANDIDATES, sum(sizes.values()))
    allocations = Counter()
    available = ordered
    while remaining:
        base, extra = divmod(remaining, len(available))
        for position, key in enumerate(available):
            count = min(base + (position < extra), sizes[key] - allocations[key])
            allocations[key] += count
            remaining -= count
        available = [key for key in available if allocations[key] < sizes[key]]
    pool = {}
    for key in ordered:
        cancel()
        tensors = structures[key]
        ends = list(accumulate(row["count"] for row in tensors))
        for ordinal in rng.sample(range(ends[-1]), allocations[key]):
            tensor_index = bisect_right(ends, ordinal)
            start = ends[tensor_index - 1] if tensor_index else 0
            pool[tensors[tensor_index]["tensor"], ordinal - start] = "uniform"
    return pool


def _ranked_candidates(pool, rankings, rng, cancel):
    # The saved shortlist gives rare high-magnitude coordinates a chance
    # without requiring a full scan or making all validation samples leaders.
    for key in rng.sample(sorted(rankings), min(_RANKED_GROUPS, len(rankings))):
        cancel()
        rows = rankings[key]
        for _ in range(2):
            tensor, entries = rng.choice(rows)
            flat, _score = rng.choice(entries)
            pool.setdefault((tensor, flat), "ranking")


def _select(strata, sample_size, rng):
    magnitudes = list(_BANDS)
    rng.shuffle(magnitudes)
    band_order = {band: index for index, band in enumerate(magnitudes)}
    keys = sorted(strata)
    rng.shuffle(keys)
    band_counts = Counter()
    layer_counts = Counter()
    family_counts = Counter()
    structure_counts = Counter()
    for _ in range(sample_size):
        available = [key for key in keys if strata[key]]
        if not available:
            break

        def priority(key):
            layer, family, band = key
            return (band_counts[band], layer_counts[layer], family_counts[family],
                    structure_counts[layer, family], band_order[band])

        key = min(available, key=priority)
        layer, family, band = key
        band_counts[band] += 1
        layer_counts[layer] += 1
        family_counts[family] += 1
        structure_counts[layer, family] += 1
        group = strata[key]
        yield group.pop(rng.randrange(len(group)))


def sample_coordinates(scan, example_indices, sample_size, seed, cancel_check=None):
    """Sample tensor/coordinate pairs for checks at the selected Atlas inputs.

    Draw a uniform pilot within each layer and tensor family, supplemented by
    random draws from the stored ranking shortlists. Score each candidate by
    its maximum absolute stored effect across observed examples. Return a
    balanced sample across zero, small (<1e-4), medium (<1e-2) and large effects,
    with a preference for diverse layers and tensor families. Scores are in
    mean target-token log probability units. Unused tensor/example pairs do
    not enter the calculation. Layers and families come from tensor names.

    The pool has at most 1,280 coordinates even for a billion-parameter model.
    The returned sample is designed to discover failures across strata. Its
    raw error rate does not estimate a population error rate.
    """
    if type(sample_size) is not int or not 1 <= sample_size <= MAX_VALIDATION_SAMPLE:
        raise ValueError(f"Validation sample size must be between 1 and {MAX_VALIDATION_SAMPLE}.")
    if type(seed) is not int:
        raise ValueError("Validation seed must be an integer.")
    selected = list(example_indices)
    if (not selected or any(type(i) is not int or i not in scan.completed for i in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("Choose unique completed examples for validation sampling.")

    def cancel():
        if cancel_check is not None:
            cancel_check()

    rng = random.Random(seed)
    selected.sort()
    observed = defaultdict(list)
    summaries = defaultdict(list)
    for index in selected:
        cancel()
        for summary in scan.summary(index):
            if not summary["unused"]:
                tensor = summary["tensor"]
                observed[tensor].append(index)
                summaries[tensor].append(summary)

    structures = defaultdict(list)
    rankings = defaultdict(list)
    specs = {}
    for row in sorted(scan.tensors, key=lambda row: row["tensor"]):
        name = row["tensor"]
        if name not in observed:
            continue
        key = _layer(name), _family(name, row.get("aliases", ()))
        structures[key].append(row)
        specs[name] = key, row["shape"]
        for summary in summaries[name]:
            for sign in ("negative", "positive"):
                entries = summary[sign]
                if entries:
                    rankings[key].append((name, entries))
    if not structures:
        raise ValueError("No executed atlas tensors were observed for the selected examples.")

    pool = _uniform_candidates(structures, rng, cancel)
    _ranked_candidates(pool, rankings, rng, cancel)
    strata = defaultdict(list)
    progress_interval = max(1, len(pool) // 16)
    _progress(cancel_check, "sampling", 0, len(pool))
    with ExitStack() as stack:
        readers = {i: stack.enter_context(scan.reader(i)) for i in selected}
        # Walking physical tensors and offsets in order improves locality in
        # the mapped score files without changing the random candidate pool.
        for done, ((tensor, flat), origin) in enumerate(sorted(pool.items()), start=1):
            cancel()
            (layer, family), shape = specs[tensor]
            coords = _indices(flat, shape)
            active = observed[tensor]
            peak = max(abs(readers[i].value(tensor, coords)) for i in active)
            magnitude = _band(peak)
            strata[layer, family, magnitude].append({
                "tensor": tensor,
                "indices": coords,
                "stratum": {"layer": int(layer) if layer != "other" else None,
                            "family": family, "magnitude": magnitude},
                "peak_abs_score": peak,
                "observed_examples": len(active),
                "candidate_source": origin,
            })
            if done % progress_interval == 0 or done == len(pool):
                _progress(cancel_check, "sampling", done, len(pool))

    cancel()
    return list(_select(strata, sample_size, rng))

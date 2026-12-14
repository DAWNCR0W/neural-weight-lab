"""Search and validate a fixed Atlas. Publish compact searchable evidence atomically."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
import heapq
import math
from pathlib import Path
import tempfile
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .atlas import MAX_ATLAS_EXAMPLES, _ID, _digest, _directory, _execution, _publish, _read, _save, open_atlas
from .atlas_dose import (
    DEFAULT_FRACTIONS, MAX_COORDINATES, MAX_COORDINATE_EXAMPLES, MAX_FRACTIONS, MAX_PAIR_COORDINATES,
    measure_dose,
)
from .atlas_query import _by_name, _validate_indices
from .atlas_roles import RoleSearch, roles
from .atlas_sampling import sample_coordinates
from .influence import _progress
from .prompting import _check_state

ScanID = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
DoseFilter = Literal["all", "reverse", "flip", "jump", "positive", "negative", "interaction"]


class AtlasRoles(RoleSearch):
    scan_id: ScanID


class Coordinate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tensor: str = Field(min_length=1, max_length=2048)
    indices: list[Annotated[int, Field(ge=0)]] = Field(max_length=32)


class AtlasDose(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    scan_id: ScanID
    coordinates: list[Coordinate] = Field(default_factory=list, max_length=MAX_COORDINATES)
    sample_size: int | None = Field(default=None, ge=1, le=MAX_COORDINATES)
    seed: int = Field(default=0, ge=0, le=2**63 - 1)
    example_indices: list[Annotated[int, Field(ge=0, lt=MAX_ATLAS_EXAMPLES)]] | None = Field(
        default=None, min_length=1, max_length=MAX_ATLAS_EXAMPLES)
    fractions: list[Annotated[float, Field(gt=0, le=1)]] = Field(
        default_factory=lambda: list(DEFAULT_FRACTIONS), min_length=1, max_length=MAX_FRACTIONS)
    epsilon: float = Field(default=0, ge=0)
    pairs: bool = False
    precision: Literal["scan", "reference", "native"] = "scan"

    @model_validator(mode="after")
    def check_protocol(self):
        if bool(self.coordinates) == bool(self.sample_size):
            raise ValueError("Select coordinates or a diagnostic sample size.")
        if self.fractions != sorted(set(self.fractions)) or self.fractions[-1] != 1:
            raise ValueError("Use unique, increasing reduction fractions ending at 1.")
        size = self.sample_size or len(self.coordinates)
        if self.pairs and not 2 <= size <= MAX_PAIR_COORDINATES:
            raise ValueError(f"Select 2 to {MAX_PAIR_COORDINATES} weights for pair measurements.")
        if self.example_indices and len(set(self.example_indices)) != len(self.example_indices):
            raise ValueError("Use each completed example at most once.")
        return self


def _summary(rows):
    counts = Counter(row["comparison"] for row in rows)
    errors = [abs(row["delta"] - row["estimate"]) for row in rows if row["estimate"] is not None]
    comparable = counts["match"] + counts["reverse"]
    return {**{key: counts[key] for key in ("match", "reverse", "neutral", "unused")},
            "compared": comparable, "observations": len(rows),
            "agreement": counts["match"] / comparable if comparable else None,
            "mae": math.fsum(errors) / len(errors) if errors else None,
            "mae_count": len(errors), "flips": sum(row["flip"] for row in rows)}


def _summarize(result, scan):
    # A pair can have a strong joint effect even with two near-zero individual effects.
    interactions = defaultdict(list)
    for pair in result["pairs"]:
        for observation in pair["observations"]:
            for i in pair["members"]:
                interactions[i, observation["example_index"]].append(observation["interaction"])
    rows = []
    groups = defaultdict(list)
    sources = defaultdict(list)
    strata = defaultdict(list)
    for i, weight in enumerate(result["weights"]):
        for curve in weight["curves"]:
            j = curve["example_index"]
            group = scan.examples[j]["group"]
            comparison = {"match": "match", "opposite": "reverse", "not_available": "unused"}.get(
                curve["comparison"], "neutral")
            step = curve["largest_step"]
            row = {"tensor": weight["tensor"], "indices": weight["indices"], "example_index": j,
                   "group": group, "source": curve["atlas_method"], "estimate": curve["atlas_zero_delta"],
                   "delta": curve["points"][-1]["delta"], "direction": curve["direction"],
                   "comparison": comparison, "flip": bool(curve["reversals"]),
                   "jump": step["delta"], "jump_fraction": step["end_fraction"],
                   "jump_start": step["start_fraction"], "steps": len(curve["points"]),
                   "interaction": max(interactions[i, j], key=abs, default=None)}
            points = [{"fraction": 0., "delta": 0.}, *curve["points"]]
            row["segments"] = [[a["fraction"], b["fraction"], b["delta"] - a["delta"]]
                               for a, b in zip(points, points[1:])]
            rows.append(row)
            groups[group].append(row)
            sources[row["source"]].append(row)
            if result["sampling"]:
                strata[weight["stratum"]["magnitude"]].append(row)
    same_precision = result["execution"]["compute_dtype"] == scan.plan["execution"]["compute_dtype"]
    result["summary"] = {
        **_summary(rows), "same_precision": same_precision,
        "same_execution": result["execution"] == scan.plan["execution"],
        "groups": [{"group": key, **_summary(values)} for key, values in groups.items()],
        "sources": [{"source": key, **_summary(values)} for key, values in sources.items()],
        "bands": [{"magnitude": key, **_summary(values)} for key, values in strata.items()],
        "scope": "Selected coordinates and examples only. Neutral outcomes are excluded from direction agreement.",
    }
    return rows


def _store(scan, result, rows, cancel_check):
    root = _directory(scan.path, "validations")
    root.mkdir(exist_ok=True)
    summary = {key: result[key] for key in ("scan_id", "created_at", "summary", "sampling", "execution")}
    index = {**summary, "rows": rows, "sha256": _digest(result)}
    identifier = _digest(index)[:32]
    with tempfile.TemporaryDirectory(dir=root, prefix=".work-") as directory:
        data = Path(directory) / "data"
        data.mkdir()
        _save(data / "report.json", result)
        _save(data / "index.json", index)
        if cancel_check:
            cancel_check()
        _publish(data, _directory(root, identifier))
    return {**result, "id": identifier}


def _index(scan, root, identifier):
    if not _ID.fullmatch(identifier):
        raise ValueError("Invalid validation identifier.")
    path = _directory(root, identifier)
    index = _read(path / "index.json")
    if _digest(index)[:32] != identifier or index["scan_id"] != scan.id:
        raise ValueError("Validation index changed or belongs to a different atlas.")
    return path, index


def read_validation(scan, run_id):
    path, index = _index(scan, _directory(scan.path, "validations"), run_id)
    result = _read(path / "report.json")
    if _digest(result) != index["sha256"] or result["scan_id"] != scan.id:
        raise ValueError("Validation report changed or belongs to a different atlas.")
    return {**result, "id": run_id}


def _strength(row, kind, min_fraction):
    if kind == "jump":
        segments = [s for s in row["segments"] if s[1] >= min_fraction]
        if row["steps"] < 2 or not segments:
            return None
        row["jump_start"], row["jump_fraction"], row["jump"] = max(segments, key=lambda s: abs(s[2]))
        return abs(row["jump"])
    if kind == "interaction":
        return None if row["interaction"] is None else abs(row["interaction"])
    if kind == "reverse" and row["comparison"] != "reverse":
        return None
    if kind == "flip" and not row["flip"]:
        return None
    if kind in ("positive", "negative") and row["direction"] != kind:
        return None
    return abs(row["delta"])


def list_validations(scan, filter: DoseFilter = "all", min_fraction=0, min_delta=0,
                     group="", tensor="", indices=None, limit=50):
    """Query compact indexes, without loading token distributions or the model."""
    if not 1 <= limit <= 256 or not 0 <= min_fraction <= 1 or not 0 <= min_delta < math.inf:
        raise ValueError("Invalid validation filters.")
    if indices is not None and not tensor:
        raise ValueError("Choose a tensor before specifying indices.")
    if tensor:
        spec = _by_name(scan.tensors).get(tensor)
        if not spec:
            raise ValueError("This tensor is outside the atlas.")
        tensor = spec["tensor"]
        if indices is not None:
            _validate_indices(indices, spec["shape"])
    root = _directory(scan.path, "validations")
    hits, runs, total, damaged = [], [], 0, 0
    for folder in root.iterdir() if root.is_dir() else ():
        if not _ID.fullmatch(folder.name):
            continue
        try:
            _, index = _index(scan, root, folder.name)
        except (OSError, KeyError, ValueError, TypeError):
            damaged += 1
            continue
        stamp = index["created_at"]
        runs.append({**{k: index[k] for k in ("created_at", "summary", "sampling", "execution")}, "id": folder.name})
        for row in index["rows"]:
            if (group and row["group"] != group or tensor and row["tensor"] != tensor
                    or indices is not None and row["indices"] != indices):
                continue
            strength = _strength(row, filter, min_fraction)
            if strength is None or strength < min_delta or filter in ("interaction", "jump") and strength == 0:
                continue
            total += 1
            row.pop("segments", None)
            hit = {**row, "id": folder.name, "created_at": stamp, "same_precision": index["summary"]["same_precision"]}
            item = (strength, stamp, total, hit)
            if len(hits) < limit:
                heapq.heappush(hits, item)
            elif item > hits[0]:
                heapq.heapreplace(hits, item)
    runs.sort(key=lambda r: r["created_at"], reverse=True)
    return {"hits": [x[-1] for x in sorted(hits, reverse=True)], "total": total,
            "runs": runs[:100], "run_count": len(runs), "invalid_indexes": damaged}


def run_analysis(runtime, root, plan: AtlasDose | AtlasRoles, cancel_check=None):
    revision = runtime.revision
    runtime._cancel(cancel_check)
    _progress(cancel_check, "preflight")
    scan = open_atlas(runtime.workspace, root, plan.scan_id)
    if not scan.completed:
        raise ValueError("Complete an example before using this atlas.")
    if isinstance(plan, AtlasRoles):
        found = roles(scan, plan, cancel_check=cancel_check)
        runtime.workspace._ensure_unchanged()
        runtime._check_provenance()
        return {**found, "scan_id": scan.id, "execution": scan.plan["execution"], "mode": scan.mode}

    indices = plan.example_indices or scan.completed
    if not set(indices).issubset(scan.completed):
        raise ValueError("Select completed examples only.")
    if (plan.sample_size or len(plan.coordinates)) * len(indices) > MAX_COORDINATE_EXAMPLES:
        raise ValueError(f"Select at most {MAX_COORDINATE_EXAMPLES} weight and example combinations.")
    sampling = None
    coordinates = [c.model_dump() for c in plan.coordinates]
    if plan.sample_size:
        selected = sample_coordinates(scan, indices, plan.sample_size, plan.seed, cancel_check=cancel_check)
        coordinates = [{"tensor": item["tensor"], "indices": item["indices"]} for item in selected]
        sampling = {"seed": plan.seed, "sample_size": len(selected), "requested": plan.sample_size,
                    "method": "Layer, family and magnitude coverage from a random pilot and stored rankings",
                    "scope": "Diagnostic sample. It does not estimate a population error rate."}
    precision = scan.plan["execution"]["execution_precision"] if plan.precision == "scan" else plan.precision
    active = runtime.for_precision(precision)
    context = nullcontext()
    if scan.mode == "curvature":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        context = sdpa_kernel(SDPBackend.MATH)
    with context:
        result = measure_dose(active, scan, coordinates, indices, plan.fractions, plan.pairs,
                              cancel_check=cancel_check, epsilon=plan.epsilon)
    if sampling:
        for weight, item in zip(result["weights"], selected):
            weight.update(stratum=item["stratum"], candidate_source=item["candidate_source"])
    result["execution"] = _execution(active, scan.mode)
    result.update(created_at=datetime.now(timezone.utc).isoformat(), sampling=sampling,
                  atlas_execution=scan.plan["execution"])
    rows = _summarize(result, scan)
    _check_state(active, revision, cancel_check)
    saved = _store(scan, result, rows, cancel_check)
    _progress(cancel_check, "completed", 1, 1)
    return saved

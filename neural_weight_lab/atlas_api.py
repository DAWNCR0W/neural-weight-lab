"""Read the atlas for the active checkpoint without materializing a model."""
from __future__ import annotations

import math
import re
import shutil
from typing import Literal

from fastapi import HTTPException, Query

from .influence_history import search_history
from .atlas import MAX_ATLAS_EXAMPLES, _digest, _source, list_atlases, open_atlas
from .atlas_analysis import DoseFilter, list_validations, read_validation
from .atlas_query import browse, matrix, profile, search
from .atlas_semantics import presets


def _comparisons(scan, report, weight):
    """Link only the same tokenized prompts and target continuations."""
    if (not isinstance(report.get("prompt_manifest"), dict) or not isinstance(weight.get("zero"), dict)
            or not isinstance(report.get("method"), dict)
            or report["method"].get("score") != "mean_target_token_log_probability"):
        return []
    frozen = report["prompt_manifest"].get("examples")
    observations = weight["zero"].get("observations")
    if not isinstance(frozen, list) or not isinstance(observations, list) or len(frozen) != len(observations):
        return []
    keys = ("prompt_token_sha256", "target_token_sha256", "bos_fallback")
    lookup = {tuple(scan.plan["token_manifest"][i][k] for k in keys): i for i in scan.completed}
    rows = []
    for prompt, result in zip(frozen[:64], observations):
        if not isinstance(prompt, dict) or not isinstance(result, dict):
            continue
        identity = tuple(prompt.get(k) for k in keys)
        if not all(isinstance(key, str) for key in identity[:2]) or type(identity[-1]) is not bool:
            continue
        index, delta = lookup.get(identity), result.get("delta")
        if index is not None and type(delta) in (int, float) and abs(delta) <= 1e300 and math.isfinite(delta):
            rows.append({"example_index": index, "delta": delta})
    return rows


def register_atlas_routes(app, lab):
    identity = None
    source = None
    snapshot = None

    def active_source():
        # Only a browsing cache. Publication always rechecks checkpoint bytes
        # and runtime provenance through the scanner's separate code path.
        nonlocal identity, source, snapshot
        runtime = lab.require_runtime()
        runtime._check_provenance()
        key = lab.session_id, runtime.revision
        if identity != key:
            source = _source(runtime.workspace, runtime)
            snapshot = runtime.workspace.patch()
            snapshot.pop("created_at", None)
            identity = key
        return source

    def current(identifier):
        try:
            return open_atlas(lab.require_workspace(), lab.work_dir, identifier, source=active_source())
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(409, "Atlas unavailable for the current weights. Reload the atlas list.") from exc

    @app.get("/api/atlas")
    def catalog():
        with lab.readable():
            runtime = lab.require_runtime()
            info = runtime.info()
            existing = (lab.work_dir / "atlases").is_dir()
            return {
                "free_bytes": shutil.disk_usage(lab.work_dir).free,
                "coordinates": runtime.workspace.summary()["parameters"],
                "presets": presets(bool(info["demo"])),
                "demo": bool(info["demo"]), "execution_precision": info["execution_precision"],
                "scans": list_atlases(runtime.workspace, lab.work_dir, source=active_source()) if existing else [],
            }

    @app.get("/api/atlas/{identifier}")
    def details(identifier: str):
        with lab.readable():
            scan = current(identifier)
            return {**scan.info(), "matrix": matrix(scan), "tensors": scan.tensors, "skipped": scan.skipped}

    @app.get("/api/atlas/{identifier}/browse")
    def page(identifier: str, query: str = Query("", max_length=4096), group: str = Query("", max_length=80),
             layer: str = Query("", max_length=32), start: int = Query(0, ge=0, le=2**53 - 1),
             limit: int = Query(24, ge=1, le=256)):
        with lab.readable():
            return browse(current(identifier), query=query, group=group, layer=layer, start=start, limit=limit)

    @app.get("/api/atlas/{identifier}/similar")
    def suggestions(identifier: str, query: str = Query(min_length=1, max_length=512)):
        from .atlas_similarity import similar
        with lab.readable():
            return {"matches": similar(lab.require_workspace(), current(identifier), query)}

    @app.get("/api/atlas/{identifier}/search")
    def ranked(identifier: str, query: str = Query("", max_length=4096), group: str = Query("", max_length=80),
               layer: str = Query("", max_length=32), direction: Literal["any", "positive", "negative"] = "any",
               limit: int = Query(24, ge=1, le=32)):
        with lab.readable():
            return {"hits": search(current(identifier), query=query, group=group, layer=layer,
                                   direction=direction, limit=limit)}

    def address(indices):
        parts = indices.split(",") if indices else []
        if len(parts) > 32 or any(not re.fullmatch(r"[0-9]{1,16}", p.strip()) for p in parts):
            raise ValueError("Enter zero-based indices separated by commas.")
        return [int(x) for x in parts]

    @app.get("/api/atlas/{identifier}/validations")
    def validations(identifier: str, filter: DoseFilter = "all",
                    min_fraction: float = Query(0, ge=0, le=1), min_delta: float = Query(0, ge=0),
                    group: str = Query("", max_length=80), tensor: str = Query("", max_length=2048),
                    indices: str | None = Query(None, max_length=768), limit: int = Query(50, ge=1, le=256)):
        with lab.readable():
            return list_validations(current(identifier), filter=filter, min_fraction=min_fraction,
                                    min_delta=min_delta, group=group, tensor=tensor,
                                    indices=None if indices is None else address(indices), limit=limit)

    @app.get("/api/atlas/{identifier}/validations/{run_id}")
    def validation(identifier: str, run_id: str):
        with lab.readable():
            return read_validation(current(identifier), run_id)

    @app.get("/api/atlas/{identifier}/evidence")
    def evidence(identifier: str, tensor: str = Query(min_length=1, max_length=2048),
                 indices: str = Query(max_length=768)):
        with lab.readable():
            scan = current(identifier)
            canonical = next((t["tensor"] for t in scan.tensors
                              if tensor == t["tensor"] or tensor in t["aliases"]), None)
            if not canonical:
                raise ValueError("This tensor is outside the atlas coverage.")
            coordinate = canonical, address(indices)
            digests, measured = {}, {}

            def compatible(record):
                # The journal hash includes a revision counter. Rebuild it
                # with the recorded counter and the *current* source/edits.
                revision = record.get("model_revision")
                if type(revision) is not int or revision < 0:
                    return False
                if revision not in digests:
                    digests[revision] = _digest({**snapshot, "revision": revision})
                if digests[revision] != record.get("weight_snapshot_sha256"):
                    return False
                provenance = record.get("runtime_provenance")
                if not isinstance(provenance, dict):
                    return False
                execution = scan.plan["execution"]
                if (any(provenance.get(k) != execution[k] for k in ("compute_dtype", "backend"))
                        or not isinstance(provenance.get("metadata"), list)
                        or sorted(provenance["metadata"], key=str) != sorted(source["metadata"], key=str)):
                    return False
                report = record.get("result")
                if not isinstance(report, dict) or not isinstance(report.get("weights"), list):
                    return False
                for weight in report["weights"][:16]:
                    if isinstance(weight, dict) and (weight.get("tensor"), weight.get("indices")) == coordinate:
                        measured[record["id"]] = _comparisons(scan, report, weight)
                        return True
                return False

            found = search_history(lab, limit=8, matches_record=compatible, coordinate=coordinate)
            for hit in found["hits"]:
                hit["comparisons"] = measured[hit["id"]]
            return found

    @app.get("/api/atlas/{identifier}/profile")
    def coordinate(identifier: str, tensor: str = Query(min_length=1, max_length=2048),
                   indices: str = Query(max_length=768), example_index: int | None = Query(None, ge=0, lt=MAX_ATLAS_EXAMPLES)):
        with lab.readable():
            return profile(current(identifier), lab.require_workspace(), tensor,
                           address(indices), example_index=example_index)

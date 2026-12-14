"""Read-only access to durable intervention evidence for the active checkpoint."""

from contextlib import contextmanager
import re

from fastapi import HTTPException, Query

from .exact import list_exact, open_exact
from .exact_query import profile_exact


def register_exact_routes(app, lab):
    @contextmanager
    def evidence():
        # During a scan only the committed database and a frozen identity can be read.
        # Neither operation uses the live runtime or its temporarily modified parameters.
        snapshot = lab.exact_snapshot
        if snapshot is not None:
            yield {"workspace": None, "root": lab.work_dir, "source": snapshot["source"]}
        else:
            with lab.readable():
                yield {"workspace": lab.require_workspace(), "root": lab.work_dir}

    def current(identifier, context):
        try:
            return open_exact(scan_id=identifier, **context)
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(409, "Exact results unavailable for the current weights. Reload the list.") from exc

    @app.get("/api/exact")
    def catalog():
        with evidence() as context:
            return {"scans": list_exact(**context)}

    @app.get("/api/exact/{identifier}")
    def detail(identifier: str):
        with evidence() as context, current(identifier, context) as scan:
            return scan.info(details=True)

    @app.get("/api/exact/{identifier}/profile")
    def profile(identifier: str, tensor: str = Query(min_length=1, max_length=2048),
                indices: str = Query(max_length=768), epsilon: float = Query(0, ge=0, allow_inf_nan=False)):
        parts = indices.split(",") if indices else []
        if len(parts) > 32 or any(not re.fullmatch(r"[0-9]{1,16}", p.strip()) for p in parts):
            raise ValueError("Enter zero-based indices separated by commas.")
        with evidence() as context, current(identifier, context) as scan:
            return profile_exact(scan, tensor, [int(x) for x in parts], epsilon)

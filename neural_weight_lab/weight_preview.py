"""Bounded, storage-rounded manual-edit previews bound to a model session."""
from __future__ import annotations

import hashlib
import hmac
import json
import math

from .tensors import (
    MAX_HISTORY_CELLS, MAX_HISTORY_TRANSACTIONS, MAX_PATCH_CELLS,
    _integer, _same,
)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _plan(workspace, payload, session_id):
    if not isinstance(payload, dict):
        raise ValueError("A weight preview requires a structured request.")
    if not session_id or payload.get("session_id") != session_id:
        raise ValueError("The model session changed. Preview the current model before applying.")
    workspace._ensure_unchanged()
    revision = _integer(payload.get("revision"), "revision")
    workspace._check_revision(revision)
    name = payload.get("tensor")
    if not isinstance(name, str) or not name:
        raise ValueError("Choose a tensor before previewing a change.")
    spec = workspace._spec(name)
    scope, operation = payload.get("scope"), payload.get("operation")
    if not isinstance(scope, str) or scope not in {"cell", "window"}:
        raise ValueError("Choose a selected weight or a displayed window.")
    if not isinstance(operation, str) or operation not in {"set", "scale", "add", "zero"} or (scope == "window" and operation == "set"):
        raise ValueError("A window supports scale, add or zero; setting a value requires one selected weight.")
    if operation != "zero" and "value" not in payload:
        raise ValueError("Set, scale and add require an explicit numeric value.")
    value = payload.get("value", 0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("The requested change must be a finite number.")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("The requested change must be a finite number.") from exc
    if not math.isfinite(value):
        raise ValueError("The requested change must be a finite number.")
    request = {"session_id": session_id, "revision": revision, "tensor": name,
               "scope": scope, "operation": operation, "value": value}
    if scope == "cell":
        indices = payload.get("indices")
        flat = workspace._flat(spec, indices)
        positions = [flat]
        row, col = divmod(flat, spec.matrix_shape[1])
        bounds = {"row": row, "col": col, "rows": 1, "cols": 1}
        request["indices"] = list(indices)
    else:
        if payload.get("indices") not in (None, []):
            raise ValueError("A window preview cannot also select an individual coordinate.")
        row, col = (_integer(payload.get(key, 0), key) for key in ("row", "col"))
        rows, cols = (_integer(payload.get(key, 16), key, 1) for key in ("rows", "cols"))
        if rows > 256 or cols > 256:
            raise ValueError("Preview windows are limited to 256 rows and columns.")
        nr, nc, window = workspace._window(spec, row, col, rows, cols)
        positions = [int(flat) for flat in window.flat]
        bounds = {"row": row, "col": col, "rows": nr, "cols": nc}
        request.update(bounds)
    if not positions:
        raise ValueError("This selection contains no weight values.")

    samples, proposals, identities = [], [], []
    changed = rounding = 0
    final_count = sum(map(len, workspace._overlay.values()))
    for flat in positions:
        before = workspace._current(spec, flat)
        if not math.isfinite(before):
            raise ValueError("The selected weights contain a non-finite value; this preview requires finite weights.")
        requested = (value if operation == "set" else 0.0 if operation == "zero"
                     else before * value if operation == "scale" else before + value)
        after = workspace._cast(spec, requested)
        different = not _same(before, after)
        changed += int(different)
        rounding += int(not _same(requested, after))
        if different:
            was_edited = flat in workspace._overlay.get(name, {})
            will_be_edited = not _same(after, workspace._original(spec, flat))
            final_count += int(will_be_edited) - int(was_edited)
        proposals.append((name, flat, after))
        identities.append([flat, before, requested, after])
        if len(samples) < 8:
            samples.append({"indices": workspace._indices(spec, flat), "before": before,
                            "requested": requested, "after": after})
    if changed:
        if final_count > MAX_PATCH_CELLS:
            raise ValueError(f"This change exceeds the {MAX_PATCH_CELLS:,}-value edit budget. Undo changes or export and reopen first.")
        history = sum(len(item["entries"]) for item in workspace._transactions[:workspace._cursor])
        if history + changed > MAX_HISTORY_CELLS or workspace._cursor >= MAX_HISTORY_TRANSACTIONS:
            raise ValueError("Undo history capacity reached. Export and reopen before previewing another change.")
    workspace._ensure_unchanged()
    workspace._check_revision(revision)
    identity = {"schema": "nwl-weight-preview-v1", "request": request,
                "shape": list(spec.shape), "dtype": spec.dtype, "values": identities}
    preview_id = hashlib.sha256(_canonical(identity)).hexdigest()
    result = {"schema": identity["schema"], "preview_id": preview_id,
              "session_id": session_id, "revision": revision, "tensor": name,
              "dtype": spec.dtype, "scope": scope, "operation": operation, "value": value,
              "bounds": bounds, "count": len(positions), "component_values": spec.count,
              "changed": changed, "rounding_count": rounding, "samples": samples,
              "request": request,
              "interpretation": "A numerical change to the selected values. It does not predict a semantic ability or an entire expert's strength."}
    return result, proposals


def preview_weight_change(workspace, payload, *, session_id):
    """Compute effective stored values without changing the overlay or history."""
    result, _ = _plan(workspace, payload, session_id)
    return result


def apply_weight_change(workspace, payload, *, session_id, before_commit=None):
    """Recompute a preview under the caller's mutation lock before one transaction."""
    supplied = payload.get("preview_id") if isinstance(payload, dict) else None
    if not isinstance(supplied, str) or len(supplied) != 64 or any(char not in "0123456789abcdef" for char in supplied):
        raise ValueError("Preview this change before applying it.")
    preview, proposals = _plan(workspace, payload, session_id)
    if not hmac.compare_digest(supplied, preview["preview_id"]):
        raise ValueError("The preview no longer matches this change. Preview it again before applying.")
    workspace._ensure_unchanged()
    workspace._check_revision(preview["revision"])
    if before_commit is not None:
        before_commit()
        workspace._ensure_unchanged()
        workspace._check_revision(preview["revision"])
    result = workspace._commit(
        f"{preview['operation'].capitalize()} {preview['tensor']} {preview['scope']} (reviewed preview)", proposals)
    return {**result, "session_id": session_id, "applied_preview_id": preview["preview_id"], "tensor": preview["tensor"],
            "scope": preview["scope"], "count": preview["count"]}

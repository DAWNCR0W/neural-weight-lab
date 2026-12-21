"""Short-lived prompt traces and reversible scalar experiments for Weight Studio."""

from contextlib import contextmanager
import json
from typing import Annotated
from uuid import uuid4

from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from pydantic import Field, FiniteFloat

from .app import Input, SessionId
from . import studio_inner, studio_readout, studio_replay
from .weight_preview import preview_weight_change


MAX_STUDIO_TRACES = 4
StudioIndex = Annotated[int, Field(ge=0, strict=True)]


class StudioContext(Input):
    session_id: SessionId
    revision: StudioIndex

    @property
    def context(self):
        return self.session_id, self.revision


class StudioTarget(Input):
    target_id: StudioIndex | None = None
    target: str = Field(default="", max_length=2048, strict=True)


class StudioTraceInput(StudioContext, StudioTarget):
    prompts: list[Annotated[str, Field(max_length=8192, strict=True)]] = Field(min_length=1, max_length=8)


class StudioTraceReference(StudioContext):
    trace_id: str = Field(pattern=r"^[a-f0-9]{32}$", strict=True)


class StudioSelectInput(StudioTraceReference, StudioTarget):
    pass


class StudioInnerInput(StudioTraceReference):
    target_id: StudioIndex
    layer: StudioIndex | None = None


class StudioInspectInput(StudioTraceReference):
    tensor: str = Field(min_length=1, max_length=2048, strict=True)
    indices: list[StudioIndex] = Field(max_length=32)


class StudioCheckInput(StudioInspectInput):
    value: FiniteFloat = Field(strict=True)
    target_id: StudioIndex
    tokens: int = Field(default=0, ge=0, le=16, strict=True)


class StudioSweepInput(StudioInspectInput):
    values: list[Annotated[FiniteFloat, Field(strict=True)]] = Field(
        min_length=1, max_length=studio_replay.MAX_SWEEP_VALUES
    )
    target_id: StudioIndex


class StudioCompareInput(StudioSweepInput):
    tokens: int = Field(default=0, ge=0, le=16, strict=True)


def _preview(runtime, data, value):
    request = {"session_id": data.session_id, "revision": data.revision,
               "tensor": data.tensor, "indices": data.indices, "scope": "cell",
               "operation": "set", "value": value}
    return preview_weight_change(runtime.workspace, request, session_id=data.session_id)


def _comparison(runtime, trace, data, tokens=0):
    # A full model run is shared only for the same stored bit pattern.
    # Preserve the first preview per effective value for the streamed UI.
    requested, distinct = [], {}
    for value in data.values:
        preview = _preview(runtime, data, value)
        key = preview["samples"][0]["after"].hex()
        requested.append((key, preview))
        distinct.setdefault(key, preview)
    values = [item["samples"][0]["after"] for item in distinct.values()]
    reports = studio_replay.verify_many(runtime, trace, data.tensor, data.indices, values, data.target_id, tokens)
    return requested, distinct, reports


def register_studio_routes(app, lab, manual_metadata_guard):
    @contextmanager
    def active_model(data):
        # Full replays temporarily change the executing parameter. All access
        # here uses the same exclusion as permanent edits and model switches.
        with lab.idle():
            lab.check_model_context(data.context)
            runtime = lab.require_runtime()

            def check_source():
                runtime.workspace._ensure_unchanged()
                manual_metadata_guard(runtime)

            check_source()
            yield runtime, check_source

    def current_trace(data):
        entry = lab.studio_traces.get(data.trace_id)
        if entry is None or entry[0] != data.context:
            raise HTTPException(409, "This prompt trace expired or belongs to older weights. Analyze the prompts again.")
        lab.studio_traces.move_to_end(data.trace_id)
        return entry[1]

    @app.post("/api/studio/trace")
    def trace_prompts(data: StudioTraceInput):
        with active_model(data) as (runtime, check_source):
            trace = studio_readout.capture(runtime, data.prompts)
            options = trace.options(data.target_id, data.target)
            layers = studio_inner.available_inner_layers(runtime)
            check_source()
            expired = [key for key, (context, _) in lab.studio_traces.items() if context != data.context]
            for key in expired:
                del lab.studio_traces[key]
            if len(lab.studio_traces) >= MAX_STUDIO_TRACES:
                lab.studio_traces.popitem(last=False)
            trace_id = uuid4().hex
            lab.studio_traces[trace_id] = (data.context, trace)
            return {"trace_id": trace_id, "session_id": data.session_id, "revision": data.revision,
                    "prompts": list(trace.prompts), "options": options, "layers": layers}

    @app.post("/api/studio/select")
    def select_token(data: StudioSelectInput):
        with active_model(data) as (_, check_source):
            options = current_trace(data).options(data.target_id, data.target)
            check_source()
            return {"options": options}

    @app.post("/api/studio/inner")
    def find_internal_weights(data: StudioInnerInput):
        with active_model(data) as (runtime, check_source):
            report = studio_inner.discover_inner(runtime, current_trace(data), data.target_id, layer=data.layer)
            check_source()
            return report

    @app.post("/api/studio/inspect")
    def inspect_weight(data: StudioInspectInput):
        with active_model(data) as (runtime, check_source):
            report = studio_replay.inspect_coordinate(runtime, current_trace(data), data.tensor, data.indices)
            check_source()
            return report

    @app.post("/api/studio/check")
    def check_replacement(data: StudioCheckInput):
        with active_model(data) as (runtime, check_source):
            trace = current_trace(data)
            preview = _preview(runtime, data, data.value)
            effective = preview["samples"][0]["after"]
            report = studio_replay.verify(runtime, trace, data.tensor, data.indices, effective, data.target_id,
                                          tokens=data.tokens)
            check_source()
            return {"preview": preview, "report": report}

    @app.post("/api/studio/compare")
    def compare_candidates(data: StudioCompareInput):
        """One preview per requested value, in order, for non-streaming clients."""
        with active_model(data) as (runtime, check_source):
            requests, distinct, reports = _comparison(runtime, current_trace(data), data, data.tokens)
            measured = dict(zip(distinct, reports, strict=True))
            check_source()
            return {"candidates": [{"preview": preview, "report": measured[key]} for key, preview in requests]}

    @app.post("/api/studio/sweep")
    def compare_replacements(data: StudioSweepInput):
        with active_model(data) as (runtime, check_source):
            trace = current_trace(data)
            _, distinct, reports = _comparison(runtime, trace, data)
            previews = list(distinct.values())
            first = next(reports)
            check_source()

        def line(item):
            return json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n"

        def results():
            # A stream can resume on another worker thread. Acquire and
            # release the model lock in the same step, before yielding bytes.
            for i, preview in enumerate(previews):
                try:
                    if i == 0:
                        report = first
                    else:
                        with active_model(data) as (_, check_source):
                            if current_trace(data) is not trace:
                                raise HTTPException(409, "The prompt trace expired. Analyze the prompts again.")
                            report = next(reports)
                            check_source()
                    yield line({"preview": preview, "report": report, "total": len(previews)})
                except (HTTPException, ValueError, RuntimeError, OSError) as exc:
                    yield line({"error": exc.detail if isinstance(exc, HTTPException) else str(exc)})
                    return

        return StreamingResponse(results(), media_type="application/x-ndjson")

"""Expose the running loopback workbench through the official MCP stdio SDK."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
import json
from threading import Lock
from typing import Annotated, Any
from urllib.parse import urlencode

from pydantic import Field, FiniteFloat

from . import __version__

_HISTORY_LIMIT = 32
_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_MODEL = ("name", "format", "tensors", "parameters", "bytes", "revision", "edits", "shards", "can_undo", "can_redo")
_RUNTIME = ("available", "backend", "model_type", "parameters", "capabilities", "revision",
            "compute_dtype", "execution_precision", "demo", "status", "score_name")
_READ = {"/api/models", "/api/state", "/api/session", "/api/tensors", "/api/tensor", "/api/patch"}
_POST = {"/api/predict", "/api/studio/trace", "/api/studio/select", "/api/studio/inner",
         "/api/studio/inspect", "/api/studio/check", "/api/studio/compare", "/api/weight-apply", "/api/undo"}
_ERRORS = {
    400: "The workbench rejected this input or the model context changed. Check the tool arguments and model summary.",
    403: "The workbench rejected the local request. Check that the running service is Neural Weight Lab.",
    404: "This checkpoint data or workbench operation is unavailable. Check the checkpoint and workbench version.",
    409: "The workbench is busy or the selected model, weights, or trace changed. Refresh the model summary and trace.",
    422: "The workbench could not run this analysis. Check the selected input, compatible checkpoint, and runtime limits.",
}

SessionId = Annotated[str, Field(strict=True, pattern=r"^[a-f0-9]{32}$")]
TraceId = Annotated[str, Field(strict=True, pattern=r"^[a-f0-9]{32}$")]
PreviewId = Annotated[str, Field(strict=True, pattern=r"^[a-f0-9]{64}$")]
Index = Annotated[int, Field(strict=True, ge=0, le=2**53 - 1)]
PageSize = Annotated[int, Field(strict=True, ge=1, le=64)]
WindowSize = Annotated[int, Field(strict=True, ge=1, le=32)]
TensorName = Annotated[str, Field(strict=True, min_length=1, max_length=2048)]
Indices = Annotated[list[Index], Field(max_length=32)]
Prompt = Annotated[str, Field(strict=True, max_length=8192)]
Prompts = Annotated[list[Prompt], Field(min_length=1, max_length=8)]
Target = Annotated[str, Field(strict=True, max_length=2048)]
ReplayTokens = Annotated[int, Field(strict=True, ge=0, le=16)]
PredictionTokens = Annotated[int, Field(strict=True, ge=1, le=32)]
CandidateValues = Annotated[list[Annotated[FiniteFloat, Field(strict=True)]], Field(min_length=1, max_length=8)]


def _select(data, fields):
    return {key: data[key] for key in fields if key in data}


def _context(session_id, revision):
    return {"session_id": session_id, "revision": revision}


def _page(entries, offset, limit):
    end = min(offset + limit, len(entries))
    return entries[offset:end], (end if end < len(entries) else None)


@dataclass(frozen=True)
class _Preview:
    identifier: str
    session_id: str
    revision: int
    tensor: str
    indices: tuple[int, ...]
    value: float

    def request(self):
        return {**_context(self.session_id, self.revision), "tensor": self.tensor, "indices": list(self.indices),
                "scope": "cell", "operation": "set", "value": self.value}


class Workbench:
    """A bounded HTTP client with no network destination beyond the NWL port."""

    def __init__(self, port: int, *, allow_edits: bool = False, timeout: int = 120):
        if type(port) is not int or not 1 <= port <= 65_535:
            raise ValueError("Use a loopback port from 1 to 65535.")
        if type(timeout) is not int or not 1 <= timeout <= 600:
            raise ValueError("Use a timeout from 1 to 600 seconds.")
        self.port = port
        self.timeout = timeout
        self.allow_edits = allow_edits
        self._lock = Lock()
        self._previews: OrderedDict[str, _Preview] = OrderedDict()
        self._own_revision: tuple[str, int] | None = None

    def _request(self, path, *, query=None, payload=None, token=None, mutation=False):
        allowed = _READ if payload is None else _POST
        if path not in allowed:
            raise RuntimeError("Unknown local workbench operation.")
        connection = HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        headers = {"Accept": "application/json"}
        body = None
        if payload is not None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            headers.update({"Content-Type": "application/json", "X-NWL-Token": token})
        try:
            suffix = f"?{urlencode(query)}" if query else ""
            connection.request("GET" if payload is None else "POST", path + suffix, body=body, headers=headers)
            with connection.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(_ERRORS.get(response.status, "The loopback service returned an unexpected status."))
                if not response.getheader("Content-Type", "").lower().startswith("application/json"):
                    raise RuntimeError("The loopback service did not return workbench JSON.")
                raw = response.read(_MAX_RESPONSE_BYTES + 1)
        except (TimeoutError, HTTPException, OSError) as exc:
            if mutation:
                raise RuntimeError("Connection lost during a change. Inspect the current patch before retrying.") from exc
            raise RuntimeError("Could not reach Neural Weight Lab on the configured loopback port.") from exc
        finally:
            connection.close()
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise RuntimeError("The workbench response exceeded the local MCP size limit.")
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            raise RuntimeError("The workbench returned malformed JSON.") from exc
        if not isinstance(data, dict):
            raise RuntimeError("The workbench returned an unexpected response.")
        return data

    def _get(self, path, query=None):
        return self._request(path, query=query)

    def _post(self, path, payload, *, mutation=False):
        token = self._get("/api/session").get("token")
        if not isinstance(token, str) or not token or len(token) > 128 or not token.isascii():
            raise RuntimeError("The loopback service did not provide a valid workbench session.")
        return self._request(path, payload=payload, token=token, mutation=mutation)

    def _check_context(self, expected):
        summary = self.summary()
        if summary["model"] is None or expected != _context(summary["session_id"], summary["model"]["revision"]):
            raise RuntimeError("The model session or revision changed. Read model_summary before retrying.")

    def read_at(self, path, context, query=None):
        # These read-only endpoints do not accept a revision. Verify both sides
        # of the request before returning data to the MCP caller.
        self._check_context(context)
        result = self._get(path, query)
        self._check_context(context)
        return result

    def summary(self):
        state = self._get("/api/state")
        if state.get("app") != "Neural Weight Lab":
            raise RuntimeError("The loopback service did not identify itself as Neural Weight Lab.")
        return {**_select(state, ("app", "version", "session_id", "exact_running")),
                "model": _select(state["model"], _MODEL) if state.get("model") else None,
                "runtime": _select(state["runtime"], _RUNTIME) if state.get("runtime") else None}

    def studio(self, operation, context, **inputs):
        return self._post(f"/api/studio/{operation}", {**context, **inputs})

    def check(self, context, *, trace_id, tensor, indices, value, target_id, tokens):
        result = self.studio("check", context, trace_id=trace_id, tensor=tensor, indices=indices,
                             value=value, target_id=target_id, tokens=tokens)
        self._remember([self._verified(result, context, tensor, indices, value, target_id)])
        return _select(result, ("preview", "report"))

    def compare(self, context, *, trace_id, tensor, indices, values, target_id, tokens):
        result = self.studio("compare", context, trace_id=trace_id, tensor=tensor, indices=indices,
                             values=values, target_id=target_id, tokens=tokens)
        rows = result.get("candidates")
        if not isinstance(rows, list) or len(rows) != len(values):
            raise RuntimeError("The workbench returned an incomplete comparison.")
        # A partial or reordered response cannot register any editable draft.
        drafts = [self._verified(row, context, tensor, indices, value, target_id)
                  for row, value in zip(rows, values, strict=True)]
        if len({draft.identifier for draft in drafts}) != len(drafts):
            raise RuntimeError("The workbench returned duplicate comparison previews.")
        self._remember(drafts)
        return {"tensor": tensor, "indices": indices, **context,
                "candidates": [_select(row, ("preview", "report")) for row in rows]}

    @staticmethod
    def _verified(result, context, tensor, indices, value, target_id):
        if not isinstance(result, dict):
            raise RuntimeError("The workbench returned an invalid result.")
        report, response = result.get("report"), result.get("preview")
        if (not isinstance(report, dict) or not isinstance(response, dict)
                or report.get("method") != "full_model_replay" or not report.get("contexts")
                or report.get("target_id") != target_id or report.get("tensor") != tensor
                or report.get("indices") != indices or not isinstance(response.get("preview_id"), str)):
            raise RuntimeError("The workbench did not return a verified full-model replay.")
        draft = _Preview(response["preview_id"], context["session_id"], context["revision"],
                         tensor, tuple(indices), value)
        samples = response.get("samples")
        if (response.get("request") != draft.request() or not isinstance(samples, list) or len(samples) != 1
                or not isinstance(samples[0], dict) or samples[0].get("indices") != indices
                or samples[0].get("before") != report.get("current") or samples[0].get("after") != report.get("value")):
            raise RuntimeError("The checked preview did not match this exact scalar replacement.")
        return draft

    def _remember(self, drafts):
        if self.allow_edits:
            with self._lock:
                for draft in drafts:
                    self._previews[draft.identifier] = draft
                    self._previews.move_to_end(draft.identifier)
                while len(self._previews) > _HISTORY_LIMIT:
                    self._previews.popitem(last=False)

    def commit(self, preview_id, session_id, revision):
        if not self.allow_edits:
            raise RuntimeError("Workspace edits are disabled.")
        with self._lock:
            draft = self._previews.get(preview_id)
            if draft is None or (draft.session_id, draft.revision) != (session_id, revision):
                raise RuntimeError("Check this exact replacement using Studio on the current revision first.")
            result = self._post("/api/weight-apply", {**draft.request(), "preview_id": preview_id}, mutation=True)
            self._previews.pop(preview_id, None)
            # Only its own latest successful mutation can be undone through MCP.
            if (result.get("changes") == 1 and result.get("revision") == revision + 1
                    and result.get("session_id") == session_id and result.get("applied_preview_id") == preview_id):
                self._own_revision = session_id, result["revision"]
            return _select(result, ("session_id", "revision", "changes", "edits", "applied_preview_id",
                                    "tensor", "scope", "count", "state_refresh_required"))

    def undo(self, session_id, revision):
        if not self.allow_edits:
            raise RuntimeError("Workspace edits are disabled.")
        with self._lock:
            if self._own_revision != (session_id, revision):
                raise RuntimeError("Undo requires the most recent edit committed by this MCP process.")
            result = self._post("/api/undo", _context(session_id, revision), mutation=True)
            self._own_revision = None
            model = result.get("model") or {}
            return {**_select(result, ("session_id", "revision", "changes", "edits", "state_refresh_required")),
                    "model": _select(model, _MODEL)}


def create_server(port: int = 8765, *, allow_edits: bool = False, timeout: int = 120):
    """Create an MCP server whose tools share the browser's current workspace."""
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    workbench = Workbench(port, allow_edits=allow_edits, timeout=timeout)
    server = FastMCP(
        "Neural Weight Lab",
        instructions=("Inspect the active local workbench and compare one stored weight's effects on explicit inputs. "
                      "Call model_summary before revision-bound operations. Studio measures fixed next-token targets. "
                      "Request user authorization before committing a reviewed preview or undoing a change."),
        log_level="WARNING",
    )
    read = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    record = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)
    edit = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False)

    @server.tool(annotations=read)
    def list_models(offset: Index = 0, limit: PageSize = 32) -> dict[str, Any]:
        """List the workbench's registered SafeTensors models by relative path."""
        models = workbench._get("/api/models")["models"]
        entries, next_offset = _page(models, offset, limit)
        return {"models": [_select(row, ("path", "name", "format")) for row in entries],
                "total": len(models), "next_offset": next_offset}

    @server.tool(annotations=read)
    def model_summary() -> dict[str, Any]:
        """Read the active model, execution availability, session ID, and model revision."""
        return workbench.summary()

    @server.tool(annotations=read)
    def list_tensors(session_id: SessionId, revision: Index, query: Target = "", offset: Index = 0,
                     limit: PageSize = 32) -> dict[str, Any]:
        """List paginated tensor metadata by optional name substring."""
        result = workbench.read_at("/api/tensors", _context(session_id, revision), {"query": query})
        entries, next_offset = _page(result["tensors"], offset, limit)
        return {**_context(session_id, revision), "tensors": entries, "total": len(result["tensors"]),
                "next_offset": next_offset}

    @server.tool(annotations=read)
    def tensor_window(session_id: SessionId, revision: Index, tensor: TensorName, row: Index = 0, col: Index = 0,
                      rows: WindowSize = 8, cols: WindowSize = 8) -> dict[str, Any]:
        """Read a bounded window of current and original weights with local statistics."""
        result = workbench.read_at("/api/tensor", _context(session_id, revision),
                                   {"name": tensor, "row": row, "col": col, "rows": rows, "cols": cols})
        return {"session_id": session_id, **result}

    @server.tool(annotations=record)
    def predict(session_id: SessionId, revision: Index, prompt: Prompt,
                max_new_tokens: PredictionTokens = 8) -> dict[str, Any]:
        """Run greedy generation on the selected revision and save the workbench experiment."""
        result = workbench._post("/api/predict", {**_context(session_id, revision), "prompt": prompt,
                                                  "max_new_tokens": max_new_tokens})
        if result.get("revision") != revision:
            raise RuntimeError("The prediction belongs to a different workbench revision.")
        # The input prompt is already known by the caller.
        return {"session_id": session_id, **_select(result, (
            "completion", "token_scores", "backend", "revision", "decoding", "generated_tokens", "experiment_id"))}

    @server.tool(annotations=read)
    def studio_trace(session_id: SessionId, revision: Index, prompts: Prompts, target_id: Index | None = None,
                     target: Target = "") -> dict[str, Any]:
        """Capture prompt distributions and list the candidate next tokens and layer indices."""
        return workbench.studio("trace", _context(session_id, revision), prompts=prompts, target_id=target_id,
                                target=target)

    @server.tool(annotations=read)
    def studio_select(session_id: SessionId, revision: Index, trace_id: TraceId, target_id: Index | None = None,
                      target: Target = "") -> dict[str, Any]:
        """Select a next-token ID or resolve the first token of target text in an existing trace."""
        return workbench.studio("select", _context(session_id, revision), trace_id=trace_id, target_id=target_id,
                                target=target)

    @server.tool(annotations=read)
    def studio_inner(session_id: SessionId, revision: Index, trace_id: TraceId, target_id: Index,
                     layer: Index | None = None) -> dict[str, Any]:
        """Find bounded candidates for a selected token and verify the tested internal weights."""
        return workbench.studio("inner", _context(session_id, revision), trace_id=trace_id, target_id=target_id,
                                layer=layer)

    @server.tool(annotations=read)
    def studio_inspect(session_id: SessionId, revision: Index, trace_id: TraceId, tensor: TensorName,
                       indices: Indices) -> dict[str, Any]:
        """Read the current and original values and available mechanism for one weight."""
        return workbench.studio("inspect", _context(session_id, revision), trace_id=trace_id, tensor=tensor,
                                indices=indices)

    @server.tool(annotations=read)
    def studio_check(session_id: SessionId, revision: Index, trace_id: TraceId, tensor: TensorName,
                     indices: Indices, value: FiniteFloat, target_id: Index,
                     tokens: ReplayTokens = 0) -> dict[str, Any]:
        """Replay one temporary replacement and return its immutable preview and measured effect."""
        return workbench.check(_context(session_id, revision), trace_id=trace_id, tensor=tensor, indices=indices,
                               value=value, target_id=target_id, tokens=tokens)

    @server.tool(annotations=read)
    def studio_compare(session_id: SessionId, revision: Index, trace_id: TraceId, tensor: TensorName,
                       indices: Indices, values: CandidateValues, target_id: Index,
                       tokens: ReplayTokens = 0) -> dict[str, Any]:
        """Compare up to eight replacements against one fresh baseline, with a preview for each."""
        if len(set(values)) != len(values):
            raise ValueError("Use distinct candidate values.")
        return workbench.compare(_context(session_id, revision), trace_id=trace_id, tensor=tensor, indices=indices,
                                 values=values, target_id=target_id, tokens=tokens)

    @server.tool(annotations=read)
    def inspect_patch(session_id: SessionId, revision: Index, offset: Index = 0,
                      limit: PageSize = 32) -> dict[str, Any]:
        """Inspect a page of sparse changes in memory and the base checkpoint fingerprint."""
        result = workbench._get("/api/patch", _context(session_id, revision))
        entries, next_offset = _page(result["edits"], offset, limit)
        return {**_context(session_id, revision), "schema": result["schema"],
                "base_sha256": result["base"]["sha256"], "edits": entries, "total": len(result["edits"]),
                "next_offset": next_offset}

    if allow_edits:
        @server.tool(annotations=edit)
        def commit_weight(preview_id: PreviewId, session_id: SessionId, revision: Index) -> dict[str, Any]:
            """With user authorization, apply an immutable replacement checked by this MCP process."""
            return workbench.commit(preview_id, session_id, revision)

        @server.tool(annotations=edit)
        def undo_weight(session_id: SessionId, revision: Index) -> dict[str, Any]:
            """With user authorization, revert this MCP process's latest edit at the current revision."""
            return workbench.undo(session_id, revision)

    return server


def main():
    parser = argparse.ArgumentParser(prog="nwl-mcp", description="Inspect a running local workbench using MCP over stdio.")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--port", type=int, default=8765, help="Existing workbench port on 127.0.0.1")
    parser.add_argument("--timeout", type=int, default=120, help="Local HTTP request timeout in seconds")
    parser.add_argument("--allow-edits", action="store_true", help="Expose reviewed scalar commit and undo tools")
    args = parser.parse_args()
    try:
        server = create_server(args.port, allow_edits=args.allow_edits, timeout=args.timeout)
    except ImportError:
        parser.error("Install the MCP extra with pip install 'neural-weight-lab[mcp]'.")
    except ValueError as exc:
        parser.error(str(exc))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()

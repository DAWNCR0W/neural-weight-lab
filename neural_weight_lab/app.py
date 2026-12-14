"""Local HTTP application. Edits and experiments share one serialized model state.

Original checkpoints are immutable. Persistent experiment evidence and patches
live in the selected workspace, outside the source repository by default.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import threading
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from . import __version__
from .expert_catalog import inspect_expert_catalog
from .jobs import ResearchJobs
from .runtime import ResearchRuntime, create_demo
from .tensors import TensorWorkspace
from .weight_preview import apply_weight_change, preview_weight_change

MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_EXPERIMENTS = 1000
MAX_EXPERIMENT_BYTES = 16 * 1024 * 1024
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")


class BodyLimitMiddleware:
    """Bound accumulated bytes before FastAPI/Pydantic parses JSON, including chunked requests."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH"}:
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        try:
            declared_size = int(headers.get(b"content-length", b"0"))
        except ValueError:
            return await JSONResponse({"detail": "Invalid Content-Length."}, status_code=400)(scope, receive, send)
        if declared_size > MAX_BODY_BYTES:
            return await JSONResponse({"detail": "Request body is too large."}, status_code=413)(scope, receive, send)
        chunks, total = [], 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body = message.get("body", b"")
            total += len(body)
            if total > MAX_BODY_BYTES:
                return await JSONResponse({"detail": "Request body is too large."}, status_code=413)(scope, receive, send)
            chunks.append(body)
            if not message.get("more_body", False):
                break
        buffered = b"".join(chunks)
        delivered = False

        async def bounded_receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": buffered, "more_body": False}
            return await receive()

        await self.app(scope, bounded_receive, send)


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


SessionId = Annotated[str, Field(min_length=1, max_length=128, strict=True)]
ModelContext = tuple[str | None, int | None]


class ModelContextInput(Input):
    session_id: SessionId | None = None
    revision: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def complete_context(self):
        fields = self.model_fields_set & {"session_id", "revision"}
        if fields and (len(fields) != 2 or (self.session_id is None) != (self.revision is None)):
            raise ValueError("Supply both session_id and revision, or set both to null to expect no open checkpoint.")
        return self

    def model_context(self) -> ModelContext | None:
        if "session_id" in self.model_fields_set:
            return self.session_id, self.revision
        return None


class OpenInput(Input):
    path: str = Field(min_length=1, max_length=4096)


class SwitchInput(OpenInput, ModelContextInput):
    pass


class RevisionInput(Input):
    session_id: SessionId | None = None
    revision: int = Field(ge=0)

    def model_context(self) -> ModelContext | None:
        if "session_id" in self.model_fields_set:
            return self.session_id, self.revision
        return None


class EditInput(RevisionInput):
    tensor: str = Field(min_length=1, max_length=2048)
    indices: list[Annotated[int, Field(ge=0, strict=True)]] = Field(max_length=32)
    value: FiniteFloat


class Window(Input):
    tensor: str = Field(min_length=1, max_length=2048)
    row: int = Field(default=0, ge=0)
    col: int = Field(default=0, ge=0)
    rows: int = Field(default=1, ge=1, le=256)
    cols: int = Field(default=1, ge=1, le=256)


class TransformInput(Window, RevisionInput):
    operation: Literal["scale", "add", "zero"]
    value: FiniteFloat = 0

    @model_validator(mode="before")
    @classmethod
    def explicit_operand(cls, data):
        if (isinstance(data, dict) and isinstance(data.get("operation"), str)
                and data["operation"] in {"scale", "add"} and "value" not in data):
            raise ValueError("Scale and add require an explicit numeric value.")
        return data


class WeightPreviewInput(Input):
    session_id: str = Field(min_length=1, max_length=128, strict=True)
    revision: int = Field(ge=0, strict=True)
    tensor: str = Field(min_length=1, max_length=2048, strict=True)
    scope: Literal["cell", "window"]
    operation: Literal["set", "scale", "add", "zero"]
    value: FiniteFloat = Field(default=0.0, strict=True)
    indices: list[Annotated[int, Field(ge=0, strict=True)]] | None = Field(default=None, max_length=32)
    row: int = Field(default=0, ge=0, strict=True)
    col: int = Field(default=0, ge=0, strict=True)
    rows: int = Field(default=16, ge=1, le=256, strict=True)
    cols: int = Field(default=16, ge=1, le=256, strict=True)

    @model_validator(mode="before")
    @classmethod
    def explicit_operand(cls, data):
        if (isinstance(data, dict) and isinstance(data.get("operation"), str)
                and data["operation"] in {"set", "scale", "add"} and "value" not in data):
            raise ValueError("Set, scale and add require an explicit numeric value.")
        return data


class WeightApplyInput(WeightPreviewInput):
    preview_id: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$", strict=True)


class HistoryInput(Input):
    session_id: str | None = Field(default=None, min_length=1, max_length=128, strict=True)
    revision: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def complete_context(self):
        if self.model_fields_set and (self.session_id is None or self.revision is None):
            raise ValueError("History actions require both session_id and revision when either is supplied.")
        return self


class PatchInput(ModelContextInput):
    patch: dict[str, Any]


class ExportInput(ModelContextInput):
    name: str = Field(min_length=1, max_length=96)


class PredictInput(ModelContextInput):
    prompt: str = Field(max_length=8192)
    max_new_tokens: int = Field(default=32, ge=1, le=128)


class Example(Input):
    prompt: str = Field(max_length=8192)
    target: str = Field(min_length=1, max_length=2048)
    group: str = Field(default="default", min_length=1, max_length=80)


class EvaluateInput(Input):
    examples: list[Example] = Field(min_length=1, max_length=64)


class SensitivityInput(Input):
    prompt: str = Field(max_length=8192)
    target: str = Field(min_length=1, max_length=2048)
    tensor: str = Field(min_length=1, max_length=2048)
    indices: list[Annotated[int, Field(ge=0, strict=True)]] = Field(max_length=32)
    delta: FiniteFloat


class RankInput(EvaluateInput):
    tensor: str = Field(min_length=1, max_length=2048)
    top_k: int = Field(default=12, ge=1, le=100)


class AblateInput(Window):
    examples: list[Example] = Field(min_length=1, max_length=64)


class DecomposeInput(Input):
    tensor: str = Field(min_length=1, max_length=2048)
    rank: int = Field(default=6, ge=1, le=64)


class OptimizeInput(Input):
    target_examples: list[Example] = Field(min_length=1, max_length=32)
    preserve_examples: list[Example] = Field(min_length=1, max_length=32)
    tensor: str = Field(min_length=1, max_length=2048)
    step_size: FiniteFloat = Field(default=0.01, gt=0, le=1)
    max_parameters: int = Field(default=4096, ge=1, le=4096)


class ActivationInput(Input):
    prompt: str = Field(max_length=8192)
    module: str | None = Field(default=None, max_length=2048)


class ApplyProposalInput(Input):
    experiment_id: str = Field(pattern=r"^[a-f0-9]{32}$")


def _inside(root: Path, value: str) -> Path:
    if Path(value).is_absolute():
        raise ValueError("Use a path relative to the configured models directory.")
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Path is outside the configured directory.")
    return path


def _atomic_json(path: Path, value: Any, *, serialized: str | None = None) -> None:
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            if serialized is None:
                json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            else:
                stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class Lab:
    def __init__(self, models_dir: Path, work_dir: Path):
        self.models_dir = models_dir.expanduser().resolve()
        self.work_dir = work_dir.expanduser().resolve()
        self.exports_dir = self.work_dir / "exports"
        self.journal_dir = self.work_dir / "experiments"
        self._journal_summaries: dict[Path, tuple[tuple[int, ...], dict]] = {}
        self.snapshots_dir = self.work_dir / "snapshots"
        self.sae_dir = self.work_dir / "sae"
        if any(path.is_symlink() for path in (self.exports_dir, self.journal_dir, self.snapshots_dir, self.sae_dir)):
            raise ValueError("Internal workspace directories must not be symbolic links.")
        for path in (self.models_dir, self.exports_dir, self.journal_dir, self.snapshots_dir, self.sae_dir):
            path.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.jobs = ResearchJobs()
        # Immutable pre-intervention metadata lets a reloaded browser reconnect
        # without inspecting the temporary model state while an exact job runs.
        self.exact_snapshot = None
        self.studio_traces = OrderedDict()
        self.token = secrets.token_urlsafe(32)
        self.workspace: TensorWorkspace | None = None
        self.runtime: ResearchRuntime | None = None
        self.session_id: str | None = None
        self.current_path: str | None = None

    @contextmanager
    def idle(self):
        """Never queue a hidden mutation behind a long-running experiment."""
        if not self.lock.acquire(blocking=False):
            raise HTTPException(409, "An experiment is running. Cancel it or wait before changing the model.")
        try:
            if self.jobs.busy:
                raise HTTPException(409, "Research jobs are queued or running. Wait for them before changing the model.")
            yield
        finally:
            self.lock.release()

    @contextmanager
    def readable(self):
        if not self.lock.acquire(blocking=False):
            raise HTTPException(409, "An experiment is using the model. Job status and cancellation remain available.")
        try:
            yield
        finally:
            self.lock.release()

    def state(self) -> dict:
        return {
            "app": "Neural Weight Lab", "version": __version__, "models_dir": str(self.models_dir),
            "model": self.workspace.summary() if self.workspace else None,
            "runtime": self.runtime.info() if self.runtime else None,
            "session_id": self.session_id, "token": self.token,
            "capabilities": [
                {"id": "weights", "status": "implemented", "label": "SafeTensors read / edit / export"},
                {"id": "atlas", "status": "estimated", "label": "Search estimated and independently calculated effects by example and layer"},
                {"id": "exact", "status": "measured", "label": "Single-weight finite interventions and measured behavior search"},
                {"id": "influence", "status": "measured", "label": "Screen projections and test weight effects on supplied examples"},
                {"id": "sensitivity", "status": "measured", "label": "Gradient vs actual intervention"},
                {"id": "holdout", "status": "measured", "label": "Paired held-out task evaluation"},
                {"id": "activation_patching", "status": "measured", "label": "Prompt-aligned causal interventions"},
                {"id": "sae", "status": "experimental", "label": "Bounded ReLU SAE with held-out reconstruction and behavior checks"},
                {"id": "semantics", "status": "not_implemented", "label": "Universal parameter semantics"},
                {"id": "guarantees", "status": "not_claimed", "label": "Global capability preservation"},
            ],
        }

    def require_workspace(self) -> TensorWorkspace:
        if self.workspace is None:
            raise HTTPException(409, "Open a checkpoint first.")
        return self.workspace

    def check_model_context(self, expected: ModelContext | None) -> None:
        """Reject a stale view while the caller holds the workspace lock."""
        current = (self.session_id, self.workspace.revision if self.workspace else None)
        if expected is not None and expected != current:
            raise HTTPException(409, "The model session or revision changed. Refresh the workspace before retrying.")

    def require_runtime(self) -> ResearchRuntime:
        self.require_workspace()
        assert self.runtime is not None
        return self.runtime

    def open(self, relative: str) -> dict:
        path = _inside(self.models_dir, relative)
        if not path.exists():
            raise FileNotFoundError("Checkpoint does not exist in the models directory.")
        candidate = TensorWorkspace(path)
        try:
            runtime = ResearchRuntime(candidate)
        except Exception:
            candidate.close()
            raise
        old = self.workspace
        self.studio_traces.clear()
        self.workspace, self.runtime = candidate, runtime
        self.current_path, self.session_id = relative, uuid.uuid4().hex
        if old:
            old.close()
        return self.state()

    def demo(self) -> dict:
        path = create_demo(self.models_dir / "tiny-demo")
        return self.open(str(Path(path).resolve().relative_to(self.models_dir)))

    def check_model(self, relative: str) -> dict:
        """Inspect a candidate's metadata without replacing the active session."""
        path = _inside(self.models_dir, relative)
        if not path.exists():
            raise FileNotFoundError("Checkpoint does not exist in the models directory.")
        with TensorWorkspace(path) as candidate:
            report = ResearchRuntime(candidate).compatibility()
            return {"path": relative, "model": candidate.summary(), "compatibility": report}

    def record(self, kind: str, inputs: dict, result: Any) -> dict:
        ws = self.require_workspace()
        patch = ws.patch()
        # Time of serialization is not part of model identity. This deduplicates
        # identical states while preserving the complete verified edit overlay.
        patch.pop("created_at", None)
        payload = json.dumps(patch, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        snapshot_id = hashlib.sha256(payload).hexdigest()
        snapshot_path = self.snapshots_dir / f"{snapshot_id}.json"
        provenance = self.require_runtime().provenance()
        if kind in {"atlas", "atlas_roles", "atlas_dose", "atlas_exact", "atlas_exact_search"} and isinstance(result, dict) and result.get("execution"):
            # A job can select a different policy without changing the session.
            # Catalog searches use only saved scores and never load the model.
            execution = result["execution"]
            provenance.update({key: execution[key] for key in (
                "backend", "compute_dtype", "execution_precision", "device")})
            provenance["precision_policy"] = (
                f"Atlas {execution['execution_precision']} ({execution['compute_dtype']}). "
                "Dose points use the execution dtype. Stored-score precision is recorded separately."
            )
            if kind.startswith("atlas_exact"):
                provenance["precision_policy"] = (
                    f"Finite zeroing using {execution['execution_precision']} ({execution['compute_dtype']}). "
                    "Float64 scores, with the calculation path recorded per observation."
                )
            if kind in {"atlas_roles", "atlas_exact_search"}:
                provenance["forward_policy"] = "Read stored Atlas scores. No new model forward."
        record = {
            "id": uuid.uuid4().hex,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "kind": kind,
            "session_id": self.session_id,
            "checkpoint": self.current_path,
            "model_revision": ws.summary()["revision"],
            "weight_snapshot_sha256": snapshot_id,
            "base_fingerprint": patch["base"],
            "inputs": inputs,
            "result": result,
            "app_version": __version__,
            "runtime_provenance": provenance,
            "evidence_scope": "Supplied examples on this checkpoint revision; no universal guarantees.",
        }
        # Token manifests contain many small integers. Indented serialization
        # can exceed the reader's budget even when the complete report fits its
        # own limit. Check the exact compact record, including inputs/metadata,
        # before publishing either file; keep snapshot identity/format intact.
        serialized = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(serialized.encode("utf-8")) > MAX_EXPERIMENT_BYTES:
            raise ValueError("Complete experiment journal record exceeds the 16 MiB storage and retrieval budget")
        if not snapshot_path.exists():
            _atomic_json(snapshot_path, patch)
        _atomic_json(self.journal_dir / f"{record['created_at'].replace(':', '-')}_{record['id']}.json", record,
                     serialized=serialized)
        return record

    def experiments(self) -> list:
        records = []
        for path in sorted(self.journal_dir.glob("*.json"), reverse=True)[:MAX_EXPERIMENTS]:
            try:
                if path.is_symlink() or path.stat().st_size > MAX_EXPERIMENT_BYTES:
                    continue
                records.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return records

    def experiment_summaries(self) -> list[dict]:
        """Read each changed journal file once and keep only list metadata."""
        previous = self._journal_summaries
        summaries = {}
        for path in sorted(self.journal_dir.glob("*.json"), reverse=True)[:MAX_EXPERIMENTS]:
            try:
                if path.is_symlink():
                    continue
                stat = path.stat()
                if stat.st_size > MAX_EXPERIMENT_BYTES:
                    continue
                stamp = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino)
                cached = previous.get(path)
                if cached is not None and cached[0] == stamp:
                    summaries[path] = cached
                    continue
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, RecursionError):
                continue
            if not isinstance(record, dict):
                continue
            record_id = record.get("id")
            if not isinstance(record_id, str) or not re.fullmatch(r"[a-f0-9]{32}", record_id):
                continue
            if not path.name.endswith(f"_{record_id}.json"):
                continue
            summary = {key: record[key][:4096] for key in (
                "id", "kind", "created_at", "session_id", "checkpoint", "app_version", "weight_snapshot_sha256"
            ) if isinstance(record.get(key), str)}
            revision = record.get("model_revision")
            if type(revision) is int and 0 <= revision <= 2**53 - 1:
                summary["model_revision"] = revision
            result = record.get("result")
            if isinstance(result, dict):
                summary["result"] = {key: result[key] for key in ("mean_score", "actual_change", "absolute_error")
                                     if type(result.get(key)) in (int, float) and abs(result[key]) <= 1e300}
            summaries[path] = (stamp, summary)
        self._journal_summaries = summaries
        return [item[1] for item in summaries.values()]

    def experiment_file(self, record_id: str) -> Path:
        if re.fullmatch(r"[a-f0-9]{32}", record_id):
            for path in self.journal_dir.glob(f"*_{record_id}.json"):
                try:
                    if not path.is_symlink() and path.is_file() and path.stat().st_size <= MAX_EXPERIMENT_BYTES:
                        return path
                except OSError:
                    continue
        raise FileNotFoundError("Experiment record was not found.")


def create_app(
    models_dir: str | Path = "models",
    work_dir: str | Path = ".nwl",
    *, preload_demo: bool = False, open_model: str | None = None,
    allowed_hosts: list[str] | None = None,
) -> FastAPI:
    if preload_demo and open_model is not None:
        raise ValueError("Choose either a checkpoint or the demo.")
    lab = Lab(Path(models_dir), Path(work_dir))

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            with lab.lock:
                if preload_demo:
                    lab.demo()
                elif open_model is not None:
                    lab.open(open_model)
            yield
        finally:
            lab.import_jobs.close()
            _app.state.hub_downloads.close()
            lab.jobs.close()
            with lab.lock:
                if lab.workspace:
                    lab.workspace.close()

    app = FastAPI(title="Neural Weight Lab", version=__version__, lifespan=lifespan)
    app.state.lab = lab

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if request.url.path.startswith("/api/"):
            if request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "Cross-site API requests are disabled."}, status_code=403)
            origin = request.headers.get("origin")
            if origin:
                parsed = urlsplit(origin)
                if parsed.scheme not in ("http", "https") or parsed.netloc != request.headers.get("host"):
                    return JSONResponse({"detail": "Use the local workbench origin."}, status_code=403)
            if request.method in ("POST", "PUT", "DELETE", "PATCH"):
                if not secrets.compare_digest(request.headers.get("x-nwl-token", ""), lab.token):
                    return JSONResponse({"detail": "Invalid session token. Reload the workbench."}, status_code=403)
                if "application/json" not in request.headers.get("content-type", ""):
                    return JSONResponse({"detail": "JSON requests are required."}, status_code=415)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    app.add_middleware(BodyLimitMiddleware)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts or ["localhost", "127.0.0.1"])

    @app.exception_handler(ValueError)
    async def invalid(_request: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(FileNotFoundError)
    async def missing(_request: Request, exc: FileNotFoundError):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(FileExistsError)
    async def collision(_request: Request, exc: FileExistsError):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(RuntimeError)
    async def runtime_error(_request: Request, exc: RuntimeError):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(NotImplementedError)
    async def unsupported(_request: Request, exc: NotImplementedError):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(MemoryError)
    async def capacity(_request: Request, _exc: MemoryError):
        return JSONResponse({"detail": "Insufficient memory. Select a smaller checkpoint or tensor."}, status_code=422)

    @app.get("/api/session")
    async def session():
        # Cancellation must remain usable after a page reload while the model
        # lock is held. This metadata does not inspect or synchronize weights.
        return {"token": lab.token, "session_id": lab.session_id, "version": __version__}

    @app.get("/api/state")
    def state():
        snapshot = lab.exact_snapshot
        if snapshot is not None:
            return {**snapshot["state"], "exact_running": True}
        with lab.readable():
            return lab.state()

    @app.get("/api/models")
    def models():
        result = []
        visited = 0
        # Bounded discovery. Users can open a deeper relative path explicitly.
        for directory, dirs, files in os.walk(lab.models_dir, followlinks=False):
            base = Path(directory)
            depth = len(base.relative_to(lab.models_dir).parts)
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not (base / d).is_symlink())
            if depth >= 4:
                dirs.clear()
            visited += 1
            if visited > 2048 or len(result) >= 200:
                break
            st_files = sorted(f for f in files if f.endswith(".safetensors") and not (base / f).is_symlink())
            indexes = sorted(f for f in files if f.endswith(".safetensors.index.json"))
            if indexes or (len(st_files) == 1 and any((base / name).is_file()
                    for name in ("config.json", "nwl_model.json"))):
                relative = base.relative_to(lab.models_dir).as_posix()
                result.append({"path": relative, "name": base.name, "format": "SafeTensors checkpoint"})
                dirs.clear()
            else:
                result.extend({"path": (base / f).relative_to(lab.models_dir).as_posix(), "name": f,
                               "format": "SafeTensors"} for f in st_files[:200-len(result)])
            ggufs = sorted(f for f in files if f.lower().endswith(".gguf") and not (base / f).is_symlink())
            result.extend({"path": (base / f).relative_to(lab.models_dir).as_posix(), "name": f,
                           "format": "GGUF", "kind": "gguf"} for f in ggufs[:200-len(result)])
        return {"models": result, "models_dir": str(lab.models_dir)}

    @app.post("/api/models/check")
    def check_model(data: OpenInput):
        return lab.check_model(data.path)

    @app.get("/api/compatibility")
    def compatibility():
        with lab.readable():
            return lab.require_runtime().compatibility()

    @app.post("/api/open")
    def open_checkpoint(data: SwitchInput):
        with lab.idle():
            lab.check_model_context(data.model_context())
            return lab.open(data.path)

    @app.post("/api/demo")
    def demo(data: ModelContextInput | None = None):
        with lab.idle():
            lab.check_model_context(data.model_context() if data else None)
            return lab.demo()

    @app.get("/api/tensors")
    def tensors(query: str = Query(default="", max_length=2048)):
        with lab.readable():
            return {"tensors": lab.require_workspace().list_tensors(query)}

    @app.get("/api/experts")
    def experts(layer: str | None = Query(default=None, max_length=4, pattern=r"^(0|[1-9][0-9]{0,3})$")):
        selected_layer = None if layer is None else int(layer)
        if selected_layer is not None and selected_layer >= 4096:
            raise HTTPException(422, "Expert layer must be an integer from 0 through 4095.")
        with lab.readable():
            return {**inspect_expert_catalog(lab.require_runtime(), selected_layer), "session_id": lab.session_id}

    @app.get("/api/tensor")
    def tensor(name: str, row: int = Query(0, ge=0), col: int = Query(0, ge=0),
               rows: int = Query(16, ge=1, le=256), cols: int = Query(16, ge=1, le=256)):
        with lab.readable():
            return lab.require_workspace().view(name, row, col, rows, cols)

    def mutation_result(result):
        # A summary read can fail after a successful mutation if source files change.
        # Keep the committed revision visible instead of reporting a rejected edit.
        payload = {**(result if isinstance(result, dict) else {"result": result}), "session_id": lab.session_id}
        try:
            payload["model"] = lab.require_workspace().summary()
        except (OSError, ValueError, RuntimeError) as exc:
            logging.getLogger(__name__).warning("Model summary failed after a successful mutation: %s", exc)
            payload.update(model=None, state_refresh_required=True, model_state_error=str(exc)[:1024],
                           warning="The change succeeded, but model state could not be refreshed. Reopen the checkpoint before another change.")
        return payload

    def manual_metadata_guard(runtime):
        # Numeric inspection remains available with unsupported inference assets.
        # A changed architecture or tokenizer still invalidates the displayed context.
        signature = runtime._metadata_signature()
        initial_errors = (runtime._initial_tokenizer_assets_error, runtime._initial_chat_template_assets_error)
        current_errors = (runtime._tokenizer_assets_error, runtime._chat_template_assets_error)
        if signature != runtime._metadata or current_errors != initial_errors:
            raise ValueError("Model metadata changed after opening. Reopen the checkpoint before previewing or applying a weight change.")

    @app.post("/api/weight-preview")
    def weight_preview(data: WeightPreviewInput):
        with lab.readable():
            runtime = lab.require_runtime()
            manual_metadata_guard(runtime)
            if data.scope == "window" and data.indices is not None:
                raise ValueError("A window preview cannot also specify individual indices.")
            result = preview_weight_change(runtime.workspace, data.model_dump(), session_id=lab.session_id)
            manual_metadata_guard(runtime)
            return result

    @app.post("/api/weight-apply")
    def weight_apply(data: WeightApplyInput):
        with lab.idle():
            runtime = lab.require_runtime()
            manual_metadata_guard(runtime)
            if data.scope == "window" and data.indices is not None:
                raise ValueError("A window change cannot also specify individual indices.")
            return mutation_result(apply_weight_change(runtime.workspace, data.model_dump(), session_id=lab.session_id,
                                                      before_commit=lambda: manual_metadata_guard(runtime)))

    @app.post("/api/edit")
    def edit(data: EditInput):
        with lab.idle():
            lab.check_model_context(data.model_context())
            return mutation_result(lab.require_workspace().edit(data.tensor, data.indices, data.value, data.revision))

    @app.post("/api/transform")
    def transform(data: TransformInput):
        with lab.idle():
            lab.check_model_context(data.model_context())
            return mutation_result(lab.require_workspace().transform(data.tensor, data.operation, data.value,
                data.row, data.col, data.rows, data.cols, expected_revision=data.revision))

    def history_context(data, workspace):
        if data is not None and data.session_id is not None:
            if data.session_id != lab.session_id or data.revision != workspace.revision:
                raise HTTPException(409, "The model session or revision changed. Refresh before using Undo or Redo.")

    @app.post("/api/undo")
    def undo(data: HistoryInput | None = None):
        with lab.idle():
            workspace = lab.require_workspace()
            history_context(data, workspace)
            return mutation_result(workspace.undo())

    @app.post("/api/redo")
    def redo(data: HistoryInput | None = None):
        with lab.idle():
            workspace = lab.require_workspace()
            history_context(data, workspace)
            return mutation_result(workspace.redo())

    @app.get("/api/history")
    def history():
        with lab.readable():
            return {"history": lab.require_workspace().history()}

    @app.get("/api/patch")
    def patch(session_id: str | None = Query(default=None, min_length=1, max_length=128),
              revision: int | None = Query(default=None, ge=0)):
        if (session_id is None) != (revision is None):
            raise HTTPException(422, "Supply both session_id and revision to download a specific model revision.")
        with lab.readable():
            lab.check_model_context((session_id, revision) if session_id is not None else None)
            return JSONResponse(lab.require_workspace().patch(), headers={"Content-Disposition": 'attachment; filename="weight-patch.json"'})

    @app.post("/api/patch")
    def import_patch(data: PatchInput):
        with lab.idle():
            lab.check_model_context(data.model_context())
            return mutation_result(lab.require_workspace().apply_patch(data.patch))

    @app.post("/api/export")
    def export(data: ExportInput):
        if not SAFE_NAME.fullmatch(data.name) or ".." in data.name:
            raise ValueError("Export name must use letters, digits, dots, hyphens or underscores without '..'.")
        with lab.idle():
            lab.check_model_context(data.model_context())
            destination = _inside(lab.exports_dir.resolve(), data.name)
            result = lab.require_workspace().export(destination)
            return result if isinstance(result, dict) else {"path": str(result)}

    def research(kind: str, payload: BaseModel, function, *args, **kwargs):
        with lab.idle():
            if isinstance(payload, ModelContextInput):
                lab.check_model_context(payload.model_context())
            result = function(lab.require_runtime(), *args, **kwargs)
            record = lab.record(kind, payload.model_dump(exclude={"session_id", "revision"}), result)
            return {**result, "experiment_id": record["id"]}

    @app.post("/api/predict")
    def predict(data: PredictInput):
        return research("predict", data, lambda r: r.predict(data.prompt, data.max_new_tokens))

    @app.post("/api/evaluate")
    def evaluate(data: EvaluateInput):
        return research("evaluate", data, lambda r: r.evaluate([e.model_dump() for e in data.examples]))

    @app.post("/api/sensitivity")
    def sensitivity(data: SensitivityInput):
        return research("sensitivity", data, lambda r: r.sensitivity(data.prompt, data.target, data.tensor, data.indices, data.delta))

    @app.post("/api/rank")
    def rank(data: RankInput):
        return research("rank", data, lambda r: r.rank([e.model_dump() for e in data.examples], data.tensor, data.top_k))

    @app.post("/api/ablate")
    def ablate(data: AblateInput):
        return research("ablate", data, lambda r: r.ablate([e.model_dump() for e in data.examples], data.tensor,
            data.row, data.col, data.rows, data.cols))

    @app.post("/api/decompose")
    def decompose(data: DecomposeInput):
        return research("decompose", data, lambda r: r.decompose(data.tensor, data.rank))

    @app.post("/api/optimize")
    def optimize(data: OptimizeInput):
        return research("optimize", data, lambda r: r.optimize([e.model_dump() for e in data.target_examples],
            [e.model_dump() for e in data.preserve_examples], data.tensor, data.step_size, data.max_parameters))

    @app.post("/api/activations")
    def activations(data: ActivationInput):
        return research("activations", data, lambda r: r.activations(data.prompt, data.module))

    @app.post("/api/proposals/apply")
    def apply_proposal(data: ApplyProposalInput):
        with lab.idle():
            ws = lab.require_workspace()
            candidates = list(lab.journal_dir.glob(f"*_{data.experiment_id}.json"))
            if len(candidates) != 1 or candidates[0].is_symlink():
                raise ValueError("Measured proposal was not found.")
            record = json.loads(candidates[0].read_text(encoding="utf-8"))
            if record["kind"] not in {"optimize", "guarded_optimize", "campaign"} or record["session_id"] != lab.session_id:
                raise ValueError("Proposal belongs to another experiment or model session.")
            if record["kind"] in {"guarded_optimize", "campaign"} and not record["result"].get("accepted"):
                raise ValueError("This proposal failed its preservation or holdout checks and cannot be applied.")
            if record["model_revision"] != ws.summary()["revision"]:
                raise ValueError("Weights changed after this proposal. Measure a new proposal first.")
            if self_runtime := lab.runtime:
                self_runtime.provenance()
            result = ws.apply_changes(record["result"]["changes"], record["model_revision"], label="Apply measured constrained-edit proposal")
            journal_status, journal_warning = "recorded", None
            try:
                lab.record("apply_proposal", {"proposal_experiment_id": record["id"]}, result)
            except Exception:
                # The revision-checked edit has already committed. A journal
                # error must not tell clients the mutation failed or invite a retry.
                logging.getLogger(__name__).exception("Applied proposal %s; journal persistence failed", record["id"])
                journal_status = "unconfirmed"
                journal_warning = "The edit was applied, but its audit record could not be confirmed. Export the patch before closing."
            return mutation_result({**result, "committed": True, "journal_status": journal_status,
                "journal_warning": journal_warning})

    @app.get("/api/experiments")
    def experiments(view: Literal["full", "summary"] = "full"):
        records = lab.experiment_summaries() if view == "summary" else lab.experiments()
        return {"experiments": records, "limit": MAX_EXPERIMENTS}

    @app.get("/api/experiments/export")
    def export_experiments():
        return JSONResponse({"app_version": __version__, "experiments": lab.experiments()},
            headers={"Content-Disposition": 'attachment; filename="experiments.json"'})

    @app.get("/api/experiments/{record_id}")
    def experiment_record(record_id: str, download: bool = False):
        path = lab.experiment_file(record_id)
        filename = f"neural-weight-lab-experiment-{record_id}.json" if download else None
        return FileResponse(path, media_type="application/json", filename=filename,
                            headers={"Cache-Control": "no-store"})

    @app.get("/api/snapshots/{snapshot_id}")
    def snapshot(snapshot_id: str):
        if not re.fullmatch(r"[a-f0-9]{64}", snapshot_id):
            raise ValueError("Invalid snapshot identifier.")
        path = lab.snapshots_dir / f"{snapshot_id}.json"
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError("Weight snapshot was not found.")
        return FileResponse(path, media_type="application/json", filename=f"weight-state-{snapshot_id[:12]}.json")

    from .assistant_api import register_assistant_routes
    from .hub_api import register_hub_routes
    from .import_api import register_import_routes
    from .studio_api import register_studio_routes

    register_assistant_routes(app, lab)
    register_hub_routes(app, lab)
    lab.import_jobs = register_import_routes(app, lab)
    register_studio_routes(app, lab, manual_metadata_guard)

    from .research_api import register_research_routes
    register_research_routes(app, lab)

    static = Path(__file__).with_name("static")
    app.mount("/static", StaticFiles(directory=static), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(static / "index.html", headers={"Cache-Control": "no-store"})

    return app

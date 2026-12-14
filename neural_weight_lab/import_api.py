"""Plan and publish editable copies of local quantized checkpoints."""
from __future__ import annotations

import ctypes
import errno
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
from contextlib import contextmanager
from typing import Literal
import unicodedata

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .jobs import ResearchJobs
from .tensors import TensorWorkspace

_DTYPES = {"float16": "F16", "float32": "F32"}
_MAX_CONVERSION_BYTES = 512 * 1024**3
_DISK_RESERVE = 64 * 1024**2
_MAX_TREE_ENTRIES = 8192
_MAX_TREE_DEPTH = 16
_MAX_CATALOG = 200
_QUANT_CONFIGS = ("config.json", "quant_config.json", "quantize_config.json", "quantization_config.json")
_UNSUPPORTED_FILES = {
    ".bin": "PyTorch checkpoint", ".pt": "PyTorch checkpoint", ".pth": "PyTorch checkpoint",
    ".onnx": "ONNX", ".mlmodel": "Core ML", ".tflite": "TensorFlow Lite",
}
_UNSUPPORTED_METHODS = {
    "aqlm", "exl2", "eetq", "fbgemm_fp8", "finegrained_fp8", "hqq", "mxfp4", "quanto",
    "quark", "sinq", "spqr", "torchao", "vptq",
}
_RESERVED_NAMES = {"hub", "tiny-demo", "con", "prn", "aux", "nul",
                   *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))}


class ImportPlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source: str = Field(min_length=1, max_length=1024)
    dtype: Literal["float16", "float32"] = "float16"


class ImportRequest(ImportPlanRequest):
    destination: str = Field(min_length=1, max_length=96)


def _source_path(root, value):
    parts = value.split("/")
    if ("\\" in value or ":" in value or any(unicodedata.category(char) == "Cc" for char in value)
            or any(not part or part.startswith(".") for part in parts)):
        raise ValueError("Choose a visible path relative to the models directory.")
    path = root
    for part in parts:
        path /= part
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            raise ValueError("Import sources may not contain symbolic links.")
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise ValueError("Import sources must be regular files or directories.")
    return path


def _destination_name(value):
    name = unicodedata.normalize("NFC", value)
    if (not name or len(os.fsencode(name)) > 255 or not name[0].isalnum() or name[-1] in " ."
            or not all(c.isalnum() or c in " _.-" for c in name)):
        raise ValueError("Choose one output folder name using letters, numbers, spaces, dots, dashes or underscores.")
    if name.split(".", 1)[0].casefold() in _RESERVED_NAMES:
        raise ValueError("Choose a different output folder name.")
    return name


def _assert_destination_available(root, name):
    with os.scandir(root) as entries:
        if any(unicodedata.normalize("NFC", entry.name).casefold() == name.casefold() for entry in entries):
            raise FileExistsError("That output folder already exists. Choose another name.")


def _limit(variable):
    try:
        number = int(os.environ.get(variable, _MAX_CONVERSION_BYTES))
    except ValueError as exc:
        raise ValueError(f"Set {variable} to a positive integer number of bytes.") from exc
    if not 0 < number <= 2**53 - 1:
        raise ValueError(f"Set {variable} to an integer between 1 and {2**53 - 1:,} bytes.")
    return number


def _tree(path, byte_limit, cancel_check=None):
    """Validate the entire tree and retain stats to detect changes before publication."""
    root_dev = path.lstat().st_dev
    stack = [(path, 0)]
    records = {}
    count = size = 0
    while stack:
        item, depth = stack.pop()
        if cancel_check:
            cancel_check()
        item_stat = item.lstat()
        if (item_stat.st_dev != root_dev or item.is_symlink()
                or not (stat.S_ISREG(item_stat.st_mode) or stat.S_ISDIR(item_stat.st_mode))):
            raise ValueError("Checkpoint trees must contain regular files and directories on one filesystem.")
        signature = (item_stat.st_dev, item_stat.st_ino, item_stat.st_mode, item_stat.st_size,
                     item_stat.st_mtime_ns, item_stat.st_ctime_ns)
        records[item.relative_to(path).as_posix()] = signature
        if stat.S_ISDIR(item_stat.st_mode):
            if depth >= _MAX_TREE_DEPTH:
                raise ValueError(f"Checkpoint folder depth exceeds {_MAX_TREE_DEPTH}.")
            with os.scandir(item) as items:
                for entry in items:
                    count += 1
                    if count >= _MAX_TREE_ENTRIES:
                        raise ValueError(f"Checkpoint contains more than {_MAX_TREE_ENTRIES:,} files and folders.")
                    stack.append((Path(entry.path), depth + 1))
        else:
            size += item_stat.st_size
            if size > byte_limit:
                raise ValueError(f"Checkpoint exceeds the configured limit of {byte_limit:,} bytes.")
    return records, size


def _metadata(path):
    import json

    config = path / "config.json"
    if config.is_symlink() or not config.is_file() or config.stat().st_size > 1024 * 1024:
        return {}
    try:
        value = json.loads(config.read_bytes())
    except (OSError, ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def _lookup(path):
    """Return catalog classification and the converter's two callables."""
    if path.is_file():
        extension = path.suffix.casefold()
        if extension == ".gguf":
            from .gguf_import import convert_gguf, plan_gguf

            return "gguf", plan_gguf, convert_gguf, None
        if extension in _UNSUPPORTED_FILES:
            return _UNSUPPORTED_FILES[extension], None, None, "Choose a supported quantized checkpoint or editable SafeTensors."
        return None, None, None, None
    if not path.is_dir():
        return None, None, None, None
    if any((path / name).is_symlink() for name in _QUANT_CONFIGS):
        return "quantized SafeTensors", None, None, "Checkpoint metadata must be regular local files."
    from .packed_import import convert_packed, detect_packed, plan_packed
    from .scaled_import import convert_scaled, detect_scaled, plan_scaled

    fmt = detect_packed(path)
    if fmt is not None:
        return fmt, plan_packed, convert_packed, None
    fmt = detect_scaled(path)
    if fmt is not None:
        return fmt, plan_scaled, convert_scaled, None
    config = _metadata(path)
    quant = config.get("quantization_config")
    if isinstance(quant, dict):
        name = quant.get("quant_method")
        label = name[:80] if isinstance(name, str) and name else "quantized SafeTensors"
        return label, None, None, "This quantization layout has no converter."
    for fmt in _UNSUPPORTED_METHODS:
        if config.get("quant_method") == fmt:
            return fmt, None, None, "This quantization layout has no converter."
    return None, None, None, None


def import_catalog(root: Path):
    sources = []
    visited = 0
    for directory, dirs, files in os.walk(root, followlinks=False):
        base = Path(directory)
        relative = base.relative_to(root)
        visited += 1
        if visited > 2048 or len(sources) >= _MAX_CATALOG:
            break
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not (base / d).is_symlink())
        if len(relative.parts) >= 4:
            dirs.clear()
        candidates = ([base] if relative.parts else []) + [
            base / f for f in sorted(files)
            if not f.startswith(".") and Path(f).suffix.casefold() in {*_UNSUPPORTED_FILES, ".gguf"}
        ]
        for candidate in candidates:
            if candidate.is_symlink():
                continue
            try:
                fmt, plan, _, reason = _lookup(candidate)
            except (OSError, ValueError):
                continue
            if fmt:
                source = candidate.relative_to(root).as_posix()
                sources.append({"source": source, "format": fmt, "supported": plan is not None, "reason": reason})
                if candidate == base:
                    dirs.clear()
                if len(sources) >= _MAX_CATALOG:
                    break
    return {"sources": sources, "free_bytes": shutil.disk_usage(root).free, "dtypes": list(_DTYPES)}


def _prepare(root, path, dtype, cancel_check=None):
    if dtype not in _DTYPES:
        raise ValueError("Choose float16 or float32 for the converted checkpoint.")
    snapshot, input_bytes = _tree(path, _limit("NWL_IMPORT_MAX_INPUT_BYTES"), cancel_check)
    fmt, planner, converter, reason = _lookup(path)
    plan = {
        "source": path.relative_to(root).as_posix(), "format": fmt, "dtype": dtype,
        "output_bytes": None, "free_bytes": shutil.disk_usage(root).free, "input_bytes": input_bytes,
        "runnable": None, "warnings": [], "dependencies": ["gguf"] if fmt == "gguf" else [],
        "can_convert": False, "reason": None,
    }
    if planner is None:
        plan["reason"] = reason or "No quantized checkpoint was found here."
        return plan, snapshot, None
    try:
        details = planner(path, dtype)
    except ImportError as exc:
        plan["reason"] = f"Converter dependency could not be loaded. {exc}"
        return plan, snapshot, None
    except (ValueError, RuntimeError, NotImplementedError, OSError) as exc:
        plan["reason"] = str(exc)
        return plan, snapshot, None
    if not isinstance(details, dict):
        raise RuntimeError("The checkpoint converter returned an invalid plan.")
    if cancel_check:
        cancel_check()
    for key in ("format", "source_format", "variant", "architecture", "encodings", "output_bytes",
                "tensor_count", "restored_tensors", "parameters", "runnable", "dependencies", "warnings", "files"):
        if key in details:
            plan[key] = details[key]
    if not isinstance(plan["warnings"], list) or not isinstance(plan["dependencies"], list):
        raise RuntimeError("The checkpoint converter returned invalid warnings or dependencies.")
    if "tensor_count" not in plan and type(details.get("tensors")) is int:
        plan["tensor_count"] = details["tensors"]
    if details.get("can_convert") is False or details.get("convertible") is False:
        plan["reason"] = details.get("reason") or "The converter could not prepare this checkpoint."
        return plan, snapshot, converter
    size = plan["output_bytes"]
    if type(size) is not int or size < 1:
        raise RuntimeError("The checkpoint converter did not report a valid output size.")
    if size > _limit("NWL_IMPORT_MAX_OUTPUT_BYTES"):
        plan["reason"] = "The converted checkpoint would exceed the configured output size limit."
    elif size + _DISK_RESERVE > plan["free_bytes"]:
        plan["reason"] = "Free disk space for the converted checkpoint and 64 MiB of working room."
    else:
        plan["can_convert"] = True
    return plan, snapshot, converter


def plan_import(root: Path, source: str, dtype: str):
    """Inspect a source and report whether conversion can start."""
    path = _source_path(root, source)
    return _prepare(root, path, dtype)[0]


def _publish(staged: Path, destination: Path):
    """Atomically publish a new directory without replacing any existing entry."""
    if sys.platform.startswith(("linux", "darwin")):
        libc = ctypes.CDLL(None, use_errno=True)
        staged_name, destination_name = os.fsencode(staged), os.fsencode(destination)
        if sys.platform == "darwin":
            # RENAME_EXCL is an atomic no-replacement request.
            rename = libc.renamex_np
            rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
            result = rename(staged_name, destination_name, 0x4)
        else:
            rename = getattr(libc, "renameat2", None)
            if rename is None:
                raise OSError("Atomic directory import requires renameat2 support on Linux.")
            rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            result = rename(-100, staged_name, -100, destination_name, 1)
        if result:
            error = ctypes.get_errno()
            if error in (errno.EEXIST, errno.ENOTEMPTY):
                raise FileExistsError("That output folder already exists. Choose another name.")
            raise OSError(error, os.strerror(error), destination.name)
    elif os.name == "nt":
        # Unlike POSIX rename(), Windows rename() is exclusive by default.
        staged.rename(destination)
    else:
        raise OSError("Atomic directory import is unavailable on this operating system.")


def _verify(staged, dtype, expected_runnable):
    from .runtime import ResearchRuntime

    with TensorWorkspace(staged) as workspace:
        tensors = workspace.list_tensors()
        editable = [tensor for tensor in tensors if tensor["editable"]]
        if not editable or not any(tensor["count"] for tensor in editable):
            raise ValueError("The converted checkpoint contains no editable weights.")
        if any(tensor["dtype"] != _DTYPES[dtype] for tensor in editable):
            raise ValueError("The converted checkpoint contains a different floating-point dtype.")
        summary = workspace.summary()
        runtime = ResearchRuntime(workspace).info()
        runnable = bool(expected_runnable is not False and runtime["available"])
        return {
            "runnable": runnable, "runtime_reason": None if runnable else runtime.get("reason"),
            "tensor_count": summary["tensors"], "parameters": summary["parameters"],
            "size_bytes": summary["bytes"],
        }


def convert_import(root: Path, request: ImportRequest, progress=None, cancel_check=None):
    """Build an editable copy in private staging and publish it after validation."""
    check = cancel_check or (lambda: None)
    notify = progress or (lambda completed, total, phase: None)
    source = _source_path(root, request.source)
    name = _destination_name(request.destination)
    _assert_destination_available(root, name)
    notify(0, 1, "preflight")
    check()
    plan, before, converter = _prepare(root, source, request.dtype, check)
    if not plan["can_convert"]:
        raise ValueError(plan["reason"])
    with tempfile.TemporaryDirectory(dir=root, prefix=".nwl-import-") as directory:
        staged = Path(directory) / "model"

        def on_conversion(completed, total, phase="converting"):
            check()
            notify(completed, total, "converting")

        result = converter(source, staged, request.dtype, on_conversion, check)
        result = result if isinstance(result, dict) else {}
        check()
        notify(0, 1, "validating")
        _tree(staged, _limit("NWL_IMPORT_MAX_OUTPUT_BYTES"), check)
        verified = _verify(staged, request.dtype, result.get("runnable", plan["runnable"]))
        after, _ = _tree(source, _limit("NWL_IMPORT_MAX_INPUT_BYTES"), check)
        if before != after:
            raise ValueError("The source checkpoint changed during conversion. Retry after its files are stable.")
        _assert_destination_available(root, name)
        notify(0, 1, "publishing")
        check()
        _publish(staged, root / name)
    notify(1, 1, "completed")
    warnings = list(plan["warnings"] or [])
    warnings += [warning for warning in result.get("warnings", []) or [] if warning not in warnings]
    return {**verified, "model": name, "destination": name, "source": plan["source"],
            "format": plan["format"], "dtype": request.dtype, "warnings": warnings}


def register_import_routes(app, lab):
    """Register a bounded conversion queue independent of model sessions."""
    from threading import Lock

    import_jobs = ResearchJobs(capacity=2, retained=24)
    submit_lock = Lock()
    reservations = {}

    def remove_finished_reservations():
        active = {job["id"] for job in import_jobs.list() if job["status"] in {"queued", "running"}}
        for name, (identifier, _) in tuple(reservations.items()):
            if identifier not in active:
                del reservations[name]

    @contextmanager
    def guard_import_sources(directory):
        # Hold the submission lock through the move, so a successful source
        # check cannot race with a queued conversion or a move to Trash.
        with submit_lock:
            remove_finished_reservations()
            for _, source in reservations.values():
                if source.is_relative_to(directory) or directory.is_relative_to(source):
                    raise HTTPException(409, "Cancel the conversion using this download or wait for it to finish.")
            yield

    if (hub_downloads := getattr(app.state, "hub_downloads", None)) is not None:
        hub_downloads.guard_import_sources = guard_import_sources

    @app.get("/api/import")
    def catalog():
        return import_catalog(lab.models_dir)

    @app.post("/api/import/plan")
    def plan(request: ImportPlanRequest):
        return plan_import(lab.models_dir, request.source, request.dtype)

    @app.get("/api/import/jobs")
    def jobs():
        return {"jobs": import_jobs.list()}

    @app.get("/api/import/jobs/{identifier}")
    def status(identifier: str):
        return import_jobs.get(identifier)

    @app.post("/api/import/jobs/{identifier}/cancel")
    def cancel(identifier: str):
        return import_jobs.cancel(identifier)

    @app.post("/api/import", status_code=202)
    def submit(request: ImportRequest):
        name = _destination_name(request.destination)

        def run(check_cancel):
            def report(completed, total, phase):
                check_cancel.report_progress({"phase": phase, "task_id": None,
                                              "completed_tasks": completed, "total_tasks": total})
            return convert_import(lab.models_dir, request, report, check_cancel)

        with submit_lock:
            source = _source_path(lab.models_dir, request.source)
            _assert_destination_available(lab.models_dir, name)
            remove_finished_reservations()
            if name.casefold() in reservations:
                raise FileExistsError("That output folder is reserved by a conversion job.")
            job = import_jobs.submit("model_import", None, None, run)
            reservations[name.casefold()] = job["id"], source
            return job

    return import_jobs

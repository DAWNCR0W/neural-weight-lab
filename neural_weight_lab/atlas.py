"""Resumable, checkpoint-bound per-example sensitivity maps.

The manifest names one immutable experiment. Each worker publishes a whole
example (all scores and the signed ranking index) with one directory rename.
Readers only see complete examples, even if the server stops mid-backward.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from functools import lru_cache
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .atlas_gradient import MAX_TOKENS, layout, measure
from .atlas_scores import ScoreReader, ScoreWriter
from .influence import _progress
from .prompting import prepare_prompt_dataset, _check_state
from .runtime import ResearchRuntime

SCHEMA = "nwl-weight-atlas-v1"
_ID = re.compile(r"[a-f0-9]{32}")
MAX_ATLAS_EXAMPLES = 128
_MAX_JSON = 64 * 1024 * 1024


class AtlasExample(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    prompt: str = Field(max_length=8192)
    target: str = Field(min_length=1, max_length=2048)
    group: str = Field(min_length=1, max_length=80, pattern=r"\S")


class AtlasPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(default="Weight atlas", min_length=1, max_length=80, pattern=r"\S")
    examples: list[AtlasExample] = Field(default_factory=list, max_length=MAX_ATLAS_EXAMPLES)
    scan_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    example_indices: list[Annotated[int, Field(ge=0, lt=MAX_ATLAS_EXAMPLES)]] | None = Field(
        default=None, min_length=1, max_length=MAX_ATLAS_EXAMPLES)

    method: Literal["linear", "hybrid", "curvature"] = "linear"
    precision: Literal["current", "reference", "native"] = "current"
    storage_dtype: Literal["bf16", "fp32"] = "bf16"
    probes: int = Field(default=4, ge=1, le=32)
    seed: int = Field(default=0, ge=0, le=2**63 - 1)

    @model_validator(mode="after")
    def check_plan(self):
        if bool(self.examples) == bool(self.scan_id):
            raise ValueError("Supply examples for a new atlas or a scan_id to resume one.")
        if self.scan_id and self.model_fields_set - {"scan_id", "example_indices"}:
            raise ValueError("Resume the saved atlas without changing its settings.")
        if self.method != "curvature" and {"seed", "probes"} & self.model_fields_set:
            raise ValueError("Only curvature analysis uses a seed and probes.")
        if self.example_indices:
            if len(set(self.example_indices)) != len(self.example_indices):
                raise ValueError("Each example index must be unique.")
            if self.examples and max(self.example_indices) >= len(self.examples):
                raise ValueError("Example index outside the scan plan.")
        return self


def _encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _digest(data):
    return hashlib.sha256(_encode(data)).hexdigest()


def _save(path, data):
    raw = _encode(data)
    if len(raw) > _MAX_JSON:
        raise ValueError("Atlas index exceeds the 64 MiB per-example metadata limit.")
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _read(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_JSON:
        raise ValueError("Missing or invalid atlas metadata file.")
    return json.loads(path.read_bytes())


@lru_cache(maxsize=16)
def _ranking(path, digest, stamp):
    # Hot search requests share verified immutable tensor indexes. A fresh
    # stamp always triggers revalidation, including simultaneous CLI workers.
    rows = _read(path)
    if _digest(rows) != digest:
        raise ValueError("Atlas ranking index has changed.")
    return rows


def _directory(parent, name):
    path = parent / name
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError("Atlas data must stay in regular directories inside the workspace.")
    return path


def _root(root):
    return _directory(Path(root).expanduser().resolve(), "atlases")


def _source(workspace, runtime=None):
    patch = workspace.patch()
    metadata = (runtime or ResearchRuntime(workspace)).provenance()["metadata"]
    return {"checkpoint": patch["base"]["sha256"], "edits": _digest(patch["edits"]),
            "metadata": sorted(metadata, key=lambda item: item["name"])}


def _execution(runtime, mode):
    provenance = runtime.provenance()
    execution = {k: provenance[k] for k in ("compute_dtype", "execution_precision", "backend")}
    execution.update(device=runtime._device.type, torch=version("torch"))
    if execution["backend"] == "transformers":
        execution["transformers"] = version("transformers")
    if mode in {"hybrid", "curvature"}:
        from .runtime import _torch
        torch = _torch()
        # The normal full-precision policy is implicit. Reduced-precision
        # matmul changes eligibility for the output projection on resume.
        policy = torch.get_float32_matmul_precision()
        if policy != "highest":
            execution["float32_matmul_precision"] = policy
        if runtime._device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32:
            execution["tf32"] = True
    if mode == "curvature":
        execution["sdpa"] = "math"
    return execution


def _manifest(runtime, name, examples, frozen, options):
    tensors, skipped = layout(runtime)
    if not tensors:
        raise ValueError("This model has no editable executable floating-point weights.")
    offset = 0
    for tensor in tensors:
        tensor["offset"] = offset
        offset += tensor["count"]
    execution = _execution(runtime, options["method"])
    manifest = {
        "schema": SCHEMA, "source": _source(runtime.workspace, runtime),
        "name": name, "examples": examples, "token_manifest": frozen["examples"],
        "execution": execution, "tensors": tensors, "skipped": skipped, "coordinates": offset,
        "method": "First-order zeroing delta of mean target log probability (-weight * gradient)",
        "storage": "little-endian bfloat16, row-major, shared parameters counted once",
    }

    # Preserve identity and resumability of v1 linear/BF16 scans.
    if options["method"] != "linear" or options["storage_dtype"] != "bf16":
        manifest["analysis"] = options
        if options["storage_dtype"] == "fp32":
            manifest["storage"] = manifest["storage"].replace("bfloat16", "float32")
        if options["method"] == "hybrid":
            manifest["method"] = ("Analytic single-logit zeroing on eligible output rows, "
                                  "first-order elsewhere (mean target log probability)")
        if options["method"] == "curvature":
            manifest["method"] = ("Second-order zeroing with a sampled Hessian diagonal "
                                  "(mean target log probability)")
    return manifest


def _publish(temp, dest):
    # A competing worker may finish the exact same immutable shard first.
    # Replacing a populated directory is forbidden by the filesystem.
    try:
        temp.rename(dest)
    except OSError:
        if dest.is_symlink() or not dest.is_dir():
            raise


def _create(root, manifest):
    root.mkdir(parents=True, exist_ok=True)
    identifier = _digest(manifest)[:32]
    dest = _directory(root, identifier)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=root, prefix=".plan-") as directory:
            temp = Path(directory) / "data"
            temp.mkdir()
            _save(temp / "manifest.json", {"created_at": datetime.now(timezone.utc).isoformat(),
                                           "plan": manifest})
            _publish(temp, dest)
    return Atlas(dest, manifest["source"])


class Atlas:
    def __init__(self, path, source):
        self.path = path
        self.id = path.name
        data = _read(path / "manifest.json")
        plan = data["plan"]
        if plan.get("schema") != SCHEMA or _digest(plan)[:32] != self.id or plan["source"] != source:
            raise ValueError("Atlas does not match the current checkpoint, metadata or edits.")
        self.created_at = data["created_at"]
        self.plan = plan
        self.options = plan.get("analysis", {"method": "linear", "storage_dtype": "bf16"})
        self.mode = self.options["method"]
        self.storage_dtype = self.options["storage_dtype"]
        self.bytes_per_example = {"bf16": 2, "fp32": 4}[self.storage_dtype] * plan["coordinates"]
        self.tensors = plan["tensors"]
        self.examples = plan["examples"]
        self.skipped = plan["skipped"]
        self.completed = []
        self._records = {}
        self._summaries = {}
        for i in range(len(self.examples)):
            folder = self.folder(i)
            if folder.exists():
                self._register(i)

    def folder(self, index):
        if type(index) is not int or not 0 <= index < len(self.examples):
            raise ValueError("Example index outside the scan plan.")
        return _directory(self.path, f"example-{index:02d}")

    def _register(self, index):
        folder = self.folder(index)
        record = _read(folder / "measurement.json")
        scores = folder / f"scores.{self.storage_dtype}"
        if (record["id"] != self.id or record["index"] != index or scores.is_symlink()
                or not scores.is_file() or scores.stat().st_size != self.bytes_per_example
                or scores.stat().st_mtime_ns != record["mtime_ns"]):
            raise ValueError("Atlas scores are incomplete or changed. Check the saved files.")
        self._records[index] = record
        self.completed.append(index)
        self.completed.sort()

    def info(self):
        return {"id": self.id, "created_at": self.created_at, "name": self.plan["name"],
                "mode": self.mode, "storage_dtype": self.storage_dtype, "analysis": self.options,
                "schema": SCHEMA, "examples": self.examples, "completed": list(self.completed),
                "coordinates": self.plan["coordinates"], "bytes_per_example": self.bytes_per_example,
                "excluded": sum(row["count"] for row in self.skipped),
                "method": self.plan["method"], "storage": self.plan["storage"],
                "execution": self.plan["execution"],
                "measurements": [{k: self._records[i][k] for k in (
                    "index", "score", "observed_tensors", "observed_coordinates", "target_tokens",
                    "head", "curvature"
                ) if k in self._records[i]} for i in self.completed]}

    def summary(self, index):
        if index not in self.completed:
            raise ValueError("This example has not finished scanning.")
        if index not in self._summaries:
            path = self.folder(index) / "ranking.json"
            if path.is_symlink():
                raise ValueError("Atlas ranking index may not be a symbolic link.")
            stat = path.stat()
            stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
            self._summaries[index] = _ranking(path, self._records[index]["ranking_sha256"], stamp)
        return self._summaries[index]

    def reader(self, index):
        if index not in self.completed:
            raise ValueError("This example has not finished scanning.")
        return ScoreReader(self.folder(index) / f"scores.{self.storage_dtype}", self.tensors,
                           storage_dtype=self.storage_dtype)

    def unused(self, index):
        return frozenset(self._records[index]["unused"])

    def score_source(self, index, tensor, indices):
        record = self._records[index]
        if tensor in record["unused"]:
            return "unused"
        head = record.get("head") or {}
        if tensor == head.get("tensor") and indices and indices[0] not in head["excluded_rows"]:
            return "analytic"
        return "curvature" if self.mode == "curvature" else "linear"


def open_atlas(workspace, root, scan_id, *, source=None):
    if not isinstance(scan_id, str) or not _ID.fullmatch(scan_id):
        raise ValueError("Invalid atlas identifier.")
    path = _directory(_root(root), scan_id)
    if not path.exists():
        raise FileNotFoundError("No atlas with that identifier.")
    return Atlas(path, source or _source(workspace))


def list_atlases(workspace, root, *, source=None):
    directory = _root(root)
    if not directory.exists():
        return []
    source = source or _source(workspace)
    scans = []
    for path in directory.iterdir():
        if path.is_symlink() or not path.is_dir() or not _ID.fullmatch(path.name):
            continue
        try:
            scans.append(Atlas(path, source).info())
        except (ValueError, KeyError, TypeError, OSError):
            # Foreign checkpoints, incomplete transfers and malformed manifests
            # never block access to other independent atlases.
            continue
    return sorted(scans, key=lambda scan: scan["created_at"], reverse=True)


def run_atlas(runtime, root, plan: AtlasPlan, cancel_check=None):
    revision = runtime.revision
    runtime._cancel(cancel_check)
    _progress(cancel_check, "preflight")
    if plan.scan_id:
        previous = open_atlas(runtime.workspace, root, plan.scan_id)
        name, examples = previous.plan["name"], previous.examples
        options = previous.options
        precision = previous.plan["execution"]["execution_precision"]
    else:
        name, examples = plan.name, [x.model_dump() for x in plan.examples]
        options = {"method": plan.method, "storage_dtype": plan.storage_dtype}
        if plan.method == "curvature":
            options.update(probes=plan.probes, seed=plan.seed)
        precision = plan.precision
    runtime = runtime.for_precision(precision)
    analyze = measure
    if options["method"] == "hybrid":
        from .atlas_head import measure_head
        analyze = measure_head
    elif options["method"] == "curvature":
        from functools import partial
        from .atlas_curvature import measure_curvature
        analyze = partial(measure_curvature, probes=options["probes"], seed=options["seed"])
    indices = plan.example_indices or list(range(len(examples)))
    if max(indices) >= len(examples):
        raise ValueError("Example index outside the scan plan.")
    _, frozen = prepare_prompt_dataset(runtime, [{**e, "split": "edit"} for e in examples],
                                       check_cancel=cancel_check)
    if any(max(1, len(r["input_ids"])) + r["target_tokens"] > MAX_TOKENS for r in frozen["examples"]):
        raise ValueError(f"Shorten each prompt and target to {MAX_TOKENS} tokens or fewer.")
    manifest = _manifest(runtime, name, examples, frozen, options)
    if plan.scan_id and _digest(manifest)[:32] != plan.scan_id:
        raise ValueError("Resume with the original device type, precision, software and prompt encoding.")
    scan = _create(_root(root), manifest)
    pending = [i for i in indices if i not in scan.completed]
    required = len(pending) * (scan.bytes_per_example + 4096 * len(scan.tensors))
    if required > shutil.disk_usage(scan.path).free:
        raise ValueError(f"Atlas needs about {required:,} free bytes. Use fewer examples or free disk space.")
    total = len(indices)
    _progress(cancel_check, "scanning", total - len(pending), total)
    for n, i in enumerate(pending, start=1):
        _check_state(runtime, revision, cancel_check)
        with tempfile.TemporaryDirectory(dir=scan.path, prefix=f".work-{i}-") as directory:
            temp = Path(directory) / "data"
            temp.mkdir()
            path = temp / f"scores.{scan.storage_dtype}"
            with ScoreWriter(path, scan.tensors, cancel_check=cancel_check, storage_dtype=scan.storage_dtype) as writer:
                result = analyze(runtime, examples[i], writer.emit, cancel_check=cancel_check)
                rows = writer.finish(result["unused"])
            _save(temp / "ranking.json", rows)
            _save(temp / "measurement.json", {**result, "id": scan.id, "index": i,
                                              "mtime_ns": path.stat().st_mtime_ns,
                                              "ranking_sha256": _digest(rows)})
            _check_state(runtime, revision, cancel_check)
            _publish(temp, scan.folder(i))
        scan._register(i)
        _progress(cancel_check, "scanning", total - len(pending) + n, total)
    _progress(cancel_check, "completed", total, total)
    return Atlas(scan.path, manifest["source"]).info()

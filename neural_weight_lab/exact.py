"""Checkpoint-bound exhaustive finite interventions, including partial, resumable runs."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .atlas import (AtlasExample, MAX_ATLAS_EXAMPLES, _ID, _digest, _directory, _manifest, _publish,
                    _read, _save, _source)
from .atlas_gradient import MAX_TOKENS, _read_chunk
from .atlas_query import _by_name, _layer, _validate_indices
from .exact_head import HeadEvaluator, UnsupportedHeadError
from .exact_replay import ReplayEvaluator
from .exact_store import ExactStore, SOURCES
from .exact_tail import TailEvaluator
from .influence import _progress
from .influence_discovery import _assert_safe_to_trace
from .influence_probe import _encode_examples
from .prompting import _check_state, _preserve_rng, prepare_prompt_dataset
from .runtime import _torch

SCHEMA = "nwl-exact-interventions-v1"
_MAX = 2**53 - 1
_Index = Annotated[int, Field(ge=0, le=_MAX)]
_Example = Annotated[int, Field(ge=0, lt=MAX_ATLAS_EXAMPLES)]
_IMMUTABLE = {"examples", "name", "strategy", "precision", "batch_size", "verify_every"}


class ExactCoordinate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tensor: str = Field(min_length=1, max_length=2048)
    indices: list[_Index] = Field(max_length=32)


class ExactPlan(BaseModel):
    """Only the experiment definition enters the identity. Worker bounds are transient."""
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(default="Exact weight effects", min_length=1, max_length=80, pattern=r"\S")
    examples: list[AtlasExample] = Field(default_factory=list, max_length=MAX_ATLAS_EXAMPLES)
    scan_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    strategy: Literal["auto", "full"] = "auto"
    precision: Literal["reference", "native", "current"] = "reference"
    batch_size: int = Field(default=1, ge=1, le=128)
    verify_every: int = Field(default=0, ge=0, le=_MAX)
    example_indices: list[_Example] | None = Field(default=None, min_length=1, max_length=MAX_ATLAS_EXAMPLES)
    max_cases: int | None = Field(default=None, ge=1, le=_MAX)
    tensor: str = Field(default="", max_length=2048)
    start: _Index = 0
    stop: _Index | None = None
    worker_count: int = Field(default=1, ge=1, le=1_000_000)
    worker_index: int = Field(default=0, ge=0, lt=1_000_000)
    analytic_only: bool = False
    priority: list[ExactCoordinate] = Field(default_factory=list, max_length=256)
    only_priority: bool = False
    verify_priority: bool = False

    @model_validator(mode="after")
    def validate_request(self):
        if bool(self.examples) == bool(self.scan_id):
            raise ValueError("Supply examples for a new scan or a scan_id to continue.")
        if self.scan_id and self.model_fields_set & _IMMUTABLE:
            raise ValueError("Continue with the saved scan settings.")
        if self.example_indices:
            if len(set(self.example_indices)) != len(self.example_indices):
                raise ValueError("Each example must be selected only once.")
            if self.examples and max(self.example_indices) >= len(self.examples):
                raise ValueError("Example index outside this plan.")
        if self.strategy == "full" and (self.batch_size != 1 or self.analytic_only):
            raise ValueError("Full replay requires a single independent intervention per forward.")
        if self.worker_index >= self.worker_count:
            raise ValueError("Worker indices run from zero to worker_count minus one.")
        if self.stop is not None and self.stop <= self.start:
            raise ValueError("The exclusive stop must be larger than the starting offset.")
        if self.verify_priority and (not self.only_priority or self.max_cases is not None):
            raise ValueError("Verify selected coordinates with only_priority and no case budget.")
        if self.only_priority and not self.priority:
            raise ValueError("Choose at least one coordinate to measure.")
        if self.priority and (self.tensor or self.start or self.stop is not None or self.worker_count > 1
                              or self.analytic_only):
            raise ValueError("Use priorities separately from ranges, workers or analytic-only runs.")
        return self


def _root(root):
    return _directory(Path(root).expanduser().resolve(), "exact")


def _identity(runtime, examples, name, frozen, settings):
    # Reuse only the canonical checkpoint layout, execution policy and provenance.
    # No legacy scan data or first-order score participates in this experiment.
    plan = _manifest(runtime, name, examples, frozen, {"method": "hybrid", "storage_dtype": "fp32"})
    plan.update(schema=SCHEMA, analysis=settings, method="Single-scalar zeroing, mean target log probability change",
                storage="little-endian float64, row-major, one observation per coordinate and example")
    if plan["coordinates"] * len(examples) > _MAX:
        raise ValueError("Too many weight-example pairs for this scan. Split the examples across plans.")
    return plan


class ExactScan:
    def __init__(self, path, source):
        self.path, self.id = path, path.name
        metadata = _read(path / "manifest.json")
        plan = metadata["plan"]
        if (plan.get("schema") != SCHEMA or _digest(plan)[:32] != self.id
                or plan["source"] != source):
            raise ValueError("Exact scan does not match the checkpoint, metadata or edits.")
        self.plan = plan
        self.created_at = metadata["created_at"]
        self.examples, self.tensors = plan["examples"], plan["tensors"]
        if not (path / "evidence.sqlite3").is_file():
            raise ValueError("Missing exact evidence database. Check the transferred scan.")
        self.store = ExactStore(path, plan)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.store.close()

    def info(self, details=False):
        n = len(self.examples)
        coordinates = self.plan["coordinates"]
        total = coordinates * n
        counts = dict.fromkeys(SOURCES[1:], 0)
        sizes, completed = Counter(), Counter()
        per_example = [0] * n
        for row in self.tensors:
            sizes[_layer(row["tensor"])] += n * row["count"]
        checked = 0
        maximum = 0.
        for row in self.store.stats():
            counts[row["source"]] += row["count"]
            completed[_layer(row["tensor"])] += row["count"]
            per_example[row["example"]] += row["count"]
            checked += row["checked"]
            maximum = max(maximum, row["max_error"] or 0.)
        done = sum(counts.values())
        actual = (self.path / "evidence.sqlite3").stat().st_size
        try:
            actual += (self.path / "evidence.sqlite3-wal").stat().st_size
        except FileNotFoundError:
            pass
        result = dict(
            id=self.id, schema=SCHEMA, name=self.plan["name"], created_at=self.created_at,
            examples=self.examples, execution=self.plan["execution"], **self.plan["analysis"],
            coordinates=coordinates, total=total, completed=done, pending=total-done, complete=done == total,
            checked=checked, max_error=maximum, counts=counts, storage_bytes=actual, projected_bytes=total * 8,
            excluded=sum(row["count"] for row in self.plan["skipped"]),
            layers=[dict(layer=k, total=sizes[k], completed=completed[k]) for k in
                    sorted(sizes, key=lambda key: (key == "other", int(key) if key != "other" else 0))],
            by_example=[dict(example_index=i, total=coordinates, completed=v) for i, v in enumerate(per_example)],
        )
        if details:
            result.update(tensors=self.tensors, skipped=self.plan["skipped"])
        return result


def open_exact(workspace, root, scan_id, *, source=None):
    if not isinstance(scan_id, str) or not _ID.fullmatch(scan_id):
        raise ValueError("Invalid exact scan identifier.")
    path = _directory(_root(root), scan_id)
    if not path.exists():
        raise FileNotFoundError("No exact scan with that identifier.")
    return ExactScan(path, source or _source(workspace))


def list_exact(workspace, root, *, source=None):
    directory = _root(root)
    if not directory.exists():
        return []
    source = source or _source(workspace)
    results = []
    for path in directory.iterdir():
        if not _ID.fullmatch(path.name) or not path.is_dir() or path.is_symlink():
            continue
        try:
            with ExactScan(path, source) as scan:
                results.append(scan.info())
        except (KeyError, TypeError, ValueError, OSError, sqlite3.DatabaseError):
            continue
    return sorted(results, key=lambda entry: entry["created_at"], reverse=True)


def _create(root, plan):
    directory = _root(root)
    directory.mkdir(parents=True, exist_ok=True)
    dest = _directory(directory, _digest(plan)[:32])
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=directory, prefix=".new-") as scratch:
            temp = Path(scratch) / "data"
            temp.mkdir()
            _save(temp / "manifest.json", {"created_at": datetime.now(timezone.utc).isoformat(), "plan": plan})
            ExactStore(temp, plan).close()
            _publish(temp, dest)
    return ExactScan(dest, plan["source"])


def merge_exact(workspace, root, other_root, scan_id, cancel_check=None):
    """Import only checked, complete chunks with matching checkpoint and computation identity."""
    if _root(root) == _root(other_root):
        raise ValueError("Choose a different source workspace for the merge.")
    with open_exact(workspace, other_root, scan_id) as other, _create(root, other.plan) as dest:
        if dest.plan != other.plan:
            raise ValueError("These scans have incompatible plans.")
        added = 0
        with other.store.snapshot():
            total = sum(row["count"] for row in other.store.stats())
            processed = 0
            for index, name, start, values, source, checks in other.store.iter_blocks():
                if cancel_check:
                    cancel_check()
                workspace._ensure_unchanged()
                added += dest.store.publish(index, name, start, values, source, checks=checks)
                processed += len(values)
                _progress(cancel_check, "scanning", processed, max(total, 1))
        return {**dest.info(), "added": added}


def _selection(manifest, request):
    names = _by_name(manifest["tensors"])
    priority = []
    for item in request.priority:
        row = names.get(item.tensor)
        if row is None:
            raise ValueError("Priority coordinate is outside the executable model.")
        _validate_indices(item.indices, row["shape"])
        index = 0
        for size, value in zip(row["shape"], item.indices):
            index = index * size + value
        entry = (row["tensor"], index, index + 1)
        if entry not in priority:
            priority.append(entry)
    if request.tensor and request.tensor not in names:
        raise ValueError("Tensor is outside the executable model.")
    chosen = names.get(request.tensor)
    size = chosen["count"] if chosen else manifest["coordinates"]
    stop = request.stop if request.stop is not None else size
    if stop > size or request.start >= size:
        raise ValueError("Requested range is outside the scan layout.")
    length = stop - request.start
    lo = request.start + length * request.worker_index // request.worker_count
    hi = request.start + length * (request.worker_index + 1) // request.worker_count
    if hi <= lo:
        raise ValueError("This worker has no coordinates. Use fewer workers.")
    base = chosen["offset"] if chosen else 0
    ranges = []
    if not request.only_priority:
        for row in manifest["tensors"]:
            left = max(0, lo + base - row["offset"])
            right = min(row["count"], hi + base - row["offset"])
            if left < right:
                ranges.append((row["tensor"], left, right))
    return priority, ranges


def _ordered(ranges, head, tail, analytic_only):
    """Visit the fast analytic ranges before doing independent downstream forwards."""
    outputs, finals, direct = [], [], []
    for name, start, stop in ranges:
        if tail and tail.supports(name):
            finals.append((name, start, stop, "tail"))
            continue
        cursor = start
        for a, b in head.eligible_ranges(name) if head else ():
            lo, hi = max(start, a), min(stop, b)
            if lo >= hi:
                continue
            if lo > cursor:
                direct.append((name, cursor, lo, "direct"))
            outputs.append((name, lo, hi, "head"))
            cursor = hi
        if cursor < stop:
            direct.append((name, cursor, stop, "direct"))
    yield from outputs
    yield from sorted(finals, key=lambda item: item[2]-item[1])
    if not analytic_only:
        yield from direct


class _ExampleRun:
    """Own all temporary activations for a single prompt. Replays are created on demand."""

    def __init__(self, scan, runtime, index, check, stack):
        from .prompting import _token_hash

        self.scan, self.runtime, self.index = scan, runtime, index
        self.revision = runtime.revision
        self.check, self.stack = check, stack
        self.settings = scan.plan["analysis"]
        self.replays = {}
        (prompt, target), = _encode_examples(runtime, [scan.examples[index]], generation_tokens=0)
        frozen = scan.plan["token_manifest"][index]
        if prompt != (frozen["input_ids"] or [runtime._bos()]) or _token_hash(target) != frozen["target_token_sha256"]:
            raise ValueError("The tokenizer does not match this exact scan.")
        self.args = (runtime, prompt, target, check)
        self.head = self.tail = None
        if self.settings["strategy"] == "auto":
            self.head, self.tail = HeadEvaluator(*self.args), TailEvaluator(*self.args)
            stack.callback(self.head.close)
            stack.callback(self.tail.close)

    def replay(self, strategy):
        if strategy not in self.replays:
            batch = self.settings["batch_size"] if strategy == "auto" else 1
            instance = ReplayEvaluator(*self.args, batch_size=batch, strategy=strategy)
            self.stack.callback(instance.close)
            self.replays[strategy] = instance
        return self.replays[strategy]

    def ranges(self, phase, positions):
        if phase == "priority":
            for item in positions:
                yield from _ordered([item], self.head, self.tail, False)
            return
        for entry in _ordered(positions, self.head, self.tail, phase != "direct"):
            if entry[3] == phase:
                yield entry

    def block(self, name, start, stop, method):
        if method == "head":
            return self.head.evaluate(name, start, stop), "head"
        if method == "tail":
            return self.tail.evaluate(name, start, stop), "tail"
        if method == "zero":
            return np.zeros(stop - start, dtype=np.float64), "zero"
        return self.replay(self.settings["strategy"]).evaluate(name, start, stop)

    def pair(self, positions):
        """Append an independent direct value to selected records, including older observations."""
        store = self.scan.store
        for name, left, right in positions:
            self.runtime._cancel(self.check)
            values, sources = store.read(self.index, name, left, right)
            method = SOURCES[int(sources[0])]
            if method == "pending":
                raise ValueError("Cannot check a missing intervention.")
            if method not in {"full", "zero"} and store.check(self.index, name, left) is None:
                direct, _ = self.replay("full").evaluate(name, left, right)
                _check_state(self.runtime, self.revision, self.check)
                store.publish(self.index, name, left, values, method,
                              checks=[dict(offset=left, direct=float(direct[0]))])
            yield 1

    def measure(self, phase, positions, budget, analytic_only):
        every = self.settings["verify_every"]
        direct_chunk = max(16, self.settings["batch_size"])
        for name, start, stop, method in self.ranges(phase, positions):
            self.runtime._cancel(self.check)
            for left, right in self.scan.store.gaps(self.index, name, start, stop):
                while left < right and budget:
                    self.runtime._cancel(self.check)
                    size = {"head": 524288, "tail": 2048, "direct": direct_chunk}[method]
                    if every:
                        size = min(size, 16 * every)
                    end = min(left + min(size, budget), right)
                    if shutil.disk_usage(self.scan.path).free < 32 * 1024**2 + 24 * (end-left):
                        raise ValueError("Low disk space. Completed ranges are saved. Free space and continue.")
                    route = method
                    if method == "direct":
                        # A coefficient that is already zero is a proven no-op.
                        # Keep this provenance independent of worker and chunk boundaries.
                        weights = self.runtime._params[name].detach()
                        zero = _read_chunk(self.runtime, weights, left, end-left).eq(0).cpu().numpy()
                        boundaries = np.flatnonzero(zero[1:] != zero[:-1])
                        if len(boundaries):
                            end = left + int(boundaries[0]) + 1
                        if zero[0]:
                            route = "zero"
                    try:
                        values, source = self.block(name, left, end, route)
                    except UnsupportedHeadError:
                        if analytic_only:
                            return
                        # A changed projection must never silently use a first-order substitute.
                        method = "direct"
                        continue
                    checks = []
                    if every and source not in ("full", "zero"):
                        offsets = list(range(left + (-left % every), end, every))
                        if offsets:
                            direct, _ = self.replay("full").evaluate_indices(name, offsets)
                            checks = [dict(offset=i, direct=float(v)) for i, v in zip(offsets, direct)]
                    _check_state(self.runtime, self.revision, self.check)
                    if len(values) != end-left:
                        raise ValueError("Incomplete intervention range.")
                    count = self.scan.store.publish(self.index, name, left, values, source, checks=checks)
                    left = end
                    budget -= count
                    yield count
                    if not budget:
                        return


def _notify(check, identifier, done, total, **metrics):
    notify = getattr(check, "report_progress", None)
    if notify:
        notify(dict(phase="scanning", task_id=identifier, completed_tasks=done, total_tasks=total, **metrics))


def _run(scan, runtime, request, indices, priority, ranges, cancel_check):
    initial = scan.info()
    revision = runtime.revision
    if request.verify_priority:
        total = len(indices) * len(priority)
        added = finished = 0
        _notify(cancel_check, scan.id, finished, total)
        for index in indices:
            _check_state(runtime, revision, cancel_check)
            with ExitStack() as stack:
                runner = _ExampleRun(scan, runtime, index, cancel_check, stack)
                added += sum(runner.measure("priority", priority, len(priority), False))
                for count in runner.pair(priority):
                    finished += count
                    _notify(cancel_check, scan.id, finished, total)
        return added
    width = sum(right-left for _, left, right in ranges)
    if width == initial["coordinates"] and not request.analytic_only:
        available = sum(width - initial["by_example"][i]["completed"] for i in indices)
    else:
        # Range and worker progress counts only unfinished cases in scope.
        available = 0
        for i in indices:
            _check_state(runtime, revision, cancel_check)
            with ExitStack() as stack:
                selected = ranges or priority
                if request.analytic_only:
                    runner = _ExampleRun(scan, runtime, i, cancel_check, stack)
                    selected = (entry[:3] for entry in _ordered(ranges, runner.head, runner.tail, True))
                for name, lo, hi in selected:
                    runtime._cancel(cancel_check)
                    available += sum(b-a for a, b in scan.store.gaps(i, name, lo, hi))
    limit = min(request.max_cases or _MAX, available, initial["pending"])
    _notify(cancel_check, scan.id, 0, max(1, limit))
    if not limit:
        return 0
    # Finish useful work across prompts first. Direct interventions can be orders of
    # magnitude slower than a vocabulary update. Never strand all later prompts behind them.
    phases = ["priority"] if priority else []
    if ranges:
        if scan.plan["analysis"]["strategy"] == "auto":
            phases.extend(["head", "tail"])
        if not request.analytic_only:
            phases.append("direct")
    added = 0
    coverage = [e["completed"] for e in initial["by_example"]]
    for phase in phases:
        if added >= limit:
            break
        phase_start, prior = time.monotonic(), added
        remaining = sorted(indices, key=coverage.__getitem__)
        while remaining and added < limit:
            deferred = []
            for j, index in enumerate(remaining):
                if added >= limit:
                    break
                quota = limit-added
                if request.max_cases is not None:
                    quota = (quota + len(remaining)-j-1) // (len(remaining)-j)
                _check_state(runtime, revision, cancel_check)
                before = added
                with ExitStack() as stack:
                    runner = _ExampleRun(scan, runtime, index, cancel_check, stack)
                    work = priority if phase == "priority" else ranges
                    for count in runner.measure(phase, work, quota, request.analytic_only):
                        added += count
                        coverage[index] += count
                        rate = (added - prior) / max(1e-6, time.monotonic() - phase_start)
                        _notify(cancel_check, scan.id, added, limit, method=phase, phase_rate=rate)
                if added - before == quota:
                    deferred.append(index)
            # Redistribute unused slots if some examples were already complete.
            remaining = deferred
    return added


def run_exact(runtime, root, plan: ExactPlan, cancel_check=None):
    """Run a bounded pilot or all remaining positions. Committed ranges survive cancellation."""
    started = time.monotonic()
    runtime._cancel(cancel_check)
    _progress(cancel_check, "preflight")
    if plan.scan_id:
        with open_exact(runtime.workspace, root, plan.scan_id) as previous:
            name, examples = previous.plan["name"], previous.examples
            settings = previous.plan["analysis"]
            precision = previous.plan["execution"]["execution_precision"]
    else:
        name, examples, precision = plan.name, [x.model_dump() for x in plan.examples], plan.precision
        settings = plan.model_dump(include={"strategy", "batch_size", "verify_every"})
    if plan.analytic_only and settings["strategy"] == "full":
        raise ValueError("Analytic-only work is incompatible with the full replay strategy.")
    indices = plan.example_indices or list(range(len(examples)))
    if max(indices) >= len(examples):
        raise ValueError("Example index outside this scan.")
    runtime = runtime.for_precision(precision)
    revision = runtime.revision
    _, frozen = prepare_prompt_dataset(runtime, [{**e, "split": "edit"} for e in examples],
                                       check_cancel=cancel_check)
    if any(max(1, len(r["input_ids"])) + r["target_tokens"] > MAX_TOKENS for r in frozen["examples"]):
        raise ValueError(f"Shorten each prompt and target to {MAX_TOKENS} tokens or fewer.")
    torch = _torch()
    _assert_safe_to_trace(runtime, torch)
    manifest = _identity(runtime, examples, name, frozen, settings)
    if plan.scan_id and _digest(manifest)[:32] != plan.scan_id:
        raise ValueError("Use the original device type, precision, software and tokenization to resume.")
    priority, ranges = _selection(manifest, plan)
    with _create(root, manifest) as scan, _preserve_rng(), torch.no_grad(), torch.autocast(
            device_type=runtime._device.type, enabled=False):
        _check_state(runtime, revision, cancel_check)
        before = scan.info()
        added = _run(scan, runtime, plan, indices, priority, ranges, cancel_check)
        _check_state(runtime, revision, cancel_check)
        result = scan.info()
        elapsed = time.monotonic() - started
        rate = added / elapsed if elapsed > 0 else 0.
        # Do not extrapolate fast analytic coverage over the much slower replay stages.
        eta = 0. if result["complete"] else None
        direct = {"replay", "batch", "full"}
        direct_count = sum(result["counts"][name] - before["counts"][name] for name in direct)
        if (rate and not plan.only_priority and not plan.analytic_only and not plan.tensor
                and not plan.stop and not plan.start and plan.worker_count == 1
                and (settings["strategy"] == "full" or direct_count == added)):
            eta = result["pending"] / rate
        checked_now = result["checked"] - before["checked"]
        finished = max(1, added, checked_now)
        _progress(cancel_check, "completed", finished, finished)
        return {**result, "added": added, "checked_now": checked_now, "elapsed_seconds": elapsed, "rate": rate, "eta_seconds": eta}

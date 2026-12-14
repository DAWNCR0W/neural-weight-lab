"""Bounded, serial research jobs with cooperative cancellation.

The caller owns the model lock. A cancelled job is terminal only after its
runner has unwound all intervention contexts. No thread is killed mid-kernel.
"""
from __future__ import annotations

import copy
import json
import re
import threading
import uuid
from collections import deque
from datetime import datetime, timezone


class JobCancelled(Exception):
    """Cooperative cancellation after intervention contexts have unwound."""


def partial_evidence(exc):
    """Retain bounded incomplete study evidence without calling it success."""
    value = getattr(exc, "partial_result", None)
    if (not isinstance(value, dict) or value.get("schema") not in {
            "nwl-replication-report-v1", "nwl-evaluation-report-v1",
            "nwl-evaluation-suite-report-v1", "nwl-evaluation-suite-report-v2"}
            or value.get("status") not in {"failed", "cancelled"}
            or "aggregate" not in value or value["aggregate"] is not None):
        return None
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode("utf-8")) > 8 * 1024 * 1024:
            return None
        return json.loads(encoded)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None


def _now():
    return datetime.now(timezone.utc).isoformat()


class ResearchJobs:
    def __init__(self, capacity=8, retained=64):
        self.capacity = capacity
        self.retained = retained
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._pending = deque()
        self._jobs = {}
        self._events = {}
        self._closed = False
        self._worker = threading.Thread(target=self._work, name="nwl-research", daemon=True)
        self._worker.start()

    @property
    def busy(self):
        with self._lock:
            return any(j["status"] in {"queued", "running"} for j in self._jobs.values())

    def submit(self, kind, session_id, revision, runner):
        with self._lock:
            if self._closed:
                raise ValueError("The research worker is shutting down.")
            active = sum(j["status"] in {"queued", "running"} for j in self._jobs.values())
            if active >= self.capacity:
                raise ValueError("Research queue is full. Cancel a job or wait for it to finish.")
            terminal = [k for k, v in self._jobs.items() if v["status"] not in {"queued", "running"}]
            for key in terminal[:max(0, len(self._jobs) - self.retained + 1)]:
                self._jobs.pop(key, None)
                self._events.pop(key, None)
            identifier = uuid.uuid4().hex
            self._jobs[identifier] = {
                "id": identifier, "kind": kind, "session_id": session_id,
                "model_revision": revision, "status": "queued", "cancel_requested": False,
                "created_at": _now(), "started_at": None, "finished_at": None,
                "result": None, "error": None, "progress": None,
            }
            self._events[identifier] = threading.Event()
            self._pending.append((identifier, runner))
            self._condition.notify()
            return copy.deepcopy(self._jobs[identifier])

    def _work(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending or self._closed)
                if not self._pending:
                    return
                identifier, runner = self._pending.popleft()
            self._run(identifier, runner)

    def _run(self, identifier, runner):
        with self._lock:
            # A cancelled queued job may already have been evicted by retention.
            job = self._jobs.get(identifier)
            if job is None or job["status"] != "queued":
                return
            event = self._events[identifier]
            job.update(status="running", started_at=_now())

        def check_cancel():
            if event.is_set():
                raise JobCancelled("Research job cancelled; temporary interventions were restored.")

        def report_progress(value):
            # Only bounded phase metadata belongs in polling responses. Model
            # inputs, measurements and partial results remain in evidence.
            phases = {"preflight", "baseline", "current", "completed"}
            limit = 8
            if job["kind"] == "atlas":
                phases = {"preflight", "scanning", "completed"}
                limit = 128
            if job["kind"] in {"atlas_roles", "atlas_dose", "atlas_exact", "atlas_exact_search"}:
                phases = {"preflight", "scanning", "screening", "probing", "sampling", "completed"}
                limit = 2**53 - 1
            if job["kind"] == "model_import":
                phases = {"preflight", "converting", "validating", "publishing", "completed"}
                limit = 2**53 - 1
            if job["kind"] == "influence":
                phases = {"preflight", "screening", "probing", "completed"}
                limit = 10_000_000
            keys = {"phase", "task_id", "completed_tasks", "total_tasks"}
            if job["kind"] == "atlas_exact" and isinstance(value, dict) and "method" in value:
                keys.update({"method", "phase_rate"})
                if (value["method"] not in ("head", "tail", "direct", "priority")
                        or type(value.get("phase_rate")) not in (int, float)
                        or not 0 <= value["phase_rate"] <= 2**53):
                    raise ValueError("Invalid exact scan progress")
            if (not isinstance(value, dict)
                    or set(value) != keys
                    or value["phase"] not in phases
                    or (value["task_id"] is not None and (not isinstance(value["task_id"], str)
                        or re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", value["task_id"]) is None))
                    or type(value["completed_tasks"]) is not int or type(value["total_tasks"]) is not int
                    or not 0 <= value["completed_tasks"] <= value["total_tasks"] <= limit
                    or value["total_tasks"] < 1):
                raise ValueError("Invalid bounded research progress")
            with self._lock:
                if job["status"] == "running":
                    job["progress"] = copy.deepcopy(value)

        # Preserve the existing one-argument runner contract. Long protocols
        # can optionally publish progress without retaining request closures.
        check_cancel.report_progress = report_progress

        try:
            check_cancel()
            # The runner commits its complete evidence before returning. A late
            # cancellation must not turn a committed experiment into 'cancelled'.
            result = runner(check_cancel)
        except (JobCancelled, KeyboardInterrupt, InterruptedError) as exc:
            with self._lock:
                partial = partial_evidence(exc)
                job.update(status="cancelled", result=partial if partial and partial["status"] == "cancelled" else None,
                           error=str(exc), finished_at=_now())
        except BaseException as exc:
            with self._lock:
                partial = partial_evidence(exc)
                job.update(status="failed", result=partial if partial and partial["status"] == "failed" else None,
                           error=f"{type(exc).__name__}: {exc}", finished_at=_now())
        else:
            with self._lock:
                job.update(status="succeeded", result=result, finished_at=_now())

    def get(self, identifier):
        with self._lock:
            if identifier not in self._jobs:
                raise FileNotFoundError("Research job not found; jobs are retained only for this server session.")
            return copy.deepcopy(self._jobs[identifier])

    def list(self):
        with self._lock:
            return [copy.deepcopy({k: v for k, v in j.items() if k != "result"})
                    for j in reversed(list(self._jobs.values()))]

    def cancel(self, identifier):
        with self._lock:
            if identifier not in self._jobs:
                raise FileNotFoundError("Research job not found.")
            if self._jobs[identifier]["status"] in {"queued", "running"}:
                job = self._jobs[identifier]
                job["cancel_requested"] = True
                self._events[identifier].set()
                if job["status"] == "queued":
                    job.update(status="cancelled", finished_at=_now(),
                               error="Research job cancelled before it started.")
                    # Physically remove the closure: cancelled submissions must
                    # not accumulate in an unbounded executor queue.
                    self._pending = deque(item for item in self._pending if item[0] != identifier)
            return self.get(identifier)

    def close(self):
        with self._lock:
            self._closed = True
            for identifier, job in self._jobs.items():
                if job["status"] in {"queued", "running"}:
                    job["cancel_requested"] = True
                    self._events[identifier].set()
                    if job["status"] == "queued":
                        job.update(status="cancelled", finished_at=_now(),
                                   error="Research job cancelled before it started.")
            self._pending.clear()
            self._condition.notify_all()
        self._worker.join()

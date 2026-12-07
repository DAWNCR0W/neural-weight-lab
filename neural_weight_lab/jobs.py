"""Bounded, serial research jobs with cooperative cancellation.

The caller owns the model lock. A cancelled job is terminal only after its
runner has unwound all intervention contexts. No thread is killed mid-kernel.
"""
from __future__ import annotations

import copy
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone


class JobCancelled(Exception):
    """Internal cooperative cancellation, never an incomplete experiment."""


def _now():
    return datetime.now(timezone.utc).isoformat()


class ResearchJobs:
    def __init__(self, capacity=8, retained=64):
        self.capacity = capacity
        self.retained = retained
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nwl-research")
        self._jobs = {}
        self._events = {}
        self._closed = False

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
                "result": None, "error": None,
            }
            self._events[identifier] = threading.Event()
            self._executor.submit(self._run, identifier, runner)
            return copy.deepcopy(self._jobs[identifier])

    def _run(self, identifier, runner):
        event = self._events[identifier]

        def check_cancel():
            if event.is_set():
                raise JobCancelled("Research job cancelled; temporary interventions were restored.")

        with self._lock:
            job = self._jobs[identifier]
            job.update(status="running", started_at=_now())
        try:
            check_cancel()
            # The runner commits its complete evidence before returning. A late
            # cancellation must not turn a committed experiment into 'cancelled'.
            result = runner(check_cancel)
        except JobCancelled as exc:
            with self._lock:
                job.update(status="cancelled", error=str(exc), finished_at=_now())
        except Exception as exc:
            with self._lock:
                job.update(status="failed", error=f"{type(exc).__name__}: {exc}", finished_at=_now())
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
                self._jobs[identifier]["cancel_requested"] = True
                self._events[identifier].set()
            return self.get(identifier)

    def close(self):
        with self._lock:
            self._closed = True
            for identifier, job in self._jobs.items():
                if job["status"] in {"queued", "running"}:
                    job["cancel_requested"] = True
                    self._events[identifier].set()
        self._executor.shutdown(wait=True)

"""Cancellation must unwind model interventions before reporting completion."""
import threading
import time

import pytest

from neural_weight_lab.jobs import ResearchJobs


def finish(jobs, identifier, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = jobs.get(identifier)
        if result["status"] not in {"queued", "running"}:
            return result
        time.sleep(0.005)
    raise AssertionError("Job did not finish")


def test_queue_is_bounded_serial_and_cancel_unwinds():
    jobs = ResearchJobs(capacity=2)
    started, release = threading.Event(), threading.Event()
    restored, sequence = [], []

    def first(check):
        started.set()
        try:
            assert release.wait(3)
            check()
        finally:
            restored.append(True)

    try:
        one = jobs.submit("first", "session", 0, first)
        assert started.wait(2)
        two = jobs.submit("second", "session", 0, lambda check: sequence.append("ran"))
        with pytest.raises(ValueError, match="full"):
            jobs.submit("third", "session", 0, lambda check: {})
        assert jobs.get(two["id"])["status"] == "queued"
        assert jobs.cancel(one["id"])["cancel_requested"]
        jobs.cancel(two["id"])
        assert not restored  # Cancellation cannot kill a running operation.
        release.set()
        assert finish(jobs, one["id"])["status"] == "cancelled"
        assert restored == [True]
        assert finish(jobs, two["id"])["status"] == "cancelled"
        assert sequence == []
        assert not jobs.busy
    finally:
        release.set()
        jobs.close()


def test_failed_jobs_do_not_poison_worker_and_results_are_copied():
    jobs = ResearchJobs()
    try:
        def failing(check):
            raise ValueError("invalid example")
        failed = jobs.submit("bad", "session", 3, failing)
        result = finish(jobs, failed["id"])
        assert result["status"] == "failed" and "invalid example" in result["error"]
        good = jobs.submit("good", "session", 3, lambda check: {"values": [1]})
        result = finish(jobs, good["id"])
        result["result"]["values"].append(2)
        assert jobs.get(good["id"])["result"] == {"values": [1]}
        assert all("result" not in job for job in jobs.list())
        assert jobs.cancel(good["id"])["status"] == "succeeded"
    finally:
        jobs.close()


def test_late_cancel_does_not_hide_completed_commit():
    jobs = ResearchJobs()
    entered, release = threading.Event(), threading.Event()
    try:
        def committed(check):
            check()
            entered.set()
            assert release.wait(2)
            return {"experiment_id": "recorded"}
        job = jobs.submit("complete", "session", 0, committed)
        assert entered.wait(2)
        jobs.cancel(job["id"])
        release.set()
        result = finish(jobs, job["id"])
        assert result["status"] == "succeeded"
        assert result["result"]["experiment_id"] == "recorded"
    finally:
        release.set()
        jobs.close()


def test_shutdown_cancels_queued_work_and_retention_is_bounded():
    jobs = ResearchJobs(retained=2)
    identifiers = []
    for i in range(4):
        job = jobs.submit("done", "session", i, lambda check: {})
        identifiers.append(job["id"])
        assert finish(jobs, job["id"])["status"] == "succeeded"
    assert len(jobs.list()) == 2
    with pytest.raises(FileNotFoundError):
        jobs.get(identifiers[0])
    jobs.close()
    with pytest.raises(ValueError, match="shutting down"):
        jobs.submit("late", "session", 4, lambda check: {})


def test_cancelling_queued_work_frees_capacity_before_running_kernel_returns():
    jobs = ResearchJobs(capacity=2, retained=2)
    started, release = threading.Event(), threading.Event()
    ran = []

    def blocking(check):
        started.set()
        assert release.wait(3)
        return {}

    try:
        first = jobs.submit("blocking", "session", 0, blocking)
        assert started.wait(2)
        cancelled = jobs.submit("unused", "session", 0, lambda check: ran.append("cancelled"))
        state = jobs.cancel(cancelled["id"])
        assert state["status"] == "cancelled" and state["started_at"] is None
        replacement = jobs.submit("replacement", "session", 0, lambda check: ran.append("replacement"))
        # The retained record can disappear while its executor future is queued.
        with pytest.raises(FileNotFoundError):
            jobs.get(cancelled["id"])
        assert jobs.get(first["id"])["status"] == "running"
        # Cancellation frees storage too, not merely an active-job counter.
        for _ in range(20):
            jobs.cancel(replacement["id"])
            replacement = jobs.submit("replacement", "session", 0, lambda check: ran.append("replacement"))
            assert len(jobs._pending) <= 1
        release.set()
        assert finish(jobs, replacement["id"])["status"] == "succeeded"
        assert ran == ["replacement"]
    finally:
        release.set()
        jobs.close()


@pytest.mark.parametrize("cancelled", [False, True])
def test_partial_evidence_is_retained_only_after_unwinding_and_keeps_terminal_status(cancelled):
    from neural_weight_lab.jobs import JobCancelled
    jobs = ResearchJobs()
    restored = []
    partial = {"schema": "nwl-replication-report-v1", "status": "cancelled" if cancelled else "failed",
               "phase": "campaigns", "aggregate": None, "cells": [{"id": "first", "status": "completed"}]}

    def interrupted(check):
        try:
            error = JobCancelled("interrupted") if cancelled else RuntimeError("failed after first cell")
            error.partial_result = partial
            raise error
        finally:
            restored.append(True)

    try:
        job = jobs.submit("replication", "session", 0, interrupted)
        result = finish(jobs, job["id"])
        assert restored == [True] and result["status"] == partial["status"]
        assert result["result"] == partial and result["result"]["aggregate"] is None
        partial["cells"].clear()
        assert len(jobs.get(job["id"])["result"]["cells"]) == 1
    finally:
        jobs.close()


@pytest.mark.parametrize("invalid", [
    {"schema": "nwl-replication-report-v1", "status": "completed", "aggregate": None},
    {"schema": "nwl-replication-report-v1", "status": "failed", "aggregate": {"mean": 1}},
    {"schema": "nwl-replication-report-v1", "status": "failed", "aggregate": None, "value": float("nan")},
])
def test_invalid_or_misleading_partial_evidence_is_not_published(invalid):
    jobs = ResearchJobs()

    def failing(check):
        error = RuntimeError("invalid incomplete report")
        error.partial_result = invalid
        raise error

    try:
        job = jobs.submit("replication", "session", 0, failing)
        result = finish(jobs, job["id"])
        assert result["status"] == "failed" and result["result"] is None
    finally:
        jobs.close()


@pytest.mark.parametrize("error_type,status", [(RuntimeError, "failed"), (KeyboardInterrupt, "cancelled"),
                                               (InterruptedError, "cancelled"), (SystemExit, "failed")])
def test_incomplete_single_dataset_evidence_survives_worker_failures_and_interruptions(error_type, status):
    jobs = ResearchJobs()
    partial = {"schema": "nwl-evaluation-report-v1", "status": status, "phase": "current", "aggregate": None,
               "baseline": {"examples": [{"id": "observed", "completion": "retained answer"}]}}
    restored = []

    def interrupted(_check):
        try:
            error = error_type("comparison interrupted after its baseline")
            error.partial_result = partial
            raise error
        finally:
            restored.append(True)

    try:
        failed = jobs.submit("benchmark", "session", 0, interrupted)
        result = finish(jobs, failed["id"])
        assert restored == [True] and result["status"] == status
        assert result["result"] == partial and result["result"]["aggregate"] is None
        partial["baseline"]["examples"].clear()
        assert jobs.get(failed["id"])["result"]["baseline"]["examples"]
        next_job = jobs.submit("next", "session", 0, lambda _check: {"worker_survived": True})
        assert finish(jobs, next_job["id"])["result"] == {"worker_survived": True}
    finally:
        jobs.close()
